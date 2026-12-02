"""Runs the 2D-trained DQN (SearchTriageEnv) on top of AASEnv (3D) through a 2D *belief*.

The DQN only ever saw the 2D env's observation. Here that observation is rebuilt by `Belief`, a SearchTriageEnv whose
world is not simulated but *filled in from the 3D sensors*:

    AAS pose      -> x, y, yaw in the arena frame         (frames.ArenaFrame)
    AAS clock     -> time_left
    AAS lidar     -> two forward range readings (shield, triage approach) and, in view="lidar", known wall cells
    YOLO persons  -> person tracks (estimated position, confidence), same inverse-variance fusion as the 2D env
    forward view  -> explored / seen-wall grids. view="oracle": ray-cast over the building grid from the layout json,
                     exactly like the 2D camera (the sim has no depth sensor, this stands in for one).
                     view="lidar": the cone marks cells explored up to the walls the lidar has hit (no ground truth).

The observation vector itself is produced by the unmodified SearchTriageEnv._obs(), so it cannot drift from training.
"""
from __future__ import annotations

import math

import numpy as np

from aas_gym.frames import ArenaFrame, detection_to_arena, lidar_range
from aas_gym.search_triage_env import (EnvConfig, SearchTriageEnv, FORWARD, TURN_CW, TURN_CCW, TRIAGE, _wrap,
                                       TRIAGE_APPROACH, TRIAGE_MAX_DWELL, TRIAGE_MAX_STEPS, TRIAGE_MAX_TRIES,
                                       TRIAGE_LIDAR_MARGIN, LIDAR_OFFSET, LIDAR_LOOK)

ASSOC_K = 3.0          # association gate: k * combined (track + detection) std, ~99.7% CI under Gaussian noise
ASSOC_MIN = 0.75       # m: gate floor, so two very confident tracks still need to be genuinely close to associate
ASSOC_MAX = 4.0        # m: gate ceiling, so a detection is never associated across two clearly separate people
DONE_GATE_MULT = 2.5   # an already-triaged track gets this much more net: folding an ambiguous detection back into
                       # a done person is low-risk, while failing to do so spawns a "new" target that gets re-triaged
MIN_SCORE = 0.30      # YOLO confidence below this is ignored


def make_config(area: int = 60) -> EnvConfig:
    """The observation layout the checkpoint was trained with (288 inputs), for an area x area metre search area."""
    assert area % 10 == 0, "area must be a multiple of 10 (the map is pooled to 10 x 10)"
    return EnvConfig(width_m=float(area), height_m=float(area), flat_obs=True, map_pool=area // 10,
                     rays=True, ego_people=True, explore_feats=True, triage_action=True)


class Belief(SearchTriageEnv):
    def __init__(self, area: int = 60, occ: np.ndarray | None = None, view: str = "oracle", corner=(-1.0, -30.0)):
        super().__init__(make_config(area))
        assert view in ("oracle", "lidar")
        if view == "oracle" and occ is None:
            raise ValueError("view='oracle' needs the building grid (occ)")
        self.area, self.view, self._occ_truth = area, view, occ
        self.frame = ArenaFrame(width=area, height=area, corner_x=corner[0], corner_y=corner[1])
        self.lidar_l = self.lidar_r = LIDAR_LOOK
        self.reset_belief(area / 2, 1.0, 0.0, 300.0, 0.0)

    # ------------------------------------------------------------------ state
    def reset_belief(self, x, y, yaw, time_limit, sim_t):
        self.explored = np.zeros((self.ny, self.nx), bool)
        self.known_walls = np.zeros((self.ny, self.nx), bool)
        # oracle: occlusion by the real buildings.  lidar: occlusion by the walls seen so far (same array, aliased)
        self.occ = self._occ_truth if self.view == "oracle" else self.known_walls
        self.people = np.zeros((0, 2))
        self.tracks, self.track_order = {}, []
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        self.time_limit, self.time_left, self._t0, self._t_last = float(time_limit), float(time_limit), sim_t, sim_t
        self.t, self.termination_reason = 0, None
        self._update_map()

    def sense(self, pose2d, lidar_lr, dets, sim_t):
        """Fold one new 3D observation into the belief. dets: iterable of detection rows (AASEnv "detections")."""
        self.x, self.y, self.yaw = pose2d
        self.lidar_l, self.lidar_r = lidar_range(lidar_lr[0]), lidar_range(lidar_lr[1])
        dt = max(sim_t - self._t_last, 0.0)
        self._t_last = sim_t
        self.time_left = self.time_limit - (sim_t - self._t0)
        if self.view == "lidar":
            self._mark_lidar_walls()
        self._update_map()
        for d in dets:
            self._ingest(d)
        self._merge_duplicate_tracks()
        self._dwell(dt)

    def _mark_lidar_walls(self):
        for lat, r in ((LIDAR_OFFSET, self.lidar_l), (-LIDAR_OFFSET, self.lidar_r)):
            if r < LIDAR_LOOK - 1e-6:
                hx = self.x + math.cos(self.yaw) * (r + 0.05) - math.sin(self.yaw) * lat
                hy = self.y + math.sin(self.yaw) * (r + 0.05) + math.cos(self.yaw) * lat
                ix, iy = int(hx // self.cfg.cell_size), int(hy // self.cfg.cell_size)
                if 0 <= ix < self.nx and 0 <= iy < self.ny:
                    self.known_walls[iy, ix] = True

    def _ingest(self, det):
        res = detection_to_arena(det, self.frame)
        if res is None:
            return
        x, y, score, rng = res
        c = self.cfg
        if score < MIN_SCORE or not (-1.0 <= x <= c.width_m + 1.0 and -1.0 <= y <= c.height_m + 1.0):
            return
        sigma = c.sigma_down if rng <= c.down_radius else c.sigma_fwd[0] + c.sigma_fwd[1] * rng
        pid, best = None, None
        for p, tr in self.tracks.items():
            d = math.hypot(tr["swx"] / tr["sw"] - x, tr["swy"] / tr["sw"] - y)
            # gate scales with how uncertain the track's own mean still is, not a flat distance: a
            # fresh/far track (large 1/sqrt(sw)) tolerates a farther detection before giving up on it.
            mult = DONE_GATE_MULT if tr["done"] else 1.0
            gate = float(np.clip(ASSOC_K * math.hypot(1.0 / math.sqrt(tr["sw"]), sigma) * mult,
                                 ASSOC_MIN, ASSOC_MAX * mult))
            if d < gate and (best is None or d < best):
                pid, best = p, d
        if pid is None:
            pid = len(self.tracks)
            self.tracks[pid] = dict(sw=0.0, swx=0.0, swy=0.0, conf=0.0, progress=0.0, done=False, tries=0)
            self.track_order.append(pid)
        tr, w = self.tracks[pid], 1.0 / sigma ** 2
        tr["sw"] += w
        tr["swx"] += w * x
        tr["swy"] += w * y
        tr["conf"] = float(np.clip(1.0 - (1.0 / math.sqrt(tr["sw"])) / c.conf_max_std, 0.0, 1.0))

    def _dwell(self, dt):
        """Triage progress accrues while the drone is within triage_radius of the ESTIMATED position, no seen wall between."""
        c = self.cfg
        for tr in self.tracks.values():
            if tr["done"]:
                continue
            ex, ey = tr["swx"] / tr["sw"], tr["swy"] / tr["sw"]
            if math.hypot(ex - self.x, ey - self.y) <= c.triage_radius and self._clear_known(self.x, self.y, ex, ey):
                tr["progress"] += dt
                if tr["progress"] >= c.triage_time - 1e-9:
                    tr["done"] = True

    def _merge_duplicate_tracks(self):
        """Safety net on top of the association gate: two tracks whose estimated positions end up within one
        triage_radius of each other (DONE_GATE_MULT times that if either is already triaged, same asymmetry as
        the ingest-time gate) are almost certainly the same physical person, so fold the later one into the
        earlier one. Merging sums the weighted position sums directly, which is exactly the fused estimate both
        tracks' detections would have produced had they always been assigned to one track."""
        ids, dead = self.track_order, set()
        for i, pi in enumerate(ids):
            if pi in dead:
                continue
            ti = self.tracks[pi]
            tix, tiy = ti["swx"] / ti["sw"], ti["swy"] / ti["sw"]
            for pj in ids[i + 1:]:
                if pj in dead:
                    continue
                tj = self.tracks[pj]
                tjx, tjy = tj["swx"] / tj["sw"], tj["swy"] / tj["sw"]
                radius = self.cfg.triage_radius * (DONE_GATE_MULT if (ti["done"] or tj["done"]) else 1.0)
                if math.hypot(tix - tjx, tiy - tjy) <= radius:
                    ti["sw"] += tj["sw"]
                    ti["swx"] += tj["swx"]
                    ti["swy"] += tj["swy"]
                    ti["conf"] = max(ti["conf"], tj["conf"])
                    ti["progress"] = max(ti["progress"], tj["progress"])
                    ti["done"] = ti["done"] or tj["done"]
                    ti["tries"] += tj["tries"]
                    dead.add(pj)
                    tix, tiy = ti["swx"] / ti["sw"], ti["swy"] / ti["sw"]
        if dead:
            for pid in dead:
                del self.tracks[pid]
            self.track_order = [p for p in self.track_order if p not in dead]

    # ------------------------------------------------------------------ queries
    def observation(self) -> np.ndarray:
        return self._obs()

    def triage_available(self) -> bool:
        return self._triage_target() is not None

    def summary(self) -> dict:
        free = int((~self.occ).sum()) if self.view == "oracle" else self.nx * self.ny
        return dict(identified=len(self.tracks), triaged=sum(t["done"] for t in self.tracks.values()),
                    coverage=float(self.explored.sum() / max(free, 1)), time_left=self.time_left)


class Flight:
    """Turns the DQN's discrete actions into AASEnv steps ([speed, ENU yaw]) and keeps the belief up to date."""

    AIRBORNE_Z = 2.0   # m: the drone counts as airborne above this (the takeoff target is 3 m)

    def __init__(self, env, belief: Belief, skip=3, shield=True, turn_limits=True, speed=1.0, dt=1.0, takeoff_wait=120.0):
        self.env, self.b, self.skip, self.shield, self.turn_limits, self.speed, self.dt = \
            env, belief, skip, shield, turn_limits, speed, dt
        self.hz = float(getattr(env.unwrapped, "GYM_FREQ_HZ", 1))
        self.sub = max(1, int(round(self.hz * dt)))     # env.step calls per 1 s decision step
        self.takeoff_wait = takeoff_wait
        self.cmd_yaw = 0.0
        self.z = 0.0
        self._consecutive_turns = 0
        self._last_turn = None

    # ------------------------------------------------------------ io
    def _absorb(self, obs, dets):
        n = int(obs["n_detections"][0])
        dets = list(dets) + [r for r in obs["detections"][:n]]
        self.z = float(obs["pose"][2])
        sim_t = float(obs["time"][0])
        self.b.sense(self.b.frame.pose_to_2d(obs["pose"]), obs["lidar"], dets, sim_t)
        return sim_t

    def reset(self, time_limit=300.0, require_airborne=True):
        obs, _ = self.env.reset()
        # Wait (zero-speed command) until the drone is airborne, so the first decision sees the real altitude. The takeoff itself
        # is started by gymnasium_setup.py in the aircraft container and needs PX4 to pass its pre-arm checks first.
        self.z = float(obs["pose"][2])
        yaw0 = self.b.frame.pose_to_2d(obs["pose"])[2]
        waited, shown = 0.0, 0.0
        while self.z < self.AIRBORNE_Z and waited < self.takeoff_wait:
            obs, *_ = self.env.step(np.array([0.0, yaw0], np.float32))
            self.z = float(obs["pose"][2])
            waited += 1.0 / self.hz
            if waited - shown >= 10.0:
                shown = waited
                print(f"  waiting for takeoff: {waited:.0f}/{self.takeoff_wait:.0f} sim-s, z = {self.z:.2f} m", flush=True)
        if self.z < self.AIRBORNE_Z:
            msg = (f"the drone is not airborne after {waited:.0f} sim-seconds (z = {self.z:.2f} m), so it would not move. "
                   "PX4 probably refused to arm or never started: run start_here/aas_diag.sh and look at the 'commander check' and "
                   "'gymnasium' sections.")
            if require_airborne:
                raise RuntimeError(msg)
            print("WARNING: " + msg)
        x, y, yaw = self.b.frame.pose_to_2d(obs["pose"])
        self.b.reset_belief(x, y, yaw, time_limit, float(obs["time"][0]))
        self._absorb(obs, [])
        self.cmd_yaw = yaw
        self._consecutive_turns = 0
        self._last_turn = None
        return obs

    # ------------------------------------------------------------ primitives (1 s each, like the 2D env)
    def primitive(self, a: int):
        b = self.b
        if abs(_wrap(b.yaw - self.cmd_yaw)) > math.radians(25):   # lost track of the heading: resync
            self.cmd_yaw = b.yaw
        speed = 0.0
        if a == FORWARD:
            speed = self.speed
        elif a == TURN_CW:
            self.cmd_yaw = _wrap(self.cmd_yaw - b._turn)
        elif a == TURN_CCW:
            self.cmd_yaw = _wrap(self.cmd_yaw + b._turn)
        dets, obs = [], None
        for _ in range(self.sub):
            obs, *_ = self.env.step(np.array([speed, self.cmd_yaw], np.float32))
            n = int(obs["n_detections"][0])
            dets += [r for r in obs["detections"][:n]]
        b.t += 1
        self._absorb(obs, dets)

    def stop(self):
        obs, *_ = self.env.step(np.array([0.0, self.cmd_yaw], np.float32))
        self._absorb(obs, [])

    # ------------------------------------------------------------ shield: lidar and the search-area edge
    def _shielded(self, a: int) -> int:
        if not self.shield or a != FORWARD:
            return a
        b, reach = self.b, self.skip * self.speed
        ahead = (b.x + math.cos(b.yaw) * reach, b.y + math.sin(b.yaw) * reach)
        if min(b.lidar_l, b.lidar_r) < LIDAR_LOOK - 1e-6:                      # something within the 3.5 m look-ahead
            return TURN_CCW if b.lidar_l > b.lidar_r else TURN_CW             # turn towards the more open side
        if not (0.0 <= ahead[0] <= b.cfg.width_m and 0.0 <= ahead[1] <= b.cfg.height_m):   # would leave the search area
            rel = _wrap(math.atan2(b.cfg.height_m / 2 - b.y, b.cfg.width_m / 2 - b.x) - b.yaw)
            return TURN_CCW if rel > 0 else TURN_CW                           # turn towards the middle
        return a

    def _outside_ahead(self, dist):
        b = self.b
        x, y = b.x + math.cos(b.yaw) * dist, b.y + math.sin(b.yaw) * dist
        return not (0.0 <= x <= b.cfg.width_m and 0.0 <= y <= b.cfg.height_m)

    # ------------------------------------------------------------ turn limits: max 3 turns in a row, no immediate reversal
    def _limited(self, a: int) -> int:
        if self.turn_limits and a in (TURN_CW, TURN_CCW):
            if self._consecutive_turns >= 3:
                a = FORWARD
            elif self._last_turn is not None and a != self._last_turn:
                a = FORWARD
        if a in (TURN_CW, TURN_CCW):
            self._consecutive_turns += 1
            self._last_turn = a
        else:
            self._consecutive_turns = 0
            self._last_turn = None
        return a

    # ------------------------------------------------------------ one DQN decision
    def act(self, a: int):
        a = self._limited(a)
        if a == TRIAGE:
            self.triage_routine()
            return
        for _ in range(self.skip):
            if self.b.time_left <= 0:
                break
            self.primitive(self._shielded(a))

    def triage_routine(self):
        """Same closed loop as SearchTriageEnv._triage_routine, flown for real: approach the nearest pending person,
        then turn in place until triage completes."""
        b, c = self.b, self.b.cfg
        pid = b._triage_target()
        steps = dwell = 0
        if pid is None:
            self.primitive(TURN_CW)
            return
        tr = b.tracks[pid]
        while steps < TRIAGE_MAX_STEPS and not tr["done"] and b.time_left > 0:
            dx, dy = tr["swx"] / tr["sw"] - b.x, tr["swy"] / tr["sw"] - b.y
            rel, dist = _wrap(math.atan2(dy, dx) - b.yaw), math.hypot(dx, dy)
            reach = self.speed * self.dt + TRIAGE_LIDAR_MARGIN
            blocked = min(b.lidar_l, b.lidar_r) < reach
            if dist <= TRIAGE_APPROACH or (blocked and dist <= c.triage_radius):
                if dwell >= TRIAGE_MAX_DWELL:
                    break
                a, dwell = TURN_CW, dwell + 1
            elif abs(rel) > 0.5 * b._turn:
                a = TURN_CCW if rel > 0 else TURN_CW
            elif blocked or (self.shield and self._outside_ahead(self.speed * self.dt)):
                break
            else:
                a = FORWARD
            self.primitive(a)
            steps += 1
        if not tr["done"]:
            tr["tries"] += 1


def masked_greedy(q: np.ndarray, triage_ok: bool) -> int:
    q = np.array(q, dtype=np.float64).copy()
    if not triage_ok:
        q[TRIAGE] = -np.inf
    return int(np.argmax(q))


def load_qnet(path: str, device: str = "cpu"):
    """Returns f(obs_vector) -> 4 Q-values. Architecture inferred from the checkpoint (Linear-ReLU-Linear-ReLU-Linear)."""
    import torch
    import torch.nn as nn

    sd = torch.load(path, map_location=device, weights_only=True)
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    w0, w2, w4 = sd["net.0.weight"], sd["net.2.weight"], sd["net.4.weight"]
    net = nn.Sequential(nn.Linear(w0.shape[1], w0.shape[0]), nn.ReLU(), nn.Linear(w2.shape[1], w2.shape[0]), nn.ReLU(),
                        nn.Linear(w4.shape[1], w4.shape[0]))

    class Q(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)

    q = Q().to(device)
    q.load_state_dict(sd)
    q.eval()

    def f(obs):
        with torch.no_grad():
            return q(torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0))[0].cpu().numpy()

    f.in_dim, f.out_dim = w0.shape[1], w4.shape[0]
    return f

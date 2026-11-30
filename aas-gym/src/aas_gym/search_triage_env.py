"""
Search-and-triage drone environment (2D Gymnasium) - single-cell notebook version.
Everything lives in this one cell: the environment, its registration, and notebook viewers.

World conventions
-----------------
* Metric world, origin (0, 0) at the bottom-left corner of the search area, +x right, +y up.
* Yaw in radians, 0 = +x, counter-clockwise positive.
* Grid arrays (exploration map, occupancy) are indexed [row=y_cell, col=x_cell].
* One env step = `dt` seconds (default 1 s). Time is part of the observation, so running out
  of time is a true terminal condition (`terminated=True`), not a truncation.

Observation (default: EnvConfig.flat_obs=True) -> one flat float32 vector (length depends on options, see below)
----------------------------------------------------------------------------------
[0:4]       pose    x/W, y/H, sin(yaw), cos(yaw)
[4:36]      people  8 rows x (x_est/W, y_est/H, confidence, triage_progress 0..1),
                    rows in order of identification, zero padded
[36:4836]   map     40 x 40 x 3 flattened [y, x, channel], values 0..1:
                    ch0 explored free cells (forward camera only), ch1 wall cells seen so far,
                    ch2 drone cell marker
[4836]      time    time_remaining / max_time_limit
Optional extras (EnvConfig): map_pool=4 -> map is average-pooled to 10x10x2 (much smaller);
rays=True -> +12 features (7 egocentric distances to SEEN walls/boundary, inside flag, 4 edge distances);
explore_feats=True -> +15 features (unexplored-space directions); ego_people=True -> +24 features (distance, sin, cos of bearing to each identified person).
Recommended for DQN: EnvConfig(flat_obs=True, map_pool=4, rays=True, ego_people=True) -> 273 dims.
So  STATE_DIM = env.observation_space.shape[0]  works.
With EnvConfig(flat_obs=False) the observation is a Dict {"pose", "people", "map", "time"} instead.

Actions: 0 = forward, 1 = turn clockwise, 2 = turn counter-clockwise.

Episode end
-----------
* success   : every true person has been identified AND triaged
* collision : drone touches a wall (big penalty)
* time_out  : time remaining hits zero
`info["termination_reason"]` tells which one.

Usage
-----
    env = gym.make("SearchTriage-v0", render_mode="rgb_array")
    obs, info = env.reset(seed=SEED)
    live_run(env, random_policy, steps=300)      # watch it      | record_gif(...) | manual_control(env)
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

FORWARD, TURN_CW, TURN_CCW, TRIAGE = 0, 1, 2, 3
TRIAGE_MAX_DIST = 8.0   # m: only people whose estimated position is at most this far can be targeted
TRIAGE_APPROACH = 1.5   # m: the approach stops once the estimated distance is below this
TRIAGE_MAX_DWELL = 12   # s: longest turn-in-place dwell before the routine gives control back
TRIAGE_MAX_STEPS = 40   # s: hard cap on one routine (approach + dwell)
TRIAGE_MAX_TRIES = 2    # a person whose routine ended without a completed triage is dropped after this many tries
TRIAGE_LIDAR_MARGIN = 0.4  # m: stop the approach if a lidar arm sees a wall closer than (1 step + this)
LIDAR_OFFSET = 0.4      # metres from the centre line
LIDAR_LOOK = 3.5        # metres drawn ahead (3 m hold at SKIP 3, plus 0.5 m margin) 
#TODO: UPDATE LIDAR SETTINGS TO MATCH REAL DRONE


@dataclass
class RewardConfig:
    # --- positive ---
    identify: float = 25.0          # first time a person is seen (top priority)
    confidence_gain: float = 5.0    # x change in track confidence (0..1)
    new_cell: float = 0.02          # per newly explored free cell
    triage_step: float = 0.3        # per second of dwell progress
    triage_complete: float = 10.0   # per person fully triaged
    all_triaged_bonus: float = 30.0
    triage_invalid_penalty: float = 1.0  # TRIAGE action chosen with no reachable pending person (costs 1 s, does nothing)
    # --- negative ---
    revisit_penalty: float = 0.10   # x fraction of the view that was already explored (per step)
    no_new_cell_penalty: float = 0.0  # per step that reveals no new cell (not applied while triaging)
    visit_penalty: float = 0.0      # penalty for the 2nd entry into a cell; 0 turns the feature off
    visit_shape: str = "linear"     # "linear": n-th re-entry costs n x visit_penalty;  "geometric": visit_growth ** (n-1) x
    visit_growth: float = 2.0       # only for visit_shape="geometric"
    visit_max: float = 1.0          # ceiling on the penalty for a single re-entry
    dwell_penalty: float = 0.0      # per second beyond dwell_grace spent without leaving the current cell (0 = off)
    dwell_grace: int = 3            # seconds in one cell that are free (turning / looking around)
    dwell_max: float = 1.0          # ceiling on the per-step dwell penalty
    outside_penalty: float = 0.5    # per step outside the search area
    collision: float = 100.0        # terminal
    time_step: float = 0.01         # small per-step cost


@dataclass
class EnvConfig:
    # search area (metres). Map shape is fixed for a given instance.
    width_m: float = 40.0
    height_m: float = 40.0
    cell_size: float = 1.0

    # dynamics
    dt: float = 1.0
    speed: float = 1.0              # m/s
    turn_rate_deg: float = 15.0     # deg/s
    drone_radius: float = 0.3
    boundary_margin: float = 5.0    # drone may leave the area by this much (penalised), then is fenced

    # cameras
    fwd_fov_deg: float = 90.0
    fwd_range: float = 8.0
    down_radius: float = 2.0
    ray_step: float = 0.5
    p_detect_fwd: float = 0.9       # at zero range, falls to 50% of this at max range
    p_detect_down: float = 0.95
    sigma_fwd: tuple = (0.3, 0.08)  # position noise std = a + b * distance
    sigma_down: float = 0.25
    conf_max_std: float = 2.0       # confidence = 1 - est_std / conf_max_std

    # triage
    triage_radius: float = 2.0
    triage_time: float = 5.0        # seconds of dwell within radius (needs line of sight)
    triage_action: bool = True     # True: action 3 = TRIAGE (scripted approach + dwell on the nearest pending person)

    # observation format
    flat_obs: bool = False          # True: one flat float32 vector (map scaled to 0-1) instead of a Dict
    map_pool: int = 1               # flat_obs only: average-pool the map by this factor (must divide 40);
                                    #   1 = full 3-channel map, >1 = pooled explored+walls channels (much smaller)
    ego_people: bool = False        # flat_obs only: append 24 features: for each identified-person row,
                                    #   distance/20 (clipped) and sin/cos of the bearing relative to heading
    explore_feats: bool = False     # flat_obs only: append 15 features about UNEXPLORED space: unexplored fraction in 8
                                    #   heading-relative 45-deg sectors (within 16 m), distance/40 + sin/cos of bearing to the
                                    #   nearest unexplored cell, same for the centroid of all unexplored cells, and the
                                    #   overall unexplored fraction
    rays: bool = False              # flat_obs only: append 12 range features (7 egocentric wall/boundary
                                    #   distances from SEEN walls only, inside flag, 4 signed boundary distances)

    # randomised scenario
    n_people_range: tuple = (3, 8)
    obs_people: int = 0             # person slots in the observation (0 = n_people_range[1]); keeps the input size fixed when there are more people
    n_obstacles_range: tuple = (5, 12)
    wall_length_range: tuple = (3, 12)      # cells
    wall_thickness_range: tuple = (1, 2)    # cells
    time_limit_range: tuple = (200.0, 400.0)  # seconds, sampled per episode
    start_inset: float = 1.0
    start_clear_cells: int = 3
    min_person_start_dist: float = 4.0
    min_person_separation: float = 2.5


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SearchTriageEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        reward_config: Optional[RewardConfig] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.cfg = config or EnvConfig()
        self.rw = reward_config or RewardConfig()
        self.render_mode = render_mode
        c = self.cfg

        self.nx = int(round(c.width_m / c.cell_size))
        self.ny = int(round(c.height_m / c.cell_size))
        self.max_people = int(c.obs_people) if c.obs_people else int(c.n_people_range[1])   # observation slots
        self.max_time = float(c.time_limit_range[1])
        self._turn = math.radians(c.turn_rate_deg) * c.dt
        self._fov = math.radians(c.fwd_fov_deg)

        # forward-camera ray fan (precomputed offsets / sample distances)
        self._step_d = np.arange(c.ray_step, c.fwd_range + 1e-9, c.ray_step)
        n_rays = max(8, int(math.ceil(self._fov * c.fwd_range / (0.5 * c.cell_size))))
        self._ray_off = np.linspace(-self._fov / 2, self._fov / 2, n_rays)

        self.action_space = spaces.Discrete(4 if c.triage_action else 3)
        self.last_macro_steps = 1
        if c.flat_obs:
            # pose (4) + people (max_people * 4) + map + time (1) [+ 12 range features]
            k = c.map_pool
            assert self.ny % k == 0 and self.nx % k == 0, "map_pool must divide the grid size"
            map_dim = (self.ny // k) * (self.nx // k) * (3 if k == 1 else 2)
            n_flat = (4 + self.max_people * 4 + map_dim + 1 + (12 if c.rays else 0)
                      + (self.max_people * 3 if c.ego_people else 0) + (15 if c.explore_feats else 0))
            self.observation_space = spaces.Box(-10.0, 10.0, (n_flat,), np.float32)
        else:
            self.observation_space = spaces.Dict(
                {
                    "pose": spaces.Box(-10.0, 10.0, (4,), np.float32),
                    "people": spaces.Box(-10.0, 10.0, (self.max_people, 4), np.float32),
                    "map": spaces.Box(0, 255, (self.ny, self.nx, 3), np.uint8),
                    "time": spaces.Box(0.0, 1.0, (1,), np.float32),
                }
            )

        self._fig = None
        self._im = None

    # ------------------------------------------------------------------ reset
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        options = options or {}
        c = self.cfg

        self._generate_layout()
        self.time_limit = float(options.get("time_limit", self.np_random.uniform(*c.time_limit_range)))
        self.time_left = self.time_limit
        self.explored = np.zeros((self.ny, self.nx), bool)
        self.known_walls = np.zeros((self.ny, self.nx), bool)
        self.tracks: dict[int, dict] = {}
        self.track_order: list[int] = []
        self.t = 0
        self.termination_reason = None
        self.visits = np.zeros((self.ny, self.nx), np.int32)     # how many times each cell has been entered
        self._last_cell = (int(self.x // c.cell_size), int(self.y // c.cell_size))
        self._dwell = 0                                            # consecutive seconds spent in the current cell
        if 0 <= self._last_cell[0] < self.nx and 0 <= self._last_cell[1] < self.ny:
            self.visits[self._last_cell[1], self._last_cell[0]] = 1

        # initial look from the start pose (no reward)
        self._update_map()
        self._detect()
        return self._obs(), self._info()

    # ------------------------------------------------------------------- step
    def step(self, action):
        action = int(action)
        self.last_macro_steps = 1
        if action == TRIAGE and self.cfg.triage_action:
            reward, terminated = self._triage_routine()
        else:
            reward, terminated = self._advance(action)
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, terminated, False, self._info()

    def _advance(self, action):
        """One primitive 1-second step (forward / turn). Returns (reward, terminated)."""
        rw, c = self.rw, self.cfg
        reward = -rw.time_step
        self.t += 1
        action = int(action)
        collided = False

        if action == FORWARD:
            collided = self._move_forward()
        elif action == TURN_CW:
            self.yaw = _wrap(self.yaw - self._turn)
        elif action == TURN_CCW:
            self.yaw = _wrap(self.yaw + self._turn)
        else:
            raise ValueError(f"Invalid action {action}")
        self.time_left -= c.dt

        terminated = False
        if collided:
            self.termination_reason = "collision"
            reward -= rw.collision
            return reward, True

        # sensing
        new, revisit, total = self._update_map()
        reward += rw.new_cell * new
        reward += self._detect()
        triage_reward, triage_active = self._triage()
        reward += triage_reward

        # revisiting already-checked space (not while actively triaging; staring at a wall counts)
        if not triage_active:
            frac = revisit / total if total > 0 else 1.0
            reward -= rw.revisit_penalty * frac
            if new == 0:
                reward -= rw.no_new_cell_penalty

        # entering a cell the drone has already entered before (pacing / doubling back); cost grows with every re-entry. Standing or turning in
        # place never counts (the cell does not change), and neither does anything while triaging.
        cell = (int(self.x // c.cell_size), int(self.y // c.cell_size))
        if cell != self._last_cell and 0 <= cell[0] < self.nx and 0 <= cell[1] < self.ny:
            prior = int(self.visits[cell[1], cell[0]])
            self.visits[cell[1], cell[0]] += 1
            if not triage_active and prior > 0:
                mult = prior if rw.visit_shape == "linear" else rw.visit_growth ** (prior - 1)
                reward -= min(rw.visit_penalty * mult, rw.visit_max)
        # time spent without leaving the cell: free up to dwell_grace seconds (and always while triaging), then the
        # per-step cost grows by dwell_penalty every extra second, up to dwell_max. Leaving the cell resets it.
        self._dwell = 0 if (cell != self._last_cell or triage_active) else self._dwell + 1
        if rw.dwell_penalty > 0 and self._dwell > rw.dwell_grace:
            reward -= min(rw.dwell_penalty * (self._dwell - rw.dwell_grace), rw.dwell_max)
        self._last_cell = cell

        if self._outside():
            reward -= rw.outside_penalty

        n_done = sum(t["done"] for t in self.tracks.values())
        if n_done == len(self.people):
            reward += rw.all_triaged_bonus
            terminated, self.termination_reason = True, "success"
        elif self.time_left <= 1e-9:
            terminated, self.termination_reason = True, "time_out"
        return reward, terminated

    # ------------------------------------------------------- TRIAGE action
    def _clear_known(self, x0, y0, x1, y1) -> bool:
        """True if no wall the drone has SEEN lies on the segment (what the agent can know)."""
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(d / 0.25) + 1)
        t = np.linspace(0.0, 1.0, n)
        ix = np.floor((x0 + (x1 - x0) * t) / self.cfg.cell_size).astype(int)
        iy = np.floor((y0 + (y1 - y0) * t) / self.cfg.cell_size).astype(int)
        inb = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return not bool(self.known_walls[iy[inb], ix[inb]].any())

    def _triage_target(self):
        """Nearest identified-but-not-triaged person within TRIAGE_MAX_DIST (estimated position) with no
        known wall in between. Returns pid or None."""
        best = None
        for pid in self.track_order:
            tr = self.tracks[pid]
            if tr["done"] or tr["tries"] >= TRIAGE_MAX_TRIES:
                continue
            ex, ey = tr["swx"] / tr["sw"], tr["swy"] / tr["sw"]
            d = math.hypot(ex - self.x, ey - self.y)
            if d <= TRIAGE_MAX_DIST and self._clear_known(self.x, self.y, ex, ey) and (best is None or d < best[0]):
                best = (d, pid)
        return None if best is None else best[1]

    def _triage_routine(self):
        """TRIAGE action: approach the nearest pending person (closed loop on the estimated position), then turn
        in place until triage completes. Runs as one macro-step; rewards from every second are summed.
        Aborts if either lidar arm sees a wall on the way. Returns (reward, terminated)."""
        rw, c = self.rw, self.cfg
        pid = self._triage_target()
        total, steps, dwell = 0.0, 0, 0
        if pid is not None:
            tr = self.tracks[pid]
            while steps < TRIAGE_MAX_STEPS and not tr["done"]:
                dx, dy = tr["swx"] / tr["sw"] - self.x, tr["swy"] / tr["sw"] - self.y
                rel = _wrap(math.atan2(dy, dx) - self.yaw)
                dist = math.hypot(dx, dy)
                reach = c.speed * c.dt + TRIAGE_LIDAR_MARGIN
                blocked = min(self._lidar_dist(-LIDAR_OFFSET, reach), self._lidar_dist(LIDAR_OFFSET, reach)) < reach
                if dist <= TRIAGE_APPROACH or (blocked and dist <= c.triage_radius):   # close enough: dwell by turning in place
                    if dwell >= TRIAGE_MAX_DWELL:
                        break
                    a, dwell = TURN_CW, dwell + 1
                elif abs(rel) > 0.5 * self._turn:                             # aim at it
                    a = TURN_CCW if rel > 0 else TURN_CW
                elif blocked:                                                 # wall ahead and still too far: give up
                    break
                else:
                    a = FORWARD
                r, term = self._advance(a)
                total += r
                steps += 1
                if term:
                    self.last_macro_steps = steps
                    return total, True
            if not tr["done"]:
                tr["tries"] += 1
        if steps == 0:                                                        # nothing reachable: idle one second
            r, term = self._advance(TURN_CW)
            total += r - rw.triage_invalid_penalty
            steps = 1
            self.last_macro_steps = steps
            return total, term
        self.last_macro_steps = steps
        return total, False

    # ---------------------------------------------------------- scenario gen
    def _generate_layout(self):
        c, rng = self.cfg, self.np_random
        for _ in range(200):
            sx, sy, yaw = self._sample_start()
            occ = np.zeros((self.ny, self.nx), bool)
            for _ in range(int(rng.integers(c.n_obstacles_range[0], c.n_obstacles_range[1] + 1))):
                length = int(rng.integers(c.wall_length_range[0], c.wall_length_range[1] + 1))
                thick = int(rng.integers(c.wall_thickness_range[0], c.wall_thickness_range[1] + 1))
                w, h = (length, thick) if rng.random() < 0.5 else (thick, length)
                w, h = min(w, self.nx), min(h, self.ny)
                x0 = int(rng.integers(0, self.nx - w + 1))
                y0 = int(rng.integers(0, self.ny - h + 1))
                occ[y0:y0 + h, x0:x0 + w] = True

            # keep the start area clear
            r = c.start_clear_cells
            six, siy = int(sx // c.cell_size), int(sy // c.cell_size)
            occ[max(siy - r, 0):siy + r + 1, max(six - r, 0):six + r + 1] = False

            reach = self._flood(occ, (min(max(siy, 0), self.ny - 1), min(max(six, 0), self.nx - 1)))
            if reach.sum() < 0.85 * (~occ).sum():
                continue  # walls partition the area; resample

            people = self._sample_people(occ, reach, sx, sy)
            if not people:
                continue

            self.occ, self.people = occ, np.array(people, dtype=np.float64)
            self.x, self.y, self.yaw = sx, sy, yaw
            return
        raise RuntimeError("Could not generate a valid layout; relax the obstacle settings.")

    def _sample_start(self):
        c, rng = self.cfg, self.np_random
        W, H = c.width_m, c.height_m
        edge = int(rng.integers(4))
        u = rng.uniform(0.15, 0.85)
        i = c.start_inset
        if edge == 0:   # bottom, face +y
            return u * W, i, math.pi / 2
        if edge == 1:   # top, face -y
            return u * W, H - i, -math.pi / 2
        if edge == 2:   # left, face +x
            return i, u * H, 0.0
        return W - i, u * H, math.pi  # right, face -x

    def _flood(self, occ, start):
        seen = np.zeros_like(occ)
        q = deque([start])
        seen[start] = True
        while q:
            y, x = q.popleft()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny_, nx_ = y + dy, x + dx
                if 0 <= ny_ < self.ny and 0 <= nx_ < self.nx and not occ[ny_, nx_] and not seen[ny_, nx_]:
                    seen[ny_, nx_] = True
                    q.append((ny_, nx_))
        return seen

    def _sample_people(self, occ, reach, sx, sy):
        c, rng = self.cfg, self.np_random
        n = int(rng.integers(c.n_people_range[0], c.n_people_range[1] + 1))
        cand = np.argwhere(reach & ~occ)
        cx = (cand[:, 1] + 0.5) * c.cell_size
        cy = (cand[:, 0] + 0.5) * c.cell_size
        cand = cand[np.hypot(cx - sx, cy - sy) > c.min_person_start_dist]
        chosen: list[tuple[float, float]] = []
        for k in rng.permutation(len(cand)):
            iy, ix = cand[k]
            p = ((ix + 0.5 + rng.uniform(-0.3, 0.3)) * c.cell_size,
                 (iy + 0.5 + rng.uniform(-0.3, 0.3)) * c.cell_size)
            if all(math.hypot(p[0] - q[0], p[1] - q[1]) >= c.min_person_separation for q in chosen):
                chosen.append(p)
                if len(chosen) == n:
                    break
        return chosen

    # --------------------------------------------------------------- physics
    def _collides(self, x: float, y: float) -> bool:
        r, cs = self.cfg.drone_radius, self.cfg.cell_size
        ix0, ix1 = int(math.floor((x - r) / cs)), int(math.floor((x + r) / cs))
        iy0, iy1 = int(math.floor((y - r) / cs)), int(math.floor((y + r) / cs))
        for iy in range(max(iy0, 0), min(iy1, self.ny - 1) + 1):
            for ix in range(max(ix0, 0), min(ix1, self.nx - 1) + 1):
                if self.occ[iy, ix]:
                    nx_ = min(max(x, ix * cs), (ix + 1) * cs)
                    ny_ = min(max(y, iy * cs), (iy + 1) * cs)
                    if (x - nx_) ** 2 + (y - ny_) ** 2 < r * r:
                        return True
        return False

    def _move_forward(self) -> bool:
        c = self.cfg
        dist = c.speed * c.dt
        n = max(1, int(math.ceil(dist / 0.1)))  # swept collision check
        dx, dy = math.cos(self.yaw) * dist / n, math.sin(self.yaw) * dist / n
        m = c.boundary_margin
        for _ in range(n):
            nx_ = min(max(self.x + dx, -m), c.width_m + m)
            ny_ = min(max(self.y + dy, -m), c.height_m + m)
            if self._collides(nx_, ny_):
                return True
            self.x, self.y = nx_, ny_
        return False

    def _outside(self) -> bool:
        return not (0.0 <= self.x <= self.cfg.width_m and 0.0 <= self.y <= self.cfg.height_m)

    def _los(self, x0, y0, x1, y1) -> bool:
        """True if no wall cell lies on the segment."""
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(d / 0.25) + 1)
        t = np.linspace(0.0, 1.0, n)
        ix = np.floor((x0 + (x1 - x0) * t) / self.cfg.cell_size).astype(int)
        iy = np.floor((y0 + (y1 - y0) * t) / self.cfg.cell_size).astype(int)
        inb = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return not bool(self.occ[iy[inb], ix[inb]].any())

    # --------------------------------------------------------------- sensing
    def _view_mask(self) -> np.ndarray:
        """Boolean grid of cells (free and wall) the forward camera currently sees, with occlusion."""
        c = self.cfg
        ang = self.yaw + self._ray_off
        xs = self.x + np.cos(ang)[:, None] * self._step_d[None, :]
        ys = self.y + np.sin(ang)[:, None] * self._step_d[None, :]
        ix = np.floor(xs / c.cell_size).astype(int)
        iy = np.floor(ys / c.cell_size).astype(int)
        inb = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ixc, iyc = np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)
        blocked = (self.occ[iyc, ixc] & inb).astype(int)
        before = np.cumsum(blocked, axis=1) - blocked      # walls strictly before this sample
        visible = inb & (before == 0)                      # the first wall hit is itself visible

        seen = np.zeros_like(self.occ)
        seen[iyc[visible], ixc[visible]] = True
        return seen

    def _update_map(self):
        """Forward camera ray-cast. Returns (new_cells, revisited_cells, total_free_cells_in_view)."""
        seen = self._view_mask()
        seen_free = seen & ~self.occ
        new = int((seen_free & ~self.explored).sum())
        revisit = int((seen_free & self.explored).sum())
        total = int(seen_free.sum())
        self.explored |= seen_free
        self.known_walls |= seen & self.occ
        return new, revisit, total

    def _detect(self) -> float:
        """Forward + downward camera person detection. Updates tracks, returns reward."""
        c, rw, rng = self.cfg, self.rw, self.np_random
        reward = 0.0
        for pid, (px, py) in enumerate(self.people):
            dx, dy = px - self.x, py - self.y
            d = math.hypot(dx, dy)
            in_fwd = d <= c.fwd_range and abs(_wrap(math.atan2(dy, dx) - self.yaw)) <= self._fov / 2
            in_down = d <= c.down_radius
            if not (in_fwd or in_down) or not self._los(self.x, self.y, px, py):
                continue

            measurements = []
            if in_fwd and rng.random() < c.p_detect_fwd * (1.0 - 0.5 * d / c.fwd_range):
                measurements.append(c.sigma_fwd[0] + c.sigma_fwd[1] * d)
            if in_down and rng.random() < c.p_detect_down:
                measurements.append(c.sigma_down)

            for sigma in measurements:
                noisy = (px + rng.normal(0, sigma), py + rng.normal(0, sigma))
                tr = self.tracks.get(pid)
                if tr is None:
                    tr = dict(sw=0.0, swx=0.0, swy=0.0, conf=0.0, progress=0.0, done=False, tries=0)
                    self.tracks[pid] = tr
                    self.track_order.append(pid)
                    reward += rw.identify
                w = 1.0 / sigma ** 2
                tr["sw"] += w
                tr["swx"] += w * noisy[0]
                tr["swy"] += w * noisy[1]
                new_conf = float(np.clip(1.0 - (1.0 / math.sqrt(tr["sw"])) / c.conf_max_std, 0.0, 1.0))
                reward += rw.confidence_gain * (new_conf - tr["conf"])
                tr["conf"] = new_conf
        return reward

    def _lidar_dist(self, lateral: float, max_d: float) -> float:
        cs = self.cfg.cell_size
        d = np.arange(0.1, max_d + 1e-9, 0.1)
        xs = self.x + np.cos(self.yaw) * d - np.sin(self.yaw) * lateral
        ys = self.y + np.sin(self.yaw) * d + np.cos(self.yaw) * lateral
        ix, iy = np.floor(xs / cs).astype(int), np.floor(ys / cs).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        hit = np.zeros(len(d), bool)
        hit[ok] = self.occ[iy[ok], ix[ok]]
        return float(d[hit.argmax()]) if hit.any() else float(max_d)

    def _triage(self):
        """Dwell-based triage. Returns (reward, any_triage_in_progress)."""
        c, rw = self.cfg, self.rw
        reward, active = 0.0, False
        for pid, tr in self.tracks.items():
            if tr["done"]:
                continue
            px, py = self.people[pid]
            if math.hypot(px - self.x, py - self.y) <= c.triage_radius and self._los(self.x, self.y, px, py):
                active = True
                tr["progress"] += c.dt
                reward += rw.triage_step * c.dt
                if tr["progress"] >= c.triage_time - 1e-9:
                    tr["done"] = True
                    reward += rw.triage_complete
        return reward, active

    # ----------------------------------------------------------- observation
    def _obs_ids(self):
        """Which identified people fill the observation slots. Up to max_people: all, in identification order (as trained).
        More than that: people still waiting for triage first, then triaged ones, truncated to max_people."""
        if len(self.track_order) <= self.max_people:
            return self.track_order
        pending = [p for p in self.track_order if not self.tracks[p]["done"]]
        done = [p for p in self.track_order if self.tracks[p]["done"]]
        return (pending + done)[: self.max_people]

    def _obs(self):
        c = self.cfg
        pose = np.array(
            [self.x / c.width_m, self.y / c.height_m, math.sin(self.yaw), math.cos(self.yaw)], np.float32
        )
        people = np.zeros((self.max_people, 4), np.float32)
        for row, pid in enumerate(self._obs_ids()):
            tr = self.tracks[pid]
            people[row] = (
                tr["swx"] / tr["sw"] / c.width_m,
                tr["swy"] / tr["sw"] / c.height_m,
                tr["conf"],
                min(tr["progress"] / c.triage_time, 1.0),
            )
        img = np.zeros((self.ny, self.nx, 3), np.uint8)
        img[..., 0] = self.explored * 255
        img[..., 1] = self.known_walls * 255
        cx = min(max(int(self.x // c.cell_size), 0), self.nx - 1)
        cy = min(max(int(self.y // c.cell_size), 0), self.ny - 1)
        img[cy, cx, 2] = 255
        t = np.array([max(self.time_left, 0.0) / self.max_time], np.float32)
        if c.flat_obs:
            k = c.map_pool
            if k == 1:
                m = img.astype(np.float32).ravel() / 255.0
            else:  # pooled explored + walls channels (position is already in `pose`)
                m = (img[..., :2].astype(np.float32) / 255.0).reshape(self.ny // k, k, self.nx // k, k, 2)
                m = m.mean(axis=(1, 3)).ravel()
            parts = [pose.ravel(), people.ravel(), m, t.ravel()]
            if c.rays:
                parts.append(self._range_features())
            if c.ego_people:
                parts.append(self._ego_people_features())
            if c.explore_feats:
                parts.append(self._explore_features())
            return np.concatenate(parts).astype(np.float32)
        return {"pose": pose, "people": people, "map": img, "time": t}

    def _explore_features(self) -> np.ndarray:
        """15 floats describing where the unexplored (not yet seen, not a seen wall) space is, relative to heading."""
        c = self.cfg if hasattr(self, "cfg") else self.config
        if not hasattr(self, "_gx"):
            gx = (np.arange(self.nx) + 0.5) * c.cell_size
            gy = (np.arange(self.ny) + 0.5) * c.cell_size
            self._gx, self._gy = np.meshgrid(gx, gy)
        out = np.zeros(15, np.float32)
        unexp = ~self.explored & ~self.known_walls
        if not unexp.any():
            return out
        dx, dy = self._gx - self.x, self._gy - self.y
        dist = np.hypot(dx, dy)
        rel = np.arctan2(dy, dx) - self.yaw
        sector = np.floor(((rel + np.pi / 8) % (2 * np.pi)) / (np.pi / 4)).astype(int) % 8
        near = (dist <= 16.0) & (dist > 0.0)
        tot = np.bincount(sector[near], minlength=8).astype(np.float32)
        une = np.bincount(sector[near & unexp], minlength=8).astype(np.float32)
        out[:8] = une / np.maximum(tot, 1.0)
        d_u = np.where(unexp, dist, np.inf)
        j = np.unravel_index(np.argmin(d_u), d_u.shape)
        out[8:11] = (min(d_u[j] / 40.0, 1.0), math.sin(rel[j]), math.cos(rel[j]))
        cx, cy = self._gx[unexp].mean() - self.x, self._gy[unexp].mean() - self.y
        r = math.atan2(cy, cx) - self.yaw
        out[11:14] = (min(math.hypot(cx, cy) / 40.0, 1.0), math.sin(r), math.cos(r))
        out[14] = float(unexp.mean())
        return out

    def _ego_people_features(self) -> np.ndarray:
        """Per identified-person row (same order as `people`): distance/20 (clipped to 1) and sin, cos of
        the bearing to the ESTIMATED position relative to the drone's heading. Zeros for unused rows."""
        out = np.zeros((self.max_people, 3), np.float32)
        for row, pid in enumerate(self._obs_ids()):
            tr = self.tracks[pid]
            dx, dy = tr["swx"] / tr["sw"] - self.x, tr["swy"] / tr["sw"] - self.y
            rel = math.atan2(dy, dx) - self.yaw
            out[row] = (min(math.hypot(dx, dy) / 20.0, 1.0), math.sin(rel), math.cos(rel))
        return out.ravel()

    def _range_features(self) -> np.ndarray:
        """12 compact features: 7 egocentric distances (to the first SEEN wall or the area edge, 0..1 of
        camera range) at -90,-45,-20,0,20,45,90 deg from heading; an inside-the-area flag; and the signed
        distances to the left/right/bottom/top edges (negative = outside), clipped to +-1."""
        c = self.cfg
        ang = self.yaw + np.deg2rad(np.array([-90.0, -45.0, -20.0, 0.0, 20.0, 45.0, 90.0]))
        d = self._step_d
        xs = self.x + np.cos(ang)[:, None] * d[None, :]
        ys = self.y + np.sin(ang)[:, None] * d[None, :]
        ix = np.floor(xs / c.cell_size).astype(int)
        iy = np.floor(ys / c.cell_size).astype(int)
        inb = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ixc, iyc = np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)
        hit = (~inb) | self.known_walls[iyc, ixc]
        any_hit = hit.any(axis=1)
        dist = np.where(any_hit, d[hit.argmax(axis=1)], c.fwd_range) / c.fwd_range
        edges = np.clip(np.array([self.x, c.width_m - self.x, self.y, c.height_m - self.y]) / c.fwd_range, -1.0, 1.0)
        return np.concatenate([dist, [0.0 if self._outside() else 1.0], edges]).astype(np.float32)

    def _info(self) -> dict[str, Any]:
        free = int((~self.occ).sum())
        errs = [
            math.hypot(tr["swx"] / tr["sw"] - self.people[p][0], tr["swy"] / tr["sw"] - self.people[p][1])
            for p, tr in self.tracks.items()
        ]
        return {
            "x": self.x, "y": self.y, "yaw": self.yaw,
            "time_remaining": max(self.time_left, 0.0),
            "n_people": len(self.people),
            "n_identified": len(self.tracks),
            "n_triaged": sum(t["done"] for t in self.tracks.values()),
            "coverage": float(self.explored.sum() / max(free, 1)),
            "mean_position_error": float(np.mean(errs)) if errs else None,
            "outside_area": self._outside(),
            "termination_reason": self.termination_reason,
            "macro_steps": self.last_macro_steps,                      # seconds the last env.step() took (>1 only for TRIAGE)
            "triage_available": self._triage_target() is not None,     # use to mask action 3
        }

    # ------------------------------------------------------------- rendering
    @staticmethod
    def _disc(img, cx, cy, rad, color):
        h, w = img.shape[:2]
        x0, x1 = max(int(cx - rad), 0), min(int(cx + rad) + 1, w)
        y0, y1 = max(int(cy - rad), 0), min(int(cy + rad) + 1, h)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        img[y0:y1, x0:x1][(xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad] = color

    def _frame(self, s: int = 12, show_fov: bool = True, show_lidar: bool = True) -> np.ndarray:
        c = self.cfg
        base = np.zeros((self.ny, self.nx, 3), np.uint8)
        base[:] = (35, 35, 40)
        base[self.explored] = (200, 205, 210)
        base[self.occ] = (110, 60, 60)            # unseen walls (debug view shows all walls)
        base[self.known_walls] = (170, 100, 40)   # walls the drone has seen
        if show_fov:
            # forward camera: cells in view right now (occlusion-aware), tinted cyan
            vis = self._view_mask()
            tint = np.array((0, 220, 255), np.float32)
            base[vis] = (0.55 * base[vis] + 0.45 * tint).astype(np.uint8)
        img = np.repeat(np.repeat(base, s, 0), s, 1)[::-1].copy()
        H = self.ny * s

        def px(x, y):
            return x / c.cell_size * s, H - y / c.cell_size * s

        if show_fov:
            # cone edges (full range, ignoring walls) and the downward-camera footprint ring
            for off in (-self._fov / 2, self._fov / 2):
                for d in np.arange(0.0, c.fwd_range, 0.15):
                    a = self.yaw + off
                    self._disc(img, *px(self.x + d * math.cos(a), self.y + d * math.sin(a)),
                               1.0, (0, 150, 200))
            for a in np.linspace(0, 2 * math.pi, 60, endpoint=False):
                self._disc(img, *px(self.x + c.down_radius * math.cos(a), self.y + c.down_radius * math.sin(a)),
                           1.0, (200, 80, 220))
        
        if show_lidar:
            for lat in (-LIDAR_OFFSET, LIDAR_OFFSET):
                dist = self._lidar_dist(lat, LIDAR_LOOK)
                hit = dist < LIDAR_LOOK
                x0, y0 = self.x - math.sin(self.yaw) * lat, self.y + math.cos(self.yaw) * lat
                for k in np.arange(0.0, dist + 1e-9, 0.1):
                    self._disc(img, *px(x0 + k * math.cos(self.yaw), y0 + k * math.sin(self.yaw)),
                               1.3 if hit else 0.9, (255, 40, 40) if hit else (170, 60, 60))
                if hit:
                    self._disc(img, *px(x0 + dist * math.cos(self.yaw), y0 + dist * math.sin(self.yaw)), 3.0, (255, 255, 0))

        for pid, (x, y) in enumerate(self.people):
            tr = self.tracks.get(pid)
            col = (220, 60, 60) if tr is None else ((60, 200, 90) if tr["done"] else (240, 200, 40))
            self._disc(img, *px(x, y), 0.5 * s, col)
        for k in np.arange(0.0, 1.01, 0.2):
            self._disc(img, *px(self.x + k * math.cos(self.yaw), self.y + k * math.sin(self.yaw)),
                       1.5 if k else 0.5 * s, (40, 120, 255))
        return img

    def render(self):
        if self.render_mode is None:
            return None
        frame = self._frame()
        if self.render_mode == "rgb_array":
            return frame
        import matplotlib.pyplot as plt  # human mode only
        if self._fig is None:
            plt.ion()
            self._fig, ax = plt.subplots(figsize=(6, 6))
            self._im = ax.imshow(frame)
            ax.axis("off")
        else:
            self._im.set_data(frame)
        self._fig.canvas.draw_idle()
        plt.pause(1.0 / self.metadata["render_fps"])
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


if "SearchTriage-v0" not in gym.registry:
    gym.register(id="SearchTriage-v0", entry_point="aas_gym.search_triage_env:SearchTriageEnv")




# ============================================================================ registration
gym.registry.pop("SearchTriage-v0", None)   # lets you re-run this cell after edits
gym.register(id="SearchTriage-v0", entry_point=SearchTriageEnv)


def smoke_test(n_episodes: int = 3):
    """Optional sanity check (call it yourself): Gymnasium's env checker plus a few random episodes."""
    from gymnasium.utils.env_checker import check_env

    check_env(SearchTriageEnv(), skip_render_check=True)
    env = SearchTriageEnv()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total += r
            done = term or trunc
        print(f"ep {ep}: return={total:8.1f} steps={env.t:4d} reason={info['termination_reason']:9s} "
              f"id={info['n_identified']}/{info['n_people']} triaged={info['n_triaged']} "
              f"coverage={info['coverage']:.2f}")


# ============================================================================ notebook viewers
# render_mode="rgb_array" frames shown with notebook-native display (matplotlib "human" mode and
# pygame windows do not animate inside a notebook). Imports are lazy so this cell never fails on them.
# These use env.unwrapped, so they work on the env returned by gym.make (which is wrapped).

def random_policy(obs) -> int:
    """Simple wanderer: mostly forward, sometimes turn. Any function obs -> action can be used instead."""
    if np.random.rand() < 0.6:
        return FORWARD
    return int(np.random.choice([TURN_CW, TURN_CCW]))


def _hud_text(env, info) -> str:
    text = (f"t={env.unwrapped.t}  id={info['n_identified']}/{info['n_people']}  triaged={info['n_triaged']}  "
            f"cov={info['coverage']:.2f}  time_left={info['time_remaining']:.0f}s")
    if info.get("termination_reason"):
        text += f"  [{info['termination_reason']}]"
    return text


def _render_pil(env, info, scale: int = 1):
    """Env frame with a one-line status bar drawn on top, as a PIL image."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(env.render())
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 16], fill=(0, 0, 0))
    draw.text((4, 3), _hud_text(env, info), fill=(255, 255, 255))
    return img


def _png_bytes(img) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def show_frame(env, info=None):
    """Display the env's current state as a single image."""
    from IPython.display import Image as IPImage, display

    display(IPImage(data=_png_bytes(_render_pil(env, info or env.unwrapped._info()))))


def live_run(env, policy=random_policy, steps: int = 300, fps: float = 15.0, seed=0, stop_on_end: bool = True):
    """Run `policy` and redraw ONE image in place after every step."""
    import time
    from IPython.display import Image as IPImage, display

    obs, info = env.reset(seed=seed)
    handle = display(IPImage(data=_png_bytes(_render_pil(env, info))), display_id=True)
    for _ in range(steps):
        t0 = time.time()
        obs, reward, term, trunc, info = env.step(policy(obs))
        handle.update(IPImage(data=_png_bytes(_render_pil(env, info))))
        if (term or trunc) and stop_on_end:
            break
        time.sleep(max(0.0, 1.0 / fps - (time.time() - t0)))
    print("finished:", info["termination_reason"] or "step limit reached",
          f"| identified {info['n_identified']}/{info['n_people']}, triaged {info['n_triaged']}, "
          f"coverage {info['coverage']:.2f}")


def record_gif(env, policy=random_policy, steps: int = 300, seed=0, every: int = 1, fps: float = 10.0,
               path: str = "episode.gif", show: bool = True):
    """Roll out an episode, save it as a GIF and (optionally) show it inline."""
    from IPython.display import Image as IPImage, display

    obs, info = env.reset(seed=seed)
    frames = [_render_pil(env, info)]
    for i in range(steps):
        obs, reward, term, trunc, info = env.step(policy(obs))
        if i % every == 0 or term or trunc:
            frames.append(_render_pil(env, info))
        if term or trunc:
            break
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    print(f"{len(frames)} frames -> {path} | {info['termination_reason'] or 'step limit reached'}, "
          f"identified {info['n_identified']}/{info['n_people']}, triaged {info['n_triaged']}, "
          f"coverage {info['coverage']:.2f}")
    if show:
        display(IPImage(filename=path))


def _build_controls(env, seed=0, scale: int = 1):
    import ipywidgets as w

    state = {"info": None}
    image, status = w.Image(format="png"), w.HTML()

    def refresh():
        image.value = _png_bytes(_render_pil(env, state["info"], scale))
        status.value = ""

    def do_reset(_=None):
        _, state["info"] = env.reset(seed=int(np.random.randint(1 << 30)))   # new random layout
        refresh()

    def do_step(action):
        def handler(_):
            if state["info"].get("termination_reason"):
                status.value = "<b>Episode over - press Reset.</b>"
                return
            _, _, _, _, state["info"] = env.step(action)
            refresh()
        return handler

    buttons = []
    for label, action, style in (("Turn CCW", TURN_CCW, ""), ("Forward", FORWARD, "primary"), ("Turn CW", TURN_CW, "")):
        b = w.Button(description=label, button_style=style)
        b.on_click(do_step(action))
        buttons.append(b)
    reset = w.Button(description="Reset", button_style="warning")
    reset.on_click(do_reset)
    _, state["info"] = env.reset(seed=seed)
    refresh()
    return w.VBox([w.HBox(buttons + [reset]), status, image]), buttons, reset, image, state


def manual_control(env, seed=0, scale: int = 1):
    """Buttons (Turn CCW / Forward / Turn CW / Reset) that step the env and refresh the image."""
    from IPython.display import display

    display(_build_controls(env, seed, scale)[0])
    """Buttons (Turn CCW / Forward / Turn CW / Reset) that step the env and refresh the image."""
    from IPython.display import display

    display(_build_controls(env, seed, scale)[0])
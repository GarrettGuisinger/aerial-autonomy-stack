"""BA* coverage-path controller, ported verbatim from the 2D-training notebook (training.ipynb) so it can drive a
`Belief` instance the same way `Flight` drives the DQN: construct after `Flight.reset()`, then call `ctrl.act()`
once per primitive step and feed it to `Flight.primitive()`.

    Viet, Dang, Laskar, Chung, "BA*: an online complete coverage algorithm for cleaning robots", 2013
      Algorithm 5:  M = {}  ->  boustrophedon motion until a critical point  ->  detect backtracking points from M
                    -> none: done;  otherwise pick the nearest one (Eq. 9) -> A* over visited tiles -> drive there
                    -> start the next boustrophedon motion.

Adaptations for this drone (the paper's robot is a round cleaner with 4-direction moves):
  * tile = `tile` metres. One "move" = turn to the wanted axis direction (`Belief._turn` rad per step) + `tile`
    forward steps (1 primitive step = 1 s, same as the 2D env and `Flight.primitive`).
  * the tile axes are the drone's START heading (N) and the direction to its right (E), so it starts by flying inward.
  * "blocked" = two forward lidar beams (+-0.4 m, same margin as the DQN shield) see a wall within `tile` + 0.5 m, or
    the next tile centre would be outside the search area (the drone knows its arena x, y and the area size).
  * the map M only holds what the drone has done or sensed (visited tiles, tiles found blocked, walls the forward
    view has seen) - read straight off `Belief.occ` / `Belief.known_walls`, so oracle vs lidar view works unchanged.
  * A*SPT (any-angle shortcutting) is skipped: the drone can only fly in whole-metre steps at fixed headings, so the
    A* path along visited tiles is flown as is (consecutive moves in one direction need no turn).
  * TRIAGE (not in the paper): at a tile centre, if an identified-but-not-triaged person can be reached in a
    straight line over cells the forward view has already seen, the drone flies to ~1.5 m of the estimated position,
    turns 180 deg in place (the dwell), and retraces its own path back to the exact tile centre, so the tiling
    stays aligned. Expressed entirely as primitive actions (0/1/2) - BA* never requests the DQN's TRIAGE action.
"""
from __future__ import annotations

import heapq
import math
from collections import deque

import numpy as np

BA_TILE = 12                # metres per tile (integer >= 2). Lane spacing of the sweeps = tile.
BA_EDGE = 1.0               # tile centres must be at least this far inside the search area
BA_LIDAR_OFFSET = 0.4
BA_LIDAR_MARGIN = 0.5
BA_APPROACH = 1.5           # stop the triage approach when the ESTIMATED distance is below this (m)
BA_TRIAGE_MAX_DIST = 8.0    # only start a triage trip for a person estimated within this distance of the tile centre

_DIRS = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
_PRIORITY = ("N", "S", "E", "W")                        # paper: north, south, east, west
_YAW = {"N": 0.0, "S": math.pi, "E": -math.pi / 2, "W": math.pi / 2}   # relative to the start heading (E = to the right)


def _beam(e, x, y, yaw, lateral, max_d):
    """Distance along a beam starting `lateral` m to the side of (x, y), pointing along yaw, to the first wall cell."""
    cs = e.cfg.cell_size
    d = np.arange(0.1, max_d + 1e-9, 0.1)
    xs = x + np.cos(yaw) * d - np.sin(yaw) * lateral
    ys = y + np.sin(yaw) * d + np.cos(yaw) * lateral
    ix, iy = np.floor(xs / cs).astype(int), np.floor(ys / cs).astype(int)
    ok = (ix >= 0) & (ix < e.nx) & (iy >= 0) & (iy < e.ny)
    hit = np.zeros(len(d), bool)
    hit[ok] = e.occ[iy[ok], ix[ok]]
    return float(d[hit.argmax()]) if hit.any() else float(max_d)


def _path_blocked(e, x, y, yaw, dist):
    """True if either arm beam sees a wall within `dist` + margin."""
    look = dist + BA_LIDAR_MARGIN
    return min(_beam(e, x, y, yaw, -BA_LIDAR_OFFSET, look), _beam(e, x, y, yaw, BA_LIDAR_OFFSET, look)) < look


class BAStar:
    def __init__(self, env, tile=BA_TILE, triage=True, strict=True):
        """env: a Belief (or anything with the same x/y/yaw/cfg/nx/ny/occ/known_walls/tracks/track_order/_turn fields).
        strict=True: stop when the paper's backtracking list (Eq. 6-8) is empty.
        strict=False: if it is empty but a visited tile still has an unvisited free neighbour, go there anyway."""
        self.e = env
        e = self.e
        self.T, self.triage, self.strict = int(tile), triage, strict
        self.o = np.array([e.x, e.y])
        self.a0 = e.yaw
        self.north = np.array([math.cos(self.a0), math.sin(self.a0)])
        self.east = np.array([math.sin(self.a0), -math.cos(self.a0)])     # to the right of the start heading
        self.cur = (0, 0)
        self.covered = {self.cur}                                          # model M: visited tiles
        self.blocked = set()                                               # tiles found blocked
        self.queue = deque()
        self.done = False
        self.tries = {}
        self.stats = {"moves": 0, "backtracks": 0, "trips": 0}
        self._scanned = set()

    # ---------------------------------------------------------------- tile geometry
    def centre(self, t):
        return self.o + self.T * (t[0] * self.east + t[1] * self.north)

    def _inside(self, t):
        c = self.centre(t)
        W, H = self.e.cfg.width_m, self.e.cfg.height_m
        return BA_EDGE - 1e-6 <= c[0] <= W - BA_EDGE + 1e-6 and BA_EDGE - 1e-6 <= c[1] <= H - BA_EDGE + 1e-6

    def _nb(self, t, d):
        return (t[0] + _DIRS[d][0], t[1] + _DIRS[d][1])

    def _known_blocked(self, t):
        if t in self.blocked:
            return True
        c = self.centre(t)
        cs = self.e.cfg.cell_size
        ix, iy = int(c[0] // cs), int(c[1] // cs)                          # a wall the camera has already seen at the tile centre
        return 0 <= ix < self.e.nx and 0 <= iy < self.e.ny and bool(self.e.known_walls[iy, ix])

    def _lidar_blocked(self, d):
        """Query the lidar from the CURRENT tile centre (the drone must be standing there) towards direction d."""
        nb = self._nb(self.cur, d)
        if nb in self.covered:
            return False
        if nb in self.blocked:
            return True
        if not self._inside(nb) or _path_blocked(self.e, *self.centre(self.cur), self.a0 + _YAW[d], self.T):
            self.blocked.add(nb)
            return True
        return False

    def _scan(self):
        """On arrival at a tile centre: sense all four neighbours once (fills the blocked set used by Eq. 6-8)."""
        if self.cur in self._scanned:
            return
        self._scanned.add(self.cur)
        for d in _PRIORITY:
            self._lidar_blocked(d)

    # ---------------------------------------------------------------- Algorithm 3: boustrophedon motion
    def _bm_direction(self):
        for d in _PRIORITY:
            nb = self._nb(self.cur, d)
            if nb not in self.covered and not self._lidar_blocked(d):
                return d
        return None                                                        # critical point

    # ---------------------------------------------------------------- Eq. 6-8: backtracking points
    def _free_uncovered(self, t):
        return t not in self.covered and not self._known_blocked(t) and self._inside(t)

    def _backtrack_list(self):
        pairs = [((1, 0), (1, -1)), ((1, 0), (1, 1)),          # (s1,s8) (s1,s2)
                 ((-1, 0), (-1, -1)), ((-1, 0), (-1, 1)),      # (s5,s6) (s5,s4)
                 ((0, -1), (-1, -1)), ((0, -1), (1, -1))]      # (s7,s6) (s7,s8)
        L = []
        for s in self.covered:
            mu = 0
            for (a, b) in pairs:
                si, sj = (s[0] + a[0], s[1] + a[1]), (s[0] + b[0], s[1] + b[1])
                if self._free_uncovered(si) and (self._known_blocked(sj) or not self._inside(sj)):
                    mu += 1
            if mu >= 1:
                L.append(s)
        if not L and not self.strict:
            for s in self.covered:
                if any(self._free_uncovered(self._nb(s, d)) for d in _PRIORITY):
                    L.append(s)
        return L

    # ---------------------------------------------------------------- Algorithm 2: A* over visited tiles
    def _astar(self, start, goal):
        def h(t):
            return abs(t[0] - goal[0]) + abs(t[1] - goal[1])
        openq = [(h(start), 0.0, start, None)]
        best, parent = {(start, None): 0.0}, {}
        while openq:
            f, g, t, din = heapq.heappop(openq)
            if t == goal:
                path, key = [t], (t, din)
                while key in parent:
                    key = parent[key]
                    path.append(key[0])
                return path[::-1]
            if g > best.get((t, din), 1e9):
                continue
            for d in _PRIORITY:
                nb = self._nb(t, d)
                if nb not in self.covered:
                    continue
                ng = g + 1.0 + (0.3 if din is not None and d != din else 0.0)    # a turn costs a little extra
                if ng < best.get((nb, d), 1e9):
                    best[(nb, d)] = ng
                    parent[(nb, d)] = (t, din)
                    heapq.heappush(openq, (ng + h(nb), ng, nb, d))
        return None

    # ---------------------------------------------------------------- primitive actions
    def _turn_to(self, yaw_target, yaw_now):
        delta = (yaw_target - yaw_now + math.pi) % (2 * math.pi) - math.pi
        n = int(round(delta / self.e._turn))
        return [2] * n if n > 0 else [1] * (-n)                            # 2 = CCW (+), 1 = CW (-)

    def _enqueue_move(self, d):
        yaw_now = self.e.yaw if not self.queue else self._yaw_after_queue
        acts = self._turn_to(self.a0 + _YAW[d], yaw_now)
        self.queue.extend(acts + [0] * self.T)
        self._yaw_after_queue = self.a0 + _YAW[d]
        self.cur = self._nb(self.cur, d)
        self.covered.add(self.cur)
        self.stats["moves"] += 1

    # ---------------------------------------------------------------- triage trip (not part of BA*)
    def _seen_clear(self, x0, y0, x1, y1):
        e, cs = self.e, self.e.cfg.cell_size
        n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 0.25) + 1)
        for t in np.linspace(0.0, 1.0, n):
            x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            if math.hypot(x1 - x, y1 - y) < 2.0:
                continue                                                   # the last metres may be unseen (down-camera detection)
            ix, iy = int(x // cs), int(y // cs)
            if not (0 <= ix < e.nx and 0 <= iy < e.ny) or e.known_walls[iy, ix] or not e.explored[iy, ix]:
                return False
        return True

    def _plan_triage(self):
        e = self.e
        x0, y0, yaw0 = e.x, e.y, e.yaw
        pending = []
        for pid in e.track_order:
            tr = e.tracks[pid]
            if tr["done"] or self.tries.get(pid, 0) >= 2:
                continue
            px, py = tr["swx"] / tr["sw"], tr["swy"] / tr["sw"]
            d = math.hypot(px - x0, py - y0)
            if d <= BA_TRIAGE_MAX_DIST and self._seen_clear(x0, y0, px, py):
                pending.append((d, pid, px, py))
        for d, pid, px, py in sorted(pending):
            x, y, yaw, out, ok = x0, y0, yaw0, [], True
            for _ in range(80):
                dist = math.hypot(px - x, py - y)
                if dist <= BA_APPROACH:
                    break
                err = (math.atan2(py - y, px - x) - yaw + math.pi) % (2 * math.pi) - math.pi
                if err > 0.5 * e._turn + 1e-9:
                    out.append(2); yaw += e._turn
                elif err < -0.5 * e._turn - 1e-9:
                    out.append(1); yaw -= e._turn
                else:
                    if _path_blocked(e, x, y, yaw, 1.0):
                        ok = False
                        break
                    out.append(0); x += math.cos(yaw); y += math.sin(yaw)
            self.tries[pid] = self.tries.get(pid, 0) + 1
            if not ok or len(out) >= 80:
                continue
            n_turn = int(round(math.pi / e._turn))
            back = [{0: 0, 1: 2, 2: 1}[a] for a in reversed(out)]          # same path home with every turn mirrored
            self.queue.extend(out + [2] * n_turn + back)                   # approach, 180 deg turn in place (= dwell), retrace
            self._yaw_after_queue = yaw0 + math.pi
            self.stats["trips"] += 1
            return True
        return False

    # ---------------------------------------------------------------- Algorithm 5
    def _plan(self):
        self._yaw_after_queue = self.e.yaw
        self._scan()
        if self.triage and self._plan_triage():
            return
        if self.done:
            self.queue.append(1)                                           # nothing left: turn on the spot
            return
        d = self._bm_direction()
        if d is not None:                                                  # Step 2: boustrophedon motion
            self._enqueue_move(d)
            return
        L = self._backtrack_list()                                         # Step 3
        if not L:                                                          # Step 4: coverage finished
            self.done = True
            self.queue.append(1)
            return
        here = self.centre(self.cur)                                       # Step 5: nearest backtracking point (Eq. 9)
        goal = min(L, key=lambda s: float(np.linalg.norm(self.centre(s) - here)))
        path = self._astar(self.cur, goal)                                 # Step 6 (Step 7, A*SPT, skipped - see top)
        if not path or len(path) < 2:
            self.done = True
            self.queue.append(1)
            return
        self.stats["backtracks"] += 1
        for a, b in zip(path[:-1], path[1:]):                              # Step 8
            d = next(k for k, v in _DIRS.items() if (a[0] + v[0], a[1] + v[1]) == b)
            self._enqueue_move(d)

    def act(self):
        if not self.queue:
            self._plan()
        return self.queue.popleft()

"""A tiny kinematic stand-in for AASEnv (no Docker, no Gazebo) for testing the DQN runner on a city_arena layout.

It speaks the same API as AASEnv (reset/step, same observation dict, ENU frame, gym_freq_hz steps per second) and uses the
building grid and people of city_arena_layout.json: 1 m/s forward flight, yaw slewed at 15 deg/s, 3 m altitude, two lidar
arms (3.5 m) that see buildings, and a YOLO-like camera that reports people as (azimuth, elevation, score) rows.
It is NOT a physics simulation; it only checks that the plumbing and the policy behave sensibly.
"""
import json
import math

import numpy as np

from aas_gym.frames import quat_to_yaw  # noqa: F401  (kept so the module fails early if frames.py is broken)


class FakeAAS:
    MAX_DET = 8

    def __init__(self, layout_path, gym_freq_hz=1, seed=0, detect_noise=True):
        L = json.load(open(layout_path))
        self.n, self.cx, self.cy = L["n"], L["corner_x"], L["corner_y"]
        self.occ = np.array([[ch == "#" for ch in row] for row in L["grid"]], bool)   # [row=y, col=x]
        self.people = [(c + 0.5 + self.cx, r + 0.5 + self.cy) for r, c in L["people_cells_row_col"]]
        self.GYM_FREQ_HZ = gym_freq_hz
        self.rng = np.random.default_rng(seed)
        self.noise = detect_noise
        self.unwrapped = self
        self.reset()

    # -- helpers
    def _wall(self, gx, gy):
        c, r = int(math.floor(gx - self.cx)), int(math.floor(gy - self.cy))
        return 0 <= r < self.n and 0 <= c < self.n and bool(self.occ[r, c])

    def _ray(self, x, y, ang, maxd, step=0.1):
        for d in np.arange(step, maxd + 1e-9, step):
            if self._wall(x + math.cos(ang) * d, y + math.sin(ang) * d):
                return d
        return math.inf

    def _los(self, x0, y0, x1, y1):
        d = math.hypot(x1 - x0, y1 - y0)
        return self._ray(x0, y0, math.atan2(y1 - y0, x1 - x0), d, 0.2) == math.inf

    def _lidar(self):
        out = []
        for lat in (0.4, -0.4):                      # left, right arm
            ox, oy = self.x - math.sin(self.yaw) * lat, self.y + math.cos(self.yaw) * lat
            out.append(self._ray(ox, oy, self.yaw, 3.5))
        return np.array(out)

    def _pose(self):
        return np.array([self.x, self.y, self.z, 0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2)])

    def _detections(self):
        rows = []
        cam = (self.x + 0.175 * math.cos(self.yaw), self.y + 0.175 * math.sin(self.yaw), self.z - 0.05)
        for px, py in self.people:
            dx, dy, dz = px - cam[0], py - cam[1], 0.9 - cam[2]
            h = math.hypot(dx, dy)
            rel = (math.atan2(dy, dx) - self.yaw + math.pi) % (2 * math.pi) - math.pi
            in_fwd = h <= 8.0 and abs(rel) <= math.radians(45)
            in_down = h <= 2.0
            if not (in_fwd or in_down) or not self._los(cam[0], cam[1], px, py):
                continue
            p = 0.95 if in_down else 0.9 * (1 - 0.5 * h / 8.0)
            if self.rng.random() > p:
                continue
            az = -rel                                  # azimuth is positive to the right
            el = math.atan2(dz, h)
            if self.noise:
                az += self.rng.normal(0, math.radians(0.8)); el += self.rng.normal(0, math.radians(0.8))
            rows.append([self.t, math.degrees(az), math.degrees(el), 5.0, float(self.rng.uniform(0.6, 0.95)), *self._pose()])
        return rows

    def _obs(self, dets):
        d = np.zeros((self.MAX_DET, 12))
        k = min(len(dets), self.MAX_DET)
        if k:
            d[:k] = np.array(dets[:k])
        return {"pose": self._pose(), "lidar": self._lidar(), "time": np.array([self.t]),
                "detections": d, "n_detections": np.array([k], np.int64)}

    # -- gym API
    def reset(self, seed=None, options=None):
        self.x, self.y, self.z, self.yaw, self.t = 0.0, 0.0, 3.0, 0.0, 100.0
        return self._obs([]), {}

    def step(self, action):
        speed, cmd = float(action[0]), float(action[1])
        dt = 1.0 / self.GYM_FREQ_HZ
        err = (cmd - self.yaw + math.pi) % (2 * math.pi) - math.pi
        self.yaw += max(-math.radians(15) * dt, min(math.radians(15) * dt, err))
        nx, ny = self.x + math.cos(self.yaw) * speed * dt, self.y + math.sin(self.yaw) * speed * dt
        if not self._wall(nx, ny):
            self.x, self.y = nx, ny
        self.t += dt
        return self._obs(self._detections()), 0.0, False, False, {}

    def close(self):
        pass

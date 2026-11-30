"""Random neighbourhood / downtown layouts for a square arena, exported as a Gazebo world (SDF).

Cells are 1 m. Layout coordinates: x = column, y = row (the 2D env convention). Only BUILDINGS block the drone, which flies
at about 3 m; fences, roads and grass are open airspace. The arena edge is a painted line, not a wall: whoever drives the
drone (the 2D belief / wrapper) has to treat it as the limit of the search area. The drone is spawned by AAS at the Gazebo world origin facing +x, so
the arena is placed with its west edge 1 m behind the origin:  gazebo_x = x + CORNER_X,  gazebo_y = y + CORNER_Y.
"""
import json
import math
import re

import numpy as np
from collections import deque
from scipy import ndimage

N_DEFAULT = 60
CORNER_X = -1.0           # Gazebo x of arena column 0 (the drone spawns 1 m inside the west edge)
START_KEEPOUT = 9         # columns kept free of buildings next to the start
STYLES = {
    #            block size   street width  setback  split prob  alley  plaza prob  yard prob
    "hood":     dict(b=(10, 16), w=(5, 6), s=1, split=0.45, alley=3, plaza=0.12, yard=0.25, lawn=True),
    "downtown": dict(b=(11, 15), w=(6, 7), s=1, split=0.50, alley=3, plaza=0.15, yard=0.05, lawn=False),
}
BUILDING_COLOURS = [(0.80, 0.74, 0.62), (0.62, 0.33, 0.27), (0.60, 0.62, 0.66), (0.45, 0.52, 0.60), (0.85, 0.82, 0.76)]


def corner_y(n):
    return -n / 2.0       # the drone spawns at y = 0, the middle of the west edge


def _intervals(rng, bmin, bmax, wmin, wmax, n):
    out, pos = [], int(rng.integers(1, 4))
    while pos < n - bmin:
        end = min(pos + int(rng.integers(bmin, bmax + 1)), n - 1)
        out.append((pos, end)); pos = end + int(rng.integers(wmin, wmax + 1))
    return out


def _gaps(blocks, n, min_w=2):
    edges = [0] + [v for b in blocks for v in b] + [n]
    return [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2) if edges[i + 1] - edges[i] >= min_w]


def _flood(g, start):
    n = g.shape[0]; seen = np.zeros_like(g, bool); q = deque([start]); seen[start] = True
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and not g[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; q.append((ny, nx))
    return seen


def make_layout(seed, style="hood", n=N_DEFAULT, n_people=9):
    p = STYLES[style]; rng = np.random.default_rng(seed)
    g = np.zeros((n, n), int)
    L = dict(seed=seed, style=style, n=n, grid=g, buildings=[], fences=[], grass=[], roads=[], people=[], yards=[])
    mid = n // 2
    start = (mid, 1)                                              # (row, col): west edge, middle of the main street, 1 m inside
    if style == "hood":
        _hood(L, rng, n)
    else:
        bx = _intervals(rng, *p["b"], *p["w"], n); by = _intervals(rng, *p["b"], *p["w"], n)
        keep = (0, mid - 6, START_KEEPOUT, mid + 6)               # x0, y0, x1, y1 kept free of buildings
        for (y0, y1) in by:
            for (x0, x1) in bx:
                if p["lawn"]: L["grass"].append((x0, y0, x1, y1))
                inter = not (x1 <= keep[0] or x0 >= keep[2] or y1 <= keep[1] or y0 >= keep[3])
                _fill_block(L, x0, x1, y0, y1, rng, p, force_open=inter)
        for (a, b) in _gaps(bx, n): L["roads"].append((a, 0, b, n, "v"))      # vertical streets (run along y)
        for (a, b) in _gaps(by, n): L["roads"].append((0, a, n, b, "h"))      # horizontal streets (run along x)
    comp = _flood(g, start)
    clear = ~ndimage.binary_dilation(g.astype(bool), structure=np.ones((5, 5), bool))   # >= 2 cells from any building
    clear[:2, :] = clear[-2:, :] = False; clear[:, :2] = clear[:, -2:] = False             # and from the arena boundary walls
    people = []
    def ok(q):
        return (np.hypot(q[0] - start[0], q[1] - start[1]) >= 8 and all(np.hypot(q[0] - o[0], q[1] - o[1]) >= 6 for o in people))
    yard_cells = []
    for (x0, y0, x1, y1) in L["yards"]:
        ys, xs = np.where(clear[y0:y1, x0:x1] & comp[y0:y1, x0:x1])
        yard_cells += [(y0 + a, x0 + b) for a, b in zip(ys, xs)]
    for _ in range(300):                                          # about a third of the people inside fenced yards
        if not yard_cells or len(people) >= min(n_people // 3, len(L["yards"])): break
        q = yard_cells[int(rng.integers(len(yard_cells)))]
        if ok(q): people.append(q)
    cand = np.argwhere(comp & clear)
    for _ in range(3000):
        if len(people) >= n_people: break
        q = tuple(int(v) for v in cand[int(rng.integers(len(cand)))])
        if ok(q): people.append(q)
    L.update(start=start, people=people, reach=comp)
    return L


def _hood(L, rng, n):
    """One main street along x through the middle (the drone starts at its west end) and one cross street, with a row of
    houses on each side. Each lot: front yard, house, fenced backyard (open airspace). Open grass beyond the lots."""
    mid, sw, D = n // 2, 6, 18                                    # main street width, lot depth
    D = min(D, mid - sw // 2 - 4)
    y_n0, y_s1 = mid + sw // 2, mid - sw // 2                     # street edges: north lots start at y_n0, south lots end at y_s1
    cw = 5
    cx0 = int(rng.integers(int(n * 0.45), int(n * 0.65))); cx1 = cx0 + cw
    L["roads"].append((0, y_s1, n, y_n0, "h")); L["roads"].append((cx0, 0, cx1, n, "v"))
    for (a, b) in ((0, y_s1 - D), (y_n0 + D, n)):                 # open grass field beyond the lots
        if b - a > 0: L["grass"].append((0, a, n, b))
    L["grass"].append((0, y_n0, n, y_n0 + D)); L["grass"].append((0, y_s1 - D, n, y_s1))   # grass between and around the lots (roads are drawn over it)
    for side in ("n", "s"):
        x = 2
        while x + 12 <= n - 2:
            if x < cx1 + 1 and x + 12 > cx0 - 1: x = cx1 + 1; continue       # keep the cross street clear
            lw = int(rng.integers(12, 15)); lw = min(lw, n - 2 - x)
            if x < cx0 and x + lw > cx0 - 1: lw = cx0 - 1 - x            # a lot never crosses the cross street
            if lw < 11: x = cx1 + 1 if x < cx0 else n; continue
            hw, hd, front = lw - 4, int(rng.integers(6, 9)), 3
            ys, ye = (y_n0, y_n0 + D) if side == "n" else (y_s1 - D, y_s1)
            hy0 = ys + front if side == "n" else ye - front - hd             # house row, front yard towards the street
            hy1 = hy0 + hd
            hx0 = x + 2; hx1 = hx0 + hw
            L["grass"].append((x, ys, x + lw, ye))                                # lawn of the whole lot
            _add_building(L, hx0, hy0, hx1, hy1, float(rng.uniform(5.5, 7.5)), rng)
            by0, by1 = (hy1, ye) if side == "n" else (ys, hy0)                    # backyard: the rest of the lot behind the house
            fence = (x + 1, by0, x + lw - 1, by1)
            L["fences"].append(fence); L["yards"].append(fence)
            dy0, dy1 = (ys, hy0) if side == "n" else (hy1, ye)                    # driveway from the street to the house
            L["roads"].append((hx0 + 1, dy0, hx0 + 4, dy1, "d"))
            x += lw
        # next lot row starts again at x = 2 on the other side


def _fill_block(L, x0, x1, y0, y1, rng, p, force_open):
    g = L["grid"]; s = p["s"]
    bx0, bx1, by0, by1 = x0 + s, x1 - s, y0 + s, y1 - s
    if bx1 - bx0 < 4 or by1 - by0 < 4: return
    r = rng.random()
    if force_open or r < p["plaza"]:                              # open plaza / park
        if not p["lawn"]: L["grass"].append((x0, y0, x1, y1))
        return
    if r < p["plaza"] + p["yard"]:                                # fenced yard: open airspace with a small shed
        L["fences"].append((bx0, by0, bx1, by1)); L["yards"].append((bx0, by0, bx1, by1))
        if not p["lawn"]: L["grass"].append((bx0, by0, bx1, by1))
        cy, cx = (by0 + by1) // 2, (bx0 + bx1) // 2
        _add_building(L, cx - 2, cy - 1, cx + 3, cy + 2, 3.0, rng)
        return
    horizontal = (bx1 - bx0) >= (by1 - by0)
    lo, hi = (bx0, bx1) if horizontal else (by0, by1)
    parts = [(lo, hi)]
    if rng.random() < p["split"] and hi - lo >= 2 * 5 + p["alley"]:
        cut = int(rng.integers(lo + 5, hi - 5 - p["alley"] + 1)); parts = [(lo, cut), (cut + p["alley"], hi)]
    for a, b in parts:
        h = float(rng.uniform(6.0, 12.0))
        if horizontal: _add_building(L, a, by0, b, by1, h, rng)
        else:          _add_building(L, bx0, a, bx1, b, h, rng)


def _add_building(L, x0, y0, x1, y1, h, rng):
    L["grid"][y0:y1, x0:x1] = 1
    L["buildings"].append((x0, y0, x1, y1, h, int(rng.integers(len(BUILDING_COLOURS)))))


# ------------------------------------------------------------------------------------------------ SDF export
def _box(name, cx, cy, cz, sx, sy, sz, rgb, collision=False, alpha=1.0):
    col = (f'<collision name="c"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>' if collision else "")
    r, g, b = rgb
    return (f'      <link name="{name}"><pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>{col}'
            f'<visual name="v"><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>'
            f'<material><ambient>{r:.2f} {g:.2f} {b:.2f} {alpha}</ambient><diffuse>{r:.2f} {g:.2f} {b:.2f} {alpha}</diffuse>'
            f'<specular>0.05 0.05 0.05 1</specular></material></visual></link>')


def _model(name, links):
    return f'    <model name="{name}">\n      <static>true</static>\n' + "\n".join(links) + "\n    </model>"


def to_sdf(L, base_world_text, world_name="city_arena"):
    """World SDF text: header (physics, plugins, GUI, scene, GPS origin) taken from an existing AAS world, then the layout."""
    n = L["n"]; cx0, cy0 = CORNER_X, corner_y(n)
    G = lambda x, y: (x + cx0, y + cy0)                           # arena (cell) -> Gazebo
    cut = base_world_text.index('    <model name="objects">')
    head = base_world_text[:cut].replace('<world name="impalpable_greyness">', f'<world name="{world_name}">')
    head = re.sub(r"<camera_pose>[^<]*</camera_pose>", "<camera_pose>-14 0 28 0 0.95 0</camera_pose>", head, count=1)
    out = [head.rstrip("\n")]
    out.append('''    <light name="sun" type="directional">
      <pose>0 0 500 0 0 0</pose><cast_shadows>true</cast_shadows><intensity>1</intensity>
      <direction>0.3 0.4 -0.85</direction><diffuse>0.9 0.9 0.9 1</diffuse><specular>0.25 0.25 0.25 1</specular>
    </light>
    <model name="ground_plane"><static>true</static><link name="link">
      <collision name="collision"><pose>0 0 -5 0 0 0</pose><geometry><box><size>100000 100000 10</size></box></geometry></collision>
      <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>400 400</size></plane></geometry>
      <material><ambient>0.60 0.60 0.58 1</ambient><diffuse>0.60 0.60 0.58 1</diffuse><specular>0.05 0.05 0.05 1</specular></material></visual>
    </link></model>''')
    roads, k = [], 0
    for (x0, y0, x1, y1, d) in L["roads"]:
        px, py = G((x0 + x1) / 2, (y0 + y1) / 2)
        roads.append(_box(f"road{k}", px, py, 0.01, x1 - x0, y1 - y0, 0.02, (0.16, 0.16, 0.17))); k += 1
        w = (x1 - x0) if d == "v" else (y1 - y0)
        if d in ("v", "h") and w >= 5:                            # dashed centre line (not on driveways)
            L_ = (y1 - y0) if d == "v" else (x1 - x0)
            for t in np.arange(1.5, L_ - 1.0, 4.0):
                mx, my = ((x0 + x1) / 2, y0 + t) if d == "v" else (x0 + t, (y0 + y1) / 2)
                gx, gy = G(mx, my)
                roads.append(_box(f"line{k}", gx, gy, 0.025, 0.15 if d == "v" else 2.0, 2.0 if d == "v" else 0.15, 0.01, (0.9, 0.9, 0.85))); k += 1
    sx, sy = G(1.0, L["n"] // 2)
    roads.append(_box("pad", 0.0, 0.0, 0.025, 2.4, 2.4, 0.01, (0.95, 0.95, 0.95)))   # white pad under the spawn point
    out.append(_model("roads", roads))
    out.append(_model("grass", [_box(f"grass{i}", *G((x0 + x1) / 2, (y0 + y1) / 2), 0.015, x1 - x0, y1 - y0, 0.03, (0.30, 0.55, 0.22))
                                for i, (x0, y0, x1, y1) in enumerate(L["grass"])] or [_box("none", 0, 0, -1, 0.1, 0.1, 0.1, (0, 0, 0))]))
    b = []
    for i, (x0, y0, x1, y1, h, ci) in enumerate(L["buildings"]):
        px, py = G((x0 + x1) / 2, (y0 + y1) / 2)
        b.append(_box(f"building{i}", px, py, h / 2, x1 - x0, y1 - y0, h, BUILDING_COLOURS[ci], collision=True))
    out.append(_model("buildings", b))
    f = []
    for i, (x0, y0, x1, y1) in enumerate(L["fences"]):            # low fence (1.5 m): four thin boxes, drone flies over it
        for j, (a0, b0, a1, b1) in enumerate([(x0, y0, x1, y0 + 0.15), (x0, y1 - 0.15, x1, y1), (x0, y0, x0 + 0.15, y1), (x1 - 0.15, y0, x1, y1)]):
            px, py = G((a0 + a1) / 2, (b0 + b1) / 2)
            f.append(_box(f"fence{i}_{j}", px, py, 0.75, a1 - a0, b1 - b0, 1.5, (0.55, 0.40, 0.22), collision=True))
    if f: out.append(_model("fences", f))
    t = 0.4                                                       # arena outline: a flat painted line, no wall and no collision
    wl = [("west", t / 2, n / 2, t, n), ("east", n - t / 2, n / 2, t, n), ("south", n / 2, t / 2, n, t), ("north", n / 2, n - t / 2, n, t)]
    out.append(_model("boundary", [_box(f"line_{nm}", *G(px, py), 0.03, sx_, sy_, 0.01, (0.95, 0.80, 0.10)) for nm, px, py, sx_, sy_ in wl]))
    rng = np.random.default_rng(L["seed"] + 1000); inc = []
    for i, (row, col) in enumerate(L["people"]):
        gx, gy = G(col + 0.5, row + 0.5)
        inc.append(f'    <include><uri>model://person_standing</uri><name>person_{i}</name>'
                   f'<pose degrees="true">{gx:.3f} {gy:.3f} 0 0 0 {float(rng.uniform(-180, 180)):.0f}</pose><static>true</static></include>')
    out.append("\n".join(inc))
    out.append("  </world>\n</sdf>\n")
    return "\n".join(out)


def layout_json(L):
    n = L["n"]
    return json.dumps(dict(
        n=n, seed=L["seed"], style=L["style"], cell_m=1.0, corner_x=CORNER_X, corner_y=corner_y(n),
        start_cell_row_col=list(L["start"]), start_yaw_enu_rad=0.0,
        people_cells_row_col=[list(map(int, q)) for q in L["people"]],
        grid=["".join("#" if v else "." for v in row) for row in L["grid"]],
        note="x = column, y = row; gazebo_x = col + corner_x, gazebo_y = row + corner_y; '#' = building (blocks the drone), fences and roads are open airspace; the arena edge is only a painted line, the drone can physically leave it"), indent=1)

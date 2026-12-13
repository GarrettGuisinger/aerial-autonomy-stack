"""Fly BA* (no network - a coverage-path baseline) on the AAS city world, for direct comparison against dqn_run.py.

    python3 bastar_run.py --tile 12                                    # Gazebo (start sim_run.sh first)
    python3 bastar_run.py --tile 12 --fake                              # no Docker: kinematic stand-in

A run is one episode: reset (the drone takes off), then BA* decides / acts one primitive at a time until `--time`
seconds of sim time have passed, or BA* itself says coverage is complete (empty backtracking list, no queued moves).
"""
import argparse
import json
import os
import time

import numpy as np

from aas_gym.bastar import BAStar, BA_TILE
from aas_gym.dqn_belief import Belief, Flight

NAMES = ["FWD", "CW", "CCW"]
LAYOUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulation", "simulation_resources",
                      "simulation_worlds", "city_arena_layout.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default=LAYOUT, help="city_arena_layout.json of the world that is loaded")
    p.add_argument("--view", default="oracle", choices=["oracle", "lidar"],
                   help="oracle: forward-camera view is ray-cast on the building grid (like training); lidar: only lidar-seen walls")
    p.add_argument("--time", type=float, default=300.0, help="episode length in sim seconds (0 = no limit, run until BA* finishes)")
    p.add_argument("--tile", type=int, default=BA_TILE, help="BA* tile size in metres (lane spacing of the sweeps)")
    p.add_argument("--no-triage", action="store_true", help="pure coverage sweep, no triage trips")
    p.add_argument("--loose", action="store_true", help="strict=False: keep going to any free unvisited neighbour once the backtracking list is empty")
    p.add_argument("--fake", action="store_true", help="use the kinematic stand-in instead of Gazebo")
    p.add_argument("--hz", type=int, default=1, help="env steps per sim second (1 = one step per second, like the 2D env)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--instance", type=int, default=0)
    p.add_argument("--world", default="city_arena", help="Gazebo world to load; stock worlds (e.g. impalpable_greyness) are only for checking takeoff")
    p.add_argument("--takeoff-wait", type=float, default=120.0, help="sim seconds to wait for the drone to take off before giving up")
    p.add_argument("--allow-ground", action="store_true", help="keep going even if the drone never takes off (it will not move)")
    p.add_argument("--gui", action="store_true", help="open the Gazebo / QGC / rviz windows (much slower, especially on WSL2)")
    p.add_argument("--no-lidar", action="store_true",
                   help="skip the heavy 3D Livox-style sensor + livox_sim node (unused by this controller: the "
                        "tile-blocked check's two arm lidars are a separate, always-on sensor); real wall-clock speedup on Gazebo runs")
    a = p.parse_args()

    L = json.load(open(a.layout))
    occ = np.array([[ch == "#" for ch in row] for row in L["grid"]], bool)
    belief = Belief(area=L["n"], occ=occ, view=a.view, corner=(L["corner_x"], L["corner_y"]))

    if a.fake:
        from aas_gym.fake_aas import FakeAAS
        env = FakeAAS(a.layout, gym_freq_hz=a.hz, seed=a.seed)
    else:
        import gymnasium as gym
        from aas_gym.aas_env import AASEnv
        gym.register(id="AASEnv-v0", entry_point=AASEnv)
        env = gym.make("AASEnv-v0", instance=a.instance, gym_freq_hz=a.hz, world=a.world, lidar=not a.no_lidar,
                        render_mode="human" if a.gui else None)

    # BA* drives geometry itself (one primitive per decision): no skip-hold, no DQN shield/turn-limits.
    fl = Flight(env, belief, skip=1, shield=False, turn_limits=False, takeoff_wait=a.takeoff_wait)
    time_limit = a.time if a.time > 0 else 1e9
    t0, k = time.time(), 0
    try:    # always stop the Docker containers on the way out (also after Ctrl+C or an error)
        fl.reset(time_limit=time_limit, require_airborne=not a.allow_ground)
        ctrl = BAStar(belief, tile=a.tile, triage=not a.no_triage, strict=not a.loose)
        print(f"start arena pose ({belief.x:.1f}, {belief.y:.1f}) yaw {np.degrees(belief.yaw):.0f} deg | area {L['n']} m | "
              f"view {a.view} | tile {a.tile} m")
        while belief.time_left > 0 and not (ctrl.done and not ctrl.queue):
            act = ctrl.act()
            fl.primitive(act)
            s = belief.summary()
            k += 1
            print(f"[{k:3d}] {NAMES[act]:4s} xy=({belief.x:5.1f},{belief.y:5.1f}) z={fl.z:4.1f} yaw={np.degrees(belief.yaw):6.0f} "
                  f"lidar=({belief.lidar_l:.1f},{belief.lidar_r:.1f}) id={s['identified']} triaged={s['triaged']} "
                  f"cov={s['coverage']:.2f} left={s['time_left']:.0f}s "
                  f"moves={ctrl.stats['moves']} backtracks={ctrl.stats['backtracks']} trips={ctrl.stats['trips']}", flush=True)
        fl.stop()
        s = belief.summary()
        print(f"\nDONE in {time.time() - t0:.0f} s wall | identified {s['identified']}/{len(L['people_cells_row_col'])} "
              f"triaged {s['triaged']} coverage {s['coverage']:.2f} | finished sweep: {ctrl.done}")
    except KeyboardInterrupt:
        print("interrupted")
    except RuntimeError as e:
        print(f"\nSTOPPED: {e}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

"""Fly the trained 2D DQN on the AAS city world.

    python3 dqn_run.py --model ~/models/a11189c8-h256_triage_action_stage3.pth            # Gazebo (start sim_run.sh first)
    python3 dqn_run.py --model ... --fake                                                   # no Docker: kinematic stand-in

A run is one episode: reset (the drone takes off), then decide / act until `--time` seconds of sim time have passed.
"""
import argparse
import json
import os
import time

import numpy as np

import aas_gym.dqn_belief as _db
from aas_gym.dqn_belief import Belief, Flight, masked_greedy
from aas_gym.search_triage_env import TRIAGE

NAMES = ["FWD", "CW", "CCW", "TRIAGE"]
LAYOUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simulation", "simulation_resources",
                      "simulation_worlds", "city_arena_layout.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="DQN weights (.pth state_dict)")
    p.add_argument("--layout", default=LAYOUT, help="city_arena_layout.json of the world that is loaded")
    p.add_argument("--view", default="oracle", choices=["oracle", "lidar"],
                   help="oracle: forward-camera view is ray-cast on the building grid (like training); lidar: only lidar-seen walls")
    p.add_argument("--time", type=float, default=300.0, help="episode length in sim seconds (the model saw 200-400)")
    p.add_argument("--skip", type=int, default=3, help="primitive steps per DQN decision (SKIP)")
    p.add_argument("--no-shield", action="store_true", help="disable the lidar / arena-edge shield")
    p.add_argument("--no-turn-limits", action="store_true", help="disable the max-3-turns / no-immediate-reversal rule")
    p.add_argument("--fake", action="store_true", help="use the kinematic stand-in instead of Gazebo")
    p.add_argument("--hz", type=int, default=1, help="env steps per sim second (1 = one step per second, like the 2D env)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--instance", type=int, default=0)
    p.add_argument("--world", default="city_arena", help="Gazebo world to load; stock worlds (e.g. impalpable_greyness) are only for checking takeoff")
    p.add_argument("--takeoff-wait", type=float, default=120.0, help="sim seconds to wait for the drone to take off before giving up")
    p.add_argument("--allow-ground", action="store_true", help="keep going even if the drone never takes off (it will not move)")
    p.add_argument("--gui", action="store_true", help="open the Gazebo / QGC / rviz windows (much slower, especially on WSL2)")
    p.add_argument("--no-lidar", action="store_true",
                   help="skip the heavy 3D Livox-style sensor + livox_sim node (unused by this controller: the shield's "
                        "two arm lidars are a separate, always-on sensor); real wall-clock speedup on Gazebo runs")
    a = p.parse_args()

    L = json.load(open(a.layout))
    occ = np.array([[ch == "#" for ch in row] for row in L["grid"]], bool)
    belief = Belief(area=L["n"], occ=occ, view=a.view, corner=(L["corner_x"], L["corner_y"]))
    q = _db.load_qnet(a.model)
    assert q.in_dim == belief.observation_space.shape[0], f"model expects {q.in_dim} inputs, belief gives {belief.observation_space.shape[0]}"

    if a.fake:
        from aas_gym.fake_aas import FakeAAS
        env = FakeAAS(a.layout, gym_freq_hz=a.hz, seed=a.seed)
    else:
        import gymnasium as gym
        from aas_gym.aas_env import AASEnv
        gym.register(id="AASEnv-v0", entry_point=AASEnv)
        env = gym.make("AASEnv-v0", instance=a.instance, gym_freq_hz=a.hz, world=a.world, lidar=not a.no_lidar,
                        render_mode="human" if a.gui else None)

    fl = Flight(env, belief, skip=a.skip, shield=not a.no_shield, turn_limits=not a.no_turn_limits, takeoff_wait=a.takeoff_wait)
    t0, k = time.time(), 0
    try:    # always stop the Docker containers on the way out (also after Ctrl+C or an error)
        fl.reset(time_limit=a.time, require_airborne=not a.allow_ground)
        print(f"start arena pose ({belief.x:.1f}, {belief.y:.1f}) yaw {np.degrees(belief.yaw):.0f} deg | area {L['n']} m | view {a.view}")
        while belief.time_left > 0:
            ok = belief.triage_available()
            act = masked_greedy(q(belief.observation()), ok)
            fl.act(act)
            s = belief.summary()
            k += 1
            print(f"[{k:3d}] {NAMES[act]:6s} xy=({belief.x:5.1f},{belief.y:5.1f}) z={fl.z:4.1f} yaw={np.degrees(belief.yaw):6.0f} "
                  f"lidar=({belief.lidar_l:.1f},{belief.lidar_r:.1f}) id={s['identified']} triaged={s['triaged']} "
                  f"cov={s['coverage']:.2f} left={s['time_left']:.0f}s", flush=True)
        fl.stop()
        s = belief.summary()
        print(f"\nDONE in {time.time() - t0:.0f} s wall | identified {s['identified']}/{len(L['people_cells_row_col'])} "
              f"triaged {s['triaged']} coverage {s['coverage']:.2f}")
    except KeyboardInterrupt:
        print("interrupted")
    except RuntimeError as e:
        print(f"\nSTOPPED: {e}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

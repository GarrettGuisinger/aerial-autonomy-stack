"""Generate a random neighbourhood/downtown arena as an AAS world.

  python3 make_city_world.py --seed 7 --style downtown      # writes simulation/simulation_resources/simulation_worlds/city_arena.sdf
Then rebuild the images (./sim_build.sh) and use WORLD=city_arena (gym: AASEnv(world="city_arena")).
Also writes city_arena_layout.json next to it (occupancy grid, start, people) for the 2D belief / evaluation.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "aas-gym", "src"))
from aas_gym import city_layout as cl

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--style", choices=list(cl.STYLES), default="hood")
ap.add_argument("--size", type=int, default=60)
ap.add_argument("--people", type=int, default=9)
a = ap.parse_args()
worlds = os.path.join(os.path.dirname(__file__), "..", "simulation", "simulation_resources", "simulation_worlds")
base = open(os.path.join(worlds, "impalpable_greyness.sdf"), newline="").read()
L = cl.make_layout(a.seed, a.style, a.size, a.people)
open(os.path.join(worlds, "city_arena.sdf"), "w", newline="").write(cl.to_sdf(L, base))
open(os.path.join(worlds, "city_arena_layout.json"), "w", newline="").write(cl.layout_json(L))
print(f"city_arena.sdf written: {a.style}, seed {a.seed}, {a.size} m, {len(L['buildings'])} buildings, {len(L['people'])} people, start (row, col) {L['start']}")

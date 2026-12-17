"""Drive the ycb-grasp scene through its buttons, without a window: every object comes to
rest when dropped, and a full grasp runs to a result. Prints one JSON line.

    python tests/gpu/gallery_check.py [--hand o6|o30] [--repeat N] OBJECT...

``--repeat``: drop and grasp each named object N times (random spots and poses, seed 0)."""

import argparse
import json
import time

from linker_sim_isaac import gallery

play = gallery.load("ycb-grasp")  # prepares the engine before Isaac Lab is imported

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--hand", default="o6", choices=tuple(play.HANDS))
parser.add_argument("--repeat", type=int, default=1)
parser.add_argument("objects", nargs="*")
args = parser.parse_args()
spec = play.HANDS[args.hand]
artifacts = gallery.fetch("ycb-grasp", hand=args.hand)
items = play.load_objects(artifacts[spec["objects"]])
actor, demo = play.load_policy(artifacts[spec["policy"]])
grasp_items = [i for i, o in enumerate(items) if o["name"] in args.objects]
cfg = play.env_cfg(items, viewer=False, assembly=spec["assembly"])
report = {"hand": args.hand, "objects": len(items), "not_at_rest": [], "grasps": {}}
with launch_simulation(cfg, {"headless": True}):
    env = gym.make(spec["env"], cfg=cfg).unwrapped
    env.reset()
    scene = play.GraspScene(env, items, actor.to(env.device), demo, spec["assembly"])
    scene.rng = np.random.default_rng(0)

    def run_until(states, limit):
        for _ in range(limit):
            scene.step()
            if scene.state in states:
                return

    start, decisions = time.perf_counter(), 0
    for i, o in enumerate(items):
        scene.press("drop", i)
        run_until({"ready", "empty"}, 400)
        if scene.state != "ready":
            report["not_at_rest"].append(o["name"])
        decisions += scene.tick
    report["seconds_per_decision"] = round((time.perf_counter() - start) / decisions, 4)
    for i in grasp_items:
        for _ in range(args.repeat):
            scene.press("drop", i)
            run_until({"ready", "empty"}, 400)
            scene.press("grasp")
            run_until({"done"}, 800)
            if args.repeat == 1:
                report["grasps"][items[i]["name"]] = scene.message
            else:
                report["grasps"].setdefault(items[i]["name"], []).append(scene.message)
    scene.press("reset")
    scene.step()
    report["reset_state"] = scene.state
    env.close()
print("REPORT " + json.dumps(report), flush=True)

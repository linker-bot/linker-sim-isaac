"""Drive the stool-assembly scene through its buttons, without a window. Prints one JSON line.

    python tests/gpu/stool_gallery_check.py [--mode one-leg|feet|whole] [--runs N] [--reset-at TICK]
        [--pause-at TICK] [--record PATH] [--record-under SECONDS]

Always: the replay's last frame has every leg and foot in place; after Reset no part
moves and none touches the robot. Then ``--runs`` live runs of ``--mode`` from Start, each
with its outcome and simulated time. ``--reset-at`` also presses Reset that many ticks
into one more run and checks the scene is back as it was reset. ``--pause-at`` pauses one
more run from the script hook at that tick, resumes it from the hook after 10 paused frames
and checks it runs to its outcome (the hook is called while paused). ``--record`` (with
``--mode whole`` only) writes the first run that ends ``whole-seated`` (within
``--record-under`` simulated seconds) as the entry's replay (``whole_replay.npz``: time, both
units' joint positions and the nine parts' poses, environment frame, every 4th control tick,
15 Hz, and the run's last tick; float32) to PATH.
"""

import argparse
import json
import time

from linker_sim_isaac import gallery

play = gallery.load("stool-assembly")  # prepares the engine before Isaac Lab is imported

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--mode", default="one-leg", choices=("one-leg", "feet", "whole"))
parser.add_argument("--runs", type=int, default=1)
parser.add_argument("--reset-at", type=int, default=0)
parser.add_argument("--pause-at", type=int, default=0)
parser.add_argument("--record", default="")
parser.add_argument("--record-under", type=float, default=float("inf"))
args = parser.parse_args()
if args.record and args.mode != "whole":
    parser.error("--record writes the whole stool's replay: use it with --mode whole")

controller = play.controller
files = play.load_archive(gallery.fetch("stool-assembly")[play.ARCHIVE])
parts, visuals, masses = play.load_parts(files)
layout = controller.Layout(parts)
replay = play.load_replay(files)
cfg = play.env_cfg(layout, visuals, masses, viewer=False)
report = {"mode": args.mode, "runs": []}


def positions(scene):
    state = scene.sim.state()["objects"]
    return {name: np.asarray(state[name]["position"]) for name in controller.NAMES}


def at_rest(scene, ticks=60):
    """Hold the home action for ``ticks``: how far each part moved [mm], and whether any
    robot body touched a part."""
    before = positions(scene)
    touched = False
    for _ in range(ticks):
        scene.env.step(scene.sim.action[None])
        touched |= not scene.sim.hands_clear()
    after = positions(scene)
    moved = {n: 1000 * float(np.linalg.norm(after[n] - before[n])) for n in controller.NAMES}
    return {"max_moved_mm": max(moved.values()), "robot_touched": touched}


with launch_simulation(cfg, {"headless": True}):
    env = gym.make("Linker-LW-v0", cfg=cfg).unwrapped
    env.reset()
    scene = play.StoolScene(env, None, layout, replay)

    scene._show(len(replay["t"]) - 1)
    report["replay_last"] = list(controller.matches(scene.sim.state()))

    scene.press("mode", args.mode)
    scene.step()
    report["at_reset"] = at_rest(scene)

    def sample(frames):
        """The scene now: both units' joints and the parts' poses (environment frame, wxyz)."""
        frames["step"].append(scene._tick)
        for side, robot in scene.sim.robots.items():
            frames[f"q_{side}_arm"].append(robot.data.joint_pos.torch[0].cpu().numpy().copy())
        poses = [scene.sim.objects[n].data.root_link_pose_w.torch[0].cpu().numpy() for n in controller.NAMES]
        frames["part_p"].append(np.stack([p[:3] for p in poses]) - scene.sim.origin.cpu().numpy())
        frames["part_q_wxyz"].append(np.stack([p[[6, 3, 4, 5]] for p in poses]))

    recorded = False
    for _ in range(args.runs):
        scene.press("reset")
        scene.step()
        frames = {k: [] for k in ("step", "q_left_arm", "q_right_arm", "part_p", "part_q_wxyz")}
        if args.record and not recorded:
            sample(frames)
            ticked = scene.ticked

            def recording():
                ticked()
                if scene._tick % 4 == 0:
                    sample(frames)

            scene.ticked = recording
        scene.press("start")
        start = time.perf_counter()
        try:
            scene.step()  # runs the controller to its outcome
        finally:
            if args.record and not recorded:
                scene.ticked = ticked
        wall = time.perf_counter() - start
        if args.record and not recorded:
            if frames["step"][-1] != scene._tick:
                sample(frames)  # the run's last tick
            if scene.outcome == "whole-seated" and scene.sim_time <= args.record_under:
                step = np.asarray(frames["step"], dtype=np.int32)
                np.savez_compressed(
                    args.record,
                    case=np.array(f"live-{len(report['runs']) + 1:02d}"),
                    step=step,
                    t=step / 60.0,
                    part_names=np.array(controller.NAMES),
                    **{f"joint_names_{side}_arm": np.array(robot.joint_names) for side, robot in scene.sim.robots.items()},
                    **{k: np.stack(v).astype(np.float32) for k, v in frames.items() if k != "step"},
                )
                recorded = True
                report["recorded"] = len(report["runs"]) + 1
        report["runs"].append(
            {"outcome": scene.outcome, "sim_s": round(scene.sim_time, 2), "wall_s": round(wall, 1)}
        )
        print(json.dumps(report["runs"][-1]), flush=True)

    if args.reset_at:
        scene.press("reset")
        scene.step()
        reset_positions = positions(scene)
        ticked = scene.ticked

        def press_reset():
            ticked()
            if scene._tick == args.reset_at:
                scene.press("reset")

        scene.ticked = press_reset
        scene.press("start")
        scene.step()  # interrupted by the reset
        scene.ticked = ticked
        scene.step()  # handles it
        after = positions(scene)
        report["reset_mid_run"] = {
            "state": scene.state,
            "sim_s": scene.sim_time,
            "max_offset_mm": max(
                1000 * float(np.linalg.norm(after[n] - reset_positions[n]))
                for n in controller.NAMES
            ),
        }

    if args.pause_at:
        scene.press("reset")
        scene.step()
        paused_calls = []

        def pause_and_resume(s, viz):
            if s._tick == args.pause_at and not s.paused and not paused_calls:
                s.press("pause")
            if s.paused:
                paused_calls.append(s._tick)
                if len(paused_calls) == 10:
                    s.press("pause")  # resume
            return True

        scene.hook = pause_and_resume
        scene.press("start")
        scene.step()  # runs to the outcome, through the pause
        scene.hook = None
        report["pause"] = {
            "calls_while_paused": len(paused_calls),
            "paused_at": paused_calls[0] if paused_calls else None,
            "outcome": scene.outcome,
        }

    env.close()

print("REPORT " + json.dumps(report), flush=True)

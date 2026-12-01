"""Drive the l30-cylinder-rotation scene through its buttons, without a window: sizes 0.8, 1.0
and 1.3 turn the cylinder from stored grasp 0 for 20 s, size 1.0 succeeds under the training
criterion, the wrist stays within 1 mrad of 0, the parked cylinders touch no fingertip and stay
far below, Reset parks the cylinder and returns the hand to its zero pose. Prints one JSON line.

    python tests/gpu/l30_gallery_check.py [--record PATH]

``--record`` also writes linker-sim-mujoco's reference (``tests/data/l30_gallery_reference.npz``):
size 1.0's episode, per decision, what the engine gave the shared episode code (joint positions,
the cylinder's pose, the fingertip forces) and what it computed (observation, privileged input,
action, targets), so linker-sim-mujoco can check that its copy computes the same from the same
inputs.
"""

import argparse
import json
import time

from linker_sim_isaac import gallery

play = gallery.load("l30-cylinder-rotation")  # prepares the engine before Isaac Lab is imported

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402

CHECKED = (0.8, 1.0, 1.3)
ROW = 0

parser = argparse.ArgumentParser()
parser.add_argument("--record")
args = parser.parse_args()

artifacts = gallery.fetch("l30-cylinder-rotation")
actor, meta = play.load_policy(artifacts["policy.npz"])
grasps = play.load_grasps(artifacts["grasps.npz"])
files = play.scene_files(artifacts, meta)
placement = play.Placement.of(mujoco.MjModel.from_xml_path(str(files["assembly"])), meta)
cfg = play.env_cfg(files, meta, viewer=False)
report = {"sizes": {}}
record = {k: [] for k in ("q", "pos", "quat", "force", "decide_pos", "obs", "priv", "action", "targets")}
with launch_simulation(cfg, {"headless": True}):
    env = play.RotationEnv(cfg, meta)
    env.reset()
    scene = play.RotationScene(env, actor, meta, grasps, placement)
    scene._clear()
    wrist = scene.hand.joint_names.index(play.PART + "lh_wrist_pitch")

    decide, after = scene._decide, scene._after

    def recording_decide():
        obs, pos = np.concatenate(scene.frames), scene.pos
        targets = decide()
        offset = scene.placement.offset_back(pos - scene.anchor)
        priv = np.clip(np.concatenate((offset, scene.priv_static)), -play.OBS_CLIP, play.OBS_CLIP)
        for k, v in (("decide_pos", pos), ("obs", obs), ("priv", priv), ("action", scene.action),
                     ("targets", targets)):  # fmt: skip
            record[k].append(np.array(v))
        return targets

    def recording_after(q, pos, quat, force):
        for k, v in (("q", q), ("pos", pos), ("quat", quat), ("force", force)):
            record[k].append(np.array(v))
        after(q, pos, quat, force)

    start, decisions = time.perf_counter(), 0
    for s in CHECKED:
        size = play.SIZES.index(s)
        if args.record and s == 1.0:
            scene._decide, scene._after = recording_decide, recording_after
        scene.press("start", size, ROW)
        wrist_max, parked_force, parked_min_depth = 0.0, 0.0, np.inf
        while True:
            scene.step()
            decisions += 1
            wrist_max = max(wrist_max, abs(float(scene.hand.data.joint_pos.torch[0, wrist])))
            force = scene.sensor.data.force_matrix_w.torch[0].norm(dim=-1)  # (tips, cylinders)
            others = [c for i, c in enumerate(scene.columns) if i != size]
            parked_force = max(parked_force, float(force[:, others].max()))
            for i, c in enumerate(scene.cylinders):
                if i != size:
                    parked_min_depth = min(parked_min_depth, -float(c.data.root_link_pose_w.torch[0, 2]))
            if scene.state != "rotating" or scene.decisions >= play.SUCCESS_DECISIONS:
                break
        scene._decide, scene._after = decide, after
        mean = scene.rot / max(scene.decisions, 1)
        report["sizes"][f"{s:.1f}"] = {
            "state": scene.state,
            "decisions": scene.decisions,
            "mean_omega": round(mean, 4),
            "success": scene.state == "rotating" and mean >= play.MIN_ROT_SPEED,
            "message": scene.message,
            "wrist_max": wrist_max,
            "parked_fingertip_force": parked_force,
            "parked_min_depth": round(parked_min_depth, 3),
        }
    report["seconds_per_decision"] = round((time.perf_counter() - start) / decisions, 4)
    scene.press("reset")
    scene.step()
    cylinder_z = [float(c.data.root_link_pose_w.torch[0, 2]) for c in scene.cylinders]
    hand_q = float(scene.hand.data.joint_pos.torch[0].abs().max())
    report["reset"] = {"state": scene.state, "highest_cylinder_z": round(max(cylinder_z), 3),
                       "hand_max_abs_q": hand_q}  # fmt: skip
    env.close()

if args.record:
    g = grasps[1.0]
    np.savez(
        args.record,
        **{k: np.stack(v) for k, v in record.items()},
        row=ROW, start_q=g["q"][ROW], start_object_pos=g["object_pos"][ROW],
        start_object_quat_xyzw=g["object_quat_xyzw"][ROW],
        limits=np.stack((scene.lo, scene.hi), -1),
    )  # fmt: skip
    report["recorded"] = {"path": args.record, "decisions": len(record["targets"])}
print("REPORT " + json.dumps(report), flush=True)

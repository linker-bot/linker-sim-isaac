"""The stool-assembly controller on the CPU: it replays a recorded run of the research
controller act for act, its contact predicates, its assembly check, its kinematics, and it
imports nothing from Isaac Lab.

``tests/data/stool_one_leg_transcript.jsonl.gz`` is the research controller's conversation
with the simulator in one One leg run on linker-sim-isaac 2.0.0 (fabrica-stool-gt 9811d19
with the retune changes R2, R3, R6): what it read (states, contacts, hands clear) and every
command it gave. The first line is a header: the body and geom name table, each part's
lowest collision vertex [m], the mode and the outcome. States and contact forces were
float32 on the GPU and are stored as their shortest float32 text.
"""

import gzip
import importlib.util
import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "policy-gallery" / "stool-assembly"
TRANSCRIPT = Path(__file__).parent / "data" / "stool_one_leg_transcript.jsonl.gz"


def load_controller():
    name = "stool_assembly_controller_test"
    spec = importlib.util.spec_from_file_location(name, ENTRY / "controller.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve the module by name
    spec.loader.exec_module(module)
    return module


controller = load_controller()


def float32(value):
    if isinstance(value, list):
        return [float32(v) for v in value]
    if isinstance(value, dict):
        return {k: float32(v) for k, v in value.items()}
    if isinstance(value, float):
        return float(np.float32(value))
    return value


class ReplaySim:
    """Answers the controller with the recorded run's replies at the same command boundary
    and checks every command against the recorded one. A state or contacts reply is taken
    from the rows before the next command; the controller must ask with the same
    ``bodies`` and ``limit`` as the research did."""

    def __init__(self, rows, names):
        self.rows, self.names, self.i, self.acts = rows, names, 0, 0

    def _next(self, kind, match=lambda row: True):
        j = self.i
        while j < len(self.rows) and self.rows[j][0] != "a":
            if self.rows[j][0] == kind and match(self.rows[j]):
                self.i = j + 1
                return self.rows[j]
            j += 1
        raise AssertionError(f"command {self.acts}: no recorded {kind} before the next command")

    def state(self):
        return float32(self._next("s")[1])

    def contacts(self, bodies=None, limit=2000):
        assert limit == 2000
        _, _, kept, overflow, truncated = self._next("c", lambda row: row[1] == bodies)
        contacts = [
            {
                "bodies": [self.names[b] for b in pair],
                "geoms": [self.names[g] for g in geoms],
                "normal_force": float32(force),
            }
            for pair, geoms, force in kept
        ]
        return {"contacts": contacts, "overflow": overflow, "matched": len(contacts) + truncated}

    def hands_clear(self):
        return self._next("h")[1]

    def status(self, text):
        pass

    def act(self, joint_targets, steps):
        j = self.i
        while j < len(self.rows) and self.rows[j][0] != "a":
            j += 1
        assert j < len(self.rows), f"command {self.acts}: the recorded run had no more"
        _, recorded_steps, recorded = self.rows[j]
        assert steps == recorded_steps, (self.acts, steps, recorded_steps)
        assert set(joint_targets) == set(recorded)
        for side, values in recorded.items():
            error = np.abs(np.asarray(joint_targets[side], float) - values).max()
            assert error < 1e-6, f"command {self.acts} ({side}): |dq| = {error:.3g}"
        self.i = j + 1
        self.acts += 1


def test_controller_replays_the_recorded_one_leg_run():
    with gzip.open(TRANSCRIPT, "rt") as f:
        header, *rows = (json.loads(line) for line in f)
    parts = {
        name: ((np.array([[0.0, 0.0, z]]), np.zeros((0, 3), int)),)
        for name, z in header["lowest"].items()
    }
    sim = ReplaySim(rows, header["names"])
    outcome = controller.run(sim, controller.Layout(parts), header["mode"])
    assert outcome == header["outcome"] == "whole-seated"
    assert sim.acts == sum(row[0] == "a" for row in rows) == 1052


def contact(bodies, geoms=("", ""), force=1.0):
    return {"bodies": list(bodies), "geoms": list(geoms), "normal_force": force}


HAND = "_World_envs_env_0_left_Geometry_arm_AR5_5_08L_W4C4A6_base_hand_lh_index_distal"
LEG = "_World_envs_env_0_leg_1"
SEAT_GEOM = "/World/envs/env_0/seat/part_3_81"
LEG_GEOM = "/World/envs/env_0/leg_1/part_1_143"


def test_contact_selection_matches_labels_inside_body_names_and_counts_matches():
    found = [contact((HAND, LEG)), contact(("_World_envs_env_0_seat", LEG)), contact(("a", "b"))]
    report = controller.select_contacts(found, ["leg_1"], 1)
    assert report["matched"] == 2 and len(report["contacts"]) == 1
    assert controller.select_contacts(found)["matched"] == 3


def test_hands_clear_counts_any_constrained_robot_contact_with_a_stool_part():
    robot_on_leg = contact((HAND, LEG), ("/World/envs/env_0/left/x", LEG_GEOM), force=0.0)
    assert not controller.hands_clear([robot_on_leg])  # constrained at zero force
    assert controller.hands_clear([{**robot_on_leg, "normal_force": None}])  # no constraint
    robot_on_table = contact((HAND, "support"), ("/World/envs/env_0/left/x", "/support/top"))
    assert controller.hands_clear([robot_on_table])
    leg_on_seat = contact(("_World_envs_env_0_seat", LEG), (SEAT_GEOM, LEG_GEOM))
    assert controller.hands_clear([leg_on_seat])


class Contacts:
    def __init__(self, found, overflow=(), truncated=False):
        self.found, self.overflow, self.truncated = found, list(overflow), truncated

    def contacts(self, bodies=None, limit=2000):
        report = controller.select_contacts(self.found, bodies, limit)
        return {**report, "overflow": self.overflow, "matched": report["matched"] + self.truncated}


def test_held_part_forces_count_normal_force_above_zero_only():
    found = [
        contact((HAND, LEG), ("", LEG_GEOM), 2.0),
        contact((HAND, LEG), ("", LEG_GEOM), None),
        contact(("_World_envs_env_0_seat", LEG), (SEAT_GEOM, LEG_GEOM), 0.04),
    ]
    c = controller.get_contacts(Contacts(found), part="leg_1")
    assert c["hand_n"] == 2.0 and c["seat_n"] == 0.04 and c["furniture_robot"]
    assert not c["overflow"] and not c["truncated"]
    c = controller.get_contacts(Contacts(found, ["contacts"], True), part="leg_1")
    assert c["overflow"] == ["contacts"] and c["truncated"]


def assembled():
    """Every leg in its socket and every foot on its leg, in the seat frame; seat at origin."""
    m = controller.METRES
    state = {controller.SEAT: ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])}
    for i, (leg, foot) in enumerate(zip(controller.LEGS, controller.FEET)):
        x, y = np.array(controller.SLOTS[i]) * m
        state[leg] = ([x, y, 4.9 * m], [1.0, 0.0, 0.0, 0.0])
        state[foot] = ([x, y, 8.65 * m], [1.0, 0.0, 0.0, 0.0])
    return state


def as_state(poses):
    return {"objects": {n: {"position": p, "orientation_wxyz": q} for n, (p, q) in poses.items()}}


def test_assembly_check_positive_and_negative_controls():
    poses = assembled()
    assert controller.matches(as_state(poses)) == (4, 4)
    raised = dict(
        poses, leg_2=([*poses["leg_2"][0][:2], poses["leg_2"][0][2] + 0.003], poses["leg_2"][1])
    )
    assert controller.matches(as_state(raised)) == (3, 3)  # 3 mm out of its socket, foot too
    half = np.deg2rad(4) / 2
    tilted = dict(poses, foot_0=(poses["foot_0"][0], [np.cos(half), np.sin(half), 0.0, 0.0]))
    assert controller.matches(as_state(tilted)) == (4, 3)  # 4 deg off its leg

    def shifted(dx):
        (x, y, z), q = poses["leg_1"]
        return as_state(dict(poses, leg_1=([x + dx, y, z], q)))

    assert controller.matches(shifted(0.001)) == (4, 4)  # within 1.56 mm (0.0125 units at 2.5x)
    assert controller.matches(shifted(0.002)) == (3, 3)  # out of its socket, its foot with it


def test_palm_inverse_kinematics_reaches_its_target():
    arms = controller.arms()
    rng = np.random.default_rng(0)
    for arm in arms.values():
        for _ in range(20):
            q = arm.home + rng.normal(scale=0.2, size=7)
            p, r = (x.copy() for x in arm.palm_pose(q))
            target = p + rng.normal(scale=0.01, size=3)
            solution = arm.inverse(target, r, q)
            if solution is None:
                continue
            reached, turned = (x.copy() for x in arm.palm_pose(solution))
            assert np.linalg.norm(reached - target) < 0.0008
            assert np.linalg.norm(turned - r) < 0.01
            assert np.all(solution >= arm.lower) and np.all(solution <= arm.upper)


def test_controller_imports_nothing_from_isaac_lab():
    code = (
        "import importlib.util, sys;"
        f"spec = importlib.util.spec_from_file_location('c', {str(ENTRY / 'controller.py')!r});"
        "m = importlib.util.module_from_spec(spec); sys.modules['c'] = m; spec.loader.exec_module(m);"
        "print(sorted(n for n in sys.modules if n.split('.')[0] in ('isaaclab', 'isaacsim', 'omni', 'warp', 'torch')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


def test_unknown_mode_is_refused_and_outcomes_read_as_text():
    with pytest.raises(ValueError, match="mode"):
        controller.run(None, None, "two-legs")
    assert controller.describe("whole-seated").startswith("Assembled")
    assert controller.describe("whole-seated", "feet").startswith("Assembled")
    assert controller.describe("whole-seated", "one-leg").startswith("Leg seated")
    assert controller.describe("leg_3:budget") == "Stopped at leg_3: budget."


def test_pose_reads_wxyz_without_scipy_1_14():
    """``pose`` turns w, x, y, z into the rotation itself (``scalar_first`` needs SciPy 1.14;
    the project allows 1.11)."""
    half = np.pi / 4  # 90 degrees about z
    _, r = controller.pose(
        {"position": [0, 0, 0], "orientation_wxyz": [np.cos(half), 0, 0, np.sin(half)]}
    )
    np.testing.assert_allclose(r, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    assert "scalar_first" not in (ENTRY / "controller.py").read_text()


def test_replay_count_is_refreshed_also_when_frames_skip_entries():
    """At 8x and 40 frames a second a frame advances 3 entries (15 a second): the count must
    still refresh about once a second of replay, not only on exact multiples of 15."""
    from linker_sim_isaac import gallery

    play = gallery.load("stool-assembly")
    last = 5865
    shown = list(range(1, last, 3)) + [last]
    due = [k for previous, k in zip([None, *shown], shown) if play.count_due(previous, k, last)]
    assert due[0] == 1 and due[-1] == last
    assert max(np.diff(due)) <= 15 + 3  # never more than a second of replay plus one frame


class StandInSim:
    """What StoolScene asks of its sim outside a live run, without an engine: an assembled
    stool for the count, and nothing to pose."""

    def reset(self, mode):
        pass

    def state(self):
        return as_state(assembled())

    def pose_frame(self, replay, k):
        pass


def stool_scene():
    from linker_sim_isaac import gallery

    play = gallery.load("stool-assembly")
    replay = {"t": np.arange(5866) / 15, "case": np.array("live-02")}  # entry times: 15 a second, 391 s
    return play, play.StoolScene(None, None, None, replay, sim=StandInSim())


def test_replay_plays_again_from_the_start_after_its_end():
    play, scene = stool_scene()
    assert scene.replay_button() == "Pause"
    scene.replay_time = 400.0  # past the end
    scene.step()
    assert scene.state == "done" and scene.replay_button() == "Play"
    scene.press("pause")  # the button, now Play
    scene.step()
    assert scene.state == "running" and scene.replay_time < 1 and scene.replay_button() == "Pause"


def test_choosing_the_shown_mode_does_not_interrupt_a_live_run():
    play, scene = stool_scene()
    scene.press("mode", "one-leg")
    scene.step()
    scene.state = "running"  # as Start does, without running the controller
    scene.press("mode", "one-leg")
    scene.serve()  # no Interrupted: nothing to reset or change
    assert scene.mode == "one-leg" and scene.state == "running" and not scene.pending
    for button, value in (("mode", "feet"), ("reset", None)):
        scene.press(button, value)
        with pytest.raises(play.Interrupted):
            scene.serve()
        scene.pending.clear()


def test_a_pause_is_not_counted_as_running_time():
    play, scene = stool_scene()
    scene.press("mode", "one-leg")
    scene.step()
    scene.state, scene.sim_time = "running", 12.0
    frames = []

    def resume_after_five(s, viz):
        if s.paused:
            frames.append(1)
            if len(frames) == 5:
                s.press("pause")
        return True

    scene.hook = resume_after_five
    scene.press("pause")
    before = time.perf_counter()
    scene.serve()  # paused for five frames, resumed by the hook
    assert len(frames) == 5 and not scene.paused
    wall, simulated = scene._clock
    assert wall >= before + 4 * play.FRAME_TIME and simulated == 12.0


def layout_from_transcript():
    """The default layout, its parts reduced to their lowest collision vertex (all the
    controller needs to place them), from the transcript's header."""
    with gzip.open(TRANSCRIPT, "rt") as f:
        header = json.loads(f.readline())
    parts = {
        name: ((np.array([[0.0, 0.0, z]]), np.zeros((0, 3), int)),) for name, z in header["lowest"].items()
    }
    return controller.Layout(parts)


def octagon_margin(q) -> float:
    """How far [rad] a joint vector lies inside the controller's (J6, J7) octagon (as
    ``Arm.inverse`` bounds it, without its 0.004 rad guard)."""
    w = controller.WRIST
    x = max(0.0, (abs(q[5]) - w[0]) / (w[2] - w[0]))
    return float(min(w[1] + x * (w[3] - w[1]) - abs(q[6]), w[2] - abs(q[5])))


def test_the_near_feet_grasp_is_mirrored_for_the_right_arm():
    """foot_2 (right arm) is grasped as foot_3 (left) mirrored in the y = 0 plane: the palm
    point mirrored, the palm frame mirrored (its y axis reversed, so it stays right-handed)."""
    left = controller.cap_grasp(controller.NEAR_FOOT_GRASP, controller.LEFT)
    right = controller.cap_grasp(controller.NEAR_FOOT_GRASP, controller.RIGHT)
    assert (left.az, right.az, left.roll, right.roll) == (-55, 55, 25, 25)
    mirror = np.diag([1.0, -1.0, 1.0])
    for p in ((0.38, 0.36, -0.45), (0.323, 0.067, -0.21)):
        grab_left, frame_left = controller.grasp_pose(np.array(p), left)
        grab_right, frame_right = controller.grasp_pose(mirror @ np.array(p), right)
        np.testing.assert_allclose(grab_right, mirror @ grab_left, atol=1e-12)
        np.testing.assert_allclose(frame_right, mirror @ frame_left @ mirror, atol=1e-12)


def insert_margins(grasp, slot, side, layout, arms):
    """The wrist's octagon margin [rad] of the palm pose that holds a foot upright 70, 36, 15
    and 0 mm above its leg's end (the leg standing in ``slot``, as in Feet), or None where
    the controller's IK finds no pose."""
    arm = arms[side]
    seat = np.asarray(layout.place(controller.SEAT)[0])
    goal = np.asarray(layout.seated(seat, slot)) + 3.75 * controller.METRES * controller.Z
    seeds = [arm.home, *np.random.default_rng(41).uniform(arm.lower, arm.upper, size=(12, 7))]
    margins, previous = [], None
    for height in (0.07, 0.036, 0.015, 0.0):
        grab, frame = controller.grasp_pose(goal + height * controller.Z, grasp)
        for seed in ([previous] if previous is not None else []) + seeds:
            q = arm.inverse(grab, frame, seed)
            if q is not None:
                break
        margins.append(None if q is None else octagon_margin(q))
        previous = q
    return margins


def test_the_near_feet_keep_the_wrist_well_inside_its_octagon_on_their_way_in():
    """The near feet's grasp leaves the wrist at least 0.3 rad inside its octagon from 70 mm
    above the leg's end down to it (the earlier grasp, azimuth -35 deg and roll 12 deg, found
    no pose for foot_2 or foot_3 above the leg, or less than 0.1 rad)."""
    layout, arms = layout_from_transcript(), controller.arms()
    earlier = replace(controller.FOOT_GRASP, roll=12)
    checked = set()
    for part, slot, side in controller.ORDER[1]:
        if part not in controller.NEAR_FEET:
            continue
        checked.add(part)
        margins = insert_margins(controller.cap_grasp(controller.NEAR_FOOT_GRASP, side), slot, side, layout, arms)
        assert all(m is not None and m >= 0.3 for m in margins), (part, margins)
        before = insert_margins(controller.cap_grasp(earlier, side), slot, side, layout, arms)
        assert any(m is None or m < 0.1 for m in before), (part, before)
    assert checked == set(controller.NEAR_FEET)

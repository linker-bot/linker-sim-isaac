"""The gallery scenes on the GPU, headless and in their windows. ycb-grasp: every object comes
to rest when dropped; the buttons drive a grasp to a result. l30-cylinder-rotation: the checked
sizes turn the cylinder, the wrist holds, the parked cylinders touch nothing; Reset. stool-assembly:
One leg seats its leg, the replay ends assembled, the parts rest after Reset, Reset mid-run; with
STOOL_SLOW=1 also the Feet and the whole stool (about 4 and 7 minutes)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
HERE = Path(__file__).parent


def report(*args) -> dict:
    result = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    line = next((x for x in result.stdout.splitlines() if x.startswith("REPORT ")), None)
    assert line is not None, result.stdout[-3000:] + result.stderr[-3000:]
    return json.loads(line[7:])


def test_every_object_comes_to_rest_and_both_grasps_hold():
    r = report(HERE / "gallery_check.py", "005_tomato_soup_can", "013_apple")
    print(r)
    assert r["objects"] == 31 and r["not_at_rest"] == []
    assert set(r["grasps"]) == {"005_tomato_soup_can", "013_apple"}
    assert all(m.endswith(": grasped.") for m in r["grasps"].values()), r["grasps"]
    assert r["reset_state"] == "empty"


O30_GRASPS = ("005_tomato_soup_can", "013_apple", "025_mug", "065-c_cups", "077_rubiks_cube", "006_mustard_bottle")


def test_with_o30_hands_every_object_comes_to_rest_and_the_grasps_hold():
    """--hand o30: the station with O30 hands and its own policy; six objects, each dropped 3
    times at random spots and poses, at least 16 of the 18 drops grasped."""
    r = report(HERE / "gallery_check.py", "--hand", "o30", "--repeat", "3", *O30_GRASPS)
    print(r)
    assert r["hand"] == "o30" and r["objects"] == 33 and r["not_at_rest"] == []
    assert set(r["grasps"]) == set(O30_GRASPS)
    held = sum(m.endswith(": grasped.") for messages in r["grasps"].values() for m in messages)
    assert held >= 16, r["grasps"]  # of 18; the evaluation over the region: >= 95% for each object
    assert r["reset_state"] == "empty"


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display for the viewer")
def test_buttons_in_the_window(tmp_path):
    r = report(HERE / "gallery_viewer_check.py", tmp_path)
    print(r)
    assert r["states"] == ["empty", "settling", "ready", "grasping", "done", "empty"]
    assert ": " in r["result"]
    assert max(r["speeds"]) > 0.3  # ~0.6-0.8x real time measured on the development machine


def test_l30_cylinder_rotation_turns_every_checked_size():
    r = report(HERE / "l30_gallery_check.py")
    print(r)
    for size, s in r["sizes"].items():
        assert s["state"] == "rotating" and s["decisions"] == 400, (size, s)
        assert s["mean_omega"] > 0.35, (size, s)
        assert s["wrist_max"] < 1e-3, (size, s)  # the wrist drive holds the wrist
        assert s["parked_fingertip_force"] == 0 and s["parked_min_depth"] > 10, (size, s)
    assert r["sizes"]["1.0"]["success"]
    assert r["reset"]["state"] == "empty" and r["reset"]["highest_cylinder_z"] < -10
    assert r["reset"]["hand_max_abs_q"] < 0.01  # back in its zero pose


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display for the viewer")
def test_l30_cylinder_rotation_in_the_window(tmp_path):
    r = report(HERE / "l30_gallery_viewer_check.py", tmp_path)
    print(r)
    assert r["states"] == ["empty", "rotating", "empty"]
    assert r["mean_omega"] > 0.35
    assert max(r["speeds"]) > 0.5  # paced to real time (1.0x): about 1.0 on the development machine


def test_stool_assembly_one_leg_replay_and_reset():
    r = report(
        HERE / "stool_gallery_check.py", "--mode", "one-leg", "--reset-at", "600", "--pause-at", "300"
    )
    print(r)
    assert r["replay_last"] == [4, 4]  # the recorded run ends assembled
    assert r["at_reset"]["max_moved_mm"] < 2 and not r["at_reset"]["robot_touched"]
    assert [run["outcome"] for run in r["runs"]] == ["whole-seated"]
    assert 35 < r["runs"][0]["sim_s"] < 110
    assert r["reset_mid_run"] == {"state": "ready", "sim_s": 0.0, "max_offset_mm": 0.0}
    # paused from the script hook, which is still called while paused and resumes the run
    assert r["pause"] == {"calls_while_paused": 10, "paused_at": 300, "outcome": "whole-seated"}


@pytest.mark.skipif(not os.environ.get("STOOL_SLOW"), reason="set STOOL_SLOW=1 (about 11 minutes)")
def test_stool_assembly_feet_and_whole():
    feet = report(HERE / "stool_gallery_check.py", "--mode", "feet")
    print(feet)
    assert [run["outcome"] for run in feet["runs"]] == ["whole-seated"]  # 20 of 20 measured (0.2.0)
    whole = report(HERE / "stool_gallery_check.py", "--mode", "whole")
    print(whole)  # about 80% succeed: report the outcome, require only that it ran to one
    assert whole["runs"][0]["outcome"] and whole["runs"][0]["sim_s"] > 30


@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display for the viewer")
def test_stool_assembly_in_the_window(tmp_path):
    r = report(HERE / "stool_gallery_viewer_check.py", tmp_path)
    print(r)
    assert r["events"][:2] == [["replay", "running"], ["one-leg", "ready"]]
    assert ["one-leg", "done"] in r["events"] and r["events"][-1] == ["one-leg", "ready"]
    assert r["outcome"] == "whole-seated" and r["after_reset"] == [0, 0]
    assert r["replay"]["4x"]["rate"] > 3.5 and r["replay"]["8x"]["rate"] > 7
    assert min(r["live_speeds"]) > 0.5

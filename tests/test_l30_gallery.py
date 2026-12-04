"""The l30-cylinder-rotation entry's engine-free parts on the CPU: unpacking the bench archive
(once, also when several processes start on an empty cache), writing the cylinders (atomic,
and the cache key reads exactly the files written), and when an episode counts as a success."""

import io
import tarfile
import threading
import time

import numpy as np
import pytest

from linker_sim_isaac import gallery

play = gallery.load("l30-cylinder-rotation")


def bench_archive(path, with_scene=True):
    with tarfile.open(path, "w:gz") as tar:
        files = {"ASSET_VERSION": b"linker-sim-assets test\n", "hands/l30/x.obj": b"v 0 0 0\n"}
        if with_scene:
            files[play.ASSEMBLY] = b"<mujoco/>\n"
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_unpacking_on_an_empty_cache_from_many_processes_at_once(tmp_path, monkeypatch):
    """Eight callers at once on an empty cache, made to overlap where it matters: unpacking is
    slow (so all of them finish it together) and so is removing a folder (so another caller
    publishes in between). Every caller gets the complete scene."""
    archive = bench_archive(tmp_path / "bench.tar.gz")
    extractall, rmtree = tarfile.TarFile.extractall, play.shutil.rmtree

    def slow_extractall(self, *args, **kwargs):
        extractall(self, *args, **kwargs)
        time.sleep(0.05)

    def slow_rmtree(*args, **kwargs):
        rmtree(*args, **kwargs)
        time.sleep(0.05)

    monkeypatch.setattr(tarfile.TarFile, "extractall", slow_extractall)
    monkeypatch.setattr(play.shutil, "rmtree", slow_rmtree)
    dest = tmp_path / "scene" / "abc"
    start = threading.Barrier(8)
    results, errors = [], []

    def unpack():
        start.wait()
        try:
            results.append(play.extract_assembly(archive, dest))
        except Exception as error:  # collected for the assertion
            errors.append(error)

    threads = [threading.Thread(target=unpack) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert set(results) == {dest / play.ASSEMBLY}
    assert (dest / play.ASSEMBLY).read_bytes() == b"<mujoco/>\n"
    assert [p.name for p in dest.parent.iterdir()] == ["abc"]  # no temporary folder left
    assert play.extract_assembly(archive, dest) == dest / play.ASSEMBLY  # unpacked once


def test_an_archive_without_the_scene_is_refused_and_nothing_published(tmp_path):
    archive = bench_archive(tmp_path / "bench.tar.gz", with_scene=False)
    dest = tmp_path / "scene" / "abc"
    with pytest.raises(RuntimeError, match="has no"):
        play.extract_assembly(archive, dest)
    assert list(dest.parent.iterdir()) == []


META = {
    "cylinder_radius": 0.02,
    "cylinder_half_height": 0.03,
    "cylinder_mass": 0.05,
    "cylinder_condim": 4,
    "cylinder_friction": [1.0, 0.005, 0.0001],
    "cylinder_solref": [0.02, 1.0],
    "cylinder_solimp": [0.9, 0.95, 0.001],
}


def test_cylinders_are_written_atomically_and_keyed_by_their_own_files(tmp_path):
    folder = tmp_path / "cylinders"
    folder.mkdir()
    (folder / "left-over.txt").write_text("from an older version")
    path = play.write_cylinder(folder, META, 1.0)
    files = play.cylinder_files(folder, 1.0)
    assert path == files[0]
    written = {p for p in folder.iterdir() if p.name != "left-over.txt"}
    assert written == set(files)  # exactly what the cache key reads; no temporary file left
    before = [p.stat().st_mtime_ns for p in files]
    play.write_cylinder(folder, META, 1.0)  # same text: not rewritten
    assert [p.stat().st_mtime_ns for p in files] == before


def scene_at(decisions, rot_per_decision):
    """A RotationScene in the middle of an episode, without an engine: what ``_after`` reads."""
    scene = object.__new__(play.RotationScene)
    scene.prev_quat = np.array([1.0, 0.0, 0.0, 0.0])
    scene.prev_raw = np.zeros(5)
    scene.decisions, scene.rot = decisions, decisions * rot_per_decision
    scene.anchor, scene.axis0 = np.zeros(3), np.array([0.0, 0.0, 1.0])
    scene.frames, scene.targets = [None] * 3, None
    scene._frame = lambda *args: None
    scene.state, scene.reason, scene.verdict = "rotating", "", None
    scene.size, scene.omega = play.SIZES.index(1.0), 0.0
    return scene


@pytest.mark.parametrize(
    ("decision", "verdict"),
    [(play.SUCCESS_DECISIONS - 1, None), (play.SUCCESS_DECISIONS, True), (play.SUCCESS_DECISIONS + 1, True)],
)
def test_the_training_criterion_counts_a_drop_at_the_time_limit_as_held(decision, verdict):
    """As the training evaluation and the research reference do: an episode that reaches decision
    400 is judged then, even if the cylinder drops in that same decision; a later drop keeps the
    verdict; an earlier one has none."""
    scene = scene_at(decision - 1, 2 * play.MIN_ROT_SPEED)
    if decision > play.SUCCESS_DECISIONS:
        scene.verdict = True  # judged at decision 400
    dropped = np.array([0.0, 0.0, -2 * play.HEIGHT_WINDOW])
    scene._after(np.zeros(16), dropped, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(5))
    assert scene.decisions == decision and scene.state == "dropped"
    assert scene.verdict is verdict
    assert ("success" in scene.message) == (verdict is True) and "Dropped" in scene.message

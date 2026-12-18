"""Engine pins and compatibility patches (CPU)."""

import json
import subprocess
import sys
import types

import pytest

from linker_sim_isaac import engine


def run(code: str) -> str:
    """Run code in a fresh interpreter and return its last line of output."""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_import_starts_nothing():
    out = run(
        "import sys, linker_sim_isaac, linker_sim_isaac.engine, linker_sim_isaac.cli;"
        "print(sorted(m for m in ('isaaclab', 'newton', 'warp', 'torch', 'pxr') if m in sys.modules))"
    )
    assert out == "[]"


def test_installed_versions_match_pins():
    checks = engine.check_versions()
    names = {c.name for c in checks}
    assert {"isaaclab", "newton", "mujoco-warp", "mujoco", "warp-lang", "torch"} <= names
    assert all(c.ok for c in checks), [c for c in checks if not c.ok]


def test_apply_refuses_after_isaaclab_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "isaaclab.sim", types.ModuleType("isaaclab.sim"))
    monkeypatch.setattr(engine, "_applied", [])
    with pytest.raises(RuntimeError, match="before Isaac Lab is imported"):
        engine.apply()


def test_apply_after_isaac_labs_command_line():
    """``isaaclab train`` imports its command modules, then the task packages, which bootstrap."""
    out = run(
        "import isaaclab.cli, linker_sim_isaac; linker_sim_isaac.bootstrap();"
        "import isaaclab.actuators.newton.adapter; print('ok')"
    )
    assert out == "ok"


def test_patches_restore_the_names_isaac_lab_reads():
    out = run(
        "import linker_sim_isaac; linker_sim_isaac.bootstrap();"
        "import newton, newton.actuators as a, newton.sensors as s;"
        "b = newton.ModelBuilder();"
        "print(a.Clamping is a.ClampingBase,"
        " b._cloth_label is b.surface_label, b._soft_particle_end is b._volume_particle_end,"
        " issubclass(s.SensorTiledCamera, s.SensorCamera))"
    )
    assert out == "True True True True"


def test_patches_accept_isaac_labs_contact_arguments():
    """Newton 1.6's contact force request and soft contact margin, as Isaac Lab 3.0 passes them."""
    out = run(
        "import linker_sim_isaac; linker_sim_isaac.bootstrap();"
        "import newton; b = newton.ModelBuilder(); b.add_body(mass=1.0);"
        "b.request_contact_attributes('force'); m = b.finalize(device='cpu');"
        "c = newton.Contacts(8, 0, device='cpu',"
        " requested_attributes=m.get_requested_contact_attributes());"
        "p = newton.CollisionPipeline(m, broad_phase='explicit', soft_contact_margin=0.02);"
        "print(c.force, c.rigid_contact_max, p.soft_contact_gap)"
    )
    assert out == "None 8 0.02"


def test_tiled_camera_takes_newton_1_8s_layouts():
    """The old camera's ray helpers make rays on the model's device, and its update hands Newton
    1.8's layouts (one camera per world) to SensorCamera in the new ones."""
    out = run(
        "import linker_sim_isaac; linker_sim_isaac.bootstrap();"
        "import newton, newton.sensors as s, warp as wp;"
        "b = newton.ModelBuilder(); b.add_body(mass=1.0); m = b.finalize(device='cpu');"
        "cam = s.SensorTiledCamera(m); seen = {};"
        "s.SensorCamera.update = lambda self, state, t, r, **k:"
        " seen.update(t=t.shape, r=r.shape, **{n: a.shape for n, a in k.items()});"
        "rays = cam.utils.compute_camera_rays_pinhole_opencv(4, 3, 2.0, 2.0, 2.0, 1.5);"
        "old_rays = wp.zeros((1, 3, 4, 2), dtype=wp.vec3f, device='cpu');"
        "image = wp.zeros((1, 1, 3, 4), dtype=wp.uint32, device='cpu');"
        "transforms = wp.zeros((1, 1), dtype=wp.transformf, device='cpu');"
        "cam.update(None, transforms, old_rays, color_image=image, kernel_block_dim=64);"
        "print(rays.device, rays.shape, seen)"
    )
    assert out == "cpu (3, 4, 1, 2) {'t': (1,), 'r': (3, 4, 1, 2), 'color_image': (1, 3, 4)}"


def test_a_git_pin_is_checked_against_the_installed_revision(monkeypatch):
    """A package pinned to a git revision passes only when installed from that revision."""

    class Dist:
        version = "1.0"

        def __init__(self, direct: dict):
            self.direct = direct

        def read_text(self, name: str) -> str:
            return json.dumps(self.direct)

    def git(commit: str, requested: str) -> Dist:
        vcs = {"vcs": "git", "commit_id": commit, "requested_revision": requested}
        return Dist({"url": "https://example.org/r", "vcs_info": vcs})

    installed = {
        "tag": git("abc123", "v1"),
        "commit": git("abc123", "abc123"),
        "moved": git("def456", "def456"),
        "wheel": Dist({}),
    }
    revisions = {"tag": "v1", "commit": "abc123", "moved": "abc123", "wheel": "abc123"}
    pins = [f"{name} @ git+https://example.org/r@{rev}" for name, rev in revisions.items()]
    monkeypatch.setattr(engine.metadata, "requires", lambda name: pins)
    monkeypatch.setattr(engine.metadata, "distribution", installed.__getitem__)
    assert {c.name: c.ok for c in engine.check_versions()} == {
        "tag": True, "commit": True, "moved": False, "wheel": False
    }


def test_bootstrap_is_idempotent():
    out = run(
        "import linker_sim_isaac; from linker_sim_isaac import engine;"
        "linker_sim_isaac.bootstrap(); linker_sim_isaac.bootstrap(); print(engine.applied())"
    )
    assert out == (
        "['actuator_clamping_alias', 'deformable_label_aliases', 'soft_contact_margin_alias',"
        " 'contact_force_requests', 'contact_sensor_forces', 'tiled_camera_sensor',"
        " 'viewer_image_logger', 'viewer_unchanged_colors']"
    )


def test_cli_help():
    out = subprocess.run(
        [sys.executable, "-m", "linker_sim_isaac.cli", "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert "doctor" in out and "play" in out


def test_viewer_keeps_newtons_image_logger_draw():
    """Isaac Lab's viewer no longer replaces Newton 1.8's ``ImageLogger.draw``."""
    out = run(
        "import linker_sim_isaac, types; linker_sim_isaac.bootstrap();"
        "from isaaclab_visualizers.newton.newton_visualizer import _NewtonViewerUIMixin as M;"
        "from newton._src.viewer.image_logger import ImageLogger;"
        "v = types.SimpleNamespace(_image_logger=ImageLogger.__new__(ImageLogger));"
        "M._patch_image_logger(v);"
        "print('draw' not in vars(v._image_logger), v._image_logger.draw_controls(None) is None)"
    )
    assert out == "True True"


def test_viewer_syncs_colors_only_when_they_change():
    """Unchanged colours are not synced again; changed colours and a rebuilt viewer are."""
    out = run(
        "import linker_sim_isaac, types; linker_sim_isaac.bootstrap();"
        "import numpy as np, warp as wp;"
        "from newton._src.viewer.viewer import ViewerBase;"
        "sync = ViewerBase._sync_shape_colors_from_model; calls = [];"
        "sync.newton_sync = lambda self: calls.append(1);"
        "color = lambda c: wp.array(np.full((4, 3), c), dtype=wp.vec3, device='cpu');"
        "v = types.SimpleNamespace(model=types.SimpleNamespace(shape_color=color(1.0)),"
        " model_changed=False);"
        "[sync(v) for _ in range(3)];"  # first sync, then unchanged twice
        "v.model.shape_color = color(0.5); sync(v);"
        "v.model_changed = True; sync(v);"
        "print(len(calls))"
    )
    assert out == "3"


def test_bootstrap_failure_requires_a_fresh_process(monkeypatch):
    calls = []

    def first():
        calls.append("first")

    def failing():
        calls.append("failing")
        raise ValueError("patch failed")

    monkeypatch.setattr(engine, "_applied", [])
    monkeypatch.setattr(engine, "_apply_failed", False)
    monkeypatch.setattr(engine, "_SIMULATION_MODULES", ())
    monkeypatch.setattr(engine, "_PATCHES", (first, failing))
    with pytest.raises(ValueError, match="patch failed"):
        engine.apply()
    with pytest.raises(RuntimeError, match="restart the process"):
        engine.apply()
    assert calls == ["first", "failing"]


def test_bootstrap_first_patch_failure_also_prevents_retry(monkeypatch):
    def failing():
        raise ValueError("patch failed")

    monkeypatch.setattr(engine, "_applied", [])
    monkeypatch.setattr(engine, "_apply_failed", False)
    monkeypatch.setattr(engine, "_SIMULATION_MODULES", ())
    monkeypatch.setattr(engine, "_PATCHES", (failing,))
    with pytest.raises(ValueError):
        engine.apply()
    with pytest.raises(RuntimeError, match="restart the process"):
        engine.apply()

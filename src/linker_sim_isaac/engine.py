"""The physics engine linker-sim-isaac runs on, and the glue Isaac Lab 3.0 needs to run on it.

Isaac Lab 3.0 was released against Newton 1.6.1 and Warp 1.17. linker-sim-isaac pins Newton
1.10 (a development commit: no Newton release supports MuJoCo 4.2 yet) with MuJoCo and
MuJoCo-Warp 4.2 and Warp 1.20 (exact versions: this package's requirements in
``pyproject.toml``), because LW-v0 depends on physics added after 1.6, such as the implicit
gyroscopic term for free objects.

Newton 1.8 to 1.10 removed or renamed a few things Isaac Lab 3.0 still uses (aliases, the
soft contact margin, the way contact forces are requested and read), and changed one viewer
interface Isaac Lab's Newton viewer wraps; its viewer also spends most of each frame
re-reading unchanged shape colours. Each is patched by one function below, applied by
:func:`apply` (called by ``linker_sim_isaac.bootstrap()``) before the rest of Isaac Lab is
imported. Nothing here changes numerical behaviour. Only what
rigid-body scenes such as LW-v0 need is patched: Isaac Lab's deformable bodies
(cloth, soft bodies) and its native Newton actuators do not work with this engine.

This module also holds the checks ``linker-sim-isaac doctor`` runs.

Delete the patches when an Isaac Lab release depends on Newton >= 1.10.
"""

from __future__ import annotations

import importlib.metadata as metadata
import json
import subprocess
import sys
from dataclasses import dataclass

_applied: list[str] = []
_apply_failed = False


def _actuator_clamping_alias() -> None:
    """``isaaclab.actuators.newton.adapter`` imports ``newton.actuators.Clamping``.

    Newton 1.8 removed that name (deprecated in 1.6) in favour of ``ClampingBase``.
    The import runs whenever an Isaac Lab articulation is created. Only the alias
    is restored: Isaac Lab's opt-in native Newton actuator path (``use_newton_actuators``
    or ``NewtonActuator`` USD prims) also relies on other removed names and is not
    supported with this engine; LW-v0 does not use it.
    """
    import newton.actuators

    if hasattr(newton.actuators, "Clamping"):
        raise RuntimeError("newton.actuators.Clamping exists; this patch is no longer needed")
    newton.actuators.Clamping = newton.actuators.ClampingBase


def _deformable_label_aliases() -> None:
    """``isaaclab_newton.cloner.replicate`` reads ``ModelBuilder._cloth_*`` and ``_soft_*``.

    It reads them every time environments are cloned, also in scenes without any
    deformable body. Newton 1.8 renamed cloth/soft deformables to surface/volume
    (``surface_label``, ``_surface_particle_start``, ...). The old names are restored
    as read-only properties of the new ones; the data is the same.
    """
    import newton

    for old, new in (("cloth", "surface"), ("soft", "volume")):
        for old_attr, new_attr in (
            (f"_{old}_label", f"{new}_label"),
            (f"_{old}_particle_start", f"_{new}_particle_start"),
            (f"_{old}_particle_end", f"_{new}_particle_end"),
        ):
            if hasattr(newton.ModelBuilder, old_attr):
                raise RuntimeError(f"ModelBuilder.{old_attr} exists; this patch is no longer needed")
            setattr(newton.ModelBuilder, old_attr, property(lambda b, a=new_attr: getattr(b, a)))


def _soft_contact_margin_alias() -> None:
    """Isaac Lab 3.0 passes ``CollisionPipeline(soft_contact_margin=...)``.

    ``NewtonCollisionPipelineCfg`` always passes it (default 0.01 m). Newton 1.8 accepted it as
    a deprecated alias of ``soft_contact_gap``; Newton 1.9 removed the alias. It is restored:
    the value is passed as ``soft_contact_gap``. It applies to particle contacts only.
    """
    import inspect

    import newton

    init = newton.CollisionPipeline.__init__
    if "soft_contact_margin" in inspect.signature(init).parameters:
        raise RuntimeError("CollisionPipeline takes soft_contact_margin; the patch is not needed")

    def __init__(self, *args, soft_contact_margin=None, **kwargs):
        if soft_contact_margin is not None:
            kwargs.setdefault("soft_contact_gap", soft_contact_margin)
        init(self, *args, **kwargs)

    newton.CollisionPipeline.__init__ = __init__


def _contact_force_requests() -> None:
    """Isaac Lab 3.0 asks Newton for contact forces with Newton 1.6's contact attribute requests.

    ``NewtonManager.start_simulation`` calls ``ModelBuilder.request_contact_attributes`` on
    every model, also without a contact sensor; contacts are allocated with
    ``Contacts(requested_attributes=Model.get_requested_contact_attributes())``, and a contact
    sensor created after the solver checks ``Contacts.force``. Newton 1.9 removed all three:
    contact forces are a solver observable (``SolverBase.ObservableKind.CONTACT_F``) now, which
    :func:`_contact_sensor_forces` requests. The request is accepted and dropped, and
    ``Contacts.force`` is the observable a step fills, ``None`` until one is requested.
    """
    import newton

    if hasattr(newton.ModelBuilder, "request_contact_attributes"):
        raise RuntimeError("ModelBuilder.request_contact_attributes exists; patch not needed")

    def request_contact_attributes(self, *attributes: str) -> None:
        if set(attributes) - {"force"}:
            raise ValueError(f"contact attributes {attributes}: only 'force' is supported")

    init = newton.Contacts.__init__

    def __init__(self, *args, requested_attributes=(), **kwargs):
        init(self, *args, **kwargs)

    def force(self):
        observables = getattr(self, "_linker_sim_isaac_observables", None)
        return None if observables is None else observables.contact_f

    newton.ModelBuilder.request_contact_attributes = request_contact_attributes
    newton.Model.get_requested_contact_attributes = lambda self: ()
    newton.Contacts.__init__ = __init__
    newton.Contacts.force = property(force)


def _contact_sensor_forces() -> None:
    """Isaac Lab 3.0's contact sensors read forces the way Newton 1.6 reported them.

    ``NewtonManager._update_sensors`` calls ``solver.update_contacts`` after the step and
    ``SensorContact.update(state, contacts)``; Newton 1.9 computes contact forces only in a step
    that is given an ``observables`` container requesting ``CONTACT_F``, and
    ``SensorContact.update`` requires that container. Once a contact sensor exists, the
    container is allocated with the contacts (``_initialize_contacts``, before CUDA graph
    capture), passed to every solver step, and handed to the sensors. A sensor added after the
    graph was captured allocates it then and has the graph captured again. Without a contact
    sensor nothing changes.

    Supported with Newton's collision pipeline, as LW-v0 runs
    (``MJWarpSolverCfg(use_mujoco_contacts=False)``). With MuJoCo's own contacts the solver
    step gets no contacts to fill, so the first sensor update raises instead of reading none.

    Unlike the Newton aliases this one changes Isaac Lab code, so it imports Isaac Lab's
    Newton manager; it runs after the aliases that module needs.
    """
    from isaaclab_newton.physics.newton_manager import NewtonManager
    from newton.solvers import SolverBase

    initialize_contacts = NewtonManager._initialize_contacts.__func__

    def _initialize_contacts(cls) -> None:
        initialize_contacts(cls)
        contacts = NewtonManager._contacts
        if cls._report_contacts and contacts is not None and contacts.force is None:
            contacts._linker_sim_isaac_observables = cls._solver.observables(
                {SolverBase.ObservableKind.CONTACT_F}, contacts=contacts
            )
            if cls._graph is not None:  # captured without them
                cls._invalidate_graph()

    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt) -> None:
        observables = getattr(contacts, "_linker_sim_isaac_observables", None)
        cls._solver.step(state_0, state_1, control, contacts, substep_dt, observables=observables)

    def _update_sensors(cls, contacts) -> None:
        for sensor in cls._newton_frame_transform_sensors:
            sensor.update(cls.backend.state_0)
        for sensor in cls._newton_imu_sensors:
            sensor.update(cls.backend.state_0)
        if cls._report_contacts:
            contacts = contacts if contacts is not None else cls._contacts
            observables = getattr(contacts, "_linker_sim_isaac_observables", None)
            if observables is None:
                raise RuntimeError(
                    "contact sensors need Newton's collision pipeline on this engine "
                    "(MJWarpSolverCfg(use_mujoco_contacts=False)); see linker_sim_isaac.engine"
                )
            for sensor in cls._newton_contact_sensors.values():
                sensor.update(cls.backend.state_0, contacts, observables=observables)

    NewtonManager._initialize_contacts = classmethod(_initialize_contacts)
    NewtonManager._step_solver = classmethod(_step_solver)
    NewtonManager._update_sensors = classmethod(_update_sensors)


def _tiled_camera_sensor() -> None:
    """Isaac Lab 3.0's Newton Warp renderer draws cameras with ``newton.sensors.SensorTiledCamera``.

    Newton 1.7 deprecated it in favour of ``SensorCamera``, Newton 1.9 removed it. It is
    restored as a ``SensorCamera`` with what the renderer uses of the old class: ``model``,
    ``utils`` (the ray helpers and the default light are ``SensorCamera``'s own methods now),
    and ``update`` with Newton 1.8's array layouts for one camera per world, as the renderer
    passes them: transforms ``(1, worlds)``, rays ``(1, height, width, 2)``, images ``(worlds,
    1, height, width)``. ``SensorCamera`` renders view ``i`` from world ``i`` with the same
    memory viewed as ``(worlds,)``, ``(height, width, 1, 2)`` and ``(worlds, height, width)``.
    Rays from the helpers already have the new layout; the helpers, static methods of
    ``SensorCamera`` now, make them on the model's device as the old ``utils`` did.
    ``kernel_block_dim`` is dropped: ``SensorCamera`` chooses its own launch size. The images
    are the same as on Newton 1.8.
    """
    import functools

    import newton.sensors

    if hasattr(newton.sensors, "SensorTiledCamera"):
        raise RuntimeError("newton.sensors.SensorTiledCamera exists; the patch is not needed")

    class Utils:
        """The old ``SensorTiledCamera.utils``: the camera's helpers, rays on its model's device."""

        def __init__(self, camera):
            self._camera = camera

        def __getattr__(self, name):
            helper = getattr(self._camera, name)
            if name.startswith("compute_camera_rays"):
                return functools.partial(helper, device=self._camera.model.device)
            return helper

    class SensorTiledCamera(newton.sensors.SensorCamera):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            self.model = model
            self.utils = Utils(self)

        def update(self, state, camera_transforms, camera_rays, *, kernel_block_dim=None, **kwargs):
            if camera_transforms.shape[0] != 1:
                raise ValueError("SensorTiledCamera: one camera per world only")
            images = {n: a for n, a in kwargs.items() if n.endswith("_image") and a is not None}
            for name, image in images.items():  # (worlds, 1, height, width)
                if image.shape[1] != 1:
                    raise ValueError(f"SensorTiledCamera: {name}: one camera per world only")
                kwargs[name] = image.reshape((image.shape[0], *image.shape[2:]))
            size = next((tuple(a.shape[2:]) for a in images.values()), None)
            if size is not None and camera_rays.shape[:3] == (1, *size):  # (1, height, width, 2)
                camera_rays = camera_rays.reshape((*size, 1, 2))
            super().update(state, camera_transforms.reshape((-1,)), camera_rays, **kwargs)

    newton.sensors.SensorTiledCamera = SensorTiledCamera


def _viewer_image_logger() -> None:
    """Isaac Lab's Newton viewer wraps the image logger's ``draw()`` with Newton 1.6's signature.

    ``_NewtonViewerUIMixin._patch_image_logger`` replaces ``draw`` by a function taking no
    arguments, which calls the original without any; Newton 1.8 and later call
    ``draw(ui, sidebar_width_px=...)``, so every frame of a viewer window raises a
    ``TypeError``. The replacement keeps the wrapper's other change (Newton's own "Logged
    Images" sidebar section stays hidden) and leaves ``draw`` to Newton, which places
    image windows clear of the sidebar itself. Only the first size of Isaac Lab's
    streaming-camera window is lost.

    Unlike the other patches this one changes Isaac Lab code, so it imports Isaac Lab's
    viewer module; it runs after the Newton aliases it needs.
    """
    import inspect

    from isaaclab_visualizers.newton import newton_visualizer
    from newton._src.viewer.image_logger import ImageLogger

    if "ui" not in inspect.signature(ImageLogger.draw).parameters:
        raise RuntimeError("Newton's ImageLogger.draw takes no ui; this patch is no longer needed")

    def _patch_image_logger(self) -> None:
        image_logger = getattr(self, "_image_logger", None)
        if image_logger is not None:
            image_logger.draw_controls = lambda *args, **kwargs: None

    newton_visualizer._NewtonViewerUIMixin._patch_image_logger = _patch_image_logger


def _viewer_unchanged_colors() -> None:
    """Newton 1.8's viewer re-reads every shape colour from the GPU every frame.

    ``ViewerBase._sync_shape_colors_from_model`` runs each frame and marks every shape batch
    "colours changed", so ``ViewerGL.log_state`` copies each batch's colours from the GPU
    and uploads them again: one blocking copy per batch, also when nothing changed. A scene
    with many separate meshes (the grasp gallery's objects: ~1,000 batches) spends ~50 ms
    per frame on it. The replacement compares the model's colours with the last ones synced
    (one copy per frame) and syncs only when they changed or the viewer rebuilt its batches
    (``model_changed``). Rendering only; remove once Newton syncs colours on change.
    """
    import numpy as np
    from newton._src.viewer.viewer import ViewerBase

    if hasattr(ViewerBase._sync_shape_colors_from_model, "newton_sync"):
        return

    def _sync_shape_colors_from_model(self):
        colors = getattr(self.model, "shape_color", None)
        if colors is None:
            return _sync_shape_colors_from_model.newton_sync(self)
        current = colors.numpy()
        last = getattr(self, "_linker_sim_isaac_synced_colors", None)
        if self.model_changed or last is None or not np.array_equal(current, last):
            self._linker_sim_isaac_synced_colors = current
            _sync_shape_colors_from_model.newton_sync(self)

    _sync_shape_colors_from_model.newton_sync = ViewerBase._sync_shape_colors_from_model
    ViewerBase._sync_shape_colors_from_model = _sync_shape_colors_from_model


_PATCHES = (
    _actuator_clamping_alias,
    _deformable_label_aliases,
    _soft_contact_margin_alias,
    _contact_force_requests,
    _contact_sensor_forces,
    _tiled_camera_sensor,
    _viewer_image_logger,
    _viewer_unchanged_colors,
)


_SIMULATION_MODULES = ("isaaclab.actuators", "isaaclab.sim", "isaaclab_newton", "isaaclab_visualizers")
"""Isaac Lab modules that must be imported only after the patches.

``isaaclab.actuators.newton.adapter`` imports ``newton.actuators.Clamping`` by name when it is
imported; every other patched name is looked up when it is used. Isaac Lab's command line
(``isaaclab train``, ``isaaclab play``) imports only its own command modules before it loads
the task packages, so a task package can call ``linker_sim_isaac.bootstrap()`` when imported."""


def apply() -> list[str]:
    """Apply every patch once. Must run before Isaac Lab's simulation modules are imported."""
    global _apply_failed
    if _apply_failed:
        raise RuntimeError(
            "linker_sim_isaac.bootstrap() previously failed; restart the process before retrying"
        )
    if len(_applied) == len(_PATCHES):
        return list(_applied)
    early = sorted(
        name
        for name in sys.modules
        if any(name == m or name.startswith(m + ".") for m in _SIMULATION_MODULES)
    )
    if early:
        raise RuntimeError(
            "linker_sim_isaac.bootstrap() must be called before Isaac Lab is imported "
            f"(already imported: {', '.join(early[:3])}). Import linker_sim_isaac first in your script."
        )
    try:
        for patch in _PATCHES:
            patch()
            _applied.append(patch.__name__.lstrip("_"))
    except Exception:
        _apply_failed = True
        raise
    return list(_applied)


def applied() -> list[str]:
    """Names of the patches applied in this process."""
    return list(_applied)


# ---------------------------------------------------------------------------- doctor


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def check_versions() -> list[Check]:
    """Every package linker-sim-isaac pins is installed at the pinned version; one pinned to a
    git revision (``name @ git+URL@revision``) from that revision, one pinned to another URL
    from that URL."""
    from packaging.requirements import Requirement

    checks = []
    for line in metadata.requires("linker-sim-isaac") or []:
        req = Requirement(line)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        git = req.url is not None and req.url.startswith("git+")
        need = req.url.rpartition("@")[2] if git else req.url or str(req.specifier)
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            checks.append(Check(req.name, False, f"not installed (need {need})"))
            continue
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        if git:
            vcs = direct.get("vcs_info", {})
            ok = need in (vcs.get("requested_revision"), vcs.get("commit_id"))
            commit = vcs.get("commit_id")
            installed = dist.version + (f" @ {commit[:12]}" if commit else ", not from git")
        elif req.url:
            ok = direct.get("url") == req.url
            installed = f"{dist.version} from {direct.get('url', 'an index')}"
        else:
            installed = dist.version
            ok = req.specifier.contains(installed, prereleases=True)
        checks.append(Check(req.name, ok, installed + ("" if ok else f" (need {need})")))
    return checks


def check_gpu() -> Check:
    """A CUDA GPU is visible to torch."""
    import torch

    if not torch.cuda.is_available():
        return Check("gpu", False, "no CUDA device visible to torch (is the NVIDIA driver installed?)")
    name = torch.cuda.get_device_name(0)
    try:
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        driver = "unknown"
    return Check("gpu", True, f"{name}, driver {driver}, CUDA {torch.version.cuda}")


def check_patches() -> Check:
    """The compatibility patches are active in this process."""
    names = applied()
    expected = [p.__name__.lstrip("_") for p in _PATCHES]
    return Check("engine patches", names == expected, ", ".join(names) or "none applied")


def check_simulation(seconds: float = 1.0, num_envs: int = 4) -> Check:
    """Simulate LW-v0 with a box dropped onto the table; the robot holds the home pose.

    Runs Isaac Lab headless on the GPU (480 Hz physics, MuJoCo-Warp). Needs the LW-v0
    files (converted to USD on first use). Must be called after :func:`apply`.
    """
    import time

    try:
        from linker_sim_isaac import objects, workstation  # converts LW-v0 to USD on first use
    except (FileNotFoundError, RuntimeError) as error:
        return Check("simulation", False, str(error))

    import gymnasium as gym
    import torch
    import trimesh
    from isaaclab.app import launch_simulation

    edge = 0.06
    box = trimesh.creation.box((edge, edge, edge))
    parts = [(box.vertices, box.faces)]
    cfg = workstation.LWv0EnvCfg()
    cfg.scene.num_envs = num_envs
    cfg.scene.object = objects.object_cfg(
        parts, 0.1, pos=objects.on_table(parts, (0.35, 0.0), clearance=0.02)
    )
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make("Linker-LW-v0", cfg=cfg).unwrapped
        env.reset()
        action = workstation.home_action(env)
        robots = [env.scene[side] for side in workstation.SIDES]
        start = time.perf_counter()
        for _ in range(round(seconds / env.step_dt)):
            env.step(action)
        wall = time.perf_counter() - start
        drift = max(
            float((r.data.joint_pos.torch - r.data.default_joint_pos.torch).abs().max())
            for r in robots
        )
        obj = env.scene["object"]
        height = obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        error = float((height - edge / 2 - objects.table()["top"]).abs().max())
        speed = float(obj.data.root_lin_vel_w.torch.norm(dim=-1).max())
        env.close()
    ok = drift < 1e-4 and error < 1e-3 and speed < 1e-2 and bool(torch.isfinite(height).all())
    detail = (
        f"LW-v0, {num_envs} environments: home pose held to {drift:.1e} rad; a box dropped "
        f"onto the table rests {error * 1000:.2f} mm from its top, speed {speed:.1e} m/s; "
        f"{seconds:g} s simulated in {wall:.1f} s (the first run also compiles GPU kernels)"
    )
    return Check("simulation", ok, detail)

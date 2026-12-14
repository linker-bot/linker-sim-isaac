"""LW-v0 in Isaac Lab: the scene, the palm point, the cameras and the default environment.

Scene (``LWv0SceneCfg``): the four parts of LW-v0 (``linker_sim_isaac.assets``), spawned from their
USD files with nothing changed, at their poses in ``lw_v0.xml``:

    left, right   arm units (AR5 arm + O6 hand + wrist camera), one articulation each,
                  starting in the home pose. The drives' gains and torque caps are read from
                  the files (``ImplicitActuatorCfg`` with every value left unset).
    top_camera    the ZED 2i on its mount (welded to the world)
    support       table and arm-base column (welded to the world)

The environment frame is the arm-base frame: x forward over the table, z up; the table
top is 0.5 m below the origin.

Default environment (``LWv0EnvCfg``, registered as ``Linker-LW-v0``): the scene, the
physics of ``linker_sim_isaac.physics`` (480 Hz, actions at 60 Hz), an ``ArmAction`` per arm
(joint goals through the trajectory generator, real limits; ``linker_sim_isaac.arm``) and a
``HandAction`` per hand (shaft targets; ``linker_sim_isaac.hand``), joint-state observations,
reset to the home pose. User tasks subclass it and change the action options with
:func:`arm_action_cfg` and :func:`hand_action_cfg`.

The station with O30 hands (the assembly ``lw_v0_o30``, ``linker_sim_isaac.assets``): the same
scene, physics, actions and observations with the O30 in place of the O6, 20 shaft targets per
hand (:func:`hand_joints`). Build it with ``env_cfg("lw_v0_o30")`` (registered as
``Linker-LW-v0-O30``); :func:`scene_cfg`, :func:`arm_unit_cfg`, :func:`arm_action_cfg`,
:func:`hand_action_cfg`, :func:`camera_cfg`, :func:`body_path` and :func:`palm_pose_w` take
``assembly`` too. Its files are read only when it is built.

Importing this module applies ``linker_sim_isaac.bootstrap()`` (so import it before Isaac Lab)
and converts LW-v0's parts to USD on first use.
"""

from __future__ import annotations

import linker_sim_isaac

linker_sim_isaac.bootstrap()

from functools import cache

import gymnasium as gym
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    SceneEntityCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass

from linker_sim_isaac import arm, assets, hand, physics

__all__ = [
    "LWv0EnvCfg",
    "LWv0SceneCfg",
    "env_cfg",
    "scene_cfg",
    "hand_joints",
    "ActionsCfg",
    "ObservationsCfg",
    "EventsCfg",
    "RewardsCfg",
    "TerminationsCfg",
    "arm_action_cfg",
    "hand_action_cfg",
    "home_action",
    "palm_pose_w",
    "camera_cfg",
    "body_path",
    "SIDES",
    "ARM_JOINTS",
    "HAND_JOINTS",
    "TCP_BODY",
    "PALM_BODY",
    "PALM_OFFSET",
    "PALM_OFFSETS",
    "CAMERAS",
]

SIDES = ("left", "right")

ARM_JOINTS = {side: assets.controller(side)["joints"] for side in SIDES}
"""The seven arm joints J1..J7 of each arm unit (``arms/ar5_08/controller.yaml``)."""

HAND_JOINTS = {side: assets.motor(side)["shafts"] for side in SIDES}
"""The six driven hand joints (thumb pitch, thumb yaw, index, middle, ring, pinky;
``hands/o6/motor.yaml``).

The other five hand joints (thumb ip and the four dip joints) follow them through fixed
couplings in LW-v0's files. Isaac Lab orders an articulation's joints its own way, so always
select joints by name (``preserve_order=True``)."""

TCP_BODY = {side: f"arm_AR5_5_08{side[0].upper()}_W4C4A6_tcp" for side in SIDES}
"""The arm's tool point (flange face), the frame the real controller reports."""

PALM_BODY = {side: f"hand_{side[0]}h_hand_base_link" for side in SIDES}
PALM_OFFSET = (0.055, 0.0, 0.055)
"""The palm point in the hand's base-link frame [m], the same on both hands.

The base frame's x axis is the palm normal (fingers flex towards +x), z points from the
wrist to the knuckles. The palm face is at x = 0.02, so the point lies 3.5 cm in front of
the palm, halfway between wrist and knuckles."""

PALM_OFFSETS = {assets.NAME: PALM_OFFSET, "lw_v0_o30": (0.058, 0.0, 0.048)}
"""The palm point of each assembly's hand (:data:`PALM_OFFSET` for the O6). The O30's base
frame has the same axes (and the same body name); its palm face is at x = 0.023 and its
knuckles (the MCP pitch axes) 0.084-0.098 above the wrist, so the point again lies 3.5 cm in
front of the palm, halfway between wrist and knuckles."""


def _palm_offset(assembly: str) -> tuple[float, float, float]:
    if assembly not in PALM_OFFSETS:
        raise ValueError(f"unknown assembly {assembly!r}; one of {tuple(PALM_OFFSETS)}")
    return PALM_OFFSETS[assembly]


def hand_joints(side: str, assembly: str = assets.NAME) -> tuple[str, ...]:
    """The driven hand joints of one unit, in the motor's shaft order: :data:`HAND_JOINTS` for
    LW-v0, the O30's 20 for ``lw_v0_o30`` (all of its joints)."""
    return HAND_JOINTS[side] if assembly == assets.NAME else assets.motor(side, assembly)["shafts"]


# ---------------------------------------------------------------------------- scene


def _pose(part: str, assembly: str = assets.NAME) -> dict:
    return assets.part_pose(part, assembly)


@cache
def _engine_limits(part: str, assembly: str = assets.NAME) -> dict[str, tuple[float, float]]:
    """The position limits [rad] of a part's revolute joints as the engine reads them from its
    USD file: the file's float32 degrees in radians, rounded to float32."""
    import numpy as np
    from pxr import UsdPhysics

    limits = {}
    stage = assets.open_stage(assets.usd(part, assembly))
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RevoluteJoint):
            joint = UsdPhysics.RevoluteJoint(prim)
            lower, upper = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
            if lower is not None and upper is not None:
                limits[prim.GetName()] = tuple(float(np.float32(v * (np.pi / 180))) for v in (lower, upper))
    return limits


def _home(side: str, assembly: str = assets.NAME) -> dict[str, float]:
    """The unit's ``home`` keyframe, each angle within its joint's limits as the engine reads
    them. The O30's home has joints exactly at their lower limit, which the USD file stores in
    degrees: back in radians a limit can round to above the keyframe's angle (by up to 1e-7
    rad), and Isaac Lab refuses a default position outside the limits; that angle becomes the
    limit. LW-v0's home is unchanged."""
    import numpy as np

    home = dict(assets.home(side, assembly))
    limits = _engine_limits(side, assembly)
    for name, angle in home.items():
        if name in limits:
            lower, upper = limits[name]
            if np.float32(angle) < lower:
                home[name] = lower
            elif np.float32(angle) > upper:
                home[name] = upper
    return home


def arm_unit_cfg(side: str, assembly: str = assets.NAME) -> ArticulationCfg:
    """One arm unit, at its pose in ``lw_v0.xml`` (the assembly's scene), starting in the
    ``home`` keyframe."""
    home = _home(side, assembly)
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/" + side,
        spawn=UsdFileCfg(usd_path=str(assets.usd(side, assembly))),
        init_state=ArticulationCfg.InitialStateCfg(
            **_pose(side, assembly), joint_pos=dict(home), joint_vel={".*": 0.0}
        ),
        actuators={
            "drives": ImplicitActuatorCfg(
                joint_names_expr=[*ARM_JOINTS[side], *hand_joints(side, assembly)],
                stiffness=None,
                damping=None,
            )
        },
    )


def _fixed_cfgs(assembly: str = assets.NAME) -> dict:
    """The top camera and the support of an assembly."""
    return {
        "top_camera": ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/top_camera",
            spawn=UsdFileCfg(usd_path=str(assets.usd("top_camera", assembly))),
            init_state=ArticulationCfg.InitialStateCfg(
                **_pose("top_camera", assembly), joint_pos={}, joint_vel={}
            ),
            actuators={},
        ),
        "support": AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/support",
            spawn=UsdFileCfg(usd_path=str(assets.usd("support", assembly))),
            init_state=AssetBaseCfg.InitialStateCfg(**_pose("support", assembly)),
        ),
    }


@configclass
class LWv0SceneCfg(InteractiveSceneCfg):
    """The LW-v0 workstation. Cameras are off; add them with :func:`camera_cfg`."""

    left: ArticulationCfg = arm_unit_cfg("left")
    right: ArticulationCfg = arm_unit_cfg("right")
    top_camera: ArticulationCfg = _fixed_cfgs()["top_camera"]
    support: AssetBaseCfg = _fixed_cfgs()["support"]


def scene_cfg(assembly: str = assets.NAME, **options) -> LWv0SceneCfg:
    """An :class:`LWv0SceneCfg` with the parts of an assembly (``options``: its fields, e.g.
    ``num_envs``, ``env_spacing``; another name raises ``ValueError``)."""
    import dataclasses

    assets._check(assembly)
    if unknown := sorted(set(options) - {f.name for f in dataclasses.fields(LWv0SceneCfg)}):
        raise ValueError(f"scene_cfg: LWv0SceneCfg has no fields {unknown}")
    cfg = LWv0SceneCfg(**options)
    if assembly != assets.NAME:
        cfg.left, cfg.right = arm_unit_cfg("left", assembly), arm_unit_cfg("right", assembly)
        fixed = _fixed_cfgs(assembly)
        cfg.top_camera, cfg.support = fixed["top_camera"], fixed["support"]
    return cfg


# ---------------------------------------------------------------------------- cameras

CAMERAS = {
    "left_rgb": ("left", "camera_rgb_optical", 60, ("rgb",)),
    "left_depth": ("left", "camera_depth_optical", 30, ("depth",)),
    "right_rgb": ("right", "camera_rgb_optical", 60, ("rgb",)),
    "right_depth": ("right", "camera_depth_optical", 30, ("depth",)),
    "top": ("top_camera", "sensor_left_optical", 60, ("rgb", "depth")),
}
"""The camera streams: name -> (part, optical body, rate [Hz], image types). The rates are the
real cameras' (Gemini 335L colour 60 Hz, depth 30 Hz; ZED 2i 60 Hz). Resolution and intrinsics
are the ``<camera>`` on the optical body in LW-v0's files."""

CLIPPING_RANGE = (0.01, 10.0)
"""Nearest and farthest distance [m] each camera renders."""

CAMERA_FORWARD = 0.006
"""Each camera sensor sits this far [m] in front of its optical frame, along the view axis.

The optical frames lie inside the camera housings' visual meshes (the wrist cameras' front
face is 2-4 mm ahead, the top camera's under 1 mm), and Newton's ray-traced renderer has
no near clipping plane, so a camera exactly on its optical frame sees only the inside of
its own housing. 6 mm clears every housing; the error is far below the real cameras'
hand-eye calibration error. Set it to 0 once the renderer honours the near plane."""


@cache
def body_path(part: str, body: str, assembly: str = assets.NAME) -> str:
    """Path of a rigid body below the part's root prim, as written in its USD file, e.g. for
    a contact sensor on the left index fingertip:
    ``f"{{ENV_REGEX_NS}}/left/{body_path('left', 'hand_lh_index_distal')}"``."""
    from pxr import Usd, UsdPhysics

    stage = assets.open_stage(assets.usd(part, assembly))
    root = stage.GetDefaultPrim()
    found = [
        p
        for p in Usd.PrimRange(root)
        if p.GetName() == body and p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(found) != 1:
        raise ValueError(f"expected one body {body!r} in {part}'s USD, found {len(found)}")
    return str(found[0].GetPath().MakeRelativePath(root.GetPath()))


def camera_cfg(name: str, width: int | None = None, height: int | None = None, assembly: str = assets.NAME):
    """An Isaac Lab camera sensor for one of :data:`CAMERAS`, on its optical body.

    Resolution, intrinsics (the ``<camera>`` in LW-v0's files), rate and image types are the
    real camera's. ``width`` and ``height`` [px], given together, set another image size of
    the same aspect ratio (e.g. 640 x 400 for a 1280 x 800 camera): the intrinsics are scaled
    to it, so the image shows the same view with fewer or more pixels. Another aspect ratio
    is another mode of the real camera, with its own calibration, so it raises
    ``ValueError``. The sensor sits :data:`CAMERA_FORWARD` in front of the optical frame.
    ``assembly`` is the station's assembly (its cameras are LW-v0's, on bodies of its own files).
    Images are rendered with Newton's Warp renderer. Add it to a scene with e.g.
    ``cfg.scene.top = camera_cfg("top")``.
    """
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import OpenCvPinholeDistortionCfg, PinholeCameraCfg
    from isaaclab_newton.renderers import NewtonWarpRendererCfg

    part, body, rate_hz, data = CAMERAS[name]
    k = assets.camera(part, body, assembly)
    real_width, real_height = k["resolution"]
    if width is None and height is None:
        width, height = real_width, real_height
    elif width is None or height is None:
        raise ValueError(f"camera {name!r}: give both width and height, or neither")
    elif min(width, height) < 1 or (
        height != round(width * real_height / real_width)
        and width != round(height * real_width / real_height)
    ):
        raise ValueError(
            f"camera {name!r}: {width} x {height} is not the aspect ratio of the real camera's "
            f"{real_width} x {real_height}"
        )
    sx, sy = width / real_width, height / real_height
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/" + part + "/" + body_path(part, body, assembly) + "/" + name,
        update_period=1.0 / rate_hz,
        update_latest_camera_pose=True,
        width=width,
        height=height,
        data_types=list(data),
        renderer_cfg=NewtonWarpRendererCfg(),
        spawn=PinholeCameraCfg(
            clipping_range=CLIPPING_RANGE,
            # Calibrated pinhole intrinsics (fx and fy differ); no lens distortion.
            distortion=OpenCvPinholeDistortionCfg(
                fx=k["fx"] * sx,
                fy=k["fy"] * sy,
                cx=k["cx"] * sx,
                cy=k["cy"] * sy,
                image_size=(width, height),
                apply_lens_distortion=False,
            ),
        ),
        # The mount body's axes are the optical axes (OpenCV: z forward, y down), which
        # Isaac Lab calls the "ros" convention.
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, CAMERA_FORWARD), rot=(0.0, 0.0, 0.0, 1.0), convention="ros"
        ),
    )


# ---------------------------------------------------------------------------- palm point


def palm_pose_w(robot, assembly: str = assets.NAME):
    """World pose of the palm point of an arm unit: position (N, 3), quaternion (N, 4) x, y, z, w.

    ``robot`` is the unit's articulation (``env.scene["left"]``) in a station of ``assembly``.
    The orientation is the hand base frame's (see :data:`PALM_OFFSET`, :data:`PALM_OFFSETS`).
    """
    import torch
    from isaaclab.utils.math import quat_apply

    side = next(s for s in SIDES if PALM_BODY[s] in robot.body_names)
    body = robot.body_names.index(PALM_BODY[side])
    pose = robot.data.body_link_pose_w.torch[:, body]
    offset = torch.tensor(_palm_offset(assembly), device=pose.device, dtype=pose.dtype).expand(len(pose), 3)
    return pose[:, :3] + quat_apply(pose[:, 3:7], offset), pose[:, 3:7]


# ---------------------------------------------------------------------------- environment


def arm_action_cfg(side: str, *, frame: str = "tcp", assembly: str = assets.NAME, **options) -> arm.ArmActionCfg:
    """An :class:`~linker_sim_isaac.arm.ArmActionCfg` for one arm of LW-v0.

    ``options`` are the action's options (``command``, ``interpolation``, ``stream``,
    ``limits``, ``ik_damping``). Pose commands (``command="pose"``) move ``frame``: ``"tcp"``,
    the arm's tool point (the frame the real controller reports), or ``"palm"``, the palm
    point of the hand (:data:`PALM_OFFSET`; the assembly's hand's, :data:`PALM_OFFSETS`). E.g.
    ``cfg.actions.left_arm = arm_action_cfg("left", command="pose", frame="palm")``.
    """
    bodies = {"tcp": (TCP_BODY[side], (0.0, 0.0, 0.0)), "palm": (PALM_BODY[side], _palm_offset(assembly))}
    if frame not in bodies:
        raise ValueError(f"frame must be 'tcp' or 'palm', not {frame!r}")
    body, offset = bodies[frame]
    return arm.ArmActionCfg(
        asset_name=side, joint_names=list(ARM_JOINTS[side]), body_name=body, body_offset=offset, **options
    )


def hand_action_cfg(side: str, assembly: str = assets.NAME, **options) -> hand.HandActionCfg:
    """A :class:`~linker_sim_isaac.hand.HandActionCfg` for one hand of LW-v0, or of another
    assembly (``assembly="lw_v0_o30"``: the O30's 20 shafts) (``options``: e.g.
    ``normalized=True``)."""
    motor = assets.motor(side, assembly)
    return hand.HandActionCfg(asset_name=side, joint_names=list(motor["shafts"]), motor=motor, **options)


@configclass
class ActionsCfg:
    """Per arm 7 joint goals [rad] (J1..J7), per hand 6 shaft targets [rad] (``HAND_JOINTS``
    order), in this order: left arm, right arm, left hand, right hand."""

    left_arm = arm_action_cfg("left")
    right_arm = arm_action_cfg("right")
    left_hand = hand_action_cfg("left")
    right_hand = hand_action_cfg("right")


def _joints(side: str, assembly: str = assets.NAME) -> SceneEntityCfg:
    return SceneEntityCfg(
        side, joint_names=[*ARM_JOINTS[side], *hand_joints(side, assembly)], preserve_order=True
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        """Positions [rad] and velocities [rad/s] of the 13 driven joints of each unit."""

        left_joint_pos = ObservationTermCfg(func=mdp.joint_pos, params={"asset_cfg": _joints("left")})
        right_joint_pos = ObservationTermCfg(
            func=mdp.joint_pos, params={"asset_cfg": _joints("right")}
        )
        left_joint_vel = ObservationTermCfg(func=mdp.joint_vel, params={"asset_cfg": _joints("left")})
        right_joint_vel = ObservationTermCfg(
            func=mdp.joint_vel, params={"asset_cfg": _joints("right")}
        )
        concatenate_terms = True

    policy = PolicyCfg()


@configclass
class EventsCfg:
    reset_to_home = EventTermCfg(
        func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
    )


@configclass
class RewardsCfg:
    """None: LW-v0 is a workstation, not a task. Tasks add their own."""


@configclass
class TerminationsCfg:
    """None: episodes never end by themselves, so a session runs as long as you step it. Tasks
    add their own, e.g. a time limit:
    ``time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)`` (with ``episode_length_s``)."""


@configclass
class LWv0EnvCfg(ManagerBasedRLEnvCfg):
    scene: LWv0SceneCfg = LWv0SceneCfg(num_envs=1, env_spacing=3.0)
    sim = physics.simulation_cfg()
    decimation = physics.DECIMATION
    episode_length_s = 10.0  # used only by a task's time-limit term
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()


def env_cfg(assembly: str = assets.NAME, **scene_options) -> LWv0EnvCfg:
    """The default environment of the station built from ``assembly``: ``LWv0EnvCfg()`` for
    LW-v0; for ``lw_v0_o30`` the same with the O30's units, its top camera and support, a
    ``HandAction`` of 20 shafts per hand (:func:`hand_action_cfg`) and the 27 driven joints of
    each unit observed (7 arm, then the hand's in its motor's order). ``scene_options`` are
    fields of the scene (:func:`scene_cfg`), e.g. ``num_envs``.

    The assembly must have LW-v0's time step, solver settings and capacity
    (``physics.settings``), which the station is simulated with; otherwise ``ValueError``."""
    assets._check(assembly)
    cfg = LWv0EnvCfg()
    if assembly != assets.NAME and physics.settings(assembly) != physics.settings():
        raise ValueError(f"{assembly}'s time step, solver settings or capacity differ from LW-v0's")
    cfg.scene = scene_cfg(
        assembly, **{"num_envs": cfg.scene.num_envs, "env_spacing": cfg.scene.env_spacing, **scene_options}
    )
    if assembly != assets.NAME:
        for side in SIDES:
            setattr(cfg.actions, f"{side}_hand", hand_action_cfg(side, assembly))
            for kind in ("pos", "vel"):
                getattr(cfg.observations.policy, f"{side}_joint_{kind}").params["asset_cfg"] = _joints(side, assembly)
    return cfg


def _lw_v0_o30_env_cfg() -> LWv0EnvCfg:
    """``env_cfg("lw_v0_o30")``, the entry point of ``Linker-LW-v0-O30``."""
    return env_cfg("lw_v0_o30")


def home_action(env):
    """The action that holds every arm and hand at the home pose.

    For arms with joint commands (any stream but ``"samples"``) and every hand; build the
    action yourself for other arm commands.
    """
    import torch

    parts = []
    for name in env.action_manager.active_terms:
        term = env.action_manager.get_term(name)
        robot = env.scene[term.cfg.asset_name]
        ids, _ = robot.find_joints(term.cfg.joint_names, preserve_order=True)
        home = robot.data.default_joint_pos.torch[:, ids]
        if isinstance(term.cfg, arm.ArmActionCfg):
            if term.cfg.command != "joint" or term.cfg.stream == "samples":
                raise ValueError(f"home_action: {name} does not take joint points")
            if term.cfg.stream == "points_velocity":
                home = torch.cat((home, torch.zeros_like(home)), -1)
        elif isinstance(term.cfg, hand.HandActionCfg) and term.cfg.normalized:
            limits = robot.data.joint_pos_limits.torch[:, ids]
            lower, upper = limits[..., 0], limits[..., 1]
            home = 2 * (home - lower) / (upper - lower) - 1
        parts.append(home)
    return torch.cat(parts, dim=-1)


gym.register(
    id="Linker-LW-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:LWv0EnvCfg"},
)
gym.register(
    id="Linker-LW-v0-O30",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:_lw_v0_o30_env_cfg"},
)

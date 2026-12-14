"""The hand: a self-locking motor model and the ``HandAction`` term.

The real O6 drives each of its six actuated joints (thumb pitch, thumb yaw, index,
middle, ring, pinky) with a motor behind a self-locking gear, and the O30 (on the assembly
``lw_v0_o30``) each of its 20 joints; the model is the same (``geared-shaft-v1``), with each
hand's constants. Below, the O6: the motor shaft moves
toward its target, slowly and only as far as its torque allows, and an external load
can stop it but never push it back. The finger is connected to the shaft through the
compliance of the transmission, so a pushed finger deflects a little and springs back
when the load goes; a grasp holds without any command.

``HandMotor`` models this once per decision (60 Hz):

* the motor's drive torque is ``motor_stiffness · (target − shaft)``, limited to
  ``advancing_cap`` (the motor's torque budget);
* the shaft advances by the step that torque can make against the measured finger load
  (the compliance ``Kp · (shaft − q)`` and damping, with the finger position predicted
  one decision ahead), at most ``speed_limit`` and at most to the target;
* the step is never negative in the drive's direction: **the shaft never moves away
  from its target**, whatever the finger load.

Each physics step (480 Hz) the joint is pulled toward the shaft by the native implicit
PD drive in LW-v0's files (Kp 2500 thumb flexion, 1250 finger flexion, 600 thumb yaw; output
caps 60 / 10 N·m); the position target is the shaft, linearly interpolated over the
decision, plus a velocity feed-forward ``output_damping / Kp · shaft speed``. The five
coupled finger joints follow their actuated joints through equality constraints in
LW-v0's files.

:class:`HandAction` passes each physics step's target through the arm's torque guard
(:func:`linker_sim_isaac.arm.torque_guard`): the drive's torque ``Kp·(target − q) − kd·q̇`` stays
1 N·m (``TORQUE_GUARD_MARGIN``) within the joint's force limit, so a drive is never asked for
more than it can give. On MuJoCo 4 a drive held at its limit loses its implicit damping and
oscillates there, and the motor model, reading that as a load, would stop the shaft for good;
the guard keeps every MuJoCo version on the same physics (motor model
``geared-shaft-v1``).

The stiffness Kp and the shaft range are read from LW-v0's files (the joints' drive gains and
position limits); the motor's own constants from ``hands/o6/motor.yaml`` (``linker_sim_isaac.assets.motor``,
which also derives the passive damping each shaft sees from LW-v0's files).

The O30 is driven the same way, by :class:`HandMotor` and :class:`HandAction`, over its 20
joints in ``hands/o30/motor.yaml``'s order (thumb CMC roll, CMC yaw, MCP, IP; then per finger,
index to pinky, MCP roll, MCP pitch, PIP, DIP): its drive gains (Kp 450 thumb, 175 thumb IP, 700
finger MCP, 400 PIP, 112.5 DIP) and force limits (21.6 / 8.4 / 33.6 / 19.2 / 5.4 N·m), the torque
guard on every drive, and a speed limit per shaft. It has no couplings.

Presets (:data:`PRESETS`, shaft targets in rad) are the O6 poses used by the playground;
:func:`presets` gives an assembly's (the O30's "open" and "close").

Importing this module applies ``linker_sim_isaac.bootstrap()``, so import it before Isaac Lab.
"""

from __future__ import annotations

import linker_sim_isaac

linker_sim_isaac.bootstrap()

from dataclasses import MISSING
from functools import cache

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from linker_sim_isaac import arm, assets

__all__ = [
    "HandAction", "HandActionCfg", "SHAFTS", "PRESETS", "O30_CLOSE", "THUMB_OPPOSE_YAW",
    "presets", "thumb_oppose",
]

SHAFTS = ("thumb pitch", "thumb yaw", "index", "middle", "ring", "pinky")
"""The six actuated joints, in action order."""

PRESETS = {
    "open": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    "close": (0.45, 1.2, 1.45, 1.45, 1.45, 1.45),
    "pinch": (0.37, 1.04, 0.85, 0.0, 0.0, 0.0),
}
"""Shaft targets [rad]. ``thumb_oppose`` (thumb yaw 1.04, the rest unchanged) is not a full
target; see :func:`thumb_oppose`."""

O30_CLOSE = {
    "thumb_cmc_roll": 0.5, "thumb_cmc_yaw": 1.1, "thumb_mcp": 0.2, "thumb_ip": 0.5,
    **{
        f"{finger}_{joint}": angle
        for finger in ("index", "middle", "ring", "pinky")
        for joint, angle in (("mcp_roll", 0.0), ("mcp_pitch", 1.0), ("pip", 1.0), ("dip", 0.8))
    },
}
"""The O30's "close" [rad] by joint (without the ``{l,r}h_`` prefix): a power grasp, the four
fingers curled around a cylinder of about 4 cm and the thumb opposed to them. Nothing touches:
the thumb's tip stays 6.6 mm from the index fingertip (in LW-v0 O30's files), and nothing
collides on the way from "open" with every shaft at its speed limit. The side-roll (MCP roll)
joints stay at 0: each finger touches its neighbour beyond about 2-3 degrees."""


@cache
def presets(assembly: str = "lw_v0") -> dict[str, tuple[float, ...]]:
    """An assembly's hand presets: name -> shaft targets [rad] in its motor's shaft order (both
    hands alike). LW-v0: :data:`PRESETS`. ``lw_v0_o30``: "open", each joint at 0 clamped into
    its range (its lower limit where that is above 0: the home pose), and "close",
    :data:`O30_CLOSE`."""
    if assembly == "lw_v0":
        return PRESETS
    if assembly != "lw_v0_o30":
        raise ValueError(f"no hand presets for assembly {assembly!r}")
    result = {}
    for side in ("left", "right"):
        shafts = assets.motor(side, assembly)["shafts"]
        limits = assets.joint_limits(side, assembly)
        prefix = f"hand_{side[0]}h_"
        poses = {"open": {}, "close": O30_CLOSE}
        found = {
            name: tuple(min(max(pose.get(s.removeprefix(prefix), 0.0), limits[s][0]), limits[s][1]) for s in shafts)
            for name, pose in poses.items()
        }
        if result and found != result:
            raise ValueError(f"{assembly}: the hands' joint ranges differ, so do their presets")
        result = found
    return result


THUMB_OPPOSE_YAW = 1.04
"""Thumb yaw [rad] that turns the thumb opposite the index finger (as in ``pinch``)."""


def thumb_oppose(current: torch.Tensor) -> torch.Tensor:
    """``current`` shaft targets (N, 6) with the thumb rotated opposite the index finger."""
    result = current.clone()
    result[:, 1] = THUMB_OPPOSE_YAW
    return result


class HandMotor:
    """The motor model of :mod:`linker_sim_isaac.hand` for N hands of K shafts each (the O6's
    6, the O30's 20), on any torch device.

    ``kp``, ``lower`` and ``upper`` are the joints' drive stiffness and position limits
    (K values each); ``motor`` holds the motor's constants (``linker_sim_isaac.assets.motor``;
    its ``speed_limit`` one value for every shaft or one per shaft). Shaft state is kept in
    float64; the per-step position targets are float32, as the engine's.

    The whole model is :meth:`decide` and :meth:`step_target` (``geared-shaft-v1``); another
    motor model replaces those two.
    """

    def __init__(self, q, kp, lower, upper, motor: dict, steps_per_decision: int, decision_dt: float):
        self.dt = decision_dt
        self.steps = steps_per_decision
        f64 = dict(device=q.device, dtype=torch.float64)
        self.kp = torch.as_tensor(kp, **f64)
        self.lower = torch.as_tensor(lower, **f64)
        self.upper = torch.as_tensor(upper, **f64)
        self.output_damping = torch.tensor(motor["output_damping"], **f64)
        self.advancing_cap = torch.tensor(motor["advancing_cap"], **f64)
        self.viscosity = torch.tensor(motor["viscosity"], **f64)
        self.passive_damping = torch.tensor(motor["passive_damping"], **f64)
        self.motor_stiffness = motor["motor_stiffness"]
        self.speed_limit = motor["speed_limit"]
        # the most a shaft moves in one decision: dt times its speed limit, in float64 as before
        speed = self.speed_limit
        steps = decision_dt * speed if isinstance(speed, (int, float)) else [decision_dt * v for v in speed]
        self._max_step = torch.tensor(steps, **f64)
        self.shaft = torch.zeros(q.shape, **f64)
        self.previous_q = torch.zeros(q.shape, **f64)
        # fractions of the decision at the end of each physics step: 1/steps, .., 1
        self._fraction = (torch.arange(1, steps_per_decision + 1, device=q.device) / steps_per_decision)
        self._fraction = self._fraction.float()[:, None, None]
        self.targets = torch.zeros((steps_per_decision, *q.shape), device=q.device)  # this decision's
        self.step_index = 0
        self.reset(q)

    def reset(self, q, rows=slice(None)):
        """Start the selected hands with the shaft at the measured joint position."""
        q = q.double()[rows]
        shaft = torch.minimum(torch.maximum(q, self.lower), self.upper)
        self.shaft[rows] = shaft
        self.previous_q[rows] = q
        self.targets[:, rows] = shaft.float()

    def decide(self, q, target):
        """Advance every shaft once toward ``target`` (N, K) [rad], given the measured
        positions ``q`` (N, K); return the shaft positions after the decision."""
        q, old = q.double(), self.shaft
        target = torch.minimum(torch.maximum(target.double(), self.lower), self.upper)
        q_speed = (q - self.previous_q) / self.dt
        error = target - old
        drive = (self.motor_stiffness * error).clamp(-self.advancing_cap, self.advancing_cap)
        direction = torch.sign(drive)
        # Step the drive torque can make against the finger load (backward Euler of the
        # shaft against the compliance kp and the dampings), the finger predicted ahead.
        kp, damping = self.kp, self.output_damping
        predicted_q = q + self.dt * q_speed
        possible = (drive - kp * (old - predicted_q) + damping * q_speed) / (
            kp + (damping + self.viscosity) / self.dt
        )
        # Step of the unloaded motor: speed limit, or the viscous losses at this torque.
        free = torch.minimum(
            self._max_step.expand_as(drive),
            self.dt * drive.abs() / (self.viscosity + self.passive_damping),
        )
        # Never against the drive direction (self-locking), never past the target.
        step = direction * torch.minimum(
            (direction * possible).clamp(min=0), torch.minimum(error.abs(), free)
        )
        shaft = old + step
        speed = step / self.dt
        native = shaft + damping / kp * speed  # target with velocity feed-forward
        # per physics step: the shaft interpolated over the decision plus the feed-forward,
        # ending exactly on the feed-forward target
        start, end, offset = old.float(), shaft.float(), (native - shaft).float()
        self.targets = start + self._fraction * (end - start) + offset
        self.targets[-1] = native.float()
        self.shaft = shaft
        self.previous_q = q
        self.step_index = 0
        return shaft

    def step_target(self):
        """The position target for the next physics step (float32, N × K)."""
        self.step_index += 1
        return self.targets[min(self.step_index, self.steps) - 1]


class HandAction(ActionTerm):
    """A shaft target per driven joint per decision for one hand, through :class:`HandMotor`:
    the O6's six, the O30's 20 (``cfg.motor["shafts"]``).

    Actions are absolute radians in the motor's shaft order (the O6's: :data:`SHAFTS`), or
    normalized: -1 is the lower joint limit, +1 the upper (``cfg.normalized``). Targets outside the joint range are
    clamped into it. A non-finite target keeps that shaft's previous target.
    """

    cfg: HandActionCfg

    def __init__(self, cfg: HandActionCfg, env):
        super().__init__(cfg, env)
        if tuple(cfg.joint_names) != tuple(cfg.motor["shafts"]):
            raise ValueError(f"HandAction: joint_names {cfg.joint_names} are not the motor's shafts {cfg.motor['shafts']}")
        ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._dim = len(cfg.motor["shafts"])
        if len(ids) != self._dim:
            raise ValueError(f"HandAction needs the {self._dim} actuated hand joints, got {names}")
        self._joint_ids = torch.tensor(ids, device=self.device)
        data = self._asset.data
        limits = data.joint_pos_limits.torch[0, self._joint_ids]
        self._lower, self._upper = limits[:, 0].clone(), limits[:, 1].clone()
        self.motor = HandMotor(
            data.joint_pos.torch[:, self._joint_ids],
            data.joint_stiffness.torch[0, self._joint_ids],
            self._lower,
            self._upper,
            cfg.motor,
            steps_per_decision=env.cfg.decimation,
            decision_dt=env.step_dt,
        )
        self._raw = torch.zeros(self.num_envs, self._dim, device=self.device)
        self._target = self.motor.shaft.float().clone()
        self._guard_joints = self._joint_ids.to(torch.int32)
        self._guarded = torch.zeros(self.num_envs, self._dim, device=self.device)

    @property
    def action_dim(self) -> int:
        return self._dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        """The shaft targets [rad] in effect."""
        return self._target

    @property
    def shaft(self) -> torch.Tensor:
        """Motor shaft positions [rad] (N, K)."""
        return self.motor.shaft

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        target = actions
        if self.cfg.normalized:
            target = self._lower + (actions.clamp(-1, 1) + 1) * 0.5 * (self._upper - self._lower)
        self._target = torch.where(torch.isfinite(actions), target, self._target)
        self.motor.decide(self._asset.data.joint_pos.torch[:, self._joint_ids], self._target)

    def apply_actions(self):
        data = self._asset.data
        arm.torque_guard(
            self.motor.step_target(), data.joint_pos.warp, data.joint_vel.warp, data.joint_stiffness.warp,
            data.joint_damping.warp, data.joint_effort_limits.warp, self._guard_joints, out=self._guarded,
        )
        self._asset.set_joint_position_target_index(target=self._guarded, joint_ids=self._joint_ids)

    def get_state(self) -> dict:
        """Everything this term carries from one decision to the next (copies): the last
        command, the shaft targets in effect, the guarded drive targets and the motor's state."""
        tensors = {
            "raw": self._raw, "target": self._target, "guarded": self._guarded,
            "shaft": self.motor.shaft, "previous_q": self.motor.previous_q, "targets": self.motor.targets,
        }
        return {**{k: v.clone() for k, v in tensors.items()}, "step_index": self.motor.step_index}

    def set_state(self, state: dict) -> None:
        """Restore what :meth:`get_state` returned, copied into this term's own tensors. Raises
        ``ValueError`` before changing anything if the keys, shapes or dtypes differ."""
        arm.check_state(self.get_state(), state, type(self).__name__)
        for key, tensor in (
            ("raw", self._raw), ("target", self._target), ("guarded", self._guarded),
            ("shaft", self.motor.shaft), ("previous_q", self.motor.previous_q), ("targets", self.motor.targets),
        ):
            tensor.copy_(state[key])
        self.motor.step_index = int(state["step_index"])

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        self.motor.reset(q, rows)
        self._raw[rows] = 0
        self._target[rows] = self.motor.shaft[rows].float()


@configclass
class HandActionCfg(ActionTermCfg):
    """:class:`HandAction`. ``linker_sim_isaac.workstation.hand_action_cfg`` fills in the joints and the motor."""

    class_type: type = HandAction
    joint_names: list[str] = MISSING
    """The actuated joints in the motor's ``shafts`` order (the O6's six in :data:`SHAFTS` order)."""
    motor: dict = MISSING
    """The hand's motor (``linker_sim_isaac.assets.motor(side, assembly)``): its shafts and constants."""
    normalized: bool = False
    """Actions in [-1, 1] over the joint range instead of radians."""

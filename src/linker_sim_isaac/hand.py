"""The hand: a self-locking motor model and the ``HandAction`` term.

The real O6 drives each of its six actuated joints (thumb pitch, thumb yaw, index,
middle, ring, pinky) with a motor behind a self-locking gear, and the O30 (on the assembly
``lw_v0_o30``) each of its 20 joints. The motor shaft moves toward its target, only as fast and
as far as its torque allows, and an external load can stop it but never push it back. The
finger is connected to the shaft through the compliance of the transmission (the joint's
native implicit PD drive in the robot files, whose position target is the shaft), so a pushed
finger deflects a little and springs back when the load goes; a grasp holds without any
command. The O6's five coupled joints follow their actuated joints through equality
constraints; the O30 has no couplings.

Two models implement this; ``motor.yaml``'s ``model`` says which one a hand runs (linker-sim-assets,
"Hand motor", defines both):

* ``geared-shaft-v2`` (:class:`HandMotorV2`): the shaft is updated every physics step (480 Hz)
  from that step's measured joint position and speed. The motor torque
  ``motor_stiffness · (target − shaft)``, limited to ``advancing_cap``, drives the shaft at the
  speed it can hold against the transmission's load, at most ``speed_limit``, at most the
  unloaded motor's speed and, with a ``shaft_inertia``, at most what it can spin up to; a joint
  running ahead never pulls it faster than its own speed, and once the transmission carries
  the whole budget it stops. The drive's target is the shaft plus the velocity feed-forward
  ``output_damping / Kp · shaft speed``. One Warp kernel per physics step does this and the
  torque guard below, with the state (shaft, speed, target) in float64.
* ``geared-shaft-v1`` (:class:`HandMotor`): the shaft advances once per decision (60 Hz) by the
  step the torque can make against the finger load predicted one decision ahead; between
  decisions the target is interpolated. Kept for robot files that name it.

Either way **the shaft never moves away from its target**, whatever the finger load, and
:class:`HandAction` keeps each physics step's target within the drive's force limit less 1 N·m
(the torque guard, ``TORQUE_GUARD_MARGIN``: :func:`linker_sim_isaac.arm.torque_guard`), so a
drive is never asked for more than it can give. On MuJoCo 4 a drive held at its limit loses
its implicit damping and oscillates there, and the motor model, reading that as a load,
would stop the shaft for good.

The stiffness Kp, the damping kv, the force limit and the shaft range are read from the robot
files (the joints' drive gains, ``actuatorfrcrange`` and position limits); the motor's own
constants from ``hands/<hand>/motor.yaml`` (``linker_sim_isaac.assets.motor``, which also derives
the passive damping each shaft sees). The O6 (LW-v0): Kp 2500 thumb flexion, 1250 finger
flexion, 600 thumb yaw; force limits 60 / 10 N·m. The O30 (``lw_v0_o30``), 20 joints in
``hands/o30/motor.yaml``'s order (thumb CMC roll, CMC yaw, MCP, IP; then per finger, index to
pinky, MCP roll, MCP pitch, PIP, DIP): Kp 450 thumb, 175 thumb IP, 700 finger MCP, 400 PIP,
112.5 DIP; force limits 21.6 / 8.4 / 33.6 / 19.2 / 5.4 N·m; a speed limit per shaft.

Presets (:data:`PRESETS`, shaft targets in rad) are the O6 poses used by the playground;
:func:`presets` gives an assembly's (the O30's "open" and "close").

Importing this module applies ``linker_sim_isaac.bootstrap()``, so import it before Isaac Lab.
"""

from __future__ import annotations

import linker_sim_isaac

linker_sim_isaac.bootstrap()

import math
from dataclasses import MISSING
from functools import cache

import torch
import warp as wp
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from linker_sim_isaac import arm, assets

F64 = wp.float64

__all__ = [
    "HandAction", "HandActionCfg", "HandMotor", "HandMotorV2", "SHAFTS", "PRESETS", "O30_CLOSE", "THUMB_OPPOSE_YAW",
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
    """The motor model ``geared-shaft-v1`` for N hands of K shafts each (the O6's 6, the O30's
    20), on any torch device.

    ``kp``, ``lower`` and ``upper`` are the joints' drive stiffness and position limits
    (K values each); ``motor`` holds the motor's constants (``linker_sim_isaac.assets.motor``;
    its ``speed_limit`` one value for every shaft or one per shaft). Shaft state is kept in
    float64; the per-step position targets are float32, as the engine's.

    The whole model is :meth:`decide` (once per decision) and :meth:`step_target` (every
    physics step, before the torque guard).
    """

    _STATE = {"shaft": "shaft", "previous_q": "previous_q", "targets": "targets"}
    """:meth:`HandAction.get_state` key -> attribute: the motor's state between decisions (and
    ``step_index``)."""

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
        q = q[rows].double()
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


@wp.kernel
def _motor_v2_kernel(
    q: wp.array2d(dtype=wp.float32),
    qd: wp.array2d(dtype=wp.float32),
    kp: wp.array2d(dtype=wp.float32),
    kd: wp.array2d(dtype=wp.float32),
    cap: wp.array2d(dtype=wp.float32),
    joints: wp.array(dtype=wp.int32),
    constants: wp.array2d(dtype=F64),
    flags: wp.array2d(dtype=wp.int32),
    dt: F64,
    margin: wp.float32,
    shaft: wp.array2d(dtype=F64),
    speed: wp.array2d(dtype=F64),
    target: wp.array2d(dtype=F64),
    request: wp.array2d(dtype=wp.float32),
    out: wp.array2d(dtype=wp.float32),
):
    """One physics step of geared-shaft-v2 for env n, shaft i (driving joint ``joints[i]`` of the
    articulation's arrays), then the torque guard: the motor's drive target ``request`` and the
    guarded target ``out``. ``constants[k, i]``: :data:`HandMotorV2._CONSTANTS` k."""
    n, i = wp.tid()
    j = joints[i]
    stiffness = constants[0, i]
    budget = constants[1, i]
    kp64 = constants[2, i]
    damping = constants[3, i]
    spring_dt = constants[4, i]
    den = constants[5, i]
    speed_limit = constants[6, i]
    losses = constants[7, i]
    inertia = constants[8, i]
    ff = constants[9, i]
    qn = F64(q[n, j])
    qdn = F64(qd[n, j])
    s = shaft[n, i]
    w = speed[n, i]
    t = target[n, i]
    zero = F64(0.0)
    error = t - s
    tau = wp.clamp(stiffness * error, -budget, budget)
    d = zero
    if tau > zero:
        d = F64(1.0)
    elif tau < zero:
        d = F64(-1.0)
    torque = wp.abs(tau)
    spring = d * kp64 * (s - qn)  # load against the motion
    credit = wp.min(d * qdn, wp.max(d * w, zero))  # joint speed, at most the shaft's own
    loaded = (torque - spring + (damping + spring_dt) * credit) / den
    free = speed_limit
    if flags[0, i] == 0:  # losses > 0
        free = wp.min(speed_limit, torque / losses)
    v = wp.min(wp.min(loaded, free), wp.abs(error) / dt)
    if flags[1, i] != 0:  # shaft_inertia > 0: spin-up limit
        spin_up = wp.max(d * w, zero) + dt * wp.max(torque - wp.max(spring, zero), zero) / inertia
        v = wp.min(v, spin_up)
    if spring >= torque:  # budget spent, or no torque: self-locked
        v = zero
    else:
        v = wp.max(v, zero)
    new = s + d * v * dt
    new = wp.min(wp.max(new, wp.min(s, t)), wp.max(s, t))  # never backwards, never past the target
    w = (new - s) / dt
    shaft[n, i] = new
    speed[n, i] = w
    drive = wp.float32(new + ff * w)
    request[n, i] = drive
    # the torque guard (arm._guard_kernel)
    guard = cap[n, j] - margin
    torque32 = kp[n, j] * (drive - q[n, j]) - kd[n, j] * qd[n, j]
    if wp.abs(torque32) > guard:
        drive = q[n, j] + (kd[n, j] * qd[n, j] + wp.clamp(torque32, -guard, guard)) / kp[n, j]
    out[n, i] = drive


class HandMotorV2:
    """The motor model ``geared-shaft-v2`` for N hands of K shafts each, on any torch device:
    the shafts advance every physics step (:meth:`step`, fused with the torque guard in one Warp
    kernel), toward the targets of the latest decision (:meth:`decide`).

    ``q`` (N, K) is the hands' measured joint positions; ``kp``, ``lower`` and ``upper`` are the
    joints' drive stiffness and position limits (K values each, the same for every hand: a task
    that randomizes the hand's drive stiffness per environment changes the guard's Kp but not
    the motor's); ``motor`` holds the motor's constants (``linker_sim_isaac.assets.motor``: each one
    value or one per shaft, ``shaft_inertia`` optional); ``physics_dt`` is the physics step [s].
    The state, :attr:`shaft`, :attr:`speed` and :attr:`target` (N, K), is float64 and updated in
    place (fixed buffers: mutate them, never rebind them); the inputs are the engine's float32
    joint arrays, the drive targets float32. Matches linker-lab-dev's numpy reference
    ``motor_v2.py``.
    """

    _STATE = {"shaft": "shaft", "speed": "speed", "motor_target": "target"}
    """:meth:`HandAction.get_state` key -> attribute: the motor's state."""
    _CONSTANTS = ("motor_stiffness", "advancing_cap", "kp", "output_damping", "kp_dt", "denominator",
                  "speed_limit", "losses", "shaft_inertia", "feed_forward")
    """The rows of the kernel's per-shaft constants."""

    def __init__(self, q, kp, lower, upper, motor: dict, physics_dt: float):
        if q.ndim != 2:
            raise ValueError(f"geared-shaft-v2: q must be (N, K), got shape {tuple(q.shape)}")
        k = q.shape[-1]
        f64 = dict(device=q.device, dtype=torch.float64)

        def per_shaft(x):
            return torch.as_tensor(x, **f64).expand(k).clone()

        self.dt = float(physics_dt)
        self.kp, self.lower, self.upper = per_shaft(kp), per_shaft(lower), per_shaft(upper)
        inertia = motor.get("shaft_inertia")
        c = {key: per_shaft(motor[key]) for key in (
            "motor_stiffness", "advancing_cap", "output_damping", "viscosity", "passive_damping", "speed_limit")}
        c["shaft_inertia"] = per_shaft(0.0 if inertia is None else inertia)
        losses = c["viscosity"] + c["passive_damping"]

        def ok(x, positive=False):
            return bool((torch.isfinite(x) & ((x > 0) if positive else (x >= 0))).all())

        checks = {
            "physics_dt > 0": math.isfinite(self.dt) and self.dt > 0,
            "Kp > 0": ok(self.kp, positive=True),
            "lower <= upper": bool((torch.isfinite(self.lower) & torch.isfinite(self.upper)).all())
            and bool((self.lower <= self.upper).all()),
            **{f"{key} >= 0": ok(c[key]) for key in (
                "motor_stiffness", "advancing_cap", "output_damping", "viscosity", "speed_limit", "shaft_inertia")},
            "viscosity + passive_damping >= 0": ok(losses),
        }
        if bad := [name for name, good in checks.items() if not good]:
            raise ValueError(f"geared-shaft-v2: invalid constants (each finite and): {bad}")
        self.constants = c
        kp_dt = self.kp * self.dt
        lossless, has_inertia = losses == 0, c["shaft_inertia"] > 0
        rows = {
            "motor_stiffness": c["motor_stiffness"], "advancing_cap": c["advancing_cap"], "kp": self.kp,
            "output_damping": c["output_damping"], "kp_dt": kp_dt,
            "denominator": c["viscosity"] + c["output_damping"] + kp_dt,
            "speed_limit": c["speed_limit"], "losses": torch.where(lossless, 1.0, losses),
            "shaft_inertia": torch.where(has_inertia, c["shaft_inertia"], 1.0),
            "feed_forward": c["output_damping"] / self.kp,
        }
        self._constants = torch.stack([rows[name] for name in self._CONSTANTS]).contiguous()
        self._flags = torch.stack((lossless, has_inertia)).to(torch.int32).contiguous()
        self.shaft = torch.zeros(q.shape, **f64)
        self.speed = torch.zeros(q.shape, **f64)
        self.target = torch.zeros(q.shape, **f64)
        self.request = torch.zeros(q.shape, device=q.device, dtype=torch.float32)
        """The drive targets of the latest :meth:`step` before the torque guard."""
        self._launch, self._key, self._arrays, self._state_arrays = None, None, None, None
        wp.init()  # step() views torch tensors as Warp arrays (a no-op once Warp is initialized)
        self.reset(q)

    def reset(self, q, rows=slice(None)):
        """The selected hands (rows of ``q``, (N, K)): shaft at the measured joint position
        clamped into the range, at rest, target = shaft."""
        shaft = torch.minimum(torch.maximum(q[rows].double(), self.lower), self.upper)
        self.shaft[rows] = shaft
        self.speed[rows] = 0.0
        self.target[rows] = shaft

    def decide(self, target):
        """Once per decision: the shaft targets (N, K) [rad], clamped into the joint range; a
        non-finite value keeps that shaft's previous target."""
        target = target.to(self.target.device).double()
        finite = torch.isfinite(target)
        clamped = torch.minimum(torch.maximum(torch.where(finite, target, 0.0), self.lower), self.upper)
        self.target.copy_(torch.where(finite, clamped, self.target))

    def step(self, q, qd, kp, kd, cap, joints, out, margin: float = arm.TORQUE_GUARD_MARGIN):
        """One physics step: advance every shaft (in place) and write the guarded drive targets
        into ``out`` (N, K, float32); return ``out``.

        ``q``, ``qd`` (the measured joint state at the start of the step), ``kp``, ``kd`` and
        ``cap`` (the drives' gains and force limits, for the guard) are the articulation's
        float32 arrays (N, J), Warp arrays or torch tensors; ``joints`` (K, int32 tensor)
        selects the driven columns. The launch is recorded once and replayed while every array
        (and the motor's state) is the same buffer with the same shape, strides and type; the
        arrays are checked when it is recorded."""
        arrays = [x if isinstance(x, wp.array) else wp.from_torch(x) for x in (q, qd, kp, kd, cap)]
        mine = (self.shaft, self.speed, self.target, self.request, out, joints)
        key = (
            *((a.ptr, a.shape, a.strides, a.dtype) for a in arrays),
            *((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype) for t in mine),
            float(margin),
        )
        if key != self._key:
            self._check(arrays, joints, out)
            wp.init()
            device = wp.device_from_torch(self.shaft.device)
            self._arrays = [*arrays, wp.from_torch(joints), wp.from_torch(self._constants), wp.from_torch(self._flags),
                            self.dt, float(margin)]
            state = [wp.from_torch(x) for x in (self.shaft, self.speed, self.target, self.request, out)]
            self._launch = wp.launch(_motor_v2_kernel, dim=self.shaft.shape, inputs=self._arrays, outputs=state,
                                     device=device, record_cmd=True)
            self._state_arrays, self._key = state, key
        stream = wp.stream_from_torch(self.shaft.device) if self.shaft.is_cuda else None
        self._launch.launch(stream=stream)
        return out

    def _check(self, arrays, joints, out):
        """The arrays a launch is recorded on fit the motor: (N, J) float32 with J > every
        driven column, ``joints`` (K,) int32, ``out`` (N, K) float32."""
        n, k = self.shaft.shape
        if tuple(joints.shape) != (k,) or joints.dtype != torch.int32:
            raise ValueError(f"geared-shaft-v2: joints must be ({k},) int32, got {tuple(joints.shape)} {joints.dtype}")
        if tuple(out.shape) != (n, k) or out.dtype != torch.float32:
            raise ValueError(f"geared-shaft-v2: out must be ({n}, {k}) float32, got {tuple(out.shape)} {out.dtype}")
        columns = int(joints.max()) + 1 if k else 0
        if k and int(joints.min()) < 0:
            raise ValueError("geared-shaft-v2: negative joint column")
        for name, a in zip(("q", "qd", "kp", "kd", "cap"), arrays):
            if a.ndim != 2 or a.shape[0] != n or a.shape[1] < columns or a.dtype != wp.float32:
                raise ValueError(
                    f"geared-shaft-v2: {name} must be ({n}, >= {columns}) float32, got {tuple(a.shape)} {a.dtype}"
                )


class HandAction(ActionTerm):
    """A shaft target per driven joint per decision for one hand, through the motor model its
    ``motor.yaml`` names (:class:`HandMotorV2` for ``geared-shaft-v2``, :class:`HandMotor` for
    ``geared-shaft-v1``): the O6's six, the O30's 20 (``cfg.motor["shafts"]``).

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
        model = cfg.motor.get("model", "geared-shaft-v1")
        q, kp = data.joint_pos.torch[:, self._joint_ids], data.joint_stiffness.torch[0, self._joint_ids]
        if model == "geared-shaft-v2":
            self.motor = HandMotorV2(q, kp, self._lower, self._upper, cfg.motor, physics_dt=env.physics_dt)
        elif model == "geared-shaft-v1":
            self.motor = HandMotor(
                q, kp, self._lower, self._upper, cfg.motor,
                steps_per_decision=env.cfg.decimation, decision_dt=env.step_dt,
            )
        else:
            raise ValueError(f"HandAction: unknown motor model {model!r}")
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
        finite = torch.isfinite(actions)
        torch.where(finite, target, self._target, out=self._target)
        if isinstance(self.motor, HandMotorV2):  # non-finite: the motor keeps its own (float64) target
            self.motor.decide(torch.where(finite, target, torch.nan))
        else:
            self.motor.decide(self._asset.data.joint_pos.torch[:, self._joint_ids], self._target)

    def apply_actions(self):
        data = self._asset.data
        if isinstance(self.motor, HandMotorV2):  # the motor's step and the guard, one kernel
            self.motor.step(
                data.joint_pos.warp, data.joint_vel.warp, data.joint_stiffness.warp, data.joint_damping.warp,
                data.joint_effort_limits.warp, self._guard_joints, out=self._guarded,
            )
            self._asset.set_joint_position_target_index(target=self._guarded, joint_ids=self._joint_ids)
            return
        arm.torque_guard(
            self.motor.step_target(), data.joint_pos.warp, data.joint_vel.warp, data.joint_stiffness.warp,
            data.joint_damping.warp, data.joint_effort_limits.warp, self._guard_joints, out=self._guarded,
        )
        self._asset.set_joint_position_target_index(target=self._guarded, joint_ids=self._joint_ids)

    def get_state(self) -> dict:
        """Everything this term carries from one decision to the next (copies): the last
        command, the shaft targets in effect, the guarded drive targets and the motor's state."""
        tensors = {"raw": self._raw, "target": self._target, "guarded": self._guarded}
        tensors.update({key: getattr(self.motor, name) for key, name in self.motor._STATE.items()})
        state = {k: v.clone() for k, v in tensors.items()}
        if isinstance(self.motor, HandMotor):
            state["step_index"] = self.motor.step_index
        return state

    def set_state(self, state: dict) -> None:
        """Restore what :meth:`get_state` returned, copied into this term's own tensors. Raises
        ``ValueError`` before changing anything if the keys, shapes or dtypes differ."""
        arm.check_state(self.get_state(), state, type(self).__name__)
        tensors = {"raw": self._raw, "target": self._target, "guarded": self._guarded}
        tensors.update({key: getattr(self.motor, name) for key, name in self.motor._STATE.items()})
        for key, tensor in tensors.items():
            tensor.copy_(state[key])
        if isinstance(self.motor, HandMotor):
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

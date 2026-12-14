# Copied verbatim from linker-lab-dev acceptance/o30/motor_v2.py (the numpy reference of geared-shaft-v2);
# tests/test_motor_v2.py checks linker_sim_isaac.hand.HandMotorV2 against it. Do not edit here.
"""geared-shaft-v2: numpy reference of the self-locking geared-shaft hand motor, updated every physics step.

The spec is motor_v2.md (next to this file); porting notes are in motor_v2_porting.md. Every operation is
elementwise over arrays of shape (..., K): any number of environments, K shafts.

    motor = HandMotorV2(q0, kp, lower, upper, constants, physics_dt)
    motor.decide(target)          # once per decision (60 Hz): the commanded shaft targets
    ctrl = motor.step(q, qd)      # every physics step, before mj_step: the drive's position target
    ctrl = torque_guard(ctrl, q, qd, ...)   # unchanged from v1 (linker-sim-mujoco arm.py:391-409)
    motor.reset(q, rows)          # (partial) reset

`constants` holds motor.yaml's values (scalar or one per shaft) plus the derived ``passive_damping``:
motor_stiffness, advancing_cap, output_damping, viscosity, passive_damping, speed_limit and the optional
shaft_inertia (absent or 0: no spin-up limit).

Precision: the state (shaft, speed, target) is float64 and is updated in place (fixed buffers, as recorded
Warp launches and CUDA graphs need); inputs are used at the precision given (our products pass the engine's
float32 q, qd and targets); the returned drive target is float32, as the engine holds it.
"""

from __future__ import annotations

import numpy as np

MOTOR_MODEL = "geared-shaft-v2"
F32 = np.float32


class HandMotorV2:
    def __init__(self, q, kp, lower, upper, motor: dict, physics_dt: float):
        q = np.asarray(q, np.float64)
        k = q.shape[-1]
        per_shaft = lambda x: np.array(np.broadcast_to(np.asarray(x, np.float64), (k,)))  # noqa: E731
        self.dt = float(physics_dt)
        self.kp, self.lower, self.upper = per_shaft(kp), per_shaft(lower), per_shaft(upper)
        self.motor_stiffness = per_shaft(motor["motor_stiffness"])
        self.advancing_cap = per_shaft(motor["advancing_cap"])
        self.output_damping = per_shaft(motor["output_damping"])
        self.viscosity = per_shaft(motor["viscosity"])
        self.passive_damping = per_shaft(motor["passive_damping"])
        self.speed_limit = per_shaft(motor["speed_limit"])
        self.shaft_inertia = per_shaft(motor.get("shaft_inertia", 0.0))
        losses = self.viscosity + self.passive_damping
        checks = {
            "physics_dt > 0": self.dt > 0,
            "Kp > 0": (self.kp > 0).all(),
            "lower <= upper": (self.lower <= self.upper).all(),
            "motor_stiffness >= 0": (self.motor_stiffness >= 0).all(),
            "advancing_cap >= 0": (self.advancing_cap >= 0).all(),
            "output_damping >= 0": (self.output_damping >= 0).all(),
            "viscosity >= 0": (self.viscosity >= 0).all(),
            "viscosity + passive_damping >= 0": (losses >= 0).all(),
            "speed_limit >= 0": (self.speed_limit >= 0).all(),
            "shaft_inertia >= 0": (self.shaft_inertia >= 0).all(),
        }
        bad = [name for name, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"geared-shaft-v2: invalid constants: {bad}")
        # per-shaft step constants
        self._spring_dt = self.kp * self.dt                                      # Kp·dt
        self._den = self.viscosity + self.output_damping + self._spring_dt      # c + D + Kp·dt  (> 0)
        self._lossless = losses == 0                                             # free speed = speed_limit
        self._losses = np.where(self._lossless, 1.0, losses)
        self._has_inertia = self.shaft_inertia > 0
        self._inertia = np.where(self._has_inertia, self.shaft_inertia, 1.0)
        self._ff = self.output_damping / self.kp                                 # D / Kp
        # state (float64, updated in place)
        self.shaft = np.zeros(q.shape)
        self.speed = np.zeros(q.shape)
        self.target = np.zeros(q.shape)
        self.reset(q)

    def reset(self, q, rows=slice(None)):
        """The selected rows (environments): shaft at the measured joint position clamped into the range,
        at rest, target = shaft. `q` has the full state shape."""
        q = np.asarray(q, np.float64)
        shaft = np.minimum(np.maximum(q, self.lower), self.upper)
        self.shaft[rows] = shaft[rows]
        self.speed[rows] = 0.0
        self.target[rows] = shaft[rows]

    def decide(self, target):
        """Once per decision: the shaft targets, clamped into the joint range; a non-finite value keeps the
        previous target of that shaft."""
        t = np.asarray(target, np.float64)
        finite = np.isfinite(t)
        clamped = np.minimum(np.maximum(np.where(finite, t, 0.0), self.lower), self.upper)
        self.target[...] = np.where(finite, clamped, self.target)

    def step(self, q, qd):
        """One physics step: advance every shaft (in place); return the drive position targets (float32).
        q, qd: the driven joints' measured positions and velocities at the start of the step."""
        q = np.asarray(q, np.float64)
        qd = np.asarray(qd, np.float64)
        s, w, t, dt = self.shaft, self.speed, self.target, self.dt
        error = t - s
        tau = np.clip(self.motor_stiffness * error, -self.advancing_cap, self.advancing_cap)
        d = np.sign(tau)                                                   # sign(0) = 0
        torque = np.abs(tau)
        spring = d * self.kp * (s - q)                                     # load against the motion [N·m]
        credit = np.minimum(d * qd, np.maximum(d * w, 0.0))                # joint speed, at most the shaft's own
        loaded = (torque - spring + (self.output_damping + self._spring_dt) * credit) / self._den
        free = np.where(self._lossless, self.speed_limit, np.minimum(self.speed_limit, torque / self._losses))
        spin_up = np.where(self._has_inertia,
                           np.maximum(d * w, 0.0) + dt * np.maximum(torque - np.maximum(spring, 0.0), 0.0) / self._inertia,
                           np.inf)
        speed = np.minimum(np.minimum(loaded, free), np.minimum(spin_up, np.abs(error) / dt))
        speed = np.where(spring >= torque, 0.0, np.maximum(speed, 0.0))  # budget spent (or no torque): locked
        new = s + d * speed * dt
        new = np.minimum(np.maximum(new, np.minimum(s, t)), np.maximum(s, t))  # never past the target
        w[...] = (new - s) / dt
        s[...] = new
        return (s + self._ff * w).astype(F32)

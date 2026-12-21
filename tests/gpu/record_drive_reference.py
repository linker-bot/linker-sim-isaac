"""Record ``tests/data/drive_reference.npz`` with linker-sim-isaac's own action terms.

    DISPLAY=:1 python tests/gpu/record_drive_reference.py tests/data/drive_reference.npz

linker-lab-dev's ``acceptance/drive_reference/record_v1.py`` (which recorded the file for the
hand motor ``geared-shaft-v1``), ported to linker-sim-isaac and to whichever motor model LW-v0's
``motor.yaml`` names; the script is unchanged: 2 environments for 6 s; arm sinusoids about home
and a 0.1 rad J1 step at 2 s that drives the arm into its torque guard, then holding; the hand
closing so the thumb loads against the index, opening, pinching, opposing the thumb, and from
3 s closing again and pressing thumb against index (from LW-v0 2.3.0 on, the motor stalls below the
hand's guard). The arms
take Hermite points with velocities (``stream="points_velocity"``, no interpolation, no limits).

Per physics step and side: the measured joint state the guards read, the arm reference
(q_ref, v_ref), the arm's requested and written targets, the hand motor's requested (before
the guard) and written targets; per decision: the commands and the hand's measured positions
at the decision. Constants: the drives' gains and force limits and the hand's joint range, as
the engine holds them (float32), so the CPU test replays without the engine; and the motor
model recorded (``hand_motor_model``).
"""

import sys

import gymnasium as gym
import numpy as np
import torch

from linker_sim_isaac import arm, hand, workstation  # workstation bootstraps the engine

NUM_ENVS = 2
SECONDS = 6.0
DECISION_HZ = 60

AMPLITUDE = np.array([0.12, 0.08, 0.12, 0.08, 0.12, 0.06, 0.15])  # rad
FREQUENCY = 0.6  # Hz
STEP_AT = 2.0  # s
STEP = 0.1  # rad, joint 1
HAND_SCRIPT = [
    (0.0, None),  # home
    (0.25, (0.45, 1.2, 1.45, 1.45, 1.45, 1.45)),  # close: the thumb meets the index
    (1.25, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),  # open
    (1.9, (0.37, 1.04, 0.85, 0.0, 0.0, 0.0)),  # pinch
    (2.6, (0.0, 1.04, 0.0, 0.0, 0.0, 0.0)),  # thumb oppose
    (3.0, (0.45, 1.2, 1.45, 1.45, 1.45, 1.45)),  # close and keep pressing
]
PRESS_FROM = 3.0  # s: the pressing phase, where engines part (contact decides the thumb's position)

STEP_FIELDS = ("arm_q", "arm_qd", "arm_q_ref", "arm_v_ref", "arm_request", "arm_target", "arm_guard",
               "hand_q", "hand_qd", "hand_request", "hand_target", "hand_guard")
DECISION_FIELDS = ("arm_endpoint_q", "arm_endpoint_v", "hand_command", "hand_q_at_decision")
RECORD = {f: {s: [] for s in workstation.SIDES} for f in STEP_FIELDS + DECISION_FIELDS}


def keep(name, side, value):
    RECORD[name][side].append(value.detach().cpu().numpy().copy())


def arm_endpoint(home, k, env):
    t = k / DECISION_HZ
    t_motion = min(t, STEP_AT)
    phase = np.arange(7) * 0.7 + env * 1.3
    w = 2 * np.pi * FREQUENCY
    q = home + AMPLITUDE * (np.sin(w * t_motion + phase) - np.sin(phase))
    v = AMPLITUDE * w * np.cos(w * t + phase) if t < STEP_AT else np.zeros(7)
    if t >= STEP_AT:
        q = q.copy()
        q[0] += STEP if home[0] < 0 else -STEP  # towards the body's centre line
    return q, v


def hand_command(home, k):
    t = k / DECISION_HZ
    current = home
    for start, target in HAND_SCRIPT:
        if t >= start:
            current = home if target is None else np.array(target)
    return current


class RecordingArm(arm.ArmAction):
    def process_actions(self, actions):
        super().process_actions(actions)
        keep("arm_endpoint_q", self.cfg.asset_name, actions[:, :7].double())
        keep("arm_endpoint_v", self.cfg.asset_name, actions[:, 7:].double())

    def apply_actions(self):
        data, side = self._asset.data, self.cfg.asset_name
        keep("arm_q", side, data.joint_pos.torch[:, self._joint_ids])
        keep("arm_qd", side, data.joint_vel.torch[:, self._joint_ids])
        super().apply_actions()
        q_ref, v_ref = self.reference
        request = self._requested[min(self._step, self._steps) - 1]
        keep("arm_q_ref", side, q_ref)
        keep("arm_v_ref", side, v_ref)
        keep("arm_request", side, request)
        keep("arm_target", side, self._target)
        keep("arm_guard", side, self._target != request)


class RecordingHand(hand.HandAction):
    def process_actions(self, actions):
        side = self.cfg.asset_name
        keep("hand_command", side, actions)
        keep("hand_q_at_decision", side, self._asset.data.joint_pos.torch[:, self._joint_ids])
        super().process_actions(actions)

    def apply_actions(self):
        data, side = self._asset.data, self.cfg.asset_name
        keep("hand_q", side, data.joint_pos.torch[:, self._joint_ids])
        keep("hand_qd", side, data.joint_vel.torch[:, self._joint_ids])
        super().apply_actions()
        motor = self.motor
        if isinstance(motor, hand.HandMotorV2):
            request = motor.request
        else:
            request = motor.targets[min(motor.step_index, motor.steps) - 1]
        keep("hand_request", side, request)
        keep("hand_target", side, self._guarded)
        keep("hand_guard", side, self._guarded != request)


def main(out):
    from isaaclab.app import launch_simulation  # after linker_sim_isaac.workstation

    cfg = workstation.LWv0EnvCfg()
    cfg.scene.num_envs = NUM_ENVS
    for side in workstation.SIDES:
        a = workstation.arm_action_cfg(side, interpolation=False, stream="points_velocity", limits=None)
        a.class_type = RecordingArm
        h = workstation.hand_action_cfg(side)
        h.class_type = RecordingHand
        setattr(cfg.actions, f"{side}_arm", a)
        setattr(cfg.actions, f"{side}_hand", h)
    constants = {}
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make("Linker-LW-v0", cfg=cfg).unwrapped
        env.reset()
        for f in RECORD.values():  # the reset's own calls are not part of the recording
            for rows in f.values():
                rows.clear()
        home = {}
        for side in workstation.SIDES:
            robot = env.scene[side]
            data = robot.data
            ids = {p: robot.find_joints(list(n), preserve_order=True)[0]
                   for p, n in (("arm", workstation.ARM_JOINTS[side]), ("hand", workstation.HAND_JOINTS[side]))}
            default = data.default_joint_pos.torch[0].cpu().numpy().astype(np.float64)
            home[side] = (default[ids["arm"]], default[ids["hand"]])
            for part, j in ids.items():
                c = {"kp": data.joint_stiffness.torch[0, j], "kd": data.joint_damping.torch[0, j],
                     "cap": data.joint_effort_limits.torch[0, j]}
                if part == "hand":
                    limits = data.joint_pos_limits.torch[0, j]
                    c["lower"], c["upper"] = limits[:, 0], limits[:, 1]
                for k, v in c.items():
                    v = v.cpu().numpy()
                    if f"{part}_{k}" in constants:
                        assert np.array_equal(constants[f"{part}_{k}"], v), f"{part}_{k} differs between sides"
                    constants[f"{part}_{k}"] = v
        decisions = round(SECONDS * DECISION_HZ)
        for k in range(1, decisions + 1):
            parts = []
            for side in workstation.SIDES:
                rows = [arm_endpoint(home[side][0], k, e) for e in range(NUM_ENVS)]
                parts.append(torch.tensor(np.stack([np.concatenate(r) for r in rows]), device=env.device))
            for side in workstation.SIDES:
                parts.append(torch.tensor(np.tile(hand_command(home[side][1], k), (NUM_ENVS, 1)), device=env.device))
            env.step(torch.cat(parts, dim=-1).float())
        env.close()

    data = {"physics_hz": 480, "decision_hz": DECISION_HZ, "press_from_step": round(PRESS_FROM * 480)}
    data["hand_motor_model"] = np.array(cfg.actions.left_hand.motor["model"])
    for name, sides in RECORD.items():
        for side, rows in sides.items():
            data[f"{side}/{name}"] = np.stack(rows, axis=1)  # (envs, time, joints)
    data.update(constants)
    data["arm_guard_torque"] = (constants["arm_cap"] - arm.TORQUE_GUARD_MARGIN).astype(np.float64)
    for side in workstation.SIDES:
        data[f"{side}/arm_joint_names"] = np.array(workstation.ARM_JOINTS[side])
        data[f"{side}/hand_joint_names"] = np.array(workstation.HAND_JOINTS[side])
    np.savez_compressed(out, **data)
    print("wrote", out, {k: v.shape for k, v in data.items() if hasattr(v, "shape") and v.ndim == 3})
    print("constants", {k: np.round(v, 6).tolist() for k, v in constants.items()})
    for part in ("arm", "hand"):
        print(f"{part} guard-active steps", {s: data[f"{s}/{part}_guard"].any(-1).sum(-1).tolist() for s in workstation.SIDES})
        print(f"{part} peak |request torque| over cap:", {
            s: float(np.max(np.abs(constants[f"{part}_kp"] * (data[f"{s}/{part}_request"] - data[f"{s}/{part}_q"])
                                   - constants[f"{part}_kd"] * data[f"{s}/{part}_qd"]) / constants[f"{part}_cap"]))
            for s in workstation.SIDES})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "drive_reference.npz")

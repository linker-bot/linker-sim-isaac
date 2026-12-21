"""The arm and hand drive code reproduces the recorded reference trajectories (CPU).

``tests/data/drive_reference.npz`` was recorded on the GPU in the LW-v0 environment
(2 environments, 6 s, both arms and hands) with this repository's ``ArmAction`` and
``HandAction`` (``tests/gpu/record_drive_reference.py``; hand motor ``geared-shaft-v2``,
``hand_motor_model`` in the file; the O6's joints with solimplimit 0.95). The script: arm
joints following sinusoids near home as Hermite points with velocities, then a 0.1 rad step
of J1 that drives the PD torque into the arm's torque guard; the hands closing (the thumb
loads against the index finger), opening, pinching, opposing the thumb, then closing again
and pressing (under LW-v0 2.0.0's physics the thumb-yaw drive reached the hand's torque guard;
from 2.3.0 on the motor stalls at 35 % of it).

Per physics step it holds what the drives read (measured joint positions and velocities)
and wrote (the arm reference, the requested and the guarded position targets of both); the
drives' gains and force limits as the engine holds them. Feeding the recorded inputs to the
code must give the recorded outputs.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from linker_sim_isaac import arm, assets
from linker_sim_isaac.hand import HandMotor, HandMotorV2

REFERENCE = np.load(Path(__file__).with_name("data") / "drive_reference.npz")
SIDES = ("left", "right")
STEPS = 8
DECISION_DT = 1 / 60


def ref(side, name):
    return torch.from_numpy(REFERENCE[f"{side}/{name}"])


@pytest.mark.parametrize("side", SIDES)
def test_hermite_stream_reproduces_the_arm_reference(side):
    points_q, points_v = ref(side, "arm_endpoint_q"), ref(side, "arm_endpoint_v")
    q_ref, v_ref = ref(side, "arm_q_ref"), ref(side, "arm_v_ref")
    u = torch.arange(1, STEPS + 1, dtype=torch.float64)[:, None] / STEPS
    q0 = ref(side, "arm_q")[:, 0].double()  # the reset state
    v0 = torch.zeros_like(q0)
    for k in range(points_q.shape[1]):
        q, v = arm.hermite(q0, points_q[:, k], v0, points_v[:, k], u, DECISION_DT)
        # recorded on the GPU, whose fused multiply-adds round differently in the last bit
        torch.testing.assert_close(q, q_ref[:, k * STEPS : (k + 1) * STEPS], rtol=0, atol=1e-15)
        torch.testing.assert_close(v, v_ref[:, k * STEPS : (k + 1) * STEPS], rtol=0, atol=1e-15)
        q0, v0 = points_q[:, k], points_v[:, k]


@pytest.mark.parametrize("side", SIDES)
def test_servo_model_reproduces_the_arm_targets(side):
    kp = torch.from_numpy(REFERENCE["arm_kp"]).float().expand(2, 7).contiguous()
    kd = torch.from_numpy(REFERENCE["arm_kd"]).float().expand(2, 7).contiguous()
    cap = (torch.from_numpy(REFERENCE["arm_guard_torque"]).float() + arm.TORQUE_GUARD_MARGIN).expand(2, 7)
    cap, joints = cap.contiguous(), torch.arange(7, dtype=torch.int32)
    q_ref, v_ref = ref(side, "arm_q_ref"), ref(side, "arm_v_ref")
    q, qd, expected = ref(side, "arm_q"), ref(side, "arm_qd"), ref(side, "arm_target")
    requested = arm.feed_forward(q_ref, v_ref, kp[:, None], kd[:, None])
    targets = torch.stack(
        [
            arm.torque_guard(requested[:, t].contiguous(), q[:, t].contiguous(), qd[:, t].contiguous(), kp, kd, cap, joints)
            for t in range(q.shape[1])
        ],
        1,
    )
    torch.testing.assert_close(targets, expected, rtol=0, atol=0)
    assert ref(side, "arm_guard").any(), "the reference must exercise the torque guard"


V2 = assets.motor("left")["model"] == "geared-shaft-v2"
needs_v2 = pytest.mark.skipif(not V2, reason="the installed linker-lw-v0's O6 motor is not geared-shaft-v2")
REPLAY_ATOL = 1e-6
"""How far [rad] the CPU replay's float32 drive targets may be from the GPU's recording. The GPU
rounds float64 arithmetic its own way (fused multiply-adds), and a last-bit difference can flip a
float32 target by one unit in the last place (1.2e-7 rad near 1.6 rad) or a self-locking
decision by one step. Measured: 0 (x86_64 CPU against an RTX 4090)."""


@needs_v2
def test_the_reference_is_the_motor_lw_v0_runs():
    assert str(REFERENCE["hand_motor_model"]) == assets.motor("left")["model"] == "geared-shaft-v2"


@needs_v2
@pytest.mark.parametrize("side", SIDES)
def test_hand_motor_reproduces_the_hand_requests(side):
    """The recorded commands and measured joint states through HandMotorV2 on the CPU (the
    kernel fused with the guard, its launch recorded once on fixed buffers and replayed every
    step): the drive targets before and after the guard are the recorded ones, to
    :data:`REPLAY_ATOL`."""
    commands = ref(side, "hand_command")
    steps = REFERENCE[f"{side}/hand_q"].shape[1]
    motor = HandMotorV2(
        ref(side, "hand_q")[:, 0], REFERENCE["hand_kp"], REFERENCE["hand_lower"], REFERENCE["hand_upper"],
        assets.motor(side), physics_dt=1 / int(REFERENCE["physics_hz"]),
    )
    kp, kd, cap = (torch.from_numpy(REFERENCE[f"hand_{k}"]).expand(2, 6).contiguous() for k in ("kp", "kd", "cap"))
    joints, out = torch.arange(6, dtype=torch.int32), torch.zeros(2, 6)
    q, qd = torch.zeros(2, 6), torch.zeros(2, 6)  # the engine's buffers: fixed, rewritten every step
    requests, targets, launches = [], [], set()
    for t in range(steps):
        if t % STEPS == 0:
            motor.decide(commands[:, t // STEPS])
        q.copy_(ref(side, "hand_q")[:, t])
        qd.copy_(ref(side, "hand_qd")[:, t])
        motor.step(q, qd, kp, kd, cap, joints, out)
        launches.add(id(motor._launch))
        requests.append(motor.request.clone())
        targets.append(out.clone())
    assert len(launches) == 1  # recorded once, replayed every step
    for name, got in (("hand_request", requests), ("hand_target", targets)):
        torch.testing.assert_close(torch.stack(got, 1), ref(side, name), rtol=0, atol=REPLAY_ATOL)


@pytest.mark.parametrize("side", SIDES)
def test_torque_guard_reproduces_the_hand_targets(side):
    """The hand's drive targets are the motor's requests through the arm's torque guard."""
    kp, kd, cap = (torch.from_numpy(REFERENCE[f"hand_{k}"]).expand(2, 6).contiguous() for k in ("kp", "kd", "cap"))
    joints = torch.arange(6, dtype=torch.int32)
    q, qd, requested, expected = (ref(side, f"hand_{k}") for k in ("q", "qd", "request", "target"))
    targets = torch.stack(
        [
            arm.torque_guard(requested[:, t].contiguous(), q[:, t].contiguous(), qd[:, t].contiguous(), kp, kd, cap, joints)
            for t in range(q.shape[1])
        ],
        1,
    )
    torch.testing.assert_close(targets, expected, rtol=0, atol=0)
    # From LW-v0 2.3.0's physics on, the press stays below the hand's guard (at 35 % of its torque
    # limit): geared-shaft-v2's motor stalls first. The guard kernel is exercised by the arm's reference.
    assert not ref(side, "hand_guard").any()


def test_reference_gains_are_lw_v0s():
    """The recorded gains and force limits are the ones in LW-v0's files (the hand's drive
    damping is the MJCF ``kv``; the thumb yaw's passive damping is on the joint)."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(assets.path("left.xml")))
    for part, joints in (("hand", assets.motor("left")["shafts"]), ("arm", assets.controller("left")["joints"])):
        kp, kd, cap = [], [], []
        for name in joints:
            j = model.joint(name).id
            (u,) = [u for u in range(model.nu) if model.actuator_trnid[u, 0] == j]
            kp.append(model.actuator_gainprm[u][0])
            kd.append(-model.actuator_biasprm[u][2])
            cap.append(model.jnt_actfrcrange[j][1])
        np.testing.assert_allclose(REFERENCE[f"{part}_kp"], kp, rtol=1e-6)
        np.testing.assert_allclose(REFERENCE[f"{part}_kd"], kd, rtol=1e-6)
        np.testing.assert_allclose(REFERENCE[f"{part}_cap"], cap, rtol=1e-6)


# ---------------------------------------------------------------- geared-shaft-v1

V1 = np.load(Path(__file__).with_name("data") / "drive_reference_v1.npz")
"""The reference recorded with the hand motor ``geared-shaft-v1`` (LW-v0 0.6.0 / linker-lw-v0
1.0.0, whose ``hands/o6/motor.yaml`` is ``data/o6_motor_v1.yaml``), the same script: robot
files that name v1 still run it."""


@pytest.fixture
def v1_motor(monkeypatch):
    """LW-v0's hand motor read from linker-lw-v0 1.0.0's motor.yaml (geared-shaft-v1)."""
    import yaml

    data = yaml.safe_load((Path(__file__).with_name("data") / "o6_motor_v1.yaml").read_text())
    real = assets._data
    monkeypatch.setattr(assets, "_data", lambda name: data if name == "hands/o6/motor.yaml" else real(name))
    assets.motor.cache_clear()
    yield assets.motor
    assets.motor.cache_clear()


@pytest.mark.parametrize("side", SIDES)
def test_v1_hand_motor_reproduces_the_v1_hand_requests(side, v1_motor):
    motor_constants = v1_motor(side)
    assert motor_constants["model"] == "geared-shaft-v1" and "shaft_inertia" not in motor_constants
    commands = torch.from_numpy(V1[f"{side}/hand_command"])
    q_at_decision = torch.from_numpy(V1[f"{side}/hand_q_at_decision"])
    motor = HandMotor(
        torch.from_numpy(V1[f"{side}/hand_q"])[:, 0], V1["hand_kp"], V1["hand_lower"], V1["hand_upper"],
        motor_constants, steps_per_decision=STEPS, decision_dt=DECISION_DT,
    )
    targets = []
    for k in range(commands.shape[1]):
        motor.decide(q_at_decision[:, k], commands[:, k])
        targets += [motor.step_target() for _ in range(STEPS)]
    torch.testing.assert_close(torch.stack(targets, 1), torch.from_numpy(V1[f"{side}/hand_request"]), rtol=0, atol=0)


@pytest.mark.parametrize("side", SIDES)
def test_torque_guard_reproduces_the_v1_hand_targets(side):
    kp, kd, cap = (torch.from_numpy(V1[f"hand_{k}"]).expand(2, 6).contiguous() for k in ("kp", "kd", "cap"))
    q, qd, requested, expected = (torch.from_numpy(V1[f"{side}/hand_{k}"]) for k in ("q", "qd", "request", "target"))
    joints = torch.arange(6, dtype=torch.int32)
    targets = torch.stack(
        [
            arm.torque_guard(requested[:, t].contiguous(), q[:, t].contiguous(), qd[:, t].contiguous(), kp, kd, cap, joints)
            for t in range(q.shape[1])
        ],
        1,
    )
    torch.testing.assert_close(targets, expected, rtol=0, atol=0)

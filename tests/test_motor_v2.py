"""The hand motor ``geared-shaft-v2`` (CPU): linker_sim_isaac's fused Warp kernel against the numpy
reference (``tests/reference/motor_v2.py``, linker-lab-dev's ``motor_v2.py``) on the same inputs,
for both hands' constants; and the model's behaviour as ``tests/test_hand.py`` checks v1's
(the porting note's per-step version of those tests)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from linker_sim_isaac import arm, assets
from linker_sim_isaac.hand import HandMotorV2

DT = 1 / 480
STEPS = 8  # physics steps per decision
spec = importlib.util.spec_from_file_location("motor_v2", Path(__file__).with_name("reference") / "motor_v2.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def hand(assembly: str, side: str = "left") -> dict:
    """The hand's motor and its drives' gains, force limits and range as the engine holds them
    (float32), from the robot files."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(assets.path(f"{side}.xml", assembly)))
    motor = assets.motor(side, assembly)
    kp, kd, cap, lower, upper = [], [], [], [], []
    for shaft in motor["shafts"]:
        j = model.joint(shaft).id
        (u,) = [u for u in range(model.nu) if model.actuator_trnid[u, 0] == j]
        kp.append(model.actuator_gainprm[u][0])
        kd.append(-model.actuator_biasprm[u][2])
        cap.append(model.jnt_actfrcrange[j][1])
        lower.append(model.jnt_range[j][0])
        upper.append(model.jnt_range[j][1])
    f32 = lambda x: np.asarray(x, np.float32)  # noqa: E731
    return {"motor": motor, "kp": f32(kp), "kd": f32(kd), "cap": f32(cap), "lower": f32(lower), "upper": f32(upper)}


def port(h: dict, q) -> HandMotorV2:
    return HandMotorV2(torch.as_tensor(q), h["kp"], h["lower"], h["upper"], h["motor"], DT)


def step_port(motor: HandMotorV2, h: dict, q, qd) -> tuple[torch.Tensor, torch.Tensor]:
    n = q.shape[0]
    expand = lambda x: torch.as_tensor(x).expand(n, -1).contiguous()  # noqa: E731
    out = torch.zeros(q.shape, dtype=torch.float32)
    joints = torch.arange(q.shape[1], dtype=torch.int32)
    motor.step(torch.as_tensor(q), torch.as_tensor(qd), expand(h["kp"]), expand(h["kd"]), expand(h["cap"]), joints, out)
    return motor.request.clone(), out


def guard(request, q, qd, h):
    """The torque guard (linker_sim_isaac.arm), on the reference's drive targets."""
    n = q.shape[0]
    expand = lambda x: torch.as_tensor(x).expand(n, -1).contiguous()  # noqa: E731
    return arm.torque_guard(
        torch.as_tensor(request), torch.as_tensor(q), torch.as_tensor(qd), expand(h["kp"]), expand(h["kd"]),
        expand(h["cap"]), torch.arange(q.shape[1], dtype=torch.int32),
    )


@pytest.mark.parametrize("assembly", ["lw_v0", "lw_v0_o30"])
def test_the_port_matches_the_numpy_reference(assembly):
    """N environments, random targets every decision (some non-finite, some outside the range),
    a finger that follows the drive target with a lag, pushes and noise, so that the shafts run,
    stall, lock and reverse: the kernel's state, drive targets and guarded targets are the
    reference's to float tolerance (the reference's targets through the arm's torque guard)."""
    h = hand(assembly)
    if h["motor"]["model"] != "geared-shaft-v2":
        pytest.skip(f"{assembly}'s motor is {h['motor']['model']}")
    rng = np.random.default_rng(7)
    n, k = 16, len(h["motor"]["shafts"])
    lower, upper = h["lower"].astype(np.float64), h["upper"].astype(np.float64)
    q = (lower + rng.uniform(0, 1, (n, k)) * (upper - lower)).astype(np.float32)
    qd = np.zeros((n, k), np.float32)
    ref = reference.HandMotorV2(q, h["kp"], h["lower"], h["upper"], h["motor"], DT)
    mine = port(h, q)
    worst = {"shaft": 0.0, "speed": 0.0, "target": 0.0, "request": 0.0, "out": 0.0}
    for decision in range(240):
        target = (lower - 0.2 + rng.uniform(0, 1, (n, k)) * (upper - lower + 0.4)).astype(np.float32)
        target[rng.uniform(size=(n, k)) < 0.05] = np.nan
        target[rng.uniform(size=(n, k)) < 0.02] = np.inf
        if decision % 3:  # hold the previous targets two decisions in three
            target[:] = np.nan
        ref.decide(target)
        mine.decide(torch.as_tensor(target))
        if decision == 120:  # a partial reset
            rows = np.array([1, 4, 9])
            ref.reset(q, rows)
            mine.reset(torch.as_tensor(q), torch.as_tensor(rows))
        push = rng.normal(0, 0.02, (n, k)) * (rng.uniform(size=(n, k)) < 0.2)
        for _ in range(STEPS):
            request_ref = ref.step(q, qd)
            out_ref = guard(request_ref, q, qd, h).numpy()
            request, out = step_port(mine, h, q, qd)
            for name, a, b in (
                ("shaft", ref.shaft, mine.shaft), ("speed", ref.speed, mine.speed), ("target", ref.target, mine.target),
                ("request", request_ref, request), ("out", out_ref, out),
            ):
                worst[name] = max(worst[name], float(np.abs(a - b.numpy()).max()))
            # the finger: a first-order lag toward the drive target, pushes and noise
            new = q + 0.25 * (out_ref - q) + (push / STEPS + rng.normal(0, 1e-4, (n, k)))
            new = np.clip(new, lower, upper).astype(np.float32)
            qd = ((new - q) / DT).astype(np.float32)
            q = new
    print(assembly, worst)
    assert worst["shaft"] < 1e-12 and worst["target"] < 1e-12, worst
    assert worst["speed"] < 1e-9, worst  # (shaft difference) / dt
    assert worst["request"] < 1e-6 and worst["out"] < 1e-5, worst  # float32 drive targets


# ------------------------------------------------- the model's behaviour (test_hand.py, per step)


def o6():
    h = hand("lw_v0")
    if h["motor"]["model"] != "geared-shaft-v2":
        pytest.skip(f"LW-v0's motor is {h['motor']['model']}")
    return h


def decide_and_step(motor, h, target, finger, decisions):
    """``decisions`` decisions of 8 steps; ``finger(shaft, step)`` gives the measured q (float32)
    from the shaft; q̇ is its finite difference. Returns the shafts after each decision."""
    shafts = []
    q_prev = finger(motor.shaft.clone(), 0)
    for k in range(decisions):
        motor.decide(torch.as_tensor(target))
        for i in range(STEPS):
            q = finger(motor.shaft.clone(), k * STEPS + i)
            qd = ((q - q_prev) / DT).float()
            step_port(motor, h, q, qd)
            q_prev = q
        shafts.append(motor.shaft[0].clone())
    return torch.stack(shafts)


def test_a_pushed_finger_does_not_move_its_shaft_back():
    h = o6()
    held = torch.tensor([[0.4, 1.0, 1.2, 1.2, 1.2, 1.2]])
    motor = port(h, held)
    motor.decide(held)
    pushes = torch.linspace(0, 0.5, 30)
    for push in pushes:
        for _ in range(STEPS):
            q = (held - push).clamp(min=0).float()
            request, _ = step_port(motor, h, q, torch.zeros_like(q))
    torch.testing.assert_close(motor.shaft, held.double(), rtol=0, atol=0)


def test_a_blocked_finger_stalls_and_never_backs_off():
    """Closing on an obstacle at 0.9 rad: the shaft never decreases, stops within one drive
    compliance of the budget (plus one step's travel) past it, creeps by at most 1e-12 rad
    between commands 150 and 200 as the spring approaches the budget, and is held exactly once
    the finger is pushed back (``spring >= T``)."""
    h = o6()
    target = torch.tensor([[0.0, 0.0, 1.5, 1.5, 1.5, 1.5]])
    motor = port(h, torch.zeros(1, 6))

    def finger(shaft, step):
        q = shaft.float().clamp(max=0.9)
        if step > 200 * STEPS:
            q = q - 0.002 * (step / STEPS - 200)
        return q

    shafts = decide_and_step(motor, h, target, finger, 300)[:, 2:]
    assert (shafts[1:] >= shafts[:-1]).all(), "a shaft moved away from its target"
    budget, kp = h["motor"]["advancing_cap"][2], float(h["kp"][2])
    v_free = min(h["motor"]["speed_limit"], budget / (h["motor"]["viscosity"][2] + h["motor"]["passive_damping"][2]))
    assert ((shafts[-1] > 0.9) & (shafts[-1] <= 0.9 + budget / kp + DT * v_free)).all()
    assert (shafts[199] - shafts[149]).abs().max() <= 1e-12
    torch.testing.assert_close(shafts[-1], shafts[201], rtol=0, atol=0)


def test_free_shafts_move_at_most_at_the_speed_limit_and_reach_the_target():
    h = o6()
    target = torch.tensor([[0.5, 1.3, 1.5, 1.5, 1.5, 1.5]])
    motor = port(h, torch.zeros(1, 6))
    motor.decide(target)
    limit = h["motor"]["speed_limit"]
    previous = motor.shaft.clone()
    for _ in range(1500 * STEPS):
        q = motor.shaft.float()
        step_port(motor, h, q, motor.speed.float())  # unloaded: the joint moves with the shaft
        assert ((motor.shaft - previous).abs() <= limit * DT + 1e-12).all()
        previous = motor.shaft.clone()
    # reached to the float32 resolution of the measured joint: a finger that is the shaft rounded
    # to float32 can stand a few 1e-8 rad ahead of it, which the spring reads as a load
    torch.testing.assert_close(motor.shaft, target.double().clamp(max=torch.as_tensor(h["upper"]).double()),
                               rtol=0, atol=1e-6)


def test_opening_under_load_moves_toward_the_target():
    h = o6()
    motor = port(h, torch.full((1, 6), 0.5))
    motor.decide(torch.zeros(1, 6))
    q = torch.full((1, 6), 0.45)
    step_port(motor, h, q, torch.zeros_like(q))
    assert (motor.shaft < 0.5).all()


def test_targets_are_clamped_into_the_joint_range_and_non_finite_ones_keep_the_previous():
    h = o6()
    motor = port(h, torch.zeros(1, 6))
    motor.decide(torch.full((1, 6), 9.0))
    torch.testing.assert_close(motor.target, torch.as_tensor(h["upper"]).double()[None], rtol=0, atol=0)
    motor.decide(torch.tensor([[float("nan"), float("inf"), -float("inf"), 0.3, -1.0, 0.2]]))
    expected = torch.as_tensor(h["upper"]).double().clone()  # NaN and ±inf keep the previous
    expected[[3, 4, 5]] = torch.tensor([0.3, float(h["lower"][4]), 0.2]).float().double()
    torch.testing.assert_close(motor.target[0], expected, rtol=0, atol=0)


def test_the_drive_target_is_the_shaft_plus_the_feed_forward_every_step():
    h = o6()
    motor = port(h, torch.zeros(1, 6))
    motor.decide(torch.full((1, 6), 1.0))
    ff = torch.tensor(h["motor"]["output_damping"]).double() / torch.as_tensor(h["kp"]).double()
    for _ in range(3 * STEPS):
        q = motor.shaft.float()
        request, _ = step_port(motor, h, q, torch.zeros_like(q))
        torch.testing.assert_close(request, (motor.shaft + ff * motor.speed).float(), rtol=0, atol=0)
    assert (motor.speed > 0).all()


def test_reset_rows_zero_the_speed_and_take_the_target_onto_the_shaft():
    h = o6()
    motor = port(h, torch.zeros(3, 6))
    motor.decide(torch.full((3, 6), 1.0))
    for _ in range(STEPS):
        q = motor.shaft.float()
        step_port(motor, h, q, torch.zeros_like(q))
    before = motor.shaft[1].clone()
    motor.reset(torch.full((3, 6), 0.2), torch.tensor([0, 2]))
    assert (motor.speed[[0, 2]] == 0).all() and (motor.speed[1] > 0).all()
    torch.testing.assert_close(motor.shaft[[0, 2]], torch.full((2, 6), 0.2).float().double().clamp(
        torch.as_tensor(h["lower"]).double(), torch.as_tensor(h["upper"]).double()), rtol=0, atol=0)
    assert torch.equal(motor.target[[0, 2]], motor.shaft[[0, 2]]) and torch.equal(motor.shaft[1], before)


def test_invalid_constants_are_refused():
    h = o6()
    bad = dict(h["motor"], shaft_inertia=-1.0)
    with pytest.raises(ValueError, match="shaft_inertia"):
        HandMotorV2(torch.zeros(1, 6), h["kp"], h["lower"], h["upper"], bad, DT)


@pytest.mark.parametrize("normalized", [False, True])
def test_action_non_finite_values_keep_the_motors_own_target(normalized):
    """HandAction on v2: a non-finite action keeps the shaft's float64 target (right after a
    reset that is the shaft itself, not its float32 rounding); finite ones are passed on."""
    from types import SimpleNamespace

    from linker_sim_isaac import hand as hand_module

    h = o6()
    q = torch.tensor([[0.1234567, 0.3, 0.2, 0.2, 0.2, 0.2]], dtype=torch.float64)
    motor = port(h, q)
    motor.reset(q)
    before = motor.target.clone()
    lower, upper = torch.as_tensor(h["lower"]), torch.as_tensor(h["upper"])
    action = SimpleNamespace(
        cfg=SimpleNamespace(normalized=normalized), _raw=torch.zeros(1, 6), _target=motor.shaft.float().clone(),
        _lower=lower, _upper=upper, motor=motor,
    )
    command = torch.tensor([[float("nan"), float("inf"), -float("inf"), 0.5, 0.0, 0.4]])
    hand_module.HandAction.process_actions(action, command)
    assert torch.equal(motor.target[0, :3], before[0, :3])
    finite = lower[3:] + (command[0, 3:] + 1) * 0.5 * (upper[3:] - lower[3:]) if normalized else command[0, 3:]
    torch.testing.assert_close(motor.target[0, 3:], finite.double().clamp(lower[3:].double(), upper[3:].double()))

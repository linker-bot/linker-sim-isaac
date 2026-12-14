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
    (float32), from the robot files; skips if the installed linker-lw-v0 has no such assembly.
    A hand whose installed motor is still geared-shaft-v1 gets v2's constants: the same, with the
    spec's fallback ``shaft_inertia = advancing_cap x 0.03 s / speed_limit`` (the O6's 0.15 / 0.09)."""
    import mujoco

    if not (assets.root(assembly) / f"{assembly}.xml").is_file():
        pytest.skip(f"the installed linker-lw-v0 has no {assembly}")
    model = mujoco.MjModel.from_xml_path(str(assets.path(f"{side}.xml", assembly)))
    motor = assets.motor(side, assembly)
    if motor["model"] != "geared-shaft-v2":
        cap, speed = np.asarray(motor["advancing_cap"]), np.asarray(motor["speed_limit"])
        inertia = np.broadcast_to(cap * 0.03 / speed, cap.shape)
        motor = {**motor, "model": "geared-shaft-v2", "shaft_inertia": tuple(float(v) for v in inertia)}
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


def compare(h: dict, seed: int = 7, decisions: int = 240, extra_columns: int = 0) -> tuple[dict, int, set]:
    """Run the reference and the port on the same inputs: N environments, random targets every
    decision (some non-finite, some outside the range), a finger that follows the drive target
    with a lag, pushes and noise, so that the shafts run, stall, lock and reverse, and a partial
    reset. The port reads the articulation's (N, J) arrays, J = K + ``extra_columns``, through a
    shuffled ``joints`` (the other columns hold other values), from fixed buffers rewritten every
    step, as the engine's. Returns the largest differences, how many drive targets the guard
    changed, and the launches the port made."""
    rng = np.random.default_rng(seed)
    n, k = 16, len(h["motor"]["shafts"])
    j = k + extra_columns
    columns = rng.permutation(j)[:k] if extra_columns else np.arange(k)
    lower, upper = h["lower"].astype(np.float64), h["upper"].astype(np.float64)
    q = (lower + rng.uniform(0, 1, (n, k)) * (upper - lower)).astype(np.float32)
    qd = np.zeros((n, k), np.float32)
    ref = reference.HandMotorV2(q, h["kp"], h["lower"], h["upper"], h["motor"], DT)
    mine = port(h, q)

    def wide(x, fill):  # an articulation array: the shafts' values in their columns, others elsewhere
        full = np.full((n, j), fill, np.float32)
        full[:, columns] = x
        return torch.from_numpy(full)

    kp, kd, cap = (wide(np.broadcast_to(h[x], (n, k)), v) for x, v in (("kp", 9e3), ("kd", 7.0), ("cap", 1e-3)))
    q_buf, qd_buf = wide(q, 3.0), wide(qd, -5.0)
    joints, out = torch.from_numpy(columns.astype(np.int32)), torch.zeros(n, k)
    worst = {"shaft": 0.0, "speed": 0.0, "target": 0.0, "request": 0.0, "out": 0.0}
    guarded, launches = 0, set()
    for decision in range(decisions):
        target = (lower - 0.2 + rng.uniform(0, 1, (n, k)) * (upper - lower + 0.4)).astype(np.float32)
        target[rng.uniform(size=(n, k)) < 0.05] = np.nan
        target[rng.uniform(size=(n, k)) < 0.02] = np.inf
        if decision % 3:  # hold the previous targets two decisions in three
            target[:] = np.nan
        ref.decide(target)
        mine.decide(torch.as_tensor(target))
        if decision == decisions // 2:  # a partial reset
            rows = np.array([1, 4, 9])
            ref.reset(q, rows)
            mine.reset(torch.as_tensor(q), torch.as_tensor(rows))
        push = rng.normal(0, 0.15, (n, k)) * (rng.uniform(size=(n, k)) < 0.2)  # some hard enough for the guard
        for _ in range(STEPS):
            request_ref = ref.step(q, qd)
            out_ref = guard(request_ref, q, qd, h).numpy()
            guarded += int((out_ref != request_ref).sum())
            q_buf[:, columns], qd_buf[:, columns] = torch.from_numpy(q), torch.from_numpy(qd)
            mine.step(q_buf, qd_buf, kp, kd, cap, joints, out)
            launches.add(id(mine._launch))
            for name, x, y in (
                ("shaft", ref.shaft, mine.shaft), ("speed", ref.speed, mine.speed), ("target", ref.target, mine.target),
                ("request", request_ref, mine.request), ("out", out_ref, out),
            ):
                worst[name] = max(worst[name], float(np.abs(x - y.numpy()).max()))
            # the finger: a first-order lag toward the drive target, pushes and noise
            new = q + 0.25 * (out_ref - q) + (push / STEPS + rng.normal(0, 1e-4, (n, k)))
            new = np.clip(new, lower, upper).astype(np.float32)
            qd = ((new - q) / DT).astype(np.float32)
            q = new
    return worst, guarded, launches


def assert_agree(worst):
    assert worst["shaft"] < 1e-12 and worst["target"] < 1e-12, worst
    assert worst["speed"] < 1e-9, worst  # (shaft difference) / dt
    assert worst["request"] < 1e-6 and worst["out"] < 1e-5, worst  # float32 drive targets


@pytest.mark.parametrize("assembly", ["lw_v0", "lw_v0_o30"])
def test_the_port_matches_the_numpy_reference(assembly):
    """The kernel's state, drive targets and guarded targets are the reference's (its targets
    through the arm's torque guard) to float tolerance, the guard firing often; the launch is
    recorded once and replayed (measured: every difference 0)."""
    worst, guarded, launches = compare(hand(assembly))
    print(assembly, worst, "guarded drive targets:", guarded)
    assert guarded > 100  # the guard fired, and the kernel's guard agreed
    assert len(launches) == 1
    assert_agree(worst)


@pytest.mark.parametrize("assembly", ["lw_v0", "lw_v0_o30"])
def test_the_kernel_reads_the_driven_columns_of_wider_arrays(assembly):
    """The articulation's arrays have more columns than the hand has shafts, in another order
    (``joints`` shuffled): the kernel reads and guards only the driven ones."""
    worst, guarded, _ = compare(hand(assembly), seed=11, decisions=90, extra_columns=7)
    assert guarded > 0
    assert_agree(worst)


@pytest.mark.parametrize(
    "change",
    [
        {"viscosity": 0.0, "passive_damping": 0.0},  # lossless: the free speed is the speed limit
        {"shaft_inertia": 0.0},  # massless: no spin-up limit
        {"shaft_inertia": None},
        {"advancing_cap": 0.0},  # no torque: every shaft locked
        {"motor_stiffness": 0.0},
        {"speed_limit": 0.0},
    ],
    ids=["lossless", "massless", "null-inertia", "zero-budget", "zero-stiffness", "zero-speed"],
)
def test_the_port_matches_the_reference_on_the_edges_of_the_domain(change):
    """The kernel's other branches (losses 0, no shaft inertia, no torque) against the
    reference on the O6's constants, changed for every shaft."""
    h = o6()
    h = {**h, "motor": {**h["motor"], **change}}
    if change.get("shaft_inertia", 1) is None:
        h["motor"].pop("shaft_inertia")  # absent: the reference's default
    worst, _, _ = compare(h, seed=3, decisions=60)
    assert_agree(worst)


# ------------------------------------------------- the model's behaviour (test_hand.py, per step)


def o6():
    return hand("lw_v0")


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


# ------------------------------------------------- the recorded launch and its checks


def buffers(h, n=2):
    k = len(h["motor"]["shafts"])
    expand = lambda x: torch.as_tensor(x).expand(n, -1).contiguous()  # noqa: E731
    return {
        "q": torch.zeros(n, k), "qd": torch.zeros(n, k), "kp": expand(h["kp"]), "kd": expand(h["kd"]),
        "cap": expand(h["cap"]), "joints": torch.arange(k, dtype=torch.int32), "out": torch.zeros(n, k),
    }


def test_the_launch_is_recorded_once_and_again_when_an_array_changes():
    h = o6()
    b = buffers(h)
    motor = port(h, b["q"])
    motor.decide(torch.full((2, 6), 1.0))
    motor.step(**b)
    first = motor._launch
    for _ in range(5):
        b["q"].copy_(motor.shaft.float())  # rewritten in place, as the engine does
        motor.step(**b)
    assert motor._launch is first
    replayed = motor.shaft.clone()
    # the same inputs through fresh buffers every step: a new launch each time, the same result
    fresh = port(h, torch.zeros(2, 6))
    fresh.decide(torch.full((2, 6), 1.0))
    q = torch.zeros(2, 6)
    for _ in range(6):
        fresh.step(**{**buffers(h), "q": q.clone()})
        q = fresh.shaft.float()
    assert torch.equal(fresh.shaft, replayed)
    other = torch.zeros(2, 6)
    motor.step(**{**b, "q": other})  # another buffer: recorded again
    assert motor._launch is not first


@pytest.mark.parametrize(
    "change, match",
    [
        ({"out": torch.zeros(2, 5)}, "out must be"),
        ({"out": torch.zeros(2, 6, dtype=torch.float64)}, "out must be"),
        ({"joints": torch.arange(6, dtype=torch.int64)}, "joints must be"),
        ({"joints": torch.arange(5, dtype=torch.int32)}, "joints must be"),
        ({"joints": torch.tensor([0, 1, 2, 3, 4, 9], dtype=torch.int32)}, "q must be"),
        ({"joints": torch.tensor([0, 1, 2, 3, 4, -1], dtype=torch.int32)}, "negative joint column"),
        ({"q": torch.zeros(3, 6)}, "q must be"),
        ({"kd": torch.zeros(2, 6, dtype=torch.float64)}, "kd must be"),
    ],
)
def test_arrays_that_do_not_fit_are_refused_before_a_launch(change, match):
    h = o6()
    b = buffers(h)
    motor = port(h, b["q"])
    with pytest.raises(ValueError, match=match):
        motor.step(**{**b, **change})
    assert motor._launch is None


@pytest.mark.parametrize(
    "change",
    [{"viscosity": float("nan")}, {"shaft_inertia": float("inf")}, {"speed_limit": float("inf")},
     {"advancing_cap": -1.0}, {"passive_damping": -100.0}],
)
def test_constants_outside_the_domain_are_refused(change):
    h = o6()
    with pytest.raises(ValueError, match="invalid constants"):
        HandMotorV2(torch.zeros(1, 6), h["kp"], h["lower"], h["upper"], {**h["motor"], **change}, DT)
    with pytest.raises(ValueError, match=r"\(N, K\)"):
        HandMotorV2(torch.zeros(6), h["kp"], h["lower"], h["upper"], h["motor"], DT)


# ------------------------------------------------- HandAction on geared-shaft-v2 (CPU)


class Field:
    """An articulation data field: ``.torch`` and a Warp view ``.warp`` of the same buffer."""

    def __init__(self, tensor):
        import warp as wp

        self.torch = tensor
        self.warp = wp.from_torch(tensor)


class Articulation:
    """What HandAction reads and writes of an Isaac Lab articulation, on the CPU: J = K + 3
    joints, the hand's in a shuffled order among them."""

    def __init__(self, h, n=3, seed=5):
        rng = np.random.default_rng(seed)
        k = len(h["motor"]["shafts"])
        self.columns = rng.permutation(k + 3)[:k]
        self.joint_names = [f"other{i}" for i in range(k + 3)]
        for name, column in zip(h["motor"]["shafts"], self.columns):
            self.joint_names[column] = name

        def wide(x, fill):
            full = torch.full((n, k + 3), fill, dtype=torch.float32)
            full[:, self.columns] = torch.as_tensor(np.array(np.broadcast_to(x, (n, k))), dtype=torch.float32)
            return full

        lower, upper = wide(h["lower"], -1.0), wide(h["upper"], 1.0)
        start = lower + 0.3 * (upper - lower)
        self.data = type("Data", (), {})()
        self.data.joint_pos = Field(start.clone())
        self.data.joint_vel = Field(torch.zeros_like(start))
        self.data.joint_stiffness = Field(wide(h["kp"], 1.0))
        self.data.joint_damping = Field(wide(h["kd"], 1.0))
        self.data.joint_effort_limits = Field(wide(h["cap"], 1.0))
        self.data.joint_pos_limits = Field(torch.stack((lower, upper), -1))
        self.written = []

    def find_joints(self, names, preserve_order=True):
        ids = [self.joint_names.index(n) for n in names]
        return ids, list(names)

    def set_joint_position_target_index(self, target, joint_ids):
        self.written.append((target.clone(), joint_ids.clone()))


def make_action(monkeypatch, motor, h, n=3, **options):
    from types import SimpleNamespace

    from isaaclab.managers import ActionTerm

    from linker_sim_isaac import hand as hand_module

    asset = Articulation(h, n)
    env = SimpleNamespace(num_envs=n, device="cpu", physics_dt=DT, step_dt=DT * STEPS, cfg=SimpleNamespace(decimation=STEPS))

    def init(self, cfg, env):
        self.cfg, self._env, self._asset = cfg, env, asset

    monkeypatch.setattr(ActionTerm, "__init__", init)
    cfg = hand_module.HandActionCfg(asset_name="left", joint_names=list(motor["shafts"]), motor=motor, **options)
    return hand_module.HandAction(cfg, env), asset


def test_hand_action_dispatches_on_the_motor_model(monkeypatch):
    from linker_sim_isaac.hand import HandMotor

    h = o6()
    action, _ = make_action(monkeypatch, h["motor"], h)
    assert isinstance(action.motor, HandMotorV2) and action.action_dim == 6
    v1 = {**h["motor"], "model": "geared-shaft-v1"}
    assert isinstance(make_action(monkeypatch, v1, h)[0].motor, HandMotor)
    with pytest.raises(ValueError, match="unknown motor model"):
        make_action(monkeypatch, {**h["motor"], "model": "geared-shaft-v9"}, h)


@pytest.mark.parametrize("assembly", ["lw_v0", "lw_v0_o30"])
def test_hand_action_lifecycle(monkeypatch, assembly):
    """Decisions and physics steps through HandAction: the guarded targets are written to the
    hand's columns every step, from one recorded launch; a partial reset puts those hands'
    shafts on their joints, at rest, targets on the shafts, and leaves the others; get_state and
    set_state round-trip into the same buffers, so the launch stays valid."""
    h = hand(assembly)
    action, asset = make_action(monkeypatch, h["motor"], h)
    k, data = action.action_dim, asset.data
    assert k == len(h["motor"]["shafts"])
    action.reset()
    action.process_actions(torch.as_tensor(np.broadcast_to(h["upper"], (3, k))).clone())
    for _ in range(STEPS):
        action.apply_actions()
        data.joint_pos.torch[:, asset.columns] = action.motor.request  # the joints follow
    launch = action.motor._launch
    assert len(asset.written) == STEPS and all(torch.equal(ids, action._joint_ids) for _, ids in asset.written)
    assert torch.equal(asset.written[-1][0], action._guarded) and (action.motor.speed > 0).any()
    state = action.get_state()
    pointers = {key: getattr(action.motor, name).data_ptr() for key, name in action.motor._STATE.items()}
    # a partial reset of hand 1
    moving = action.motor.shaft[[0, 2]].clone()
    data.joint_pos.torch[1, asset.columns] = torch.as_tensor(h["lower"])
    action.reset(torch.tensor([1]))
    assert (action.motor.speed[1] == 0).all() and torch.equal(action.motor.target[1], action.motor.shaft[1])
    assert torch.equal(action.motor.shaft[1], torch.as_tensor(h["lower"]).double())
    assert torch.equal(action.motor.shaft[[0, 2]], moving)
    assert torch.equal(action.processed_actions[1], action.motor.shaft[1].float())
    action.set_state(state)
    for key, value in state.items():
        assert torch.equal(action.get_state()[key], value)
    assert {key: getattr(action.motor, name).data_ptr() for key, name in action.motor._STATE.items()} == pointers
    action.apply_actions()
    assert action.motor._launch is launch

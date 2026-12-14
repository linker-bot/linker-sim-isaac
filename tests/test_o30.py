"""The station with O30 hands (assembly ``lw_v0_o30``) against its files (CPU): the motor, the
station's configuration, the presets, the palm point, the USD conversion.

Skipped where the installed ``linker-lw-v0`` has no ``lw_v0_o30`` (releases before it)."""

import importlib.resources
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from linker_sim_isaac import assets, physics

A = "lw_v0_o30"
pytestmark = pytest.mark.skipif(
    not (importlib.resources.files("linker_lw_v0") / "assemblies" / A / f"{A}.xml").is_file(),
    reason=f"the installed linker-lw-v0 has no {A}",
)
SIDES = ("left", "right")
JOINTS = (
    "thumb_cmc_roll", "thumb_cmc_yaw", "thumb_mcp", "thumb_ip",
    *(f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("mcp_roll", "mcp_pitch", "pip", "dip")),
)
"""The O30's joints in hands/o30/motor.yaml's order."""


@pytest.fixture(scope="module")
def ws():
    from linker_sim_isaac import workstation

    return workstation


@pytest.fixture(scope="module")
def mj():
    import mujoco

    return mujoco, mujoco.MjModel.from_xml_path(str(assets.path(f"{A}.xml", A)))


def motor_yaml() -> dict:
    import yaml

    return yaml.safe_load((importlib.resources.files("linker_lw_v0") / "hands" / "o30" / "motor.yaml").read_text())


# ---------------------------------------------------------------- motor


@pytest.mark.parametrize("side", SIDES)
def test_motor_has_20_shafts_in_motor_yaml_order(side):
    data, motor = motor_yaml(), assets.motor(side, A)
    s = side[0]
    assert motor["shafts"] == tuple(f"hand_{n.replace('{S}', s)}" for n in data["shafts"])
    assert motor["shafts"] == tuple(f"hand_{s}h_{j}" for j in JOINTS)
    assert motor["motor_stiffness"] == 600.0
    for key in ("speed_limit", "advancing_cap", "output_damping", "viscosity"):
        assert motor[key] == tuple(float(v) for v in data[key]) and len(motor[key]) == 20


@pytest.mark.parametrize("side", SIDES)
def test_passive_damping_is_the_joints_own(side, mj):
    """No couplings, and each drive's kv is the motor's output damping: a shaft sees its
    joint's damping (= the motor's viscosity, as motor.yaml says)."""
    mujoco, model = mj
    motor = assets.motor(side, A)
    assert model.neq == 0
    for i, shaft in enumerate(motor["shafts"]):
        joint = model.joint(f"{side}/{shaft}").id
        (u,) = [u for u in range(model.nu) if model.actuator_trnid[u, 0] == joint]
        assert -model.actuator_biasprm[u][2] == pytest.approx(motor["output_damping"][i], abs=1e-12)
        assert motor["passive_damping"][i] == pytest.approx(model.dof_damping[model.jnt_dofadr[joint]], abs=1e-12)
        assert motor["passive_damping"][i] == pytest.approx(motor["viscosity"][i], abs=1e-12)


def test_urdf_speeds_are_the_motor_speed_limits():
    """The URDF's velocity limits are the motor's speed limits, shaft by shaft (the MJCF has no
    velocity limit: the motor model is it)."""
    urdf = ET.parse(assets.path(f"{A}.urdf", A)).getroot()
    velocity = {j.get("name"): float(j.find("limit").get("velocity")) for j in urdf.iter("joint") if j.find("limit") is not None}
    for side in SIDES:
        motor = assets.motor(side, A)
        names = [f"{side}/{shaft}" if f"{side}/{shaft}" in velocity else shaft for shaft in motor["shafts"]]
        missing = [n for n in names if n not in velocity]
        assert not missing, f"the URDF has no velocity limit for {missing} (its joints: {sorted(velocity)[:5]}...)"
        assert tuple(velocity[n] for n in names) == pytest.approx(motor["speed_limit"], abs=1e-6)


def test_v1_motor_moves_each_shaft_at_most_at_its_own_speed_limit():
    """geared-shaft-v1 on the O30's constants (K = 20, a speed limit per shaft): unloaded, every
    shaft reaches its target, each no faster than its own speed limit and close to it (the
    viscosity leaves 25 % of the torque budget in reserve)."""
    from linker_sim_isaac.hand import HandMotor

    motor = assets.motor("left", A)
    limits = assets.joint_limits("left", A)
    lower = torch.tensor([limits[s][0] for s in motor["shafts"]])
    upper = torch.tensor([limits[s][1] for s in motor["shafts"]])
    dt = 1 / 60
    m = HandMotor(lower[None].clone(), torch.full((20,), 500.0), lower, upper, motor, 8, dt)
    target, speed = upper[None], torch.tensor(motor["speed_limit"], dtype=torch.float64)
    fastest = torch.zeros(20, dtype=torch.float64)
    previous = m.shaft.clone()
    for _ in range(300):
        shaft = m.decide(m.shaft.float(), target)  # unloaded: the joint follows the shaft
        step = (shaft - previous)[0] / dt
        assert (step <= speed + 1e-9).all()
        fastest = torch.maximum(fastest, step)
        previous = shaft.clone()
    torch.testing.assert_close(previous, target.double(), rtol=0, atol=1e-6)
    assert (fastest > 0.99 * speed).all()  # and that fast: the speed limit, not the torque, binds


def test_v2_motor_moves_each_shaft_at_its_own_speed_limit():
    """geared-shaft-v2, what the O30 runs, through HandMotorV2 and the fused guard: unloaded (the
    joint moves with the shaft), every shaft reaches its target exactly, at most at its own speed
    limit per physics step, and spins up to it (the viscosity leaves budget in reserve)."""
    from linker_sim_isaac.hand import HandMotorV2

    motor = assets.motor("left", A)
    if motor["model"] != "geared-shaft-v2":
        pytest.skip(f"the installed O30 motor is {motor['model']}")
    limits = assets.joint_limits("left", A)
    lower = torch.tensor([limits[s][0] for s in motor["shafts"]])
    upper = torch.tensor([limits[s][1] for s in motor["shafts"]])
    dt, kp = 1 / 480, torch.full((1, 20), 500.0)
    m = HandMotorV2(lower[None].clone(), kp[0], lower, upper, motor, dt)
    m.decide(upper[None])
    speed = torch.tensor(motor["speed_limit"], dtype=torch.float64)
    q, qd, out = torch.zeros(1, 20), torch.zeros(1, 20), torch.zeros(1, 20)
    cap, joints = torch.full((1, 20), 1e3), torch.arange(20, dtype=torch.int32)
    fastest = torch.zeros(20, dtype=torch.float64)
    for _ in range(480 * 4):
        q.copy_(m.shaft.float())
        qd.copy_(m.speed.float())
        m.step(q, qd, kp, torch.ones(1, 20), cap, joints, out)
        assert (m.speed[0] <= speed + 1e-9).all()
        fastest = torch.maximum(fastest, m.speed[0])
    torch.testing.assert_close(m.shaft, upper[None].double(), rtol=0, atol=1e-6)
    assert (fastest > 0.99 * speed).all()


def test_motor_constants_are_motor_yamls():
    data = motor_yaml()
    motor = assets.motor("left", A)
    assert motor["model"] == data["model"]
    if motor["model"] == "geared-shaft-v2":
        assert motor["shaft_inertia"] == tuple(float(v) for v in data["shaft_inertia"]) and len(motor["shaft_inertia"]) == 20


# ---------------------------------------------------------------- station


def test_physics_settings_are_lw_v0s():
    assert physics.settings(A) == physics.settings()


def test_driven_joints_are_the_arm_and_the_20_hand_joints(ws, mj):
    _, model = mj
    for side in SIDES:
        driven = {
            model.joint(model.actuator_trnid[u, 0]).name.removeprefix(f"{side}/")
            for u in range(model.nu)
            if model.joint(model.actuator_trnid[u, 0]).name.startswith(f"{side}/")
        }
        assert ws.hand_joints(side, A) == assets.motor(side, A)["shafts"]
        assert driven == {*ws.ARM_JOINTS[side], *ws.hand_joints(side, A)}
        assert assets.controller(side, A) == assets.controller(side)  # the same arm
        model.body(f"{side}/{ws.TCP_BODY[side]}")
        model.body(f"{side}/{ws.PALM_BODY[side]}")


def test_the_station_builds(ws):
    from linker_sim_isaac import arm, hand

    cfg = ws.env_cfg(A, num_envs=3)
    assert cfg.scene.num_envs == 3 and cfg.decimation == physics.DECIMATION
    for part in assets.PARTS:
        usd = getattr(cfg.scene, part).spawn.usd_path
        assert usd == str(assets.usd(part, A)) and f"/{A}/" in usd
    for side in SIDES:
        unit = getattr(cfg.scene, side)
        home = assets.home(side, A)
        assert set(unit.init_state.joint_pos) == set(home)
        assert max(abs(unit.init_state.joint_pos[j] - home[j]) for j in home) < 1e-9
        assert unit.init_state.pos == assets.part_pose(side, A)["pos"]
        assert unit.actuators["drives"].joint_names_expr == [*ws.ARM_JOINTS[side], *ws.hand_joints(side, A)]
        a, h = getattr(cfg.actions, f"{side}_arm"), getattr(cfg.actions, f"{side}_hand")
        assert isinstance(a, arm.ArmActionCfg) and isinstance(h, hand.HandActionCfg)
        assert h.joint_names == list(assets.motor(side, A)["shafts"]) and h.motor == assets.motor(side, A)
        for kind in ("pos", "vel"):
            term = getattr(cfg.observations.policy, f"{side}_joint_{kind}")
            assert term.params["asset_cfg"].joint_names == [*ws.ARM_JOINTS[side], *ws.hand_joints(side, A)]
    names = [n for n in vars(cfg.actions) if not n.startswith("_")]
    assert [len(getattr(cfg.actions, n).joint_names) for n in names] == [7, 7, 20, 20]
    assert ws.hand_action_cfg("left", A, normalized=True).normalized


def test_building_the_o30_station_leaves_lw_v0s_alone(ws):
    ws.env_cfg(A)
    cfg = ws.LWv0EnvCfg()
    assert ws.env_cfg().to_dict() == cfg.to_dict()
    for side in SIDES:
        assert getattr(cfg.actions, f"{side}_hand").joint_names == list(ws.HAND_JOINTS[side])
        assert cfg.observations.policy.left_joint_pos.params["asset_cfg"].joint_names[-6:] == list(ws.HAND_JOINTS["left"])
        assert getattr(cfg.scene, side).init_state.joint_pos == assets.home(side)
        assert f"/{A}/" not in getattr(cfg.scene, side).spawn.usd_path


def test_registered(ws):
    import gymnasium as gym
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    assert gym.spec("Linker-LW-v0-O30").kwargs["env_cfg_entry_point"] == "linker_sim_isaac.workstation:_lw_v0_o30_env_cfg"
    cfg = load_cfg_from_registry("Linker-LW-v0-O30", "env_cfg_entry_point")
    assert len(cfg.actions.right_hand.joint_names) == 20


def test_home_lies_within_the_limits_the_engine_reads(ws):
    """The O30's home has joints exactly at their lower limit; in the USD file's float32
    degrees a limit can round above it, and the station's start pose is moved onto it."""
    for side in SIDES:
        limits = ws._engine_limits(side, A)
        for joint, angle in ws.arm_unit_cfg(side, A).init_state.joint_pos.items():
            lower, upper = limits[joint]
            assert lower <= np.float32(angle) <= upper, joint


def test_palm_point_lies_in_front_of_the_palm(ws, mj):
    mujoco, model = mj
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_kinematics(model, data)
    offset = ws.PALM_OFFSETS[A]
    for side in SIDES:
        palm = model.body(f"{side}/{ws.PALM_BODY[side]}").id
        rotation = data.xmat[palm].reshape(3, 3)
        points = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == palm and model.geom_contype[g]:
                mesh = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                world = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                points.append((world - data.xpos[palm]) @ rotation)
        local = np.concatenate(points)
        assert local[:, 0].max() == pytest.approx(offset[0] - 0.035, abs=1e-3)  # 3.5 cm in front of the palm
        knuckles = [
            rotation.T @ (data.xpos[model.joint(f"{side}/hand_{side[0]}h_{f}_mcp_pitch").bodyid[0]] - data.xpos[palm])
            for f in ("index", "middle", "ring", "pinky")
        ]
        assert offset[2] == pytest.approx(np.mean([k[2] for k in knuckles]) / 2, abs=3e-3)  # halfway to the knuckles


# ---------------------------------------------------------------- presets


def hand_contacts(mujoco, model, data, side, q) -> list[tuple[str, str, float]]:
    """The hand's own contacts (both bodies of the hand) with its joints at ``q``."""
    for shaft, angle in zip(assets.motor(side, A)["shafts"], q):
        data.qpos[model.jnt_qposadr[model.joint(f"{side}/{shaft}").id]] = angle
    mujoco.mj_forward(model, data)
    prefix = f"{side}/hand_"
    found = []
    for c in data.contact[: data.ncon]:
        b1, b2 = (model.body(model.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
        if b1.startswith(prefix) and b2.startswith(prefix):
            found.append((b1, b2, float(c.dist)))
    return found


def test_presets_are_in_shaft_order_and_open_is_home():
    from linker_sim_isaac import hand

    presets = hand.presets(A)
    assert set(presets) == {"open", "close"} and all(len(p) == 20 for p in presets.values())
    for side in SIDES:
        home, limits = assets.home(side, A), assets.joint_limits(side, A)
        shafts = assets.motor(side, A)["shafts"]
        assert presets["open"] == tuple(home[s] for s in shafts)
        assert presets["open"] == tuple(min(max(0.0, limits[s][0]), limits[s][1]) for s in shafts)
        for s, angle in zip(shafts, presets["close"]):
            assert limits[s][0] <= angle <= limits[s][1]
            if s.endswith("_mcp_roll"):
                assert angle == 0.0  # the side rolls touch the neighbours beyond 2-3 degrees
    assert dict(zip(JOINTS, presets["close"])) == hand.O30_CLOSE
    assert hand.presets() is hand.PRESETS
    with pytest.raises(ValueError):
        hand.presets("other")


@pytest.mark.parametrize("side", SIDES)
def test_close_touches_nothing_also_on_the_way(side, mj):
    """In "close" no two parts of the hand touch, nor at any point of the way from "open" and
    back with every shaft at its speed limit."""
    from linker_sim_isaac import hand

    mujoco, model = mj
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    presets = hand.presets(A)
    start, end = np.array(presets["open"]), np.array(presets["close"])
    speed = np.array(assets.motor(side, A)["speed_limit"])
    for a, b in ((start, end), (end, start)):
        for t in np.arange(0, 1.0, 1 / 120):
            q = a + np.clip(b - a, -speed * t, speed * t)
            assert not [c for c in hand_contacts(mujoco, model, data, side, q) if c[2] < 0], f"{t:.3f} s"
    assert hand_contacts(mujoco, model, data, side, end) == []


def test_a_side_roll_beyond_a_few_degrees_touches_the_neighbour(mj):
    """Why "close" keeps the side rolls at 0: 3.5 degrees of the ring or pinky roll is a contact."""
    from linker_sim_isaac import hand

    mujoco, model = mj
    data = mujoco.MjData(model)
    open_ = np.array(hand.presets(A)["open"])
    for joint, sign in (("ring_mcp_roll", 1), ("pinky_mcp_roll", -1)):
        q = open_.copy()
        q[JOINTS.index(joint)] = sign * np.radians(3.5)
        assert [c for c in hand_contacts(mujoco, model, data, "left", q) if c[2] < 0]


# ---------------------------------------------------------------- USD


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assets.usd.cache_clear()
    yield tmp_path
    assets.usd.cache_clear()


def test_conversion_keeps_every_hull_vertex(cache):
    """The left unit converts into the assembly's own cache folder, every collision mesh with
    ``newton:maxHullVertices = -1`` (the O30's hulls have up to 128 vertices, more than Newton's
    default 64), gravity compensation for Newton."""
    from pxr import Usd, UsdGeom, UsdPhysics

    usd = assets.usd("left", A)
    assert usd.parent.name == A and usd.parent.parent.parent == cache / "linker-sim-isaac" / "usd"
    stage = Usd.Stage.Open(str(usd))
    colliders = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.MeshCollisionAPI)]
    assert colliders and all(p.GetAttribute("newton:maxHullVertices").Get() == -1 for p in colliders)
    hand = [p for p in colliders if "/hand_lh_" in str(p.GetPath())]
    vertices = [len(UsdGeom.Mesh(p).GetPointsAttr().Get()) for p in hand]
    assert len(hand) == 61 and max(vertices) > 64
    assert any(p.GetAttribute("mjc:gravcomp").HasAuthoredValue() for p in stage.Traverse())
    assert assets.usd("left") != usd  # LW-v0's own

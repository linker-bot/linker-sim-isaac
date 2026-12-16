"""The stool controller of the ``stool-assembly`` gallery entry, without the engine.

A scripted feedback controller: no learned weights. Each tick it reads the ground truth of
the simulator (the parts' poses and velocities, the palms' poses, the contacts) and
commands joint targets. It is the controller of fabrica-stool-gt 9811d19
(``experiments/stool-assembly``: ``unified/whole.py`` with ``foot.py``,
``horizontal/live_check.py``, ``live_align.py``, ``screen.py``, ``paired-insertion/
branches.py``, ``probe.py``; ``src/kinematics.py``, ``src/policy.py``;
``evaluation/layout.py``), with the three retune changes it was measured with on
linker-sim-isaac 2.0.0 (R2, R3, R6, below), cut down to what the fixed ``default`` layout at
2.5x reaches. The functions keep the research names and order of operations, so each can
be read against its source; the parity test replays a recorded run of the research code
through them. One change since 2.0: the near feet (``foot_2``, ``foot_3``) are grasped with
the palm turned further (``NEAR_FOOT_GRASP``), so in Feet and the whole stool the commands
are the research code's only up to the first near foot's pickup.

It talks to the simulator only through ``sim`` (see :class:`Sim`); ``play.py`` implements
it on the live scene, the tests on a recording. Importing this module imports nothing from
Isaac Lab.

Sequence (whole stool): legs ``leg_1`` -> slot 0 (left arm), ``leg_0`` -> 2 (right),
``leg_3`` -> 3 (left, damped approach), ``leg_2`` -> 1 (right): side grasp off the table,
align the tip over its socket from the ground truth, insert under lateral feedback, open,
lift clear, check it stands; then the feet ``foot_1`` -> 3 (left), ``foot_0`` -> 1 (right),
``foot_3`` -> 0 (left), ``foot_2`` -> 2 (right): top grasp, servo onto the leg's end, open,
check it stays; then hold 61 ticks with the hands clear.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from importlib.resources import files
from typing import Protocol

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation, Slerp

from linker_sim_isaac import objects

HZ = 60
SCALE = 2.5
METRES = 0.01 * SCALE  # one Fabrica unit (cm) at 2.5x
LEFT, RIGHT = "left_arm", "right_arm"
Z = np.array([0.0, 0.0, 1.0])
FORCE = 0.05  # [N] a contact counts above this normal force

SEAT = "seat"
LEGS = tuple(f"leg_{n}" for n in range(4))
FEET = tuple(f"foot_{n}" for n in range(4))
NAMES = (SEAT, *LEGS, *FEET)
NUMBERS = dict(zip(NAMES, (2, 1, 3, 5, 7, 0, 6, 8, 4), strict=True))  # Fabrica part files
SLOTS = ((-2.6875, 2.6875), (2.6875, -2.6875), (-2.6875, -2.6875), (2.6875, 2.6875))
ANCHORS = {SEAT: (0, 0, 0)}  # each part's origin in the Fabrica assembly frame [cm]
ANCHORS.update({name: (*xy, 4.9) for name, xy in zip(LEGS, SLOTS, strict=True)})
ANCHORS.update({name: (*xy, 8.65) for name, xy in zip(FEET, SLOTS, strict=True)})
DENSITY = 650.0  # [kg/m^3]
PLACEMENTS = {  # the ``default`` layout: x, y [m], roll, pitch, yaw [deg]
    SEAT: (0.39, 0.0, 0, 0, 0),
    "leg_0": (0.31, -0.24, 0, 0, 0),
    "leg_1": (0.31, 0.24, 0, 0, 0),
    "leg_2": (0.44, -0.24, 0, 0, 0),
    "leg_3": (0.44, 0.24, 0, 0, 0),
    "foot_0": (0.27, -0.36, 0, 0, 0),
    "foot_1": (0.27, 0.36, 0, 0, 0),
    "foot_2": (0.38, -0.36, 0, 0, 0),
    "foot_3": (0.38, 0.36, 0, 0, 0),
}
PLACE_CLEARANCE = 0.0005  # [m] parts are released this far above the table at reset

# Hand commands: thumb rotation, thumb flexion, index, middle, ring, pinky.
OPEN = np.array([0.0, 0.27, 0.0, 0.0, 0.0, 0.0])
CLOSED = np.array([0.57, 1.34, 1.60, 1.60, 1.60, 1.60])
PRE = np.array(
    [0.0, 0.90, 0.15, 0.15, 0.15, 0.15]
)  # staged: thumb across first (horizontal/screen.py)
THUMB_FIRST = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0])

LEG_STAGES = (  # (phase, seconds) of the leg pickup, up to the hold
    ("settle", 0.7),
    ("above", 2.2),
    ("approach", 0.9),
    ("pregrasp", 0.45),
    ("grasp", 0.65),
    ("oppose", 0.50),
    ("close", 1.40),
    ("lift", 1.35),
    ("hold", 1.02),
)
ORDER = (  # (leg, slot, arm), then (foot, slot, arm)
    (("leg_1", 0, LEFT), ("leg_0", 2, RIGHT), ("leg_3", 3, LEFT), ("leg_2", 1, RIGHT)),
    (("foot_1", 3, LEFT), ("foot_0", 1, RIGHT), ("foot_3", 0, LEFT), ("foot_2", 2, RIGHT)),
)
MODES = ("whole", "one-leg", "feet")


@dataclass(frozen=True)
class Grasp:
    """A grasp of the research screens (``screen.Grasp``): azimuth and roll of the palm
    [deg], the grab point's height above the part origin and the palm offset [mm], the
    finger sequence, the IK seed, the closed hand, the approach direction."""

    name: str
    az: int
    height: int
    roll: int
    x: int = -10
    y: int = -13
    z: int = 40
    fingers: str = "staged"
    seed: tuple[float, ...] | None = None
    close: tuple[float, ...] | None = None
    approach: str = "digits"


# The frozen grasps: horizontal/candidate-2.5.json (legs) and unified/foot-candidate.json.
LEG_GRASP = Grasp(
    "tune-13", -180, 32, 0, -10, -13, 40, "staged",
    seed=(1.240022664072846, 0.6025302431925144, -0.49341177799737024, 1.3958085247804863,
          2.157011013131251, -0.665768163277904, 1.1123394062164338),
    close=(0.57, 1.34, 1.25, 1.25, 1.25, 1.25),
    approach="normal",
)  # fmt: skip
FOOT_GRASP = Grasp("top-16-gentle", -35, 46, 25, -18, 6, 70, "thumb-first", approach="gentle")
NEAR_FEET = ("foot_2", "foot_3")
"""The feet whose slots (0 and 2) are nearer the arm bases (x 0.32 m, against 0.46 m for
``foot_0`` and ``foot_1``): they get their own grasp and the fine insert's filtered branch."""
NEAR_FOOT_GRASP = replace(FOOT_GRASP, az=-55)
"""The near feet's grasp (left arm; ``cap_grasp`` mirrors it for the right): ``FOOT_GRASP``
with the palm turned to azimuth -55 deg. linker-sim-isaac 2.1.0 grasped them at azimuth -35
deg with roll 12 deg, and during their insert the arm's wrist came within 0.004 rad of its
(J6, J7) octagon (measured on MuJoCo with both hand motors): when the foot pivoted in the hand
on touching the leg's rim, the tilt correction had no IK solution (``insert-ik``). At -55 deg,
with ``FOOT_GRASP``'s roll 25 deg, it keeps 0.35-0.66 rad, as ``foot_0`` and ``foot_1`` do
(0.4-0.5 rad). This is a change after the 2.0.0 retunes; see the module docstring."""


class Sim(Protocol):
    """What the controller needs of the simulator: one environment, LW-v0 frame (the
    arm-base frame), quaternions w, x, y, z.

    ``state()``: ``objects`` (name -> ``position``, ``orientation_wxyz``,
    ``linear_velocity``, ``angular_velocity``), ``end_effectors`` (``left_arm`` /
    ``right_arm`` -> ``palm`` -> ``position``, ``orientation_wxyz``) and ``robots`` (side ->
    ``commands`` -> ``arm``: the last 7 arm targets, ``hand``: the 6 hand targets in
    effect).

    ``contacts(bodies, limit)``: the solver contacts of the last step whose body names
    contain one of ``bodies`` (all if None), at most ``limit``: ``{"contacts": [{"bodies",
    "geoms", "normal_force" (None when the contact makes no constraint)}], "overflow":
    [buffers that dropped work], "matched": how many matched}``.

    ``act(joint_targets, steps)``: hold ``{side: 7 arm + 6 hand targets}`` for ``steps``
    ticks of 1/60 s. ``hands_clear()``: no robot body touches a stool part (a constrained
    contact of any force counts). ``status(text)``: what the controller is doing, for the
    viewer.
    """

    def state(self) -> dict: ...
    def contacts(self, bodies: list[str] | None = None, limit: int = 2000) -> dict: ...
    def act(self, joint_targets: dict, steps: int) -> None: ...
    def hands_clear(self) -> bool: ...
    def status(self, text: str) -> None: ...


# ---------------------------------------------------------------------------- geometry


def collision_parts(archive, name: str) -> tuple:
    """A part's convex pieces (vertices [m] at 2.5x, faces) from ``collisions.npz``."""
    number = NUMBERS[name]
    count = sum(k.startswith(f"{number}_") and k.endswith("_v") for k in archive)
    return tuple(
        (archive[f"{number}_{i}_v"] * METRES, archive[f"{number}_{i}_f"]) for i in range(count)
    )


def visual_part(obj_gz: bytes, name: str):
    """A part's visual mesh (vertices [m] at 2.5x about its origin, faces) from its
    gzipped Fabrica OBJ."""
    import gzip
    import io

    import trimesh

    with gzip.open(io.BytesIO(obj_gz), "rb") as source:
        mesh = trimesh.load_mesh(source, file_type="obj")
    return (mesh.vertices - ANCHORS[name]) * METRES, mesh.faces


def mass(parts) -> float:
    import trimesh

    return sum(trimesh.Trimesh(v, f, process=False).volume for v, f in parts) * DENSITY


class Layout:
    """The ``default`` layout's resting poses, from the parts' collision pieces."""

    def __init__(self, parts: dict):
        self.parts = parts  # name -> collision pieces
        self.table_top = objects.table()["top"]

    def rest(self, name: str, clearance: float = 0.0, xy=None) -> np.ndarray:
        """Where a part's origin rests on the table at its placement, or at ``xy``
        (``screen.table_pose``)."""
        x, y, *rpy = PLACEMENTS[name]
        if xy is not None:
            x, y = (float(v) for v in xy)
        quat = Rotation.from_euler("xyz", rpy, degrees=True).as_quat()
        return np.asarray(objects.on_table(self.parts[name], (x, y), rot=quat, clearance=clearance))

    def place(self, name: str) -> tuple[np.ndarray, list[float]]:
        """Reset pose of a part: position and quaternion w, x, y, z."""
        x, y, *rpy = PLACEMENTS[name]
        quat = Rotation.from_euler("xyz", rpy, degrees=True).as_quat()
        return self.rest(name, PLACE_CLEARANCE), quat[[3, 0, 1, 2]].tolist()

    @staticmethod
    def seated(seat_position, slot: int) -> list[float]:
        """A leg standing fully in a socket of the seat at ``seat_position`` (Feet mode)."""
        return (np.asarray(seat_position) + METRES * np.r_[SLOTS[slot], 4.9]).tolist()


def assembly_matches(translations, rotations, *, metres=METRES):
    """Legs seated, feet seated: each slot matched to one leg and one foot from rigid poses
    in the seat frame and peg geometry."""
    anchor = np.asarray(SLOTS) * metres
    seat_radial = 0.00125 * metres / 0.02
    foot_radial = 0.00125 * metres / 0.02
    axial = 0.0018 * metres / 0.02
    cosine = np.cos(np.deg2rad(3))
    leg_p = np.stack([translations[name] for name in LEGS])
    leg_axis = np.stack([rotations[name][:, 2] for name in LEGS])
    leg_tip = leg_p - 4.75 * metres * leg_axis
    leg_shoulder = leg_p - 3.25 * metres * leg_axis
    leg_end = leg_p + 3.75 * metres * leg_axis
    leg_ok = (
        (cdist(anchor, leg_tip[:, :2]) <= seat_radial)
        & (cdist(anchor, leg_shoulder[:, :2]) <= seat_radial)
        & (abs(leg_shoulder[:, 2] - 1.65 * metres) <= axial)
        & (leg_axis[:, 2] >= cosine)
    )
    foot_p = np.stack([translations[name] for name in FEET])
    foot_axis = np.stack([rotations[name][:, 2] for name in FEET])
    foot_top = foot_p + metres * foot_axis
    leg_top = leg_end + metres * leg_axis
    foot_ok = (
        (cdist(leg_end[:, :2], foot_p[:, :2]) <= foot_radial)
        & (cdist(leg_top[:, :2], foot_top[:, :2]) <= foot_radial)
        & (abs(leg_end[:, None, 2] - foot_p[:, 2]) <= axial)
        & (leg_axis @ foot_axis.T >= cosine)
    )
    return int(leg_ok.sum()), int((leg_ok @ foot_ok).sum())


def matches(state) -> tuple[int, int]:
    """(legs, feet) seated in ``state`` (``foot.matches``)."""
    seat, frame = part_pose(state, SEAT)
    values = {name: part_pose(state, name) for name in (*LEGS, *FEET)}
    return assembly_matches(
        {name: frame.T @ (p - seat) for name, (p, _) in values.items()},
        {name: frame.T @ r for name, (_, r) in values.items()},
    )


# ---------------------------------------------------------------------------- kinematics


PALM_OFFSET = np.array([0.055, 0.0, 0.055])
# Same bounds as the LW-v0 controller, slightly inset from the coupled J6/J7 edges.
WRIST = np.deg2rad([23.0, 90.0, 60.0, 49.0])


class Arm:
    """Palm point FK and IK of one arm on the frozen LW-v0 MJCF (``src/kinematics.py``)."""

    def __init__(self, model, side):
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, self.data, 0)
        prefix = f"{side}/arm_AR5_5_08{side[0].upper()}_W4C4A6_joint_"
        joints = [model.joint(prefix + str(i)).id for i in range(1, 8)]
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.lower, self.upper = model.jnt_range[joints].T
        self.palm = model.body(f"{side}/hand_{side[0]}h_hand_base_link").id
        self.jac_position = np.empty((3, model.nv))
        self.jac_rotation = np.empty((3, model.nv))
        self.home = model.key("home").qpos[self.qpos].copy()

    def palm_pose(self, q):
        self.data.qpos[self.qpos] = q
        mujoco.mj_fwdPosition(self.model, self.data)
        matrix = self.data.xmat[self.palm].reshape(3, 3)
        return self.data.xpos[self.palm] + matrix @ PALM_OFFSET, matrix

    def inverse(self, position, matrix, seed, *, fast=False):
        margins = np.array([0.001] * 5 + [0.015, 0.015])
        low, high = self.lower + margins, self.upper - margins
        seed = np.clip(np.asarray(seed)[:7], low, high)

        def loss(q):
            current, orientation = self.palm_pose(q)
            delta = Rotation.from_matrix(matrix @ orientation.T).as_rotvec()
            return np.r_[current - position, -0.15 * delta, 0.00018 * (q - seed)]

        def jacobian(q):
            current, _ = self.palm_pose(q)
            mujoco.mj_jac(
                self.model, self.data, self.jac_position, self.jac_rotation, current, self.palm
            )
            return np.vstack(
                (
                    self.jac_position[:, self.dofs],
                    0.15 * self.jac_rotation[:, self.dofs],
                    0.00018 * np.eye(7),
                )
            )

        solution = least_squares(
            loss,
            seed,
            jac=jacobian,
            bounds=(low, high),
            max_nfev=20 if fast else 42,
            ftol=2e-5,
            xtol=2e-5,
            gtol=2e-6,
        )
        q = solution.x
        if np.linalg.norm(solution.fun[:3]) > 0.0008 or np.linalg.norm(solution.fun[3:6]) > 0.002:
            return None
        # The diagonal of the controller octagon cuts off the corners of its box.
        x = max(0.0, (abs(q[5]) - WRIST[0]) / (WRIST[2] - WRIST[0]))
        if abs(q[6]) > WRIST[1] + x * (WRIST[3] - WRIST[1]) - 0.004:
            return None
        return q


def arms() -> dict[str, Arm]:
    source = files("linker_lw_v0").joinpath("assemblies", "lw_v0", "lw_v0.xml")
    model = mujoco.MjModel.from_xml_path(str(source))
    return {f"{side}_arm": Arm(model, side) for side in ("left", "right")}


def pose(mapping):
    """Position and rotation matrix of a ``{position, orientation_wxyz}`` mapping."""
    w, x, y, z = mapping["orientation_wxyz"]  # SciPy before 1.14 takes x, y, z, w only
    return np.asarray(mapping["position"]), Rotation.from_quat([x, y, z, w]).as_matrix()


def part_pose(state, name):
    return pose(state["objects"][name])


def orientation(azimuth):
    """Palm facing down, fingers towards ``azimuth`` [rad]."""
    fingers = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    return np.column_stack((-Z, np.cross(fingers, -Z), fingers))


def align_axes(source, destination):
    """The rotation turning unit vector ``source`` onto ``destination``."""
    perpendicular = np.cross(source, destination)
    sine = np.linalg.norm(perpendicular)
    cosine = float(source @ destination)
    if sine < 1e-7:
        if cosine >= 0:
            return np.eye(3)
        axis = np.cross(source, [1, 0, 0]) if abs(source[0]) < 0.9 else np.cross(source, [0, 1, 0])
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.from_rotvec(np.arctan2(sine, cosine) * perpendicular / sine).as_matrix()


def limit(vector, magnitude):
    return vector * min(1, magnitude / max(np.linalg.norm(vector), 1e-10))


def directions(az, roll):
    """Side grasp: the outward direction and the palm frame (``screen.directions``)."""
    radians = np.deg2rad(az)
    outward = np.array([np.cos(radians), np.sin(radians), 0.0])
    x = -outward
    z = np.cross(x, Z)
    upright = np.column_stack((x, np.cross(z, x), z))
    return outward, Rotation.from_rotvec(x * np.deg2rad(roll)).as_matrix() @ upright


def solve(arm, q, matrix, positions):
    qs = []
    for point in positions:
        q = arm.inverse(point, matrix, q)
        if q is None:
            return None
        qs.append(q)
    return qs


# ---------------------------------------------------------------------------- commands


class Probe:
    """Both arms' commands, sent to the simulator each tick (``LiveProbeEnvironment``)."""

    def __init__(self, sim: Sim, state: dict):
        self.sim = sim
        self.state = state
        self.command = {
            name: values["commands"]["arm"] + values["commands"]["hand"]
            for name, values in state["robots"].items()
        }

    def apply(self, side, arm_target, fingers):
        self.command[side] = np.r_[arm_target, fingers].tolist()

    def tick(self, steps=1):
        self.sim.act(self.command, steps)
        self.state = self.sim.state()
        return self.state


def move(env, arm, point, rotation, fingers, *, side):
    q = arm.inverse(point, rotation, env.command[side][:7], fast=True)
    if q is None:
        q = arm.inverse(point, rotation, env.command[side][:7])
    if q is None:
        return False
    env.apply(side, q, fingers)
    return True


# ---------------------------------------------------------------------------- legs


def plan_leg(arm, layout, g, xy, *, part, pickup_only):
    """Joint waypoints of the side grasp of a leg resting at ``xy`` (``screen.plan``):
    above, approach, pregrasp, grasp, lift; with the transport IK checked unless
    ``pickup_only`` (a failed check aborts the pickup, as it did in the research)."""
    home = arm.home
    origin = layout.rest(part, xy=xy)
    sx, sy, *_ = PLACEMENTS[SEAT]
    slot = np.r_[np.array(SLOTS[0]) * METRES + [sx, sy], layout.table_top + 4.9 * METRES]
    travel = slot[:2] - origin[:2]
    travel = np.r_[0.10 * travel / np.linalg.norm(travel), 0.0]
    outward, matrix = directions(g.az, g.roll)
    grab = (
        origin + g.height * 0.001 * SCALE / 2.0 * Z - matrix @ (np.array([g.x, g.y, g.z]) * 0.001)
    )
    entry = {"digits": -matrix[:, 2], "digits-reverse": matrix[:, 2]}.get(g.approach, outward)
    approach = (grab + 0.095 * entry + 0.13 * Z, grab + 0.095 * entry, grab + 0.025 * entry, grab)
    lift = 0.055 * Z
    names = ("above", "approach", "pregrasp", "grasp", "lift")
    carry = [grab + lift + fraction * travel for fraction in np.linspace(0, 1, 21)[1:]]
    waypoints = (*approach, grab + lift, *([] if pickup_only else carry))
    rng = np.random.default_rng(41)
    low, high = 0.3 * home + 0.7 * arm.lower, 0.3 * home + 0.7 * arm.upper
    for seed in (g.seed if g.seed is not None else home, *rng.uniform(low, high, size=(10, 7))):
        qg = arm.inverse(grab, matrix, seed)
        if qg is None:
            continue
        back = solve(arm, qg, matrix, reversed(approach[:-1]))
        forward = solve(arm, qg, matrix, waypoints[4:])
        if back and forward:
            return dict(zip(names, [*reversed(back), qg, *forward]))
    return None


def pickup_leg(sim, arm, layout, g, *, part, side, pickup_only):
    """Grasp a leg and lift it (``live_check.run`` to its hold); the lift [mm] or None.
    The grasp is planned where the leg is now (``whole.run``'s adjusted placement)."""
    xy = sim.state()["objects"][part]["position"][:2]
    path = plan_leg(arm, layout, g, xy, part=part, pickup_only=pickup_only)
    if path is None:
        return None
    state = sim.state()
    commands = {
        key: value["commands"]["arm"] + value["commands"]["hand"]
        for key, value in state["robots"].items()
    }
    closed = np.asarray(g.close) if g.close else CLOSED
    origin = np.asarray(state["objects"][part]["position"])
    for phase, seconds in LEG_STAGES:
        sim.status(f"{part}: {phase}")
        target, fingers = path.get(phase, arm.home), OPEN
        if phase == "oppose":
            target, fingers = path["grasp"], PRE
        elif phase == "close":
            target, fingers = path["grasp"], closed
        elif phase in ("lift", "hold"):
            target, fingers = path["lift"], closed
        ticks = round(seconds * HZ)
        for frame in range(0, ticks, 5):
            commands[side] = np.r_[target, fingers].tolist()
            sim.act(commands, min(5, ticks - frame))
    lifted = np.asarray(sim.state()["objects"][part]["position"])
    return 1000 * float(lifted[2] - origin[2])


@dataclass
class Geometry:
    """A held leg against its socket (``probe.sample``)."""

    p: np.ndarray
    peg: np.ndarray
    palm: np.ndarray
    hr: np.ndarray
    mouth: np.ndarray
    axis: np.ndarray
    tip: np.ndarray
    above: float
    tip_error: np.ndarray
    shoulder_error: np.ndarray
    angle: np.ndarray
    relative: np.ndarray
    relative_r: np.ndarray
    tip_mm: float
    shoulder_mm: float
    tilt_deg: float


def sample(state, slot, *, part, side) -> Geometry:
    p, pr = part_pose(state, part)
    seat, sr = part_pose(state, SEAT)
    palm, hr = pose(state["end_effectors"][side]["palm"])
    mouth = seat + sr @ np.r_[np.array(SLOTS[slot]) * METRES, 1.65 * METRES]
    axis = sr[:, 2]
    peg = pr[:, 2]
    tip = p - 4.75 * METRES * peg
    shoulder = p - 3.25 * METRES * peg
    above = float((tip - mouth) @ axis)
    tip_error = mouth - tip + above * axis
    shoulder_error = mouth - shoulder + ((shoulder - mouth) @ axis) * axis
    angle = Rotation.from_matrix(align_axes(peg, axis)).as_rotvec()
    return Geometry(
        p=p,
        peg=peg,
        palm=palm,
        hr=hr,
        mouth=mouth,
        axis=axis,
        tip=tip,
        above=above,
        tip_error=tip_error,
        shoulder_error=shoulder_error,
        angle=angle,
        relative=hr.T @ (p - palm),
        relative_r=hr.T @ pr,
        tip_mm=float(np.linalg.norm(tip_error) * 1000),
        shoulder_mm=float(np.linalg.norm(shoulder_error) * 1000),
        tilt_deg=float(np.rad2deg(np.linalg.norm(angle))),
    )


def in_window(g):
    """Tip 2-5 mm above the mouth, within 0.35 mm of its axis, within 0.5 deg of upright."""
    return 0.002 <= g.above <= 0.005 and max(g.tip_mm, g.shoulder_mm) <= 0.35 and g.tilt_deg <= 0.5


def select_contacts(found: list[dict], bodies=None, limit=2000) -> dict:
    """The answer to ``Sim.contacts`` from a step's contacts (``found``: dicts with
    ``bodies``, ``geoms``, ``normal_force``): those whose body names contain one of
    ``bodies`` (all if None), at most ``limit``, and how many matched."""
    selected = [
        c
        for c in found
        if not bodies or any(label in body for label in bodies for body in c["bodies"])
    ]
    return {"contacts": selected[:limit], "matched": len(selected)}


def hands_clear(found: list[dict]) -> bool:
    """No robot body (``hand_``, ``arm_AR5``) in a contact that makes a constraint (any force,
    zero included) with a stool part (a geom path element naming it)."""
    for c in found:
        names = (*c["bodies"], *c["geoms"])
        furniture = any(part in name.split("/") for part in NAMES for name in names)
        robot = any("hand_" in name or "arm_AR5" in name for name in names)
        if furniture and robot and c["normal_force"] is not None:
            return False
    return True


def body_is(name, part):
    return name.endswith(("/" + part, "_" + part))


def get_contacts(sim, *, part, all_parts=False):
    """Hand and seat forces on the held part, and whether the robot touches any stool part
    (``probe.get_contacts``)."""
    report = sim.contacts(None if all_parts else [part], 2000)
    hand = seat = 0.0
    furniture_robot = False
    for c in report["contacts"]:
        force = c["normal_force"] or 0
        if not force > 0:
            continue
        bodies = c["bodies"]
        robot = any("hand_" in n or "arm_AR5" in n for n in bodies)
        matched = any(body_is(n, part) for n in bodies)
        furniture = any(
            n.split("/")[-2:-1] == ["seat"]
            or any(x.startswith(("leg_", "foot_")) for x in n.split("/"))
            for n in c["geoms"]
        )
        furniture_robot |= robot and (matched or furniture)
        if not matched:
            continue
        if robot:
            hand += force
        if not (robot or any(body_is(n, SEAT) for n in bodies)):
            continue
        if not robot:
            seat += force
    return dict(
        hand_n=hand,
        seat_n=seat,
        overflow=report["overflow"],
        truncated=report["matched"] > len(report["contacts"]),
        furniture_robot=furniture_robot,
    )


def align(sim, arm, grasp, slot, *, part, side, stability_samples, hover_height, damped_approach):
    """Bring the held leg's tip into the window over its socket and wait until it holds
    still there with the seat untouched (``live_align.align``, route "coupled", speed 8 mm,
    pitch 1.2 deg, settle 24 ticks, stability gate, fine motion)."""
    speed, pitch, settle, travel_height = 0.008, 1.2, 24, 0.042
    env = Probe(sim, sim.state())
    close = grasp.close if grasp.close else CLOSED
    waited = 0
    held = []
    filtered_error = None
    sim.status(f"{part}: align over slot {slot}")
    for k in range(760):
        g = sample(env.state, slot, part=part, side=side)
        if in_window(g) and waited < settle:
            env.tick(settle)
            waited = settle
            continue
        if in_window(g):
            held.append(g)
            first = held[max(0, len(held) - stability_samples)]
            recent = held[-stability_samples:]
            slip = max(np.linalg.norm(h.relative - first.relative) for h in recent)
            rotation = max(
                Rotation.from_matrix(first.relative_r.T @ h.relative_r).magnitude() for h in recent
            )
            if len(held) < stability_samples or slip > 0.00017 or rotation > np.deg2rad(0.25):
                env.tick(8)
                continue
            contacts = get_contacts(sim, part=part)
            if (
                contacts["hand_n"] > FORCE >= contacts["seat_n"]
                and not contacts["overflow"]
                and not contacts["truncated"]
            ):
                return "captured"
        waited = 0
        held.clear()
        lateral = np.linalg.norm(g.tip_error)
        if g.p[2] < -0.425 + 0.0475 * (SCALE - 2) or g.peg[2] < 0.65:
            return "lost-upright"
        goal_height = travel_height if lateral > 0.023 else hover_height
        z = np.clip(0.72 * (goal_height - g.above), -0.0015 if g.above < 0.015 else -0.003, 0.004)
        fine_motion = lateral < 0.008 and g.above < 0.012
        lateral_error = (g.tip_error + g.shoulder_error) / 2 if fine_motion else g.tip_error
        damped = damped_approach and k >= 225 and lateral < 0.008 and g.above < 0.028
        if damped:
            lateral_error = (g.tip_error + g.shoulder_error) / 2
            filtered_error = (
                lateral_error
                if filtered_error is None
                else 0.60 * filtered_error + 0.40 * lateral_error
            )
        else:
            filtered_error = None
        gain = 0.32 if damped else 0.45 if fine_motion and k >= 450 else 0.8
        xy = limit(
            gain * (filtered_error if damped else lateral_error),
            0.0003 if damped else 0.0008 if fine_motion else speed,
        )
        rot = (
            limit(0.32 * g.angle, np.deg2rad(0.25))
            if damped
            else limit(0.75 * g.angle, np.deg2rad(pitch))
        )
        turn = Rotation.from_rotvec(rot).as_matrix()
        point = g.tip + turn @ (g.palm - g.tip) + xy + z * g.axis
        if fine_motion or damped:
            commanded, _ = arm.palm_pose(env.command[side][:7])
            point += (0.95 if k >= 450 else 0.8) * (commanded - g.palm)
            point -= z * g.axis
            point += np.clip(z, -0.00025 if damped else -0.00045, 0.00045) * g.axis
        q = arm.inverse(point, turn @ g.hr, env.command[side][:7])
        if q is None:
            return "align-ik"
        env.apply(side, q, close)
        env.tick(12 if lateral < 0.008 else 4)
    return "budget"


def insert(sim, arm, *, slot, close, expected, part, side):
    """Insert the aligned leg, open, lift clear, and wait until it stands
    (``branches.branch`` "direct", insertion feedback, full depth, extend on progress).

    Retune v2: R3 judges progress over 361 ticks and allows up to 1,250 extra ticks while
    the leg still goes deeper (progress is bursty: descent pauses while the lateral error
    exceeds 0.65 mm); R6 lifts the open palm 5 cm above the leg's top end (7 cm left the
    hand beside the top of ``leg_3``, which a slightly tilted leg then leaned on)."""
    env = Probe(sim, sim.state())
    base = sample(env.state, slot, part=part, side=side)
    if not in_window(base):
        return "outside-window"
    release_depth = 0.0295 * SCALE / 2
    point = arm.palm_pose(np.asarray(env.command[side][:7]))[0]
    wrist = base.hr.copy()
    tick = 0
    stable = 0
    first_loss = None
    any_overflow = False
    hand_clear = False

    def observe(phase):
        nonlocal tick, first_loss, any_overflow, hand_clear
        tick += 1
        env.tick()
        geometry = sample(env.state, slot, part=part, side=side)
        contacts = get_contacts(sim, part=part, all_parts=phase == "stability" or tick % 30 == 0)
        hand_clear = not contacts["furniture_robot"]
        available = not (contacts["overflow"] or contacts["truncated"])
        any_overflow |= not available
        if available and contacts["hand_n"] <= FORCE and first_loss is None:
            first_loss = tick
        return geometry, contacts

    geometry = base
    phase_tick = 0
    phase = "insert"
    insertion_budget = 1150
    recent_depth = deque(maxlen=361)
    sim.status(f"{part}: insert into slot {slot}")
    while True:
        if tick >= insertion_budget and phase == "insert":
            ready = geometry.above < -release_depth
            progressing = (
                tick < insertion_budget + 1250
                and len(recent_depth) == recent_depth.maxlen
                and recent_depth[-1] - recent_depth[0] >= 0.0010
            )
            if not progressing and not (ready and matches(env.state)[0] == expected):
                return "budget"
        if phase == "insert":
            if geometry.above < -release_depth and matches(env.state)[0] == expected:
                env.apply(side, env.command[side][:7], OPEN)
                phase = "open"
                phase_tick = tick
                sim.status(f"{part}: release")
            elif geometry.above < -0.006 and (
                max(geometry.tip_mm, geometry.shoulder_mm) > 12
                or geometry.peg @ geometry.axis < 0.85
            ):
                return "fell-or-tipped"
            elif (tick - phase_tick) % 4 == 0:
                axial_step = 0.00025
                error = (geometry.tip_error + geometry.shoulder_error) / 2
                point += limit(0.45 * error, 0.00035)
                turn = Rotation.from_rotvec(
                    limit(0.3 * geometry.angle, np.deg2rad(0.17))
                ).as_matrix()
                point = geometry.tip + turn @ (point - geometry.tip)
                wrist = turn @ wrist
                if max(geometry.tip_mm, geometry.shoulder_mm) > 0.65:
                    axial_step = 0
                point = point - axial_step * base.axis
                if not move(env, arm, point, wrist, close, side=side):
                    return "insert-ik"
        if phase == "open" and tick - phase_tick >= 39:
            top = (geometry.p - geometry.palm) @ base.axis + 4.75 * METRES
            lift = max(0.07, top + 0.05) * base.axis
            if not move(env, arm, geometry.palm + lift, geometry.hr, OPEN, side=side) and not move(
                env, arm, geometry.palm + 0.07 * base.axis, geometry.hr, OPEN, side=side
            ):
                return "retreat-ik"
            phase = "stability"
            phase_tick = tick
            sim.status(f"{part}: check it stands")
        geometry, contacts = observe(phase)
        if phase == "insert":
            recent_depth.append(-geometry.above)
            if first_loss and tick - first_loss >= 12 and contacts["hand_n"] <= FORCE:
                return "lost-grasp"
        if phase == "stability":
            leg = env.state["objects"][part]
            still = (
                np.linalg.norm(leg["linear_velocity"]) <= 0.012
                and np.linalg.norm(leg["angular_velocity"]) <= 0.1
            )
            good = (
                matches(env.state)[0] == expected
                and still
                and hand_clear
                and contacts["seat_n"] > FORCE
                and not any_overflow
            )
            stable = stable + 1 if good else 0
            if stable >= HZ + 1:
                return "seated"
            if tick - phase_tick >= 180:
                return "unstable-after-release"


def home_after_release(sim, arm, side):
    """Raise the open hand clear of standing parts, cross over to above home, turn the
    wrist back and go home."""
    env = Probe(sim, sim.state())
    start, rotation = pose(env.state["end_effectors"][side]["palm"])
    target, home_rotation = arm.palm_pose(arm.home)
    home_rotation = home_rotation.copy()
    wrist_turns = Slerp([0, 1], Rotation.from_matrix([rotation, home_rotation]))(
        np.linspace(0.125, 1.0, 8)
    ).as_matrix()
    height = max(0.02, start[2] + 0.055)
    raised = np.r_[start[:2], height]
    over_home = np.array([target[0] - 0.01, target[1] + np.sign(target[1]) * 0.05, height])
    q = env.command[side][:7]
    waypoints = []
    for point, frame in (
        (raised, rotation),
        ((raised + over_home) / 2, rotation),
        (over_home, rotation),
        *((over_home, frame) for frame in wrist_turns),
    ):
        q = arm.inverse(point, frame, q)
        if q is None:
            return False
        waypoints.append(q)
    sim.status(f"{side.split('_')[0]} hand: home")
    for index, q in enumerate((*waypoints, arm.home)):
        env.apply(side, q, OPEN)
        env.tick(32 if 3 <= index < len(waypoints) else 85)
    return True


def park_outward(sim, arm, side, *, sideways=0.12, up=0.03, steps=10):
    """Retune v2 (R2): move the open hand straight outward (away from the table's centre
    line) and up. An arm's last foot used to leave its hand above the stool, where the
    other hand inserting the last foot hit it in every recorded run; going home from there
    has no IK path."""
    env = Probe(sim, sim.state())
    q = env.command[side][:7]
    # ``rotation`` is a view into the kinematics' MjData, so each IK solve below moves it to
    # the orientation it last evaluated; kept as the measured research code did it.
    start, rotation = arm.palm_pose(q)
    offset = np.array([0.0, np.sign(start[1]) * sideways, up])
    waypoints = []
    for fraction in np.linspace(1 / steps, 1.0, steps):
        q = arm.inverse(start + fraction * offset, rotation, q)
        if q is None:
            return False
        waypoints.append(q)
    sim.status(f"{side.split('_')[0]} hand: park outward")
    for q in waypoints:
        env.apply(side, q, OPEN)
        env.tick(8)
    env.tick(30)
    return True


# ---------------------------------------------------------------------------- feet


def cap_grasp(grasp, side):
    if side == LEFT:
        return grasp
    roll = grasp.roll if grasp.name.startswith("top") else 180 - grasp.roll
    return replace(grasp, az=-grasp.az, y=-grasp.y, roll=roll)


def grasp_pose(p, grasp):
    """The palm point and frame of a foot's top grasp with the foot upright at ``p``."""
    frame = orientation(np.deg2rad(grasp.az))
    frame = Rotation.from_rotvec(np.deg2rad(grasp.roll) * frame[:, 1]).as_matrix() @ frame
    point = p + np.array([0, 0, grasp.height * 0.001])
    return point - frame @ (np.array([grasp.x, grasp.y, grasp.z]) * 0.001), frame


def pickup_path(arm, p, grasp, home):
    """Top grasp of a foot: above, approach, pregrasp, grasp, lift (``foot.pickup_path``)."""
    grab, frame = grasp_pose(p, grasp)
    positions = (
        grab + 0.095 * Z + 0.13 * Z,
        grab + 0.095 * Z,
        grab + 0.025 * Z,
        grab,
        grab + 0.095 * Z,
    )
    rng = np.random.default_rng(41)
    low, high = 0.3 * np.array(home) + 0.7 * arm.lower, 0.3 * np.array(home) + 0.7 * arm.upper
    for seed in (home, *rng.uniform(low, high, size=(9, 7))):
        q = arm.inverse(grab, frame, seed)
        if q is None:
            continue
        back = solve(arm, q, frame, reversed(positions[:3]))
        lift = arm.inverse(positions[-1], frame, q)
        if back and lift is not None:
            return (*reversed(back), q, lift)
    return None


def pickup_foot(sim, arm, env, grasp, *, part, side):
    p, _ = part_pose(env.state, part)
    path = pickup_path(arm, p, grasp, env.command[side][:7])
    if path is None:
        return "pickup-ik"
    closed = np.asarray(grasp.close) if grasp.close is not None else CLOSED
    for phase, q, hand, duration in (
        ("above", path[0], OPEN, 145),
        ("approach", path[1], OPEN, 90),
        ("pregrasp", path[2], OPEN, 45),
        ("grasp", path[3], OPEN, 54),
        ("oppose", path[3], THUMB_FIRST, 32),
        ("close", path[3], closed, 84),
        ("lift", path[4], closed, 105),
        ("hold", path[4], closed, 60),
    ):
        sim.status(f"{part}: {phase}")
        env.apply(side, q, hand)
        env.tick(duration)
    f, _ = part_pose(env.state, part)
    return "lifted" if f[2] - p[2] >= 0.045 else "lost-pickup"


def servo(sim, env, arm, grasp, expected, *, part, leg_name, side):
    """Bring the held foot onto the leg's end under lateral and tilt feedback, then open
    and retreat (``foot.servo``, flexible yaw)."""
    wait = 0
    filtered = None
    limit_ticks = 660
    recent_heights = deque(maxlen=21)
    closed = np.asarray(grasp.close) if grasp.close is not None else CLOSED
    sim.status(f"{part}: fit onto {leg_name}")
    for n in range(limit_ticks + 180):
        f, r = part_pose(env.state, part)
        leg, lr = part_pose(env.state, leg_name)
        hand, hr = pose(env.state["end_effectors"][side]["palm"])
        axis = lr[:, 2]
        goal = leg + 3.75 * METRES * axis
        height = float((f - goal) @ axis)
        xy = goal + height * axis - f
        correction = Rotation.from_matrix(align_axes(r[:, 2], axis)).as_rotvec()
        radial = float(np.linalg.norm(xy))
        angle = float(np.linalg.norm(correction))
        rim_clearance = METRES * (1.0 + 0.9 * np.sin(angle)) + 0.002
        recent_heights.append(height)
        if n >= limit_ticks and recent_heights[0] - recent_heights[-1] < 0.0012:
            return "insert-timeout"
        if f[2] < -0.46 or r[2, 2] < 0.65:
            return "lost-transport"
        if matches(env.state) == expected and abs(height) < 0.0007:
            wait += 1
            if wait >= 6:
                sim.status(f"{part}: release")
                q = env.command[side][:7]
                for t in (0.25, 0.5, 0.75, 1.0):
                    env.apply(side, q, (1 - t) * closed + t * OPEN)
                    env.tick(15)
                palm, matrix = pose(env.state["end_effectors"][side]["palm"])
                q = arm.inverse(palm + 0.075 * Z, matrix, env.command[side][:7])
                if q is None:
                    for up in (0.045, 0.025, 0.015):
                        for degrees in (0, -8, 8, -15, 15, -25, 25):
                            turn = Rotation.from_rotvec(np.deg2rad(degrees) * Z).as_matrix()
                            q = arm.inverse(palm + up * Z, turn @ matrix, env.command[side][:7])
                            if q is not None:
                                break
                        if q is not None:
                            break
                if q is None:
                    return "retreat-ik"
                env.apply(side, q, OPEN)
                return "opened"
        else:
            wait = 0
        target_height = (
            max(0.07, height)
            if radial > 0.025
            else 0.028
            if radial > 0.0012 or angle > 0.035
            else -0.0002
        )
        raw_xy = xy
        xy = limit(0.75 * xy, 0.006 if abs(height) > 0.022 else 0.00065)
        dz = np.clip(0.7 * (target_height - height), -0.00055 if height < 0.026 else -0.005, 0.007)
        rot = Rotation.from_rotvec(limit(0.6 * correction, np.deg2rad(1.2))).as_matrix()
        point = f + rot @ (hand - f) + xy + axis * dz
        if part in NEAR_FEET and radial < 0.012 and height < 0.04:
            if filtered is None:
                filtered = np.r_[raw_xy, correction]
            else:
                filtered = 0.60 * filtered + 0.40 * np.r_[raw_xy, correction]
            commanded, _ = arm.palm_pose(env.command[side][:7])
            xy = limit(0.42 * filtered[:3], 0.00032)
            rot = Rotation.from_rotvec(limit(0.32 * filtered[3:], np.deg2rad(0.45))).as_matrix()
            dz = -0.00024 if radial < 0.0014 and angle < np.deg2rad(2) and height > 0 else 0.0
            if radial > 0.0014 and height < rim_clearance:
                dz = 0.00045
            point = f + rot @ (hand - f) + xy + axis * dz + 0.78 * (commanded - hand)
        else:
            filtered = None
        q = arm.inverse(point, rot @ hr, env.command[side][:7])
        if q is None:
            q = arm.inverse(0.5 * (hand + point), hr, env.command[side][:7])
        if q is None and height > rim_clearance:
            for degrees in (4, -4, 8, -8, 12, -12):
                yaw = Rotation.from_rotvec(np.deg2rad(degrees) * axis).as_matrix()
                q = arm.inverse(f + yaw @ (point - f), yaw @ rot @ hr, env.command[side][:7])
                if q is not None:
                    break
        if q is None and height >= METRES:
            q = arm.inverse(hand + 0.004 * axis, hr, env.command[side][:7])
        if q is None:
            return "insert-ik"
        env.apply(side, q, closed)
        env.tick(6)
    return "insert-timeout"


def fit_foot(sim, arm, grasp, *, expected, part, leg_name, side):
    """Pick a foot off the table, fit it onto a seated leg, open, and wait until it stays
    (``foot.run``)."""
    env = Probe(sim, sim.state())
    env.tick(42)
    if matches(env.state) != (expected[0], expected[1] - 1):
        return "fixture-not-seated"
    outcome = pickup_foot(sim, arm, env, grasp, part=part, side=side)
    if outcome != "lifted":
        return outcome
    outcome = servo(sim, env, arm, grasp, expected, part=part, leg_name=leg_name, side=side)
    if outcome != "opened":
        return outcome
    stable = 0
    sim.status(f"{part}: check it stays")
    for _ in range(240):
        state = env.tick()
        report = sim.contacts(None, 2000)
        pairs = [c["bodies"] for c in report["contacts"] if (c["normal_force"] or 0) > 0.05]
        robot = any(
            any("hand_" in b or "arm_AR5" in b for b in pair)
            and any(part in b or leg_name in b for b in pair)
            for pair in pairs
        )
        still = all(
            np.linalg.norm(state["objects"][name]["linear_velocity"]) <= 0.012
            and np.linalg.norm(state["objects"][name]["angular_velocity"]) <= 0.1
            for name in (part, leg_name)
        )
        good = not robot and still and not report["overflow"] and matches(state) == expected
        stable = (stable + 1) if good else 0
        if stable == 61:
            return "seated"
    return "unstable-after-release"


# ---------------------------------------------------------------------------- the run


def final_hold(sim, layout, expected):
    """61 ticks with every part in place and still, the seat upright on the table, the
    hands clear."""
    env = Probe(sim, sim.state())
    sim.status("final check")
    for _ in range(61):
        state = env.tick()
        if matches(state) != expected:
            return "whole-unstable"
        seat, seat_rotation = part_pose(state, SEAT)
        if seat_rotation[2, 2] < np.cos(np.deg2rad(4)) or abs(seat[2] - layout.table_top) >= 0.004:
            return "whole-seat-support"
        if not sim.hands_clear():
            return "whole-robot-contact"
        if any(
            np.linalg.norm(o["linear_velocity"]) > 0.012
            or np.linalg.norm(o["angular_velocity"]) > 0.1
            for o in state["objects"].values()
        ):
            return "whole-moving"
    return "whole-seated"


def run(sim: Sim, layout: Layout, mode: str = "whole", kinematics: dict | None = None) -> str:
    """Assemble from the reset scene (``whole.run``); the outcome: ``whole-seated`` on
    success, else ``<part>:<reason>``. ``mode``: ``whole``; ``one-leg`` (stop after the
    first leg); ``feet`` (the legs were placed seated at reset)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    arms_ = kinematics or arms()
    sim.status("settle")
    sim.act(
        {
            side: v["commands"]["arm"] + v["commands"]["hand"]
            for side, v in sim.state()["robots"].items()
        },
        42,
    )
    legs, caps = ORDER
    for index, (part, slot, side) in enumerate(legs, 1):
        if mode == "feet" or (mode == "one-leg" and index > 1):
            break
        arm = arms_[side]
        grasp = (
            LEG_GRASP
            if side == LEFT
            else replace(LEG_GRASP, az=-LEG_GRASP.az, roll=180, y=-LEG_GRASP.y, seed=None)
        )
        if part == "leg_3":
            grasp = replace(grasp, az=60, roll=180, seed=None)
        if part == "leg_2":
            grasp = replace(grasp, az=-60, roll=0, seed=None)
        lift_mm = pickup_leg(
            sim, arm, layout, grasp, part=part, side=side, pickup_only=part in {"leg_3", "leg_2"}
        )
        if lift_mm is None or lift_mm < 35:
            return f"{part}:pickup-failed"
        outcome = align(
            sim,
            arm,
            grasp,
            slot,
            part=part,
            side=side,
            stability_samples=4 if part in {"leg_2", "leg_3"} else 7,
            hover_height=0.0029 if part in {"leg_3", "leg_2"} else 0.0044,
            damped_approach=part == "leg_3",
        )
        if outcome != "captured":
            return f"{part}:{outcome}"
        close = grasp.close if grasp.close is not None else CLOSED
        outcome = insert(sim, arm, slot=slot, close=close, expected=index, part=part, side=side)
        if outcome != "seated":
            return f"{part}:{outcome}"
        if not home_after_release(sim, arm, side):
            return f"{part}:home-ik"
        if matches(sim.state()) != (index, 0):
            return f"{part}:home-unseated"
    if mode == "one-leg":
        return final_hold(sim, layout, (1, 0))
    leg_by_slot = {slot: part for part, slot, _ in legs}
    for index, (cap, slot, side) in enumerate(caps, 1):
        arm = arms_[side]
        grasp = cap_grasp(NEAR_FOOT_GRASP if cap in NEAR_FEET else FOOT_GRASP, side)
        outcome = fit_foot(
            sim, arm, grasp, expected=(4, index), part=cap, leg_name=leg_by_slot[slot], side=side
        )
        if outcome != "seated":
            return f"{cap}:{outcome}"
        later_same_side = any(entry[2] == side for entry in caps[index:])
        if later_same_side and not home_after_release(sim, arm, side):
            return f"{cap}:home-ik"
        if not later_same_side and index < len(caps) and not park_outward(sim, arm, side):
            return f"{cap}:park-ik"
        if matches(sim.state()) != (4, index):
            return f"{cap}:home-unseated"
    return final_hold(sim, layout, (4, 4))


def describe(outcome: str, mode: str = "whole") -> str:
    """The outcome in words, for the viewer. ``whole-seated`` is the research code's word for
    a run that ended well, also in the One leg mode, where one leg is all it places."""
    if outcome == "whole-seated":
        if mode == "one-leg":
            return "Leg seated: in its socket and still, the hands clear."
        return "Assembled: every part seated and still, the hands clear."
    part, _, reason = outcome.partition(":")
    if not reason:
        part, reason = "stool", outcome
    return f"Stopped at {part}: {reason.replace('-', ' ')}."

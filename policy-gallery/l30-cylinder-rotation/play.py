"""Rotate a cylinder in the L30 left hand (gallery entry ``l30-cylinder-rotation``).

``linker-sim-isaac gallery run l30-cylinder-rotation`` opens linker-sim-assets' L30 left bench
in the viewer: the L30 left hand lying palm up on the centre of LW-v0's table, its fingers
towards the arm-base column, under LW-v0's top camera. Pick a cylinder size in the panel and press
**Start**: the cylinder is placed in the hand in one of the policy's stored grasps, and the
policy turns it about the vertical until it drops (it leaves a 4 cm height window or tilts
more than 45°) or **Reset** is pressed. After 20 s an episode with a mean rotation speed of at
least 0.35 rad/s counts as a success under the training criterion; it keeps turning.

The policy is the teacher of an in-hand rotation policy trained in simulation (HORA). Besides
the hand's own state it reads privileged information from the simulator: where the cylinder
has moved since the start, its friction, mass and size. It needs the simulator; the hardware
policy is a student distilled from it, which this entry does not run.

The episode is the one the policy was trained with. Change it and the policy no longer sees or
does what it learned.

- Timing: physics 240 Hz (the assembly's ``<option>``), one decision every 12 steps (20 Hz).
- Action (16 values, clipped to [-1, 1]): each finger joint's target moves by action / 24 rad,
  clipped to 0.9 × its range. The wrist drive holds the wrist at 0; the four DIP joints of
  the fingers follow their PIP.
- Observation (111 values): the last 3 frames, oldest first, each the 16 joint positions
  normalized over their ranges, the 16 targets, and the 5 fingertip signals (each fingertip's
  contact force with the cylinder in the decision's last physics step, magnitude clipped to
  4 N, averaged with the previous decision's), clipped to ±5; at the start every frame is the
  start frame with no touch.
- Privileged input (9 values): the cylinder's displacement since the start, in the training
  frame; friction scale 1, mass 0.05 kg, centre-of-mass offset 0, the size.

The bench holds the hand in the orientation it was trained in, but elsewhere (on the table, not
0.15 m above it; the moving links stay at least 12 mm clear of the table): the stored grasps
are moved onto the bench by the rigid motion that takes the training hand base onto the
bench's (from the compiled assembly and ``policy.npz``; here a translation), and the
displacement is turned back. Gravity, the rotation about the vertical and the terminations do
not change under it.

The cylinder is the trained one (radius 2 cm × size, height 4 cm × size, 50 g at every size)
with a striped visual for seeing it turn: 8 sectors, light and dark blue, one orange-red. The
stripes have no mass and no contacts.

All six cylinders are rigid objects of the one environment, since the engine fixes its bodies
when the scene is built. The ones not in the hand are parked far below the scene, 0.6 m apart;
they fall together with nothing below them and one is put back each decision.
"""

from __future__ import annotations

import linker_sim_isaac

linker_sim_isaac.bootstrap()

import hashlib
import importlib.metadata
import math
import shutil
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import launch_simulation
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg, UsdFileCfg
from isaaclab.utils import configclass
from torch import nn

from linker_sim_isaac import assets, gallery

NAME = "l30-cylinder-rotation"
PHYSICS_HZ = 240
DECIMATION = 12
"""Physics steps per decision (20 Hz decisions)."""
ACTION_SCALE = 1 / 24
TARGET_LIMIT_SCALE = 0.9
OBS_CLIP = 5.0
TACTILE_CLIP = 4.0
TACTILE_SMOOTH = 0.5
HEIGHT_WINDOW = 0.02
MAX_TILT = math.radians(45)
MIN_ROT_SPEED = 0.35
SUCCESS_DECISIONS = 400
"""20 s: the training episode, after which the training criterion is reported."""
SIZES = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

ASSEMBLY = "assemblies/l30_left_bench/l30_left_bench.xml"
HAND = "left/hand_"
"""The prefix of the hand's names in the assembly (unit ``left``, part prefix ``hand_``)."""
PART = "hand_"
"""The prefix of the hand's names in its unit's own file (``left.xml``), as the engine sees them."""
COUPLED_FINGERS = ("index", "middle", "ring", "pinky")
"""Fingers whose DIP joint follows its PIP 1:1."""

STRIPES = 8
STRIPE_COLOURS = ("#E4572E", "#1F4E9C", "#F2F2F2")
"""Sector 0 (the turn marker), then dark and light alternating."""
ARC_SEGMENTS = 6

PARKING = {"origin": (-1.5, -1.5, -20.0), "spacing": 0.6, "columns": 3}
"""Where the cylinders not in the hand wait [m], environment frame: a grid far below it."""
CAMERA = {"eye": (0.1, -0.24, -0.2), "lookat": (0.3, 0.0, -0.42)}
"""Initial viewer camera [m], bench frame: above the table, looking into the open palm."""


# ---------------------------------------------------------------------------- artifacts


def extract_assembly(archive: Path, dest: Path) -> Path:
    """Unpack the archive into ``dest`` once; the scene file. Each caller unpacks into its own
    temporary sibling and renames it into place, so ``dest`` only ever appears complete. If
    another process got there first, the rename fails and its copy is used; ``dest`` is never
    removed."""
    target = dest / ASSEMBLY
    if target.is_file():
        return target
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=f".{dest.name}-"))
    try:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        if not (tmp / ASSEMBLY).is_file():
            raise RuntimeError(f"{archive.name} has no {ASSEMBLY}")
        try:
            tmp.rename(dest)
        except OSError:  # unpacked meanwhile by another process
            if not target.is_file():
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return target


class Actor(nn.Module):
    """The teacher's mean action: the privileged encoder (ELU after each layer, then tanh) on
    the raw privileged input, the trunk (ELU) on [normalized observation, latent], the linear
    mean head. Not clipped here."""

    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps
        self.register_buffer("obs_mean", torch.zeros(111))
        self.register_buffer("obs_std", torch.ones(111))
        self.encoder = nn.Sequential(
            nn.Linear(9, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 9), nn.ELU()
        )
        self.trunk = nn.Sequential(
            nn.Linear(120, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU()
        )
        self.head = nn.Linear(128, 16)

    @torch.no_grad()
    def forward(self, actor: np.ndarray, priv: np.ndarray) -> np.ndarray:
        a = torch.as_tensor(actor, dtype=torch.float32)[None]
        z = torch.tanh(self.encoder(torch.as_tensor(priv, dtype=torch.float32)[None]))
        x = torch.cat(((a - self.obs_mean) / (self.obs_std + self.eps), z), -1)
        return self.head(self.trunk(x))[0].double().numpy()


def load_policy(path) -> tuple[Actor, dict]:
    """The actor and the metadata (``meta/…``: joints in action order, fingertips in observation
    order, the training hand base pose, the cylinder, the source checkpoint)."""
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    meta = {k[5:]: v.item() if v.ndim == 0 else v for k, v in arrays.items() if k[:5] == "meta/"}
    weights = {
        k: torch.from_numpy(v) for k, v in arrays.items() if k[:5] != "meta/" and k != "obs_eps"
    }
    actor = Actor(float(arrays["obs_eps"]))
    actor.load_state_dict(weights)
    return actor.eval(), meta


def load_grasps(path) -> dict[float, dict]:
    """Per size: ``q`` (N, 16), ``object_pos`` (N, 3) and ``object_quat_xyzw`` (N, 4) in the
    training frame, ``source_row`` (N,)."""
    with np.load(path, allow_pickle=False) as f:
        keys = ("q", "object_pos", "object_quat_xyzw", "source_row")
        return {float(s): {k: f[f"{s:.1f}/{k}"] for k in keys} for s in f["scales"]}


# ---------------------------------------------------------------------------- the placement


def quat_mul(a, b):  # (w, x, y, z), as every quaternion here but the stored grasps'
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])  # fmt: skip


def quat_conj(q):
    return np.asarray(q, float) * np.array([1, -1, -1, -1])


def quat_matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def rotvec(q):
    """The rotation vector of a quaternion, the shorter way round."""
    q = -q if q[0] < 0 else q
    n = np.linalg.norm(q[1:])
    return q[1:] * (2 * math.atan2(n, q[0]) / n) if n > 1e-12 else 2 * q[1:]


def z_axis(q):
    w, x, y, z = q
    return np.array([2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)])


class Placement:
    """The rigid motion from the training frame to the bench's: it takes the training hand base
    pose (``policy.npz``) onto the hand base in the compiled assembly."""

    def __init__(self, bench_pos, bench_quat, train_pos, train_quat):
        self.quat = quat_mul(bench_quat, quat_conj(train_quat))
        self.quat /= np.linalg.norm(self.quat)
        self.rot = quat_matrix(self.quat)
        self.bench_pos, self.train_pos = np.asarray(bench_pos, float), np.asarray(train_pos, float)
        if not np.allclose(self.rot[:, 2], (0, 0, 1), atol=1e-9):
            # the episode reads ω_z, heights and gravity in the bench frame as in training
            raise ValueError("the bench turns the hand about other than the vertical")

    @classmethod
    def of(cls, model, meta: dict) -> Placement:
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        base = model.body(HAND + "lh_hand_base_link").id
        return cls(data.xpos[base], data.xquat[base], meta["hand_pos"], meta["hand_quat_wxyz"])

    def point(self, p):
        return self.bench_pos + self.rot @ (np.asarray(p, float) - self.train_pos)

    def orientation(self, q_wxyz):
        return quat_mul(self.quat, q_wxyz)

    def offset_back(self, d):
        """A displacement in the bench frame, in the training frame."""
        return self.rot.T @ d


# ---------------------------------------------------------------------------- the cylinders


def _numbers(values) -> str:
    return " ".join(repr(float(v)) for v in np.atleast_1d(values))


def _rgba(hex_colour: str) -> str:
    return _numbers([int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1.0])


def wedge(radius: float, half_height: float, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Sector ``k`` of :data:`STRIPES` as a prism (vertices, outward triangles). Caps, arc and
    the two radial faces have their own vertices, so the renderer's vertex normals keep the
    edges sharp and the arc round."""
    a = 2 * math.pi * (k + np.arange(ARC_SEGMENTS + 1) / ARC_SEGMENTS) / STRIPES
    ring = np.stack((radius * np.cos(a), radius * np.sin(a)), -1)
    n = len(ring)
    verts: list = []
    faces: list = []

    def add(points, triangles):
        faces.extend(np.asarray(triangles) + len(verts))
        verts.extend(points)

    def at(z):
        return np.column_stack((ring, np.full(n, z)))

    top, bottom = at(half_height), at(-half_height)
    add([(0, 0, half_height), *top], [(0, i + 1, i + 2) for i in range(n - 1)])
    add([(0, 0, -half_height), *bottom], [(0, i + 2, i + 1) for i in range(n - 1)])
    add([*top, *bottom], [t for i in range(n - 1)
                          for t in ((i, n + i, n + i + 1), (i, n + i + 1, i + 1))])  # fmt: skip
    for edge, order in ((0, (0, 1, 2, 0, 2, 3)), (n - 1, (0, 2, 1, 0, 3, 2))):
        quad = [(0, 0, half_height), (0, 0, -half_height), bottom[edge], top[edge]]
        add(quad, [order[:3], order[3:]])
    return np.array(verts, float), np.array(faces)


def cylinder_name(scale: float) -> str:
    """``cylinder_10`` for size 1.0: the body's and the collision geom's name (an engine's
    contact sensor tells the cylinders apart by it)."""
    return f"cylinder_{round(scale * 10):02d}"


def _write(path: Path, text: str) -> None:
    """Write ``text`` unless the file already holds it; atomically (a temporary sibling
    renamed over it), so a concurrent reader sees the old or the new file, never a part."""
    if path.is_file() and path.read_text() == text:
        return
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    with open(fd, "w") as f:
        f.write(text)
    Path(tmp).replace(path)


def cylinder_files(folder: Path, scale: float) -> list[Path]:
    """The files :func:`write_cylinder` writes for a size: its MJCF and its wedge meshes."""
    name = cylinder_name(scale)
    return [folder / f"{name}.xml", *(folder / f"{name}_stripe_{k}.obj" for k in range(STRIPES))]


def write_cylinder(folder: Path, meta: dict, scale: float) -> Path:
    """The cylinder of a size as an MJCF file in ``folder``, with its wedge meshes (OBJ): the
    trained collision cylinder (hidden, group 3) and :data:`STRIPES` visual wedges without
    mass or contacts, on a free joint. Rewritten only when its text changes."""
    folder.mkdir(parents=True, exist_ok=True)
    name = cylinder_name(scale)
    r, h = meta["cylinder_radius"] * scale, meta["cylinder_half_height"] * scale
    root = ET.Element("mujoco", model=name)
    ET.SubElement(root, "compiler", angle="radian")
    asset = ET.SubElement(root, "asset")
    body = ET.SubElement(ET.SubElement(root, "worldbody"), "body", name=name)
    ET.SubElement(body, "freejoint", name=f"{name}_joint")
    ET.SubElement(
        body, "geom", name=name, type="cylinder", size=_numbers([r, h]),
        mass=_numbers(meta["cylinder_mass"]), condim=str(int(meta["cylinder_condim"])),
        friction=_numbers(meta["cylinder_friction"]), solref=_numbers(meta["cylinder_solref"]),
        solimp=_numbers(meta["cylinder_solimp"]), group="3", contype="1", conaffinity="1",
    )  # fmt: skip
    for k in range(STRIPES):
        verts, faces = wedge(r, h, k)
        mesh = f"{name}_stripe_{k}"
        obj = "".join(f"v {_numbers(v)}\n" for v in verts)
        obj += "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces)
        _write(folder / f"{mesh}.obj", obj)
        ET.SubElement(asset, "mesh", name=mesh, file=f"{mesh}.obj")
        colour = STRIPE_COLOURS[0] if k == 0 else STRIPE_COLOURS[1 + k % 2]
        ET.SubElement(body, "geom", name=mesh, type="mesh", mesh=mesh, mass="0", contype="0",
                      conaffinity="0", group="1", rgba=_rgba(colour))  # fmt: skip
    ET.indent(root)
    path = folder / f"{name}.xml"
    _write(path, ET.tostring(root, encoding="unicode") + "\n")
    return path


def parking(i: int) -> tuple[float, float, float]:
    x, y, z = PARKING["origin"]
    row, column = divmod(i, PARKING["columns"])
    return (x + PARKING["spacing"] * column, y + PARKING["spacing"] * row, z)


# ---------------------------------------------------------------------------- scene building


def scene_files(artifacts: dict, meta: dict) -> dict:
    """The assembly unpacked, the cylinders written and every unit converted to USD, in the
    entry's cache (keyed by the archive's and the cylinders' bytes and the converter's version):
    ``assembly`` (its scene file), ``usd`` (name -> USD file), ``poses`` (unit -> pos, rot
    x, y, z, w)."""
    archive = Path(artifacts["l30_left_bench.tar.gz"])
    archive_sha256 = assets.sha256(archive)
    root = gallery.cache_dir() / NAME / "scene"
    assembly = extract_assembly(archive, root / archive_sha256[:16])
    cylinders = {s: write_cylinder(root / "cylinders", meta, s) for s in SIZES}
    digest = hashlib.sha256(archive_sha256.encode())
    digest.update(importlib.metadata.version(assets.CONVERTER).encode())
    for s in SIZES:  # exactly the files written, whatever else the folder holds
        for path in cylinder_files(root / "cylinders", s):
            digest.update(path.name.encode() + path.read_bytes())
    usd_dir = root / "usd" / digest.hexdigest()[:16]

    scene = ET.parse(assembly).getroot()
    sources = {m.get("name"): (assembly.parent / m.get("file")).resolve() for m in scene.iter("model")}
    sources |= {cylinder_name(s): path for s, path in cylinders.items()}
    usd = {}
    for name, mjcf in sources.items():
        usd[name] = usd_dir / f"{name}.usd"
        if not usd[name].is_file():
            assets.convert(mjcf, usd[name])
    poses = {}
    for frame in scene.find("worldbody").iter("frame"):
        attach = frame.find("attach")
        if attach is None:  # a frame that places no unit
            continue
        w, x, y, z = (float(v) for v in frame.get("quat", "1 0 0 0").split())
        pos = tuple(float(v) for v in frame.get("pos", "0 0 0").split())
        poses[attach.get("model")] = {"pos": pos, "rot": (x, y, z, w)}
    return {"assembly": assembly, "usd": usd, "poses": poses}


def simulation_cfg(assembly: Path, viewer: bool) -> SimulationCfg:
    """The assembly's ``<option>`` and ``<size>`` on MuJoCo-Warp, contacts from Newton's
    collision pipeline, the drives as Isaac Lab's implicit actuators with the files' gains."""
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    scene = ET.parse(assembly).getroot()
    option, size = scene.find("option"), scene.find("size")
    flag = option.find("flag")
    if round(1 / float(option.get("timestep"))) != PHYSICS_HZ:
        raise ValueError(f"{assembly.name}: timestep {option.get('timestep')} is not 1/{PHYSICS_HZ}")
    cfg = SimulationCfg(
        device="cuda:0",
        dt=float(option.get("timestep")),
        render_interval=DECIMATION // 3,  # 60 Hz in the viewer
        use_newton_actuators=False,
        physics=NewtonCfg(
            num_substeps=1,
            solver_cfg=MJWarpSolverCfg(
                integrator=option.get("integrator").lower(),
                solver=option.get("solver").lower(),
                iterations=int(option.get("iterations")),
                ls_iterations=int(option.get("ls_iterations")),
                cone=option.get("cone").lower(),
                impratio=float(option.get("impratio")),
                enable_multiccd=flag is None or flag.get("multiccd", "enable") == "enable",
                use_mujoco_contacts=False,
                nconmax=int(size.get("nconmax")),
                njmax=int(size.get("njmax")),
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            bvh_constructor_geometry="lbvh",
        ),
    )
    if viewer:
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

        cfg.visualizer_cfgs = NewtonGLVisualizerCfg(**CAMERA, window_width=1600, window_height=900)
    return cfg


def env_cfg(files: dict, meta: dict, viewer: bool = True) -> RotationEnvCfg:
    """One environment: the hand (its drives' gains from the file), the support, the top camera,
    the six cylinders parked, and the fingertips' contact sensor filtered to the cylinders."""
    usd, poses = files["usd"], files["poses"]
    joints = [PART + str(j) for j in meta["joints"]]
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=3.0)
    scene.hand = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/left",
        spawn=UsdFileCfg(usd_path=str(usd["left"])),
        init_state=ArticulationCfg.InitialStateCfg(
            **poses["left"], joint_pos={".*": 0.0}, joint_vel={".*": 0.0}
        ),
        actuators={
            "drives": ImplicitActuatorCfg(
                joint_names_expr=[*joints, PART + "lh_wrist_pitch"], stiffness=None, damping=None
            )
        },
    )
    scene.top_camera = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/top_camera",
        spawn=UsdFileCfg(usd_path=str(usd["top_camera"])),
        init_state=ArticulationCfg.InitialStateCfg(**poses["top_camera"], joint_pos={}, joint_vel={}),
        actuators={},
    )
    scene.support = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/support",
        spawn=UsdFileCfg(usd_path=str(usd["support"])),
        init_state=AssetBaseCfg.InitialStateCfg(**poses["support"]),
    )
    for i, s in enumerate(SIZES):
        name = cylinder_name(s)
        cylinder = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            spawn=UsdFileCfg(usd_path=str(usd[name])),
            init_state=RigidObjectCfg.InitialStateCfg(pos=parking(i), rot=(0, 0, 0, 1)),
        )
        setattr(scene, name, cylinder)
    tips = "|".join(str(t).removeprefix("lh_") for t in meta["fingertips"])
    scene.fingertips = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/left/Geometry/.*/" + PART + "lh_(" + tips + ")",
        filter_prim_paths_expr=[
            f"{{ENV_REGEX_NS}}/{cylinder_name(s)}/Geometry/{cylinder_name(s)}" for s in SIZES
        ],
        track_friction_forces=True,
    )
    cfg = RotationEnvCfg()
    cfg.scene = scene
    cfg.sim = simulation_cfg(files["assembly"], viewer)
    return cfg


@configclass
class RotationEnvCfg(DirectRLEnvCfg):
    decimation: int = DECIMATION
    episode_length_s: float = 1e9  # the episode is RotationScene's, not the environment's
    action_space: int = 16
    observation_space: int = 1
    state_space: int = 0


class RotationEnv(DirectRLEnv):
    """The scene stepped one decision at a time; the action is the 16 finger targets [rad].
    Episodes, observations and resets are :class:`RotationScene`'s."""

    cfg: RotationEnvCfg

    def __init__(self, cfg: RotationEnvCfg, meta: dict, **kwargs):
        super().__init__(cfg, **kwargs)
        hand = self.scene["hand"]
        self.act_ids = [hand.joint_names.index(PART + str(j)) for j in meta["joints"]]

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.scene["hand"].set_joint_position_target_index(target=actions, joint_ids=self.act_ids)

    def _apply_action(self) -> None:
        pass  # the targets set in _pre_physics_step are written every physics step

    def _get_observations(self) -> dict:
        return {"policy": torch.zeros(self.num_envs, 1, device=self.device)}

    def _get_rewards(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self):
        none = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return none, none


# ---------------------------------------------------------------------------- scene


class RotationScene:
    """The interactive episode. :meth:`press` takes the panel's buttons (``"start"`` with a size
    index, and optionally a stored grasp row; ``"reset"``); :meth:`step` advances one decision:
    :meth:`_begin` (the button, the policy), :meth:`_physics`, :meth:`_end` (the episode's
    bookkeeping).

    States: ``empty`` -> Start -> ``rotating`` -> (the cylinder drops) ``dropped``; Start or
    Reset from any state. Reset takes the cylinder out and returns the hand to its zero pose."""

    def __init__(self, env: RotationEnv, actor: Actor, meta: dict, grasps: dict, placement):
        self.env, self.actor, self.meta, self.grasps = env, actor, meta, grasps
        self.placement = placement
        self.device = env.device
        self.hand = env.scene["hand"]
        self.cylinders = [env.scene[cylinder_name(s)] for s in SIZES]
        self.sensor = env.scene["fingertips"]
        names = self.hand.joint_names
        self.act_ids = env.act_ids
        self.follow = [
            (names.index(f"{PART}lh_{f}_dip"), names.index(f"{PART}lh_{f}_pip")) for f in COUPLED_FINGERS
        ]
        limits = self.hand.data.joint_pos_limits.torch[0, self.act_ids].double().cpu().numpy()
        self.tip_rows = [self.sensor.body_names.index(PART + str(t)) for t in meta["fingertips"]]
        self.columns = [self.sensor.filter_object_names.index(cylinder_name(s)) for s in SIZES]
        self.origin = env.scene.env_origins[0].double().cpu().numpy()
        m = meta["cylinder_mass"]
        for s, c in zip(SIZES, self.cylinders):  # what the engine holds is the trained cylinder
            r, h = meta["cylinder_radius"] * s, 2 * meta["cylinder_half_height"] * s
            inertia = np.diag([m * (3 * r * r + h * h) / 12] * 2 + [m * r * r / 2]).ravel()
            held = c.data.body_inertia.torch[0, 0].double().cpu().numpy()
            if abs(float(c.data.body_mass.torch[0, 0]) - m) > 1e-6 * m or not np.allclose(
                held, inertia, rtol=1e-5, atol=1e-12
            ):
                raise RuntimeError(f"{cylinder_name(s)} does not have the trained mass and inertia")
        self._zero_velocity = torch.zeros(1, 6, device=self.device)
        self._next_park = 0
        self.sent = torch.zeros(1, len(self.act_ids), device=self.device)  # the targets held
        self._init_episode(limits)
        self._clear()  # every cylinder parked

    # -- shared with linker-sim-mujoco

    def _init_episode(self, limits):
        self.lo, self.hi = limits[:, 0], limits[:, 1]
        self.target_lo, self.target_hi = self.lo * TARGET_LIMIT_SCALE, self.hi * TARGET_LIMIT_SCALE
        self.rng = np.random.default_rng()
        self.speed = 0.0  # simulated seconds per wall-clock second (set by the viewer loop)
        self.size = None  # index into SIZES of the cylinder in the hand
        self.state, self.pending = "empty", None
        self.message = self.status()

    def press(self, button: str, size: int | None = None, row: int | None = None):
        """Queue a button press; it takes effect at the next :meth:`step`."""
        self.pending = (button, size, row)

    def _start(self, size: int, row: int | None):
        """The chosen size's cylinder in a stored grasp (random unless ``row`` is given)."""
        self._clear()
        g = self.grasps[SIZES[size]]
        row = int(self.rng.integers(len(g["q"]))) if row is None else row
        q0 = g["q"][row].astype(np.float64)
        x, y, z, w = g["object_quat_xyzw"][row].astype(np.float64)
        pos = self.placement.point(g["object_pos"][row])
        quat = self.placement.orientation((w, x, y, z))
        self.size, self.row = size, row
        self._write_start(q0, pos, quat)
        self.targets = q0.copy()
        self.anchor, self.pos, self.prev_quat, self.axis0 = pos, pos, quat, z_axis(quat)
        self.prev_raw = np.zeros(5)
        self.frames = [self._frame(q0, self.targets, np.zeros(5))] * 3
        self.priv_static = np.array([1.0, self.meta["cylinder_mass"], 0, 0, 0, SIZES[size]])
        self.decisions, self.rot, self.omega, self.verdict = 0, 0.0, 0.0, None
        self.state, self.reason = "rotating", ""
        self.message = self.status()

    def _reset(self):
        self._clear()
        self._write_rest()
        self.size, self.state = None, "empty"
        self.message = self.status()

    def _frame(self, q, targets, tactile) -> np.ndarray:
        dof_norm = (2 * q - self.hi - self.lo) / (self.hi - self.lo + 1e-8)
        return np.clip(np.concatenate((dof_norm, targets, tactile)), -OBS_CLIP, OBS_CLIP)

    def _decide(self) -> np.ndarray:
        """The new targets from the policy's mean action."""
        offset = self.placement.offset_back(self.pos - self.anchor)
        priv = np.clip(np.concatenate((offset, self.priv_static)), -OBS_CLIP, OBS_CLIP)
        self.action = np.clip(self.actor(np.concatenate(self.frames), priv), -1.0, 1.0)
        self.targets = np.clip(self.targets + ACTION_SCALE * self.action, self.target_lo, self.target_hi)
        return self.targets

    def _after(self, q, pos, quat, forces):
        """After a decision's physics: the fingertip signal, ω_z, the terminations."""
        dt = DECIMATION / PHYSICS_HZ
        self.omega = float(rotvec(quat_mul(quat, quat_conj(self.prev_quat)))[2] / dt)
        self.pos, self.prev_quat = pos, quat
        raw = np.minimum(forces, TACTILE_CLIP)
        tactile = TACTILE_SMOOTH * raw + (1 - TACTILE_SMOOTH) * self.prev_raw
        self.prev_raw = raw
        self.decisions += 1
        self.rot += self.omega
        # The training criterion is judged before the terminations, on purpose: the training
        # evaluation counts an episode that reaches its time limit as held even if it ends
        # there, as the research reference runner does (held at decision 400, then checked).
        # A drop at decision 400 is still a success; at 401 it keeps the verdict.
        if self.decisions == SUCCESS_DECISIONS:
            self.verdict = self.rot / self.decisions >= MIN_ROT_SPEED
        if abs(pos[2] - self.anchor[2]) > HEIGHT_WINDOW:
            self.state, self.reason = "dropped", "it left the 4 cm height window"
        elif float(np.clip(z_axis(quat) @ self.axis0, -1, 1)) < math.cos(MAX_TILT):
            self.state, self.reason = "dropped", "it tilted more than 45°"
        self.frames = [*self.frames[1:], self._frame(q, self.targets, tactile)]
        self.message = self.status()

    def status(self) -> str:
        if self.state == "empty":
            return "Pick a size and press Start."
        t = self.decisions * DECIMATION / PHYSICS_HZ
        mean = self.rot / max(self.decisions, 1)
        turns = self.rot * DECIMATION / PHYSICS_HZ / (2 * math.pi)
        text = (f"{SIZES[self.size]:.1f}× cylinder, {t:.1f} s: {turns:.2f} turns, "
                f"mean {mean:.2f} rad/s, now {self.omega:.2f} rad/s")  # fmt: skip
        if self.verdict is not None:
            text += f". At 20 s: {'success' if self.verdict else 'too slow'} (training criterion)"
        if self.state == "dropped":
            text += f". Dropped: {self.reason}"
        return text + "."

    def _begin(self):
        """The pending button; the new targets while rotating (else None: hold)."""
        if self.pending is not None:
            (button, size, row), self.pending = self.pending, None
            if button == "reset":
                self._reset()
            elif button == "start":
                self._start(size, row)
        return self._decide() if self.state == "rotating" else None

    def _end(self, viewer_reset: bool):
        """After the decision's physics: the viewer's own Reset, or the episode's bookkeeping."""
        if viewer_reset:
            self._reset()
        elif self.state == "rotating":
            self._after(*self._read())

    def step(self):
        """One decision."""
        self._end(self._physics(self._begin()))

    # -- the engine

    def _read(self):
        """Joint positions (16), the cylinder's position and orientation (w, x, y, z) in the
        bench frame, the fingertips' contact force magnitudes with it (5)."""
        q = self.hand.data.joint_pos.torch[0, self.act_ids].double().cpu().numpy()
        pose = self.cylinders[self.size].data.root_link_pose_w.torch[0].double().cpu().numpy()
        x, y, z, w = pose[3:]
        force = self.sensor.data.force_matrix_w.torch[0, self.tip_rows, self.columns[self.size]]
        forces = force.double().norm(dim=-1).cpu().numpy()
        return q, pose[:3] - self.origin, np.array([w, x, y, z]), forces

    def _write_hand(self, q: torch.Tensor):
        """All joints at ``q`` (the default pose with the 16 policy joints set), at rest, with
        their targets there (the wrist's at 0)."""
        for follower, leader in self.follow:
            q[0, follower] = q[0, leader]
        self.hand.write_joint_position_to_sim_index(position=q)
        self.hand.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q))
        self.hand.set_joint_position_target_index(target=q)
        self.sent = q[:, self.act_ids].clone()

    def _write_start(self, q0, pos, quat):
        f32 = dict(device=self.device, dtype=torch.float32)
        joint = self.hand.data.default_joint_pos.torch.clone()
        joint[0, self.act_ids] = torch.tensor(q0, **f32)
        self._write_hand(joint)
        w, x, y, z = quat
        root = torch.tensor([[*(pos + self.origin), x, y, z, w]], **f32)
        cylinder = self.cylinders[self.size]
        cylinder.write_root_pose_to_sim_index(root_pose=root)
        cylinder.write_root_velocity_to_sim_index(root_velocity=self._zero_velocity)

    def _write_rest(self):
        """The hand back in its default (zero) pose, at rest."""
        self._write_hand(self.hand.data.default_joint_pos.torch.clone())

    def _physics(self, targets) -> bool:
        """One decision of physics towards ``targets`` (None: hold the last ones); True if the
        viewer's Reset was pressed. Parks one waiting cylinder per decision, in turn: they fall
        together, 0.6 m apart with nothing below. A dropped cylinder that fell off the table is
        parked too."""
        self._next_park = (self._next_park + 1) % len(self.cylinders)
        if self._next_park != self.size:
            self._park(self._next_park)
        if self.state == "dropped":
            height = float(self.cylinders[self.size].data.root_link_pose_w.torch[0, 2]) - self.origin[2]
            if height < self.anchor[2] - 2.0:
                self._park(self.size)
        if targets is not None:
            self.sent = torch.tensor(targets, device=self.device, dtype=torch.float32)[None]
        _, _, terminated, _, _ = self.env.step(self.sent)
        return bool(terminated[0])

    def _park(self, i: int):
        c = self.cylinders[i]
        c.write_root_pose_to_sim_index(root_pose=c.data.default_root_pose.torch)
        c.write_root_velocity_to_sim_index(root_velocity=self._zero_velocity)

    def _clear(self):
        """Every cylinder parked."""
        for i in range(len(self.cylinders)):
            self._park(i)


# ---------------------------------------------------------------------------- viewer


class Panel:
    """The panel in the viewer: the size, Start and Reset, the status."""

    def __init__(self, scene: RotationScene):
        self.scene, self.choice = scene, SIZES.index(1.0)
        self.labels = [f"{s:.1f}× ({40 * s:.0f} mm)" for s in SIZES]

    def __call__(self, imgui):
        if not imgui.collapsing_header(NAME, imgui.TreeNodeFlags_.default_open.value):
            return
        s = self.scene
        _, self.choice = imgui.combo("Size", self.choice, self.labels)
        if imgui.button("Start"):
            s.press("start", self.choice)
        imgui.same_line()
        if imgui.button("Reset"):
            s.press("reset")
        imgui.text_wrapped(s.message)
        imgui.text(f"Speed: {s.speed:.2f}x real time")


# ---------------------------------------------------------------------------- entry point


def run(artifacts: dict, script=None, viewer: bool = True) -> None:
    """Open the scene in the viewer; returns when the window is closed. ``script(scene, viz)``,
    if given, is called before every decision and returns False to close the scene (the tests
    press the buttons with it; ``viz`` is None without the viewer)."""
    actor, meta = load_policy(artifacts["policy.npz"])
    grasps = load_grasps(artifacts["grasps.npz"])
    files = scene_files(artifacts, meta)
    placement = Placement.of(mujoco.MjModel.from_xml_path(str(files["assembly"])), meta)
    cfg = env_cfg(files, meta, viewer)
    with launch_simulation(cfg, {"headless": not viewer}):
        env = RotationEnv(cfg, meta)
        env.reset()
        scene = RotationScene(env, actor, meta, grasps, placement)
        viz = env.sim.visualizers[0] if viewer else None
        if viz is not None:
            viz.register_ui_callback(Panel(scene), position="panel")
        clock = paced = (time.perf_counter(), 0)  # (wall time, decisions)
        decisions = 0
        while (viz is None or viz.is_running()) and (script is None or script(scene, viz) is not False):
            scene.step()
            decisions += 1
            now = time.perf_counter()
            if now - clock[0] > 0.5:
                scene.speed = (decisions - clock[1]) * env.step_dt / (now - clock[0])
                clock = (now, decisions)
            if viz is None:
                continue  # no pacing without the viewer (the tests)
            ahead = (decisions - paced[1]) * env.step_dt - (now - paced[0])
            if ahead > 0:  # never faster than real time
                time.sleep(ahead)
            elif ahead < -0.25:  # fell behind or paused: don't catch up
                paced = (now, decisions)
        env.close()

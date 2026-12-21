"""Assemble the Fabrica stool (gallery entry ``stool-assembly``).

``linker-sim-isaac gallery run stool-assembly`` opens one LW-v0 workstation in the viewer with
the nine parts of a stool on the table: a seat (face down), four legs and four feet, scaled
2.5x. Both arms and O6 hands put it together: each leg into its socket in the seat, then a
foot onto the end of each leg. The stool is the ``stool_circular`` model of the Fabrica
project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica).

The controller is scripted, not learned (``controller.py``): every tick it reads the
ground truth of the simulator (the parts' and palms' poses, the contacts) and corrects the
arm's path from it. It runs on one fixed layout (``default``). It is fabrica-stool-gt's
controller, retuned for linker-sim-isaac 2.0.

Modes (the panel):

- **Whole stool, replay** (opens playing): a recorded run of the controller on this
  product's physics (linker-lw-v0 2.0.0; 365 s), shown by posing the robot and parts
  frame by frame, without stepping physics. **Speed** cycles 1x / 2x / 4x / 8x.
- **Whole stool, live**: the controller assembles the stool on live physics. It succeeds in
  about 80% of runs (33 of 40 measured) in about 370-520 s of simulated time; every failure
  is a leg that jams, tips after its release, or cannot be aligned within the arm's reach.
  The physics runs as fast as the machine allows: 1-1.5x real time on an RTX 4090.
- **One leg, live** (about 45 s, a few up to 150 s) and **Feet, live** (the four legs placed
  in their sockets, then the four feet; about 185 s): 20 of 20 runs each.

**Start** runs a live mode from the reset scene; **Pause** holds it; **Reset** puts every
part back. The status line shows what the controller is doing, how many legs and feet are
in place, the simulated time and the speed.

Robot: LW-v0 as shipped, both arms taking joint targets (``ArmAction``) and both hands
taking shaft targets (``HandAction``), at 60 Hz. Contacts are read from the MuJoCo-Warp
solver, as the controller was developed with: each contact's bodies, geoms and normal force
(none if it makes no constraint).
"""

from __future__ import annotations

import linker_sim_isaac

linker_sim_isaac.bootstrap()

import importlib.util
import io
import sys
import tarfile
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import launch_simulation

from linker_sim_isaac import physics, workstation

ARCHIVE = "fabrica_stool.tar.gz"
CAMERA = {"eye": (1.15, -0.75, 0.05), "lookat": (0.36, 0.0, -0.42)}
"""Initial viewer camera [m], environment frame: in front of the table, right of the seat."""
RENDER_EVERY = 2  # live modes: render every 2nd control tick (30 frames per simulated second)
REPLAY_SPEEDS = (1, 2, 4, 8)
REPLAY_SPEED = 4  # the replay opens playing at this speed
FRAME_TIME = 1 / 60  # wall-clock seconds per viewer frame when no physics runs
MODES = {
    "replay": "Whole stool, replay",
    "whole": "Whole stool, live",
    "one-leg": "One leg, live",
    "feet": "Feet, live",
}


def _controller():
    """``controller.py`` from this folder, registered before it runs (dataclasses)."""
    name = f"{__name__}_controller"
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("controller.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


controller = _controller()


# ---------------------------------------------------------------------------- artifacts


def load_archive(path) -> dict[str, bytes]:
    """The files of ``fabrica_stool.tar.gz`` by name."""
    with tarfile.open(path, "r:gz") as archive:
        files = {
            Path(member.name).name: archive.extractfile(member).read()
            for member in archive.getmembers()
            if member.isfile()
        }
    expected = {f"{i}.obj.gz" for i in range(9)} | {"collisions.npz", "whole_replay.npz"}
    if missing := expected - set(files):
        raise RuntimeError(f"{ARCHIVE} lacks {', '.join(sorted(missing))}")
    return files


def load_parts(files):
    """Each part's collision pieces, visual mesh and mass, at 2.5x."""
    with np.load(io.BytesIO(files["collisions.npz"])) as archive:
        parts = {name: controller.collision_parts(archive, name) for name in controller.NAMES}
    visuals = {
        name: controller.visual_part(files[f"{controller.NUMBERS[name]}.obj.gz"], name)
        for name in controller.NAMES
    }
    masses = {name: controller.mass(parts[name]) for name in controller.NAMES}
    return parts, visuals, masses


def load_replay(files) -> dict:
    with np.load(io.BytesIO(files["whole_replay.npz"])) as d:
        return {k: d[k] for k in d.files}


# ---------------------------------------------------------------------------- environment


STOOL_SOLVER = {"integrator": "implicitfast", "impratio": 10.0}
"""The stool scene's solver options: linker-lw-v0 2.0.0's, not LW-v0's own (the discrete integrator
and impratio 1000 from 2.3.0 on). The controller was tuned on them, while a held foot still slipped
in the hand; under LW-v0's options the feet are held firmly and the controller does not fit them
yet. The other gallery entries use LW-v0's options."""


def env_cfg(layout, visuals, masses, viewer: bool = True) -> workstation.LWv0EnvCfg:
    """One LW-v0 environment, its default actions (both arms and hands), the nine parts at
    their places on the table, the solver sized for their contacts and with :data:`STOOL_SOLVER`
    (as the controller was developed with), and the viewer."""
    from linker_sim_isaac import objects

    cfg = workstation.LWv0EnvCfg()
    cfg.scene.num_envs = 1
    cfg.sim.physics.solver_cfg.nconmax = 2048
    cfg.sim.physics.solver_cfg.njmax = 8192
    cfg.sim.physics.solver_cfg.integrator = STOOL_SOLVER["integrator"]
    cfg.sim.physics.solver_cfg.impratio = STOOL_SOLVER["impratio"]
    cfg.sim.render_interval = physics.DECIMATION * RENDER_EVERY  # live modes; replay renders itself
    for name in controller.NAMES:
        position, quat_wxyz = layout.place(name)
        w, x, y, z = quat_wxyz
        setattr(
            cfg.scene,
            name,
            objects.object_cfg(
                layout.parts[name],
                masses[name],
                pos=tuple(position),
                rot=(x, y, z, w),
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                visual=visuals[name],
            ),
        )
    if viewer:
        from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

        cfg.sim.visualizer_cfgs = NewtonGLVisualizerCfg(
            **CAMERA, window_width=1600, window_height=900
        )
    return cfg


def count_due(previous: int | None, k: int, last: int) -> bool:
    """Whether the replay's parts-in-place count is due when entry ``k`` is shown after
    ``previous``: about once a second of replay (every 15 entries) and at the last entry. At
    speed a frame skips entries, so it is due when ``k`` enters a new group of 15, not when it
    is a multiple of 15."""
    return previous is None or k // 15 != previous // 15 or k == last


class Interrupted(Exception):
    """The panel asked for another mode, a reset, or the window closed: the run stops."""


class LiveSim:
    """``controller.Sim`` on the live environment. ``act`` steps the physics, renders every
    ``RENDER_EVERY``-th tick and serves the panel; a reset, a mode change or closing the
    window raises :class:`Interrupted` there, which unwinds the controller."""

    def __init__(self, scene: StoolScene):
        self.scene = scene
        env = scene.env
        self.env = env
        self.origin = env.scene.env_origins[0]
        self.ids = torch.tensor([0], dtype=torch.int64, device=env.device)
        self.objects = {name: env.scene[name] for name in controller.NAMES}
        self.robots = {side: env.scene[side] for side in workstation.SIDES}
        self.action = workstation.home_action(env)[0].clone()
        from isaaclab_newton.physics import NewtonManager

        self.manager = NewtonManager
        self.host = None  # the solver's host MuJoCo model: body and geom names

    # -- controller.Sim

    def state(self) -> dict:
        objects = {}
        for name, body in self.objects.items():
            pose = body.data.root_link_pose_w.torch[0]
            velocity = body.data.root_link_vel_w.torch[0]
            objects[name] = {
                "position": (pose[:3] - self.origin).tolist(),
                "orientation_wxyz": _wxyz(pose[3:].tolist()),
                "linear_velocity": velocity[:3].tolist(),
                "angular_velocity": velocity[3:].tolist(),
            }
        palms = {}
        for side, robot in self.robots.items():
            position, rotation = workstation.palm_pose_w(robot)
            palms[f"{side}_arm"] = {
                "palm": {
                    "position": (position[0] - self.origin).tolist(),
                    "orientation_wxyz": _wxyz(rotation[0].tolist()),
                }
            }
        return {"objects": objects, "end_effectors": palms, "robots": self._commands()}

    def contacts(self, bodies=None, limit=2000) -> dict:
        found, overflow = self._contacts()
        return {**controller.select_contacts(found, bodies, limit), "overflow": overflow}

    def hands_clear(self) -> bool:
        return controller.hands_clear(self._contacts()[0])

    def act(self, joint_targets: dict, steps: int) -> None:
        left, right = joint_targets["left_arm"], joint_targets["right_arm"]
        if len(left) != 13 or len(right) != 13:
            raise ValueError("joint targets need seven arm and six hand commands per side")
        values = [*left[:7], *right[:7], *left[7:], *right[7:]]
        self.action = torch.tensor(values, dtype=torch.float32, device=self.env.device)
        for _ in range(steps):
            self.scene.serve()
            _, _, terminated, truncated, _ = self.env.step(self.action[None])
            if bool(terminated[0]) or bool(truncated[0]):  # the viewer's own reset
                raise Interrupted
            self.scene.ticked()

    def status(self, text: str) -> None:
        self.scene.doing = text

    # -- the environment

    def reset(self, mode: str) -> None:
        """The case: every part at its place (as the research's ``load_case``), the legs
        seated for Feet, the robot at home."""
        env = self.env
        env.reset(env_ids=self.ids, seed=0)
        self.action = workstation.home_action(env)[0].clone()
        layout = self.scene.layout
        for name in controller.NAMES:
            self.place(name, *layout.place(name))
        if mode == "feet":
            seat = self.state()["objects"][controller.SEAT]["position"]
            for leg, slot, _ in controller.ORDER[0]:
                self.place(leg, layout.seated(seat, slot), [1.0, 0.0, 0.0, 0.0])

    def place(self, name, position, quat_wxyz) -> None:
        w, x, y, z = quat_wxyz
        pose = torch.tensor([[*position, x, y, z, w]], dtype=torch.float32, device=self.env.device)
        pose[0, :3] += self.origin
        body = self.objects[name]
        body.write_root_pose_to_sim_index(root_pose=pose, env_ids=self.ids)
        body.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros((1, 6), device=self.env.device), env_ids=self.ids
        )
        self.env.sim.forward()

    def pose_frame(self, replay: dict, k: int) -> None:
        """Show entry ``k`` of the replay: joints and part poses, no physics step."""
        for side, robot in self.robots.items():
            names = [str(n) for n in replay[f"joint_names_{side}_arm"]]
            q = dict(zip(names, replay[f"q_{side}_arm"][k].tolist(), strict=True))
            robot.write_joint_position_to_sim_index(
                position=torch.tensor([[q[n] for n in robot.joint_names]], device=self.env.device)
            )
        for i, name in enumerate(str(n) for n in replay["part_names"]):
            w, x, y, z = replay["part_q_wxyz"][k, i].tolist()
            pose = torch.tensor(
                [[*replay["part_p"][k, i].tolist(), x, y, z, w]],
                dtype=torch.float32,
                device=self.env.device,
            )
            pose[0, :3] += self.origin
            self.objects[name].write_root_link_pose_to_sim_index(root_pose=pose)
        self.env.sim.forward()

    def _commands(self) -> dict:
        """Each arm's last command as given and its hand's targets in effect."""
        values: dict[str, dict] = {}
        manager = self.env.action_manager
        for name in manager.active_terms:
            term = manager.get_term(name)
            robot = values.setdefault(f"{term.cfg.asset_name}_arm", {"commands": {}})
            if isinstance(term.cfg, workstation.arm.ArmActionCfg):
                robot["commands"]["arm"] = term.raw_actions[0].tolist()
            elif isinstance(term.cfg, workstation.hand.HandActionCfg):
                robot["commands"]["hand"] = term.processed_actions[0].tolist()
        return values

    def _contacts(self) -> tuple[list[dict], list[str]]:
        """The solver's contacts after the latest step, and the buffers that dropped work
        (as linker-skill-creator's ``read_contacts``, which the controller was developed
        with)."""
        import mujoco_warp
        import warp as wp

        solver = self.manager._solver
        data, model = solver.mjw_data, solver.mjw_model
        if self.host is None:
            self.host = solver.mj_model
        wp.synchronize_device(solver.device)
        detected = int(data.nacon.numpy()[0])
        capacity = int(data.naconmax)
        overflow = ["contacts"] if detected > capacity else []
        stored = min(detected, capacity)
        found = []
        if stored:
            contact = data.contact
            worlds = contact.worldid.numpy()[:stored]
            geoms = contact.geom.numpy()[:stored]
            addresses = contact.efc_address.numpy()[:stored]
            ids = wp.array(np.arange(stored, dtype=np.int32), dtype=int, device=data.nacon.device)
            forces = wp.zeros(stored, dtype=wp.spatial_vector, device=data.nacon.device)
            mujoco_warp.contact_force(model, data, ids, False, forces)
            forces = forces.numpy()
            host = self.host
            for index in range(stored):
                if int(worlds[index]) != 0:
                    continue
                pair = [int(g) for g in geoms[index]]
                found.append(
                    {
                        "bodies": [_body_name(host, g) for g in pair],
                        "geoms": [_geom_name(host, g) for g in pair],
                        "normal_force": float(forces[index][0])
                        if int(addresses[index][0]) >= 0
                        else None,
                    }
                )
        overflow += self._newton_overflow(model, capacity)
        try:
            bits = int(data.overflow.numpy()[0])
        except (AttributeError, IndexError, TypeError):
            bits = 0
        overflow += [f"solver-{name}" for bit, name in SOLVER_OVERFLOWS.items() if bits & bit]
        return found, overflow

    def _newton_overflow(self, model, capacity) -> list[str]:
        """Newton's collision buffers that overflowed (rigid contacts, triangle and
        mesh-mesh pairs), and the solver's input when Newton detects the collisions."""
        result = []
        counts = {}
        contacts = self.manager.get_contacts()
        narrow = getattr(self.manager._collision_pipeline, "narrow_phase", None)
        try:
            counts["rigid_contacts"] = (
                int(contacts.rigid_contact_count.numpy()[0]),
                int(contacts.rigid_contact_max),
            )
        except (AttributeError, IndexError, TypeError):
            pass
        for name, count, buffer, disabled in (
            (
                "triangle_pairs",
                "triangle_pairs_count",
                "triangle_pairs",
                ("has_meshes", "has_heightfields"),
            ),
            (
                "mesh_mesh_pairs",
                "shape_pairs_mesh_mesh_count",
                "shape_pairs_mesh_mesh",
                ("has_meshes",),
            ),
        ):
            n, b = getattr(narrow, count, None), getattr(narrow, buffer, None)
            if n is None and b is None and all(getattr(narrow, d, None) is False for d in disabled):
                continue
            if n is not None and b is not None:
                counts[name] = (int(n.numpy()[0]), int(b.shape[0]))
        if getattr(getattr(model, "opt", None), "run_collision_detection", None) is False and (
            "rigid_contacts" in counts
        ):
            counts["solver_input"] = (counts["rigid_contacts"][0], capacity)
        for name, (count, size) in counts.items():
            if count > size:
                result.append(name)
        return result


SOLVER_OVERFLOWS = {  # MuJoCo Warp OverflowType bits that mean dropped work
    1 << 0: "constraints",
    1 << 1: "constraint-nonzeros",
    1 << 2: "broadphase",
    1 << 3: "narrowphase",
    1 << 4: "ccd",
    1 << 5: "heightfield",
    1 << 8: "epa-horizon",
}


def _wxyz(xyzw):
    x, y, z, w = xyzw
    return [w, x, y, z]


def _body_name(model, geom: int) -> str:
    return "flex" if geom < 0 else str(model.body(int(model.geom_bodyid[geom])).name)


def _geom_name(model, geom: int) -> str:
    return "flex" if geom < 0 else (str(model.geom(geom).name) or f"geom{geom}")


# ---------------------------------------------------------------------------- scene


class StoolScene:
    """The interactive scene. The panel calls :meth:`press`; :meth:`step` runs one viewer
    frame: a replay frame, or a whole live run (the controller), during which
    :meth:`serve` keeps the viewer and panel going."""

    def __init__(self, env, viz, layout, replay, hook=None, sim=None):
        self.env, self.viz, self.layout, self.replay = env, viz, layout, replay
        self.hook, self.closed = hook, False  # hook(scene, viz) -> False closes the scene
        self.sim = LiveSim(self) if sim is None else sim  # a stand-in in the CPU tests
        self.kinematics = controller.arms()  # the arms' IK, built once for every run
        self.mode = "replay"
        self.speed_index = REPLAY_SPEEDS.index(REPLAY_SPEED)
        self.pending: list[tuple[str, str | None]] = []
        self.paused = False
        self.state = "ready"  # ready, running, done
        self.doing, self.message = "", ""
        self.outcome = None
        self.seated = (0, 0)
        self.sim_time = 0.0
        self.speed = 0.0  # simulated seconds per wall-clock second
        self._clock = (time.perf_counter(), 0.0)
        self._tick = 0
        self.fps, self._frames = 0.0, (time.perf_counter(), 0)  # replay frames per second
        self._select("replay")

    # -- panel

    def press(self, button: str, value: str | None = None) -> None:
        self.pending.append((button, value))

    @property
    def replay_speed(self) -> int:
        return REPLAY_SPEEDS[self.speed_index]

    # -- one viewer frame

    def step(self) -> None:
        self._handle()
        if self.mode == "replay":
            self._replay_frame()
        elif self.state == "running":
            self._run()
        else:
            self._render()
            time.sleep(FRAME_TIME)

    def serve(self) -> None:
        """Between two live ticks: the panel's requests, Pause, a closed window."""
        if self.hook is not None and self.hook(self, self.viz) is False:
            self.closed = True
        if not self._open() or self._interrupting():
            raise Interrupted
        self._handle()
        if not self.paused:
            return
        while self.paused:
            self._render()
            time.sleep(FRAME_TIME)
            if self.hook is not None and self.hook(self, self.viz) is False:
                self.closed = True
            if not self._open() or self._interrupting():
                raise Interrupted
            self._handle()
        self._clock = (time.perf_counter(), self.sim_time)  # the pause is not running time

    def _interrupting(self) -> bool:
        """A pending Reset, or another mode: either ends the live run (choosing the mode
        already shown changes nothing)."""
        return any(b == "reset" or (b == "mode" and v != self.mode) for b, v in self.pending)

    def ticked(self) -> None:
        self._tick += 1
        self.sim_time = self._tick / 60
        if self._tick % 15 == 0:
            self.seated = controller.matches(self.sim.state())
        now = time.perf_counter()
        wall, simulated = self._clock
        if now - wall > 0.5:
            self.speed = (self.sim_time - simulated) / (now - wall)
            self._clock = (now, self.sim_time)

    # -- internals

    def _open(self) -> bool:
        return not self.closed and (self.viz is None or self.viz.is_running())

    def _render(self) -> None:
        if self.viz is not None:
            self.env.sim.render()

    def _handle(self) -> None:
        pending, self.pending = self.pending, []
        for button, value in pending:
            if button == "mode" and value != self.mode:
                self._select(value)
            elif button == "reset":
                self._select(self.mode)
            elif button == "start" and self.mode != "replay" and self.state == "ready":
                self.state = "running"
            elif button == "pause" and self.mode == "replay" and self.state == "done":
                self._select("replay")  # Play after the end: from the start
            elif button == "pause":
                self.paused = not self.paused
            elif button == "speed":
                self.speed_index = (self.speed_index + 1) % len(REPLAY_SPEEDS)

    def _select(self, mode: str) -> None:
        self.mode = mode
        self.paused = False
        self._shown = None
        self.sim.reset(mode)
        self._tick, self.sim_time, self.speed = 0, 0.0, 0.0
        self.seated = controller.matches(self.sim.state())
        self.doing = ""
        self.outcome = None
        if mode == "replay":
            self.state = "running"
            self.replay_time, self._last = 0.0, time.perf_counter()
            self.message = (
                "A recorded run on linker-sim-isaac's physics and linker-lw-v0 2.0.0 "
                f"({float(self.replay['t'][-1]):.0f} s)."
            )
            self._show(0)
        else:
            self.state = "ready"
            self.message = "Press Start."

    def _run(self) -> None:
        self._clock = (time.perf_counter(), 0.0)
        try:
            outcome = controller.run(self.sim, self.layout, self.mode, self.kinematics)
        except Interrupted:
            if not self.pending and self._open():
                self._select(self.mode)  # the viewer's own reset: put the parts back
            return  # otherwise the next frame selects the new mode or resets
        self.state = "done"
        self.doing = ""
        self.seated = controller.matches(self.sim.state())
        self.outcome = outcome
        self.message = (
            f"{controller.describe(outcome, self.mode)} ({self.sim_time:.0f} s simulated)"
        )

    def _replay_frame(self) -> None:
        now = time.perf_counter()
        if not self.paused and self.state == "running":
            self.replay_time += (now - self._last) * self.replay_speed
        self._last = now
        t = self.replay["t"]
        k = min(int(np.searchsorted(t, self.replay_time, side="right")) - 1, len(t) - 1)
        if self.replay_time >= t[-1]:
            self.state, self.replay_time = "done", float(t[-1])
        self._show(max(k, 0))
        self._render()
        start, frames = self._frames
        if now - start > 0.5:
            self.fps, self._frames = (frames + 1) / (now - start), (now, 0)
        else:
            self._frames = (start, frames + 1)
        time.sleep(max(0.0, FRAME_TIME - (time.perf_counter() - now)))

    def _show(self, k: int) -> None:
        if self._shown == k:
            return
        previous, self._shown = self._shown, k
        self.sim.pose_frame(self.replay, k)
        self.sim_time = float(self.replay["t"][k])
        self.speed = self.replay_speed if not self.paused and self.state == "running" else 0.0
        if count_due(previous, k, len(self.replay["t"]) - 1):
            self.seated = controller.matches(self.sim.state())

    def replay_button(self) -> str:
        """The replay's Pause/Play button: Play when paused or at the end."""
        return "Pause" if self.state == "running" and not self.paused else "Play"

    def status_lines(self) -> list[str]:
        legs, feet = self.seated
        running = self.state == "running" and not self.paused
        lines = [self.message] if self.message else []
        if self.doing and self.mode != "replay":
            lines.append(f"Now: {self.doing}")
        lines.append(f"In place: {legs} of 4 legs, {feet} of 4 feet")
        rate = (
            f"{self.speed:.2f}x real time" if running else ("paused" if self.paused else "stopped")
        )
        lines.append(f"Simulated time: {self.sim_time:.1f} s ({rate})")
        return lines


# ---------------------------------------------------------------------------- viewer


class Panel:
    """The panel in the viewer: mode, the buttons, the status."""

    def __init__(self, scene: StoolScene):
        self.scene = scene
        self.keys = list(MODES)

    def __call__(self, imgui):
        if not imgui.collapsing_header("stool-assembly", imgui.TreeNodeFlags_.default_open.value):
            return
        s = self.scene
        changed, choice = imgui.combo("Mode", self.keys.index(s.mode), list(MODES.values()))
        if changed and self.keys[choice] != s.mode:  # ImGui reports the current item too
            s.press("mode", self.keys[choice])
        if s.mode == "replay":
            if imgui.button(s.replay_button()):
                s.press("pause")
            imgui.same_line()
            if imgui.button(f"Speed: {s.replay_speed}x"):
                s.press("speed")
        else:
            imgui.begin_disabled(s.state != "ready")
            if imgui.button("Start"):
                s.press("start")
            imgui.end_disabled()
            imgui.same_line()
            imgui.begin_disabled(s.state != "running")
            if imgui.button("Pause" if not s.paused else "Resume"):
                s.press("pause")
            imgui.end_disabled()
        imgui.same_line()
        if imgui.button("Reset"):
            s.press("reset")
        for line in s.status_lines():
            imgui.text_wrapped(line)
        imgui.text_wrapped(
            "Scripted controller on the simulator's ground truth; one fixed layout, parts 2.5x."
        )


# ---------------------------------------------------------------------------- entry point


def run(artifacts: dict, script=None) -> None:
    """Open the scene in the viewer; returns when the window is closed. ``script(scene,
    viz)``, if given, is called before every viewer frame and between live ticks, and returns
    False to close the scene (the tests press the buttons with it)."""
    files = load_archive(artifacts[ARCHIVE])
    parts, visuals, masses = load_parts(files)
    layout = controller.Layout(parts)
    replay = load_replay(files)
    cfg = env_cfg(layout, visuals, masses)
    with launch_simulation(cfg, {"headless": False}):
        env = gym.make("Linker-LW-v0", cfg=cfg).unwrapped
        env.reset()
        viz = env.sim.visualizers[0]
        scene = StoolScene(env, viz, layout, replay, hook=script)
        viz.register_ui_callback(Panel(scene), position="panel")
        while (
            viz.is_running()
            and not scene.closed
            and (script is None or script(scene, viz) is not False)
        ):
            scene.step()
        env.close()


__all__ = ["run", "StoolScene", "LiveSim", "controller"]

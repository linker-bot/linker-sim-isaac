"""The physics settings LW-v0 is simulated with.

The robot's own properties (masses, joint limits, drives, collision shapes and the
contact settings of its surfaces) are in LW-v0's files (``linker_sim_isaac.assets``); the contact
settings of objects are in ``linker_sim_isaac.objects``. The time step and the solver settings are
read from the ``<option>`` and ``<size>`` of ``lw_v0.xml``, so Isaac Lab runs what every MuJoCo
tool loading that file runs: 480 Hz, the discrete integrator, Newton solver with 30 iterations and 50
line-search iterations, elliptic cone, impratio 1000, multi-CCD, 256 contacts and 512
constraint rows per environment. Only the decision rate is linker-sim-isaac's own.

Importing this module imports nothing from Isaac Lab.
"""

from __future__ import annotations

from linker_sim_isaac import assets

__all__ = ["PHYSICS_HZ", "DECISION_HZ", "DECIMATION", "SOLVER", "settings", "simulation_cfg"]


def settings(assembly: str = assets.NAME) -> dict:
    """The time step [s], the solver settings and the capacity in an assembly's scene file
    (``<option>`` and ``<size>``). The station is simulated with LW-v0's (the constants below);
    ``linker_sim_isaac.workstation`` builds another assembly only if its settings are the same."""
    scene = assets.scene(assembly)
    option, size = scene.find("option"), scene.find("size")
    flag = option.find("flag")
    return {
        "timestep": float(option.get("timestep")),
        "solver": {
            "integrator": option.get("integrator"),
            "solver": option.get("solver"),
            "iterations": int(option.get("iterations")),
            "ls_iterations": int(option.get("ls_iterations")),
            "cone": option.get("cone"),
            "impratio": float(option.get("impratio")),
            # MuJoCo runs multi-CCD unless <flag multiccd="disable"/>.
            "multiccd": flag is None or flag.get("multiccd", "enable") == "enable",
        },
        "capacity": {"nconmax": int(size.get("nconmax")), "njmax": int(size.get("njmax"))},
    }


_settings = settings()

PHYSICS_HZ = round(1 / _settings["timestep"])
"""Physics steps per second (480). Collision detection runs every step."""
if 1 / PHYSICS_HZ != _settings["timestep"]:
    raise ValueError("lw_v0.xml's timestep is not 1/N s")

DECISION_HZ = 60
"""Actions per second; each action is held for PHYSICS_HZ // DECISION_HZ physics steps."""

DECIMATION = PHYSICS_HZ // DECISION_HZ
"""Physics steps per action (8)."""

SOLVER = _settings["solver"]
"""MuJoCo-Warp solver settings (names as in MJCF ``<option>``)."""

CAPACITY = _settings["capacity"]
"""Contacts and constraint rows reserved per environment."""


def simulation_cfg(device: str = "cuda:0"):
    """Isaac Lab's ``SimulationCfg`` with the settings above.

    MuJoCo-Warp solves the dynamics; Newton's collision pipeline finds the contacts
    (instead of MuJoCo-Warp's own collision code) every physics step. The robot's drives
    are Isaac Lab's implicit actuators with the gains and caps from LW-v0's files, so
    Newton's own actuator models stay off.
    """
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg

    return SimulationCfg(
        device=device,
        dt=1 / PHYSICS_HZ,
        render_interval=DECIMATION,
        use_newton_actuators=False,
        physics=NewtonCfg(
            num_substeps=1,
            solver_cfg=MJWarpSolverCfg(
                integrator=SOLVER["integrator"],
                solver=SOLVER["solver"].lower(),
                iterations=SOLVER["iterations"],
                ls_iterations=SOLVER["ls_iterations"],
                cone=SOLVER["cone"],
                impratio=SOLVER["impratio"],
                enable_multiccd=SOLVER["multiccd"],
                use_mujoco_contacts=False,
                **CAPACITY,
            ),
            collision_cfg=NewtonCollisionPipelineCfg(),
            bvh_constructor_geometry="lbvh",
        ),
    )

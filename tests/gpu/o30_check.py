"""Run the station with O30 hands (assembly ``lw_v0_o30``) and report what happened (one JSON line).

    python tests/gpu/o30_check.py [num_envs]
    python tests/gpu/o30_check.py speed [num_envs] [seconds]

Builds ``workstation.env_cfg("lw_v0_o30")`` (``Linker-LW-v0-O30``), then, with every arm and
hand commanded through its action term:

home   0.5 s at the home pose: the solver's contacts (there should be none: no object, and
       the robot touches neither itself nor the table) and the largest joint deviation.
close  Both hands get ``hand.presets("lw_v0_o30")["close"]`` through ``HandAction``, the arms
       hold home, for 4 s: the time until every hand joint is within 0.01 rad of its target,
       the final error, the contacts on the way, and the largest drive torque against its
       force limit (the torque guard keeps it 1 N·m below).
open   The same back to ``"open"``.
arm    Each arm's J1..J4 get a goal 0.1 rad from home, the hands hold "open", for 3 s: the
       time until every arm joint is within 1e-3 rad of its goal, the final error, how far each
       palm point moved [m].

``speed``: N environments (default 400), the arms at home and both hands switching between
"open" and "close" every 0.5 s, for ``seconds`` (default 2); reports environment steps per
second (the first step, which captures the CUDA graph, not counted).

Run as a separate process: Isaac Lab allows one simulation per process.
"""

import json
import sys
import time

import gymnasium as gym
import torch

from linker_sim_isaac import hand, workstation  # workstation bootstraps the engine

ASSEMBLY = "lw_v0_o30"
SIDES = workstation.SIDES


def contact_count() -> int:
    """The solver's contacts after the latest step, all environments."""
    import warp as wp
    from isaaclab_newton.physics import NewtonManager

    solver = NewtonManager._solver
    wp.synchronize_device(solver.device)
    return int(solver.mjw_data.nacon.numpy()[0])


def main(num_envs: int) -> dict:
    from isaaclab.app import launch_simulation  # after linker_sim_isaac.workstation

    cfg = workstation.env_cfg(ASSEMBLY, num_envs=num_envs)
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make("Linker-LW-v0-O30", cfg=cfg).unwrapped
        env.reset()
        dev = env.device
        robots = {s: env.scene[s] for s in SIDES}
        arm_ids = {s: robots[s].find_joints(list(workstation.ARM_JOINTS[s]), preserve_order=True)[0] for s in SIDES}
        hand_ids = {
            s: robots[s].find_joints(list(workstation.hand_joints(s, ASSEMBLY)), preserve_order=True)[0] for s in SIDES
        }
        arm_home = {s: robots[s].data.default_joint_pos.torch[:, arm_ids[s]].clone() for s in SIDES}
        hand_home = {s: robots[s].data.default_joint_pos.torch[:, hand_ids[s]].clone() for s in SIDES}
        presets = {k: torch.tensor(v, device=dev).expand(num_envs, -1) for k, v in hand.presets(ASSEMBLY).items()}
        caps = {s: robots[s].data.joint_effort_limits.torch[:, hand_ids[s]] for s in SIDES}
        result = {
            "num_envs": num_envs,
            "action_dim": env.action_manager.total_action_dim,
            "hand_action_dim": env.action_manager.get_term("left_hand").action_dim,
            "home_vs_open_preset": max(float((hand_home[s] - presets["open"]).abs().max()) for s in SIDES),
        }

        def run(arms, hands, seconds, tolerance=None, check=None):
            """Step with the given arm goals and hand targets; return the time the joints of
            ``check`` ("arm" or "hand") first came within ``tolerance`` of their command, the
            final error, the most contacts and the largest hand drive torque over its cap."""
            action = torch.cat([*(arms[s] for s in SIDES), *(hands[s] for s in SIDES)], -1)
            reached, contacts, over_cap = None, 0, -1e9
            goal = arms if check == "arm" else hands
            ids = arm_ids if check == "arm" else hand_ids
            for k in range(round(seconds / env.step_dt)):
                env.step(action)
                contacts = max(contacts, contact_count())
                for s in SIDES:
                    torque = robots[s].data.applied_torque.torch[:, hand_ids[s]].abs()
                    over_cap = max(over_cap, float((torque - caps[s]).max()))
                error = max(float((robots[s].data.joint_pos.torch[:, ids[s]] - goal[s]).abs().max()) for s in SIDES)
                if reached is None and tolerance is not None and error < tolerance:
                    reached = (k + 1) * env.step_dt
            return {"reached_s": reached, "final_error": error, "max_contacts": contacts, "max_torque_over_cap": over_cap}

        home = run(arm_home, hand_home, 0.5, check="hand")
        drift = max(
            float((robots[s].data.joint_pos.torch[:, ids] - robots[s].data.default_joint_pos.torch[:, ids]).abs().max())
            for s in SIDES
            for ids in (arm_ids[s], hand_ids[s])
        )
        result["home"] = {"max_contacts": home["max_contacts"], "max_drift_rad": drift}
        close = {s: presets["close"] for s in SIDES}
        result["close"] = run(arm_home, close, 4.0, tolerance=0.01, check="hand")
        result["close"]["shaft_error"] = max(
            float((env.action_manager.get_term(f"{s}_hand").shaft - presets["close"]).abs().max()) for s in SIDES
        )
        opened = {s: presets["open"] for s in SIDES}
        result["open"] = run(arm_home, opened, 4.0, tolerance=0.01, check="hand")

        palm_before = {s: workstation.palm_pose_w(robots[s], ASSEMBLY)[0].clone() for s in SIDES}
        goals = {}
        for s in SIDES:
            goals[s] = arm_home[s].clone()
            goals[s][:, :4] += 0.1
        result["arm"] = run(goals, opened, 3.0, tolerance=1e-3, check="arm")
        result["arm"]["palm_moved_m"] = {
            s: float((workstation.palm_pose_w(robots[s], ASSEMBLY)[0] - palm_before[s]).norm(dim=-1).min()) for s in SIDES
        }
        q = torch.cat([robots[s].data.joint_pos.torch for s in SIDES])
        result["finite"] = bool(torch.isfinite(q).all())
        env.close()
    return result


def speed(num_envs: int, seconds: float) -> dict:
    from isaaclab.app import launch_simulation

    cfg = workstation.env_cfg(ASSEMBLY, num_envs=num_envs)
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make("Linker-LW-v0-O30", cfg=cfg).unwrapped
        env.reset()
        dev = env.device
        arms = [env.scene[s].data.default_joint_pos.torch[
            :, env.scene[s].find_joints(list(workstation.ARM_JOINTS[s]), preserve_order=True)[0]] for s in SIDES]
        presets = hand.presets(ASSEMBLY)
        actions = [
            torch.cat([*arms, *(torch.tensor(presets[k], device=dev).expand(num_envs, -1) for _ in SIDES)], -1)
            for k in ("close", "open")
        ]
        steps = max(2, round(seconds / env.step_dt))
        env.step(actions[0])  # first step compiles and captures the CUDA graph
        torch.cuda.synchronize()
        start = time.perf_counter()
        for k in range(1, steps):
            env.step(actions[(k // 30) % 2])
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        q = torch.cat([env.scene[s].data.joint_pos.torch for s in SIDES])
        result = {"num_envs": num_envs, "simulated_s": (steps - 1) * env.step_dt, "wall_s": wall,
                  "env_steps_per_s": num_envs * (steps - 1) / wall, "finite": bool(torch.isfinite(q).all())}
        env.close()
    return result


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "speed":
        result = speed(int(args[1]) if len(args) > 1 else 400, float(args[2]) if len(args) > 2 else 2.0)
    else:
        result = main(int(args[0]) if args else 2)
    print("RESULT " + json.dumps(result))

"""Run 16 LW-v0 workstations headlessly for ten simulated seconds."""

import gymnasium as gym

from linker_sim_isaac import workstation


def main():
    # Import the simulator after workstation has prepared the physics engine.
    from isaaclab.app import launch_simulation

    cfg = workstation.LWv0EnvCfg()
    cfg.scene.num_envs = 16
    steps = 600
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make("Linker-LW-v0", cfg=cfg).unwrapped
        try:
            env.reset()
            action = workstation.home_action(env)
            for _ in range(steps):
                obs, *_ = env.step(action)
            shape = tuple(obs["policy"].shape)
        finally:
            env.close()

    print(f"Completed {steps} steps; policy observation shape: {shape}")


if __name__ == "__main__":
    main()

![LinkerBot and NVIDIA Isaac Lab banner](docs/images/banner.png)

# linker-sim-isaac

English · [中文快速入门](docs/zh-CN/README.md)

Part of [Linker Sim](https://github.com/linker-bot/linker-sim) · GPU simulation and task training

Simulate the **Linker LW-v0** workstation in Isaac Lab: two AR5 robot arms, each with an
O6 hand and a wrist camera, plus an overhead camera and a shared table. The simulation uses
the workstation’s drive parameters and controller motion limits. Validate task performance
on the physical workstation before deployment.

- [Drive the arms and hands](docs/getting-started.md#2-drive-the-robot-the-playground) with the keyboard and mouse.
- [Run the pretrained grasp policy](docs/getting-started.md#3-run-a-pretrained-policy-the-gallery) on YCB objects. The `ycb-grasp` weights are for **non-commercial research only**. See the [entry manifest](policy-gallery/ycb-grasp/manifest.yaml).
- [Watch the L30 left hand rotate a cylinder](docs/gallery.md#l30-cylinder-rotation-rotate-a-cylinder-in-the-l30-left-hand) with a pretrained in-hand rotation policy on linker-sim-assets' L30 left bench (Apache-2.0; a simulation-only teacher).
- [Watch both arms assemble a stool](docs/gallery.md#stool-assembly-assemble-the-fabrica-stool-with-both-arms) from nine Fabrica parts, with a scripted controller on the simulator's ground truth (a recorded run, or live).
- [Build your own task](templates/task/README.md) by adapting the scene, observations and rewards in the task template.

![In simulation, the left O6 hand grasps a YCB tomato soup can and lifts it, shown in real time in the ycb-grasp gallery.](docs/images/ycb-grasp.gif)

![In simulation, both arms of LW-v0 assemble the Fabrica stool: legs into the seat, then a foot onto each leg, from the stool-assembly gallery's recorded run, sped up 24 times with the middle cut.](docs/images/stool-assembly.gif)

## Quick start

Choose the path for your machine before installing:

| Machine | First run |
| --- | --- |
| Linux with an NVIDIA GPU and a display | Drive the robot in the playground or try the grasp policy. |
| Linux with an NVIDIA GPU over SSH, without a display | Run the headless Python example. |
| CPU only | Use [linker-sim-mujoco](https://github.com/linker-bot/linker-sim-mujoco) to simulate LW-v0 with MuJoCo. |

For the Isaac Lab paths, you need Linux x86_64 or aarch64, glibc 2.35 or newer
(e.g. Ubuntu 22.04), NVIDIA driver 580 or newer, and Git. Allow about **4 GB to download**
and **10 GB of free disk space**. See the [full requirements](docs/requirements.md).

```bash
git clone https://github.com/linker-bot/linker-sim-isaac.git
cd linker-sim-isaac
./install.sh
```

The installer creates `.venv` and runs a one-second headless simulation. Look for
`All checks passed.` in the doctor output. If the installer added uv, run
`source ~/.local/bin/env` in this terminal. Run the commands below from the cloned
repository. If you open a new terminal, return to that directory first.

| Try it | Command | What to look for |
| --- | --- | --- |
| Headless simulation | `uv run python examples/first_sim.py` | After 600 steps: `Completed 600 steps; policy observation shape: (16, 52)`. |
| Manual control | `uv run linker-sim-isaac play` | A workstation and a box appear. Press I or K to move the palm target and watch the arm follow. |
| Grasp demo | `uv run linker-sim-isaac gallery run ycb-grasp [--hand o30]` | Choose an object, press **Drop**, wait for it to settle, then press **Grasp**. The left hand (O6, or with `--hand o30` the O30) attempts to lift it. |
| In-hand rotation demo | `uv run linker-sim-isaac gallery run l30-cylinder-rotation` | Choose a cylinder size and press **Start**. The L30 left hand turns the striped cylinder until it drops or you press **Reset**. |
| Assembly demo | `uv run linker-sim-isaac gallery run stool-assembly` | A recorded assembly of the stool plays at 4x. Pick a live mode and press **Start** to run the controller on live physics. |

## Workstation architecture

![Interactive control, pretrained policies and custom tasks share the LW-v0 workstation, which configures scene assets, arm and hand actions, and physics.](docs/images/workstation-architecture-en.gif)

To write a Python script, start with [the headless example](examples/first_sim.py).
It imports `workstation` from `linker_sim_isaac` before loading the simulator.

## Documentation

- [Getting started and troubleshooting](docs/getting-started.md) covers installation, playground controls and the grasp demo.
- [The LW-v0 environment](docs/environment.md) describes the scene, coordinate frames, arm and hand commands, objects and cameras.
- [The policy gallery](docs/gallery.md) explains how to run and publish gallery entries.
- [API reference](docs/api.md) defines the public Python interfaces covered by semantic versioning from 2.0.0.
- [Development and validation](docs/development.md) lists the CPU, wheel, GPU and viewer checks.

## Versions

The quick start above uses the current `main` checkout.

| Component | Version or tag | What it identifies |
| --- | --- | --- |
| Simulation code | 2.1.0 code on `main` | The Isaac Lab extension, Python API and CLI. See the [changelog](CHANGELOG.md) and [published releases](https://github.com/linker-bot/linker-sim-isaac/releases). |
| Robot assets | [linker-sim-assets v3.0.0](https://github.com/linker-bot/linker-sim-assets/tree/v3.0.0) | The `linker-lw-v0` robot files installed with the environment: LW-v0 (its O6 on the hand motor `geared-shaft-v2`) and LW-v0 with O30 hands (rubber fingertip pads). |
| Grasp policy | [ycb-grasp-0.4.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/ycb-grasp-0.4.0) | Policy weights (O6 and O30) and YCB object data downloaded on first use. |
| In-hand rotation policy | [l30-cylinder-rotation-0.1.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/l30-cylinder-rotation-0.1.0) | Policy weights, stored grasps and the L30 left bench from linker-sim-assets 1.1.0, downloaded on first use. |
| Stool assembly | [stool-assembly-0.2.0](https://github.com/linker-bot/linker-sim-isaac/releases/tag/stool-assembly-0.2.0) | The Fabrica stool's meshes and collision shapes and a recorded run, downloaded on first use. |

For legacy Mirror and Kaleidoscope commands, use [this repository’s v1.0.0 documentation](https://github.com/linker-bot/linker-sim-isaac/tree/v1.0.0#readme).
That release uses the earlier `linkerbot_sim` package. Port those scripts to
`linker_sim_isaac.workstation` and the Isaac Lab task API when moving to 2.0.0.

## License

Project code is licensed under [Apache-2.0](LICENSE). The [NOTICE](NOTICE) includes
the MIT attribution for the drive models. Each gallery manifest lists the terms for its
weights and data: [ycb-grasp](policy-gallery/ycb-grasp/manifest.yaml) (non-commercial
research only), [l30-cylinder-rotation](policy-gallery/l30-cylinder-rotation/manifest.yaml)
(Apache-2.0), [stool-assembly](policy-gallery/stool-assembly/manifest.yaml) (MIT stool meshes
from Fabrica).

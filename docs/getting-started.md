# Getting started

From a fresh clone to driving the robot and running a pretrained policy: install (7 minutes
in a test from an empty home directory on a fast connection; most of it is downloading), the
playground (5 minutes), the gallery (10 minutes).

## 1. Install

You need a Linux computer (x86_64, or aarch64 such as a Jetson Thor) with an NVIDIA GPU (driver 580 or newer), glibc 2.35 or
newer (Ubuntu 22.04 or newer), `git`, internet access and 10 GB of free disk; see
[requirements](requirements.md). Everything else is installed by the script.

```bash
git clone https://github.com/linker-bot/linker-sim-isaac.git
cd linker-sim-isaac
./install.sh
```

`install.sh` checks the requirements, installs [uv](https://docs.astral.sh/uv/) if it is
missing, creates `.venv` from `uv.lock` (Python 3.12, Isaac Lab 3.0, the physics engine, about
4 GB to download), then runs `linker-sim-isaac doctor`. The doctor checks the package versions,
GPU and engine patches, simulates one second of LW-v0, and reports `All checks passed.`
The first run also compiles GPU kernels and can take about a minute.

If the installer added uv, run `source ~/.local/bin/env` in this terminal. Run the
following commands from the cloned repository. If you open a new terminal, return to
that directory first. To repeat the installation check, run `uv run linker-sim-isaac doctor`.

**Headless NVIDIA server:** run the [first simulation](../examples/first_sim.py):

```bash
uv run python examples/first_sim.py
```

After ten simulated seconds, expect `Completed 600 steps; policy observation shape: (16, 52)`.

**Desktop with a display:** continue to the playground below. Move a palm target with
I or K to check that the arm responds.

## 2. Drive the robot: the playground

```bash
uv run linker-sim-isaac play
```

A window opens with LW-v0 and a box on the table. You move the **palm point** (3.5 cm in front
of the middle of the palm's surface) of one arm; the arm follows within the real controller's
limits, as the real arm does in the xCore SDK's tracking mode.

| Input | Action |
| --- | --- |
| I/K, J/L, U/O | Move the goal forward/back, left/right, up/down (relative to the camera) |
| Shift + the same keys | Turn the goal about the palm point |
| Mouse | Fly the camera; right-drag pulls objects; drag the gizmo to move or turn the goal |
| Tab | Switch arm |
| 1 / 2 / 3 / 4 | Hand open / close / pinch / thumb oppose |
| R | Reset |

W/A/S/D, Q/E and the arrows move the camera, Space pauses, H hides the panel, Esc quits.
The panel shows the arm's TCP pose as the controller reports it, how far the palm point is
from its goal, contacts and the simulation speed. Try it: move the open hand over the box
(J/L, I/K, then U/O down), close it (2), lift (U).

The arm is slow on purpose: the real controller's speed limits (0.32-0.49 rad/s per joint)
move the palm point at most about 0.15 m/s. Goals at the edge of the arm's reach are approached
slowly.

`uv run linker-sim-isaac play --selftest` runs a scripted session instead (a move, a turn, a pinch,
the other arm, a reset) and reports whether the arm and hand followed. It still needs a
display. To save the JSON report and screenshots:

```bash
uv run linker-sim-isaac play --selftest --out tests/outputs/playground
```

## 3. Run a pretrained policy: the gallery

```bash
uv run linker-sim-isaac gallery list               # the entries
uv run linker-sim-isaac gallery info ycb-grasp     # what it does, its licences, its files
uv run linker-sim-isaac gallery run ycb-grasp      # open it (O6 hands)
uv run linker-sim-isaac gallery run ycb-grasp --hand o30   # with LinkerHand O30 hands
```

`run` downloads the entry's files for the hand (about 12-13 MB) into
`~/.cache/linker-sim-isaac/gallery/`, checks them, and opens the scene. Pick one of the held-out
YCB objects (31 with the O6, 33 with the O30) and press **Drop**.
It lands at a random spot on the left half of the table, in a random resting pose and
orientation. Once it settles, press **Grasp**.
The policy uses stored surface points and simulated state to adjust a recorded grasp once.
The hand follows that path, then attempts a 15 cm lift and a 2 s hold. The status line
reports the result. **Reset** clears the table. See [the gallery](gallery.md) for how the
objects and their resting poses were selected.

## Troubleshooting

- **Unsupported platform or no CUDA device:** linker-sim-isaac simulates on an NVIDIA GPU under
  Linux only ([requirements](requirements.md)); on other computers use
  [linker-sim-mujoco](https://github.com/linker-bot/linker-sim-mujoco), the same LW-v0 on the CPU.
- **A missing package or wrong version:** from the repository root run `uv sync --locked`,
  then `uv run --no-sync linker-sim-isaac doctor`. Keep the pinned Newton/MuJoCo-Warp stack together;
  the compatibility patches target those versions. A failed bootstrap requires a fresh
  Python process after fixing the environment.
- **Bootstrap/import-order error in a script:** call `linker_sim_isaac.bootstrap()` before
  importing Isaac Lab simulation modules, or import `linker_sim_isaac.workstation` first.
  Importing `linker_sim_isaac` alone does not apply the patches.
- **Viewer cannot open:** check that a display is available. `play`, `play --selftest` and
  `gallery run` open windows and have no headless flag. Use a headless environment script
  or the task template for unattended simulation.
- **Gallery download or checksum failure:** `gallery info ENTRY` shows the files' URLs;
  download them by hand into the cache ([the gallery's files](gallery.md#the-files)). A file
  whose sha256 differs from the manifest's is not used.
- **USD conversion fails:** the error includes the affected part and cache location.
  Check the converter installation and glibc requirement. If using a compatible machine
  to prepare USDs, copy the entire indicated directory, including `Textures/`.
- **Snapshot is refused:** the error names the reason: `num_envs` is not 1, a package
  version or the configuration differs from the snapshot's, or the environment has state a
  snapshot cannot hold ([what is saved](api.md#linker_sim_isaacsnapshot)).

Robot USDs, generated object USDs and gallery downloads live in
`~/.cache/linker-sim-isaac/{usd,objects,gallery}/`. If `XDG_CACHE_HOME` is set, its value replaces
`~/.cache`. These directories can be copied for an offline run together with the installed
environment; kernel compilation has its own Warp cache and may still run on first use.

## 4. Next

- [The LW-v0 environment](environment.md): the scene, its frames, how the arm and hand are
  commanded, objects and cameras, in your own scripts.
- [The task template](../templates/task/README.md): your own task on LW-v0, as your own
  project, trained with Isaac Lab's trainers.
- [API reference](api.md): everything linker-sim-isaac provides, and what stays stable.
- [Development and validation](development.md): CPU, wheel, GPU and release checks.

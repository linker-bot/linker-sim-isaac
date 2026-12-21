# Changelog

linker-sim-isaac follows [semantic versions](https://semver.org/) from 2.0.0. The public API is
what [docs/api.md](docs/api.md) lists. A change that breaks it is a new major version, a
removal first warns for one minor release, and a new version of LW-v0's files is a new minor
version.

## 2.3.0 (2026-12-21)

- **LW-v0's files: `linker-lw-v0` 3.0.0** (linker-sim-assets 3.0.0; `pyproject.toml` pins the tag
  `v3.0.0`; was 2.0.0).
  It changes LW-v0's physics twice. 2.3.0, both stations: the discrete integrator and `impratio`
  1000, so a held object no longer slips when the arm accelerates; the O30's drives hold at most
  1.15 times their torque budget plus 1 N·m (was 12 times) and its hands' friction is 1.5 (was 4).
  3.0.0, the O30: rubber fingertip pads, each four passive spring joints and rows of contact
  spheres, and a thin rubber layer's contact law on the rest of the hand. Each O30 hand has 20
  driven and 20 pad joints (the station with O30 hands 94 joints, was 54); the hand action selects
  the driven ones by name (`motor.yaml` `shafts`), as before.
- **The drive recording is recorded again** on LW-v0 3.0.0
  (`tests/data/drive_reference.npz`, same script). The hands' press no longer reaches their torque
  guard: `geared-shaft-v2`'s motor stalls at 35 % of it.
- **Gallery entry `stool-assembly` keeps linker-lw-v0 2.0.0's solver options on its own scene**
  (`STOOL_SOLVER` in its `play.py`: implicit-fast, `impratio` 10). Its controller was tuned while a
  held foot slipped in the hand; under LW-v0's new options the feet are held firmly and the
  controller does not fit them yet. The other gallery entries run LW-v0's options. The
  `ycb-grasp` policies are still the ones trained before 2.3.0.
- **Engine: MuJoCo and MuJoCo-Warp 4.2** (were 3.17), on Newton 1.10 (a development commit, the one
  that updates Newton to MuJoCo 4.2: newton-physics/newton#6147; was 1.8.0), Warp 1.20.1 (was
  1.17.0) and mujoco-usd-converter 0.11.0 (was 0.9.1). `pyproject.toml` overrides Isaac Lab 3.0's
  Newton and Warp pins and the converter's MuJoCo bound; the task template repeats the overrides.
  Isaac Lab 3.0 runs on it with four more patches (`linker_sim_isaac.engine`): the soft contact
  margin argument; Newton 1.6's contact force requests; contact sensors, whose forces Newton now
  computes only when a step asks for them (supported with Newton's collision pipeline, as LW-v0
  runs); and the tiled camera the Newton Warp renderer draws with. LW-v0 behaves as before: the
  drives follow the recorded reference as closely as on 3.17, the home pose holds, the cameras'
  images are the same, and the gallery entries' checks pass; 64 and 1,024 environments of the
  station with O30 hands step 14 % and 9 % faster.
- **`doctor` checks a package pinned to a git revision against the revision it was installed
  from** (Newton now, linker-lw-v0 as before); a version number alone said nothing for those.
- **Object surfaces no longer author a rolling friction coefficient** (`objects.write_usd`).
  Newton 1.9 and later read an authored coefficient as "this surface has rolling friction", so
  the objects became condim 6 in Newton; condim 4, as `MATERIAL` says, has none. Contacts were
  unchanged (a zero rolling coefficient drops the rows). Object files cached by earlier versions
  are written again (their names include the file format).
## 2.2.0 (2026-12-17)

- **Gallery entry `stool-assembly` 0.2.0:** the recorded run is re-recorded with the current
  controller on linker-lw-v0 2.0.0 (`whole_replay.npz` in `fabrica_stool.tar.gz`, 365 s; was
  `trial03_replay.npz` on 1.x's O6), and the quoted rates are measured again on it, with the
  same numbers of runs: the whole stool 33 of 40 (was 31 of 40), the feet 20 of 20, one leg 20 of
  20. `tests/gpu/stool_gallery_check.py --record` records a run in the replay's format.
- **LW-v0's files: `linker-lw-v0` 2.0.0** (linker-sim-assets 2.0.0; `pyproject.toml` pins the tag
  `v2.0.0`). It changes LW-v0's physics in one place, the O6: the hand motor model
  `geared-shaft-v2` (shaft inertia 0.15 / 0.09 kg·m²) and softer joint limits (solimplimit 0.95);
  and it carries LW-v0 with O30 hands (`assemblies/lw_v0_o30/`). A policy trained on 1.x's O6 may
  grasp differently: evaluate it again.
- **Gallery entry `ycb-grasp` 0.4.0: choose the hand.** `gallery run ycb-grasp --hand o30` opens
  LW-v0 with LinkerHand O30 hands and an O30 grasp policy (the O6 policy's recipe, one-step PPO
  with a PointNet actor, on the O30 with geared-shaft-v2, 2,000 updates; deterministic
  evaluation over the drop region: 95.3% of training objects, 80.8% of all YCB objects), with the
  33 YCB objects it grasps in at least 95% of trials there; `--hand o6` (the default) is 0.3.0's
  policy and objects, trained, evaluated (91.4% and 76.8%) and selected on the O6's first motor
  model, geared-shaft-v1. The O30's six hand offsets are the O6's shafts, mapped onto its 20
  joints by its demonstration's synergy. The gallery has entry options: a manifest's `options`
  (choices and a default) and artifacts for one choice only; `gallery.run`/`fetch` take them and
  fetch only the chosen hand's files (`gallery.options`); `gallery run` takes `--hand`.
- **Gallery entry `stool-assembly`: the near feet (`foot_2`, `foot_3`) are grasped with the palm
  turned to azimuth ±55° (`NEAR_FOOT_GRASP`, −55° on the left arm, mirrored for the right; was ±35°
  with roll 12°, now the other feet's roll 25°).**
  During their insert the wrist had come within 0.004 rad of its joint limits (J6/J7 octagon), and
  a foot that pivoted in the hand on the leg's rim then had no reachable correction (`insert-ik`);
  it now keeps 0.35-0.66 rad. Feet live on MuJoCo from 10 start offsets: 8/10 -> 10/10 with v1
  files and 8/10 -> 10/10 with geared-shaft-v2 files. Here: feet 10 of 10 runs with v2 files
  and 10 of 10 with v1 files, whole 9 of 10 with v2 files (the failure a leg, before any foot). The released recorded run is the earlier
  controller's; it still replays.
- **Hand motor `geared-shaft-v2`** for every hand whose `motor.yaml` names it (linker-sim-assets
  from this release on: the O6 and the O30): the shaft is updated every physics step from the
  measured joint position and speed, with an optional `shaft_inertia`, fused with the torque
  guard in one Warp kernel (`hand.HandMotorV2`; float64 state). A finger closing on a stop no
  longer jams far beyond its torque budget, and a loaded finger no longer coasts on. Robot files
  that name `geared-shaft-v1` still run it (`hand.HandMotor`). `HandAction.get_state()` holds
  the v2 motor's shafts, speeds and targets. `tests/data/drive_reference.npz` is re-recorded
  with v2 (`tests/gpu/record_drive_reference.py`).
- **LW-v0 with O30 hands** (linker-sim-assets' assembly `lw_v0_o30`; needs a `linker-lw-v0`
  that contains it): `workstation.env_cfg("lw_v0_o30")`, registered as `Linker-LW-v0-O30`,
  builds the station with a LinkerHand O30 (20 driven joints) on each arm, the same arms,
  cameras, support, poses and physics. Each hand is a `HandAction` of 20 shafts with the
  motor `hands/o30/motor.yaml` names (`geared-shaft-v2` from linker-sim-assets' O30 on; a speed
  limit per shaft) and the torque guard on every drive. `hand.presets("lw_v0_o30")` has its "open" (its home) and "close" (a power
  grasp, `hand.O30_CLOSE`). `assets`, `physics` and `workstation` take an `assembly` argument
  (default `"lw_v0"`, built as before); the O30's USD files convert into `<key>/lw_v0_o30/` of
  the cache.

## 2.1.0 (2026-12-02)

- **Gallery entry `l30-cylinder-rotation` 0.1.0**: rotate a cylinder in the L30 left hand.
  The scene is linker-sim-assets' L30 left bench (`assemblies/l30_left_bench/`, linker-sim-assets
  1.1.0): the hand lying palm up on LW-v0's table, under LW-v0's top camera. The policy, an
  in-hand rotation teacher, turns a cylinder of six sizes taken from its stored grasps; a striped
  visual shows the rotation. The entry downloads the assembly as an archive built from a
  linker-sim-assets release tag and converts it to USD in its cache, so the `linker-lw-v0`
  package stays at v1.0.0. Weights, grasps and robot files are Apache-2.0.
- **Gallery entry `stool-assembly` 0.1.0**: both arms assemble the Fabrica stool (nine parts,
  scaled 2.5x) with a scripted controller that reads the simulator's ground truth. Modes: a
  recorded whole-stool run on this version's physics (opens playing, 1x-8x), the whole stool
  live (31 of 40 measured runs succeed), one leg and the feet live (20 of 20 each). The
  controller is a consolidated copy of fabrica-stool-gt's, retuned for 2.0, and replays its
  recorded runs command for command (`tests/test_stool_gallery.py`). Stool meshes: MIT
  (Fabrica, Yunsheng Tian et al.).
- The gallery holds pretrained policies and scripted controllers, on LW-v0 and on
  linker-sim-assets assemblies (wording in `gallery`, the CLI help and the documentation).

## 2.0.0 (2026-11-29)

The first release of linker-sim-isaac: one Linker workstation, LW-v0, in Isaac Lab 3.0, behaving
like the real robot. It replaces this repository's earlier package, `linkerbot_sim`, whose
releases end at `v1.0.0`; hence 2.0.0.

- **LW-v0** (two AR5 arms with O6 hands, the table and three cameras) from the files of
  linker-sim-assets `v1.0.0`, converted to USD on first use; the gym environment
  `Linker-LW-v0` (`workstation.LWv0EnvCfg`) for tasks to subclass.
- **Physics** from LW-v0's files: 480 Hz with collision detection every step, actions at
  60 Hz, on Newton 1.8 with MuJoCo-Warp 3.17 (pinned; `linker_sim_isaac.bootstrap()` prepares
  Isaac Lab 3.0 for it).
- **Arm actions** (`arm.ArmAction`) as the real arm is commanded through the xCore SDK: joint
  goals through a jerk-limited trajectory generator (tracking mode), or your own path
  (servo mode); joint or pose commands; the real controller's velocity, acceleration and
  jerk limits, joint ranges and wrist region; the servo model with the real torque caps.
- **Hand actions** (`hand.HandAction`): the O6's self-locking motors (motor model
  `geared-shaft-v1`).
- **Objects** from meshes (`objects`), cameras with the real resolution, intrinsics and rates,
  or a smaller image of the same aspect ratio (`workstation.camera_cfg(name, width, height)`).
- **Playground** (`linker-sim-isaac play`): drive either arm and hand from the keyboard and mouse.
- **Policy gallery** (`linker-sim-isaac gallery`): `ycb-grasp`, the left hand grasping 31 YCB
  objects it has not seen in training, dropped anywhere on the left half of the table.
- **Installation** (`install.sh`, one `uv.lock`) and `linker-sim-isaac doctor`, on Linux x86_64 and
  aarch64 (Jetson Thor).
- **No time limit by default:** `LWv0EnvCfg` has no termination terms, so an LW-v0
  environment runs until you reset it; tasks add their own (the task template adds a 5 s
  time limit).
- **Snapshots** (`linker_sim_isaac.snapshot`): save an environment between two steps and restore it,
  in the same or a new process, without a reset; `get_state()` / `set_state()` on `ArmAction` and
  `HandAction`.
- **Documentation** (`docs/`): getting started and troubleshooting, the LW-v0 environment, the
  gallery, requirements, the API reference, development and validation, and a Chinese quick
  start. The documentation tests collect Python examples for CPU and GPU checks.
- **Task template** (`templates/task/`): a task as its own project, with linker-sim-isaac as a
  dependency, an `LWv0EnvCfg` subclass and Isaac Lab's `isaaclab.tasks` entry point, so
  `isaaclab train` and `isaaclab play` can run it once a learner configuration is added.
  `linker_sim_isaac.bootstrap()` works after Isaac Lab's command line is imported.

Changed while 2.0.0 was in preparation (these were listed under Unreleased, but the
`v2.0.0` tag already includes them):

- Use `linker-sim-isaac` for the distribution, CLI and cache directory, and
  `linker_sim_isaac` for Python imports and the gallery compatibility field.
  Sync the environment again and update external task imports and manifests.
  Snapshot schema 3 records the renamed package and commit field. Replay earlier
  snapshots with the checkout that created them.

- Require glibc 2.35 (Ubuntu 22.04's): some locked wheels need it, so `install.sh` no longer
  accepts 2.34.

- `install.sh` and `uv sync` no longer install the test tools (pytest, Ruff, Ruckig), so an
  aarch64 installation no longer compiles Ruckig; `uv sync --locked --group dev` adds them.

- `snapshot.capture` and `restore` refuse an observation delay, a modifier or noise model that
  is a class, and a reset event with a cooldown: Isaac Lab keeps their state outside the
  snapshot.

- Use separate temporary USD layers for concurrent object conversions, including threads
  in the same process, and remove temporary files when conversion fails.

- `object_cfg`, `write_usd` and `mass_properties` reject a mass that is not positive, and a
  given `com` or `inertia` that is malformed or (for the inertia) not symmetric.

- With goals, a moving joint close to its goal now takes the fastest motion (Ruckig's): it
  could brake and accelerate again (0.27 s instead of 0.22 s for 0.05 rad at 0.4 rad/s), and
  replanning every decision could change the path.

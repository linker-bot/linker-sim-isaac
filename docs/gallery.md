# The policy gallery

The gallery is for trying pretrained policies and scripted controllers on LW-v0 and on
linker-sim-assets assemblies, interactively, in the viewer. Measuring one belongs to the
repository it was trained or developed in; the gallery shows it.

```bash
uv run linker-sim-isaac gallery list               # the entries
uv run linker-sim-isaac gallery info ycb-grasp     # its description, licences and files
uv run linker-sim-isaac gallery run ycb-grasp      # open it
uv run linker-sim-isaac gallery run ycb-grasp --hand o30   # with LinkerHand O30 hands
```

`run` checks that the entry is made for this linker-sim-isaac version, downloads its files into
`~/.cache/linker-sim-isaac/gallery/<entry>/` (or under `XDG_CACHE_HOME`), checks each against its sha256 and opens the
entry's scene. It returns when you close the window.

## The files

An entry's weights and data (for `ycb-grasp`: `policy.npz` and `objects.npz`, and with
`--hand o30` `policy_o30.npz` and `objects_o30.npz`; only the chosen hand's are downloaded; for
`l30-cylinder-rotation`: `policy.npz`, `grasps.npz` and the robot files `l30_left_bench.tar.gz`;
for `stool-assembly`: the stool and its recorded run, `fabrica_stool.tar.gz`) are not in the
repository or the package. Each entry version is a release of this repository named
`<entry>-<version>` (for example `ycb-grasp-0.4.0`) holding those files; the manifest lists
their URLs and sha256. A download goes to a temporary file and is moved into the cache only
when its sha256 matches, so an interrupted or wrong download never replaces a good file.

Without internet access on the machine, download the files elsewhere and copy them into
`~/.cache/linker-sim-isaac/gallery/<entry>/` (with `XDG_CACHE_HOME` set, under that directory
instead of `~/.cache`); `run` uses them if their sha256 matches.

## `ycb-grasp`: grasp YCB objects with the left hand

One workstation and a panel. `--hand` picks the hand: `o6` (the default; LW-v0 as shipped) or
`o30` (LW-v0 with LinkerHand O30 hands, the station `lw_v0_o30`). Each hand has its own policy,
trained on that hand, and its own objects; the panel's title names the hand.

- **Object**: one of the objects of the YCB Object and Model Set the hand's policy grasps
  (cans, boxes, bottles, fruit, ten stacking cups, balls, a mug, a foam brick, a Rubik's cube;
  31 with the O6, which also holds a padlock; 33 with the O30, which also holds the bowl, the
  sponge and the banana). None of them was
  among the policy's training objects. The [entry manifest](../policy-gallery/ycb-grasp/manifest.yaml)
  reports how the objects and resting poses were selected: each met a 95% grasp-success
  threshold in the training project's evaluation over the drop region below.
- **Drop**: puts the object at a random spot on the left half of the table (the region the
  policy was trained on: x 0.2-0.62 m, y 0-0.56 m in the environment frame), in one of its
  resting poses at random, turned at random, just above the table. If it does not come to
  rest it is placed again.
- **Grasp** (once the object is at rest): the policy reads 512 surface points stored in `objects.npz`,
  the simulated object pose and velocity, the robot state, and the demonstration grasp pose.
  From this single observation it adjusts the recorded palm path and finger closure. The grasp then runs open loop through
  the arm's path mode within the real controller's limits: approach, close, lift 15 cm, hold
  2 s. The status line says whether the object was held by the left hand alone, 10 cm up, and
  if not, why.
- **Reset**: clears the table and sends the arm home.

Thin and flat objects (cutlery, markers, dice, screwdrivers) are not in the lists because
grasps are unreliable. The O30's policy is the stronger: over the drop region it grasps 95.3%
of training objects and 80.8% of all YCB objects in the training project's deterministic
evaluation (the O6's: 91.4% and 76.8%, trained and evaluated on the O6's first motor model,
`geared-shaft-v1`, as its objects were selected). The
[GPU regression test](../tests/gpu/test_gallery_gpu.py) checks that every object settles with
either hand, that the O6 grasps the tomato soup can and the apple, and that the O30 grasps in
at least 16 of 18 drops (six objects, three drops each).

The scene runs at about 0.5-0.8× real time: fastest with the object
at rest, slower while it settles or is grasped (contacts cost time).

**Licences.** The objects are CC BY 4.0 (Calli et al., "The YCB Object and Model Set", 2015).
The policy weights are for research use only (non-commercial). `gallery info` shows the
licences of the weights and the objects.

## `l30-cylinder-rotation`: rotate a cylinder in the L30 left hand

![In simulation, the L30 left hand, palm up, turns a striped 4 cm cylinder about the vertical, shown in real time in the l30-cylinder-rotation gallery.](images/l30-cylinder-rotation.gif)

linker-sim-assets' L30 left bench (`assemblies/l30_left_bench/`, from linker-sim-assets 1.1.0):
the L30 left hand lying palm up on the centre of LW-v0's table, its fingers towards the
arm-base column, under LW-v0's top camera, without arms. The entry downloads the assembly and every file
it loads as one archive, built from a linker-sim-assets release tag, and converts it to USD in
its cache. The `linker-lw-v0` package is not involved.

- **Size**: the cylinder, 0.8× to 1.3× (3.2 to 5.2 cm across and as tall; 50 g at every
  size), the six sizes the policy was trained on.
- **Start**: puts the cylinder in the hand in one of the policy's stored grasps, chosen at
  random (1,000 per size). The policy turns it about the vertical from the first decision.
  The episode runs until the cylinder drops, meaning it leaves a 4 cm height window or tilts
  more than 45°, or until Reset. After 20 s, a mean rotation speed of at least 0.35 rad/s is
  reported as a success under the training criterion; the cylinder keeps turning.
- **Reset**: takes the cylinder out of the hand.

The status line shows the time, the mean and current rotation speed about the vertical, the
turns so far, and why the cylinder dropped. The cylinder has a striped visual to show it
turning, 8 sectors with one orange-red as the marker. The stripes have no mass and no
contacts; the physics is the trained cylinder's.

The policy is the teacher of an in-hand rotation policy (HORA), trained in simulation with
domain randomization. It reads privileged information from the simulator: the cylinder's
displacement since the start, its friction, mass and size. It therefore runs in simulation
only. The policy for the real hand is a student distilled from it, not part of this entry.
The [GPU regression test](../tests/gpu/test_gallery_gpu.py) checks that the 0.8×, 1.0× and
1.3× cylinders turn for 20 s from the same stored grasp, that the wrist stays held and that
the parked cylinders touch nothing.

**Licences.** The policy weights, the stored grasps and the robot files are Apache-2.0; the
archive carries linker-sim-assets' NOTICE.

## `stool-assembly`: assemble the Fabrica stool with both arms

One workstation with the nine parts of a stool on the table, scaled 2.5×: the seat (face
down), four legs and four feet. Both arms and O6 hands put it together: each leg into its
socket in the seat, then a foot onto the end of each leg. The stool is the `stool_circular`
model of the Fabrica project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica).

![In simulation, both arms of LW-v0 assemble the Fabrica stool: legs into the seat, then a foot onto each leg, from the stool-assembly gallery's recorded run, sped up 24 times with the middle cut (t = 0-116 s, then 275-391 s).](images/stool-assembly.gif)

The entry is a **scripted controller**, not a learned policy: every tick it reads the ground
truth of the simulator (the parts' and palms' poses, the solver's contacts) and corrects the
arms' paths from it. It works on one fixed layout of the parts. It is the controller of the
fabrica-stool-gt research repository, retuned for linker-sim-isaac 2.0; that repository
measures it, and the entry's `controller.py` is a consolidated copy that reproduces it act for
act (below).

The panel:

- **Mode**:
  - **Whole stool, replay** (opens playing): a recorded run of the controller on this product's
    physics (linker-lw-v0 2.0.0, 365 s of simulated time). It poses the robot and the parts
    frame by frame without stepping physics, so **Speed** (1×, 2×, 4×, 8×; it opens at 4×) is
    exact at every level.
  - **Whole stool, live**: the controller on live physics. It succeeded in 33 of 40 measured
    runs through this entry (on linker-lw-v0 2.0.0, the O6 on the hand motor geared-shaft-v2;
    with 1.x's O6, 31 of 40), in 370-520 s of simulated time. Every failure is a leg: one that
    jams in its socket (3), tips after its release (3) or cannot be aligned within the arm's
    reach (1), most often the last two legs: their grasp presses the leg into the palm, so it
    cannot centre itself.
  - **One leg, live** (about 45 s; 4 of 20 runs took 110-150 s) and **Feet, live** (the four
    legs placed in their sockets, then the four feet; about 185 s): 20 of 20 runs each.
- **Start** runs a live mode from the reset scene, **Pause** holds it, **Reset** puts every part
  back. Changing the mode resets the scene.
- The status line shows what the controller is doing, how many legs and feet are in place
  (the task's own check: pose and peg geometry), the simulated time and the speed.

Live modes run as fast as the machine allows, rendering every second control tick: 1-1.5×
real time in the viewer on an RTX 4090. The physics itself sets the limit (one 60 Hz control
tick is about 12 ms, almost all of it the engine's step), so live modes have no speed button.

How the copy was checked. The research controller ran with every call to the simulator
logged (what it read, every command it gave), for one run of each mode; the entry's
controller, fed the same readings, gave the same commands to the last bit (1,052, 1,731
and 6,326 commands). [tests/test_stool_gallery.py](../tests/test_stool_gallery.py) replays
the One leg run on the CPU in CI. One change since: the near feet (`foot_2`, `foot_3`) are
grasped with the palm turned further (azimuth ±55° instead of ±35°; `NEAR_FOOT_GRASP`), which keeps
the wrist well inside its joint limits while they go on, so in Feet and the whole stool the
commands are the research controller's only up to the first near foot's pickup. The [GPU check](../tests/gpu/stool_gallery_check.py) runs
the modes through the entry's own scene.

**Licences.** The stool's meshes and collision shapes are MIT (Fabrica; the licence is in the
archive). The recorded run was generated with this repository's code.

## Writing an entry

Develop an entry in the `policy-gallery/` folder of a clone of this repository. Editable installs
read entries from that folder, so changes are visible without rebuilding. Wheels include
the gallery inside the `linker_sim_isaac` package; ordinary installs read those packaged entries.
Rebuild and reinstall the package to distribute a new or changed entry:

```
policy-gallery/<entry>/
  manifest.yaml   what it is and which files it needs
  play.py         run(artifacts): opens the entry's scene
```

`manifest.yaml` has these fields, all required:

| Field | Content |
| --- | --- |
| `name` | the folder's name |
| `version` | the entry's own version |
| `title`, `description` | what someone trying it sees |
| `license` | the licences of the weights and of any data (objects, scenes) |
| `linker_sim_isaac` | the linker-sim-isaac versions it runs on, a version range such as `">=2.0,<3"` |
| `artifacts` | file name → `url` and `sha256` of each file it needs (weights, object data) |

`play.py` defines `run(artifacts)`, called with each artifact's local path; it owns
everything else: its scene (usually an `LWv0EnvCfg` with its own objects and actions, or a
linker-sim-assets assembly shipped as an artifact, as `l30-cylinder-rotation` does), the
policy's observations and actions, and the episode. The runner interprets nothing else.
An entry that imports Isaac Lab prepares the engine first, with `linker_sim_isaac.bootstrap()` or
by importing `linker_sim_isaac.workstation`. An entry may keep more files next to `play.py` (`stool-assembly`
loads its `controller.py` from its own folder); wheels carry the whole folder.

Keep the files out of git: publish them where `url` points, for example as release assets.
Check that each URL serves the matching file before distributing the manifest.

To try an entry before its files are published, put each file where the runner keeps it
(`linker_sim_isaac.gallery.artifact_path(entry, file)`, i.e.
`~/.cache/linker-sim-isaac/gallery/<entry>/<file>`): a file there is used if its sha256 matches.

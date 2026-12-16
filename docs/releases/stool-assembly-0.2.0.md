The files of the policy gallery entry `stool-assembly`, version 0.2.0: both arms assemble the Fabrica stool with a scripted controller. Requires the linker-sim-isaac release after 2.1 (it pins linker-lw-v0 2.0.0, on whose physics the run was recorded).

You don't need to download these by hand. `uv run linker-sim-isaac gallery run stool-assembly` downloads them into `~/.cache/linker-sim-isaac/gallery/stool-assembly/`, checks the sha256 and opens the scene. If you set `XDG_CACHE_HOME`, use that directory in place of `~/.cache`. On a machine without internet access, copy the file into that folder; see [docs/gallery.md](https://github.com/linker-bot/linker-sim-isaac/blob/main/docs/gallery.md).

| File | Contents | sha256 |
|---|---|---|
| `fabrica_stool.tar.gz` | The nine OBJ meshes of Fabrica's `stool_circular` (commit `215a30fe51e59299588a5b5e417a9cb934fb393e`), their convex collision shapes, the meshes' SHA-256, Fabrica's MIT licence, a provenance note, and `whole_replay.npz`: a recorded whole-stool run of this version's controller on linker-lw-v0 2.0.0 (the O6 on the hand motor `geared-shaft-v2`; 365 s; joint positions and part poses at 15 Hz) | `53841b5cf780931a117e3fd55c961c137e90ecfaaeabb33c96a97d07dd23a1a7` |

Changes from 0.1.0: the near feet (`foot_2`, `foot_3`) are grasped with the palm turned to azimuth ±55° (was ±35°, with roll 12°), which keeps the wrist well inside its joint limits while they go on; the recorded run is re-recorded with that controller on linker-lw-v0 2.0.0 (0.1.0's `trial03_replay.npz` was on 1.x's O6). Measured through this entry on linker-lw-v0 2.0.0: the whole stool live 33 of 40 runs (0.1.0 on 1.x: 31 of 40), the feet 20 of 20, one leg 20 of 20.

The controller is code in this repository (`policy-gallery/stool-assembly/controller.py`), not a download. It reads the simulator's ground truth and works on one fixed layout of the parts.

**Licences.** The stool is the `stool_circular` model of the Fabrica project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica); the licence is in the archive. The recorded run was generated with this repository's code (Apache-2.0).

The files of the policy gallery entry `stool-assembly`, version 0.1.0: both arms assemble the Fabrica stool with a scripted controller. Requires linker-sim-isaac 2.1 (`>=2.1.0,<3`).

You don't need to download these by hand. `uv run linker-sim-isaac gallery run stool-assembly` downloads them into `~/.cache/linker-sim-isaac/gallery/stool-assembly/`, checks the sha256 and opens the scene. If you set `XDG_CACHE_HOME`, use that directory in place of `~/.cache`. On a machine without internet access, copy the file into that folder; see [docs/gallery.md](https://github.com/linker-bot/linker-sim-isaac/blob/main/docs/gallery.md).

| File | Contents | sha256 |
|---|---|---|
| `fabrica_stool.tar.gz` | The nine OBJ meshes of Fabrica's `stool_circular` (commit `215a30fe51e59299588a5b5e417a9cb934fb393e`), their convex collision shapes, the meshes' SHA-256, Fabrica's MIT licence, a provenance note, and `trial03_replay.npz`: a recorded whole-stool run on linker-sim-isaac 2.0.0 (391 s; joint positions and part poses at 15 Hz) | `c6fb5881e22f96d0f6453e7ca0281fc2fe02a1e72a0acef3b8e5321411c89711` |

The controller is code in this repository (`policy-gallery/stool-assembly/controller.py`), not a download. It reads the simulator's ground truth and works on one fixed layout of the parts.

**Licences.** The stool is the `stool_circular` model of the Fabrica project by Yunsheng Tian et al. (MIT licence, github.com/yunshengtian/Fabrica); the licence is in the archive. The recorded run was generated with this repository's code (Apache-2.0).

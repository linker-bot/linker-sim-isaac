The files of the policy gallery entry `l30-cylinder-rotation`, version 0.1.0: rotate a cylinder in the L30 left hand, on linker-sim-assets' L30 left bench. Requires linker-sim-isaac 2.1 (`>=2.1.0,<3`).

You don't need to download these by hand. `uv run linker-sim-isaac gallery run l30-cylinder-rotation` downloads them into `~/.cache/linker-sim-isaac/gallery/l30-cylinder-rotation/`, checks each sha256 and opens the scene. If you set `XDG_CACHE_HOME`, use that directory in place of `~/.cache`. On a machine without internet access, copy the three files into that folder; see [docs/gallery.md](https://github.com/linker-bot/linker-sim-isaac/blob/main/docs/gallery.md).

| File | Contents | sha256 |
|---|---|---|
| `policy.npz` | The teacher's actor (observation normalizer, privileged encoder, trunk, mean head) and the task's metadata | `cb56659b860ad7c15fcaee8a9dec384ce37e48e2fd0398b28ca4abab9d54c929` |
| `grasps.npz` | 1,000 stored grasps for each of the six cylinder sizes | `7922b4a955f1b0071572fa409b1dcfcba031d00476587e64b2d5f0d2775d2f34` |
| `l30_left_bench.tar.gz` | linker-sim-assets' `assemblies/l30_left_bench/` and every file it loads, at the release tag named in its `ASSET_VERSION` | `1eaec5f53bdf84516e8b76846902249468912234283f6f9cb52acd55836be61b` |

The policy is a teacher: it reads privileged information from the simulator and runs in simulation only.

**Licences.** Policy weights, stored grasps and robot files: Apache-2.0. The archive carries linker-sim-assets' LICENSE and NOTICE.

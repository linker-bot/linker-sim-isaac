The files of the policy gallery entry `ycb-grasp`, version 0.4.0: grasp YCB objects with the left hand of the LW-v0 workstation, with its O6 hands or with LinkerHand O30 hands (`--hand o30`). Requires linker-sim-isaac 2.2 (`>=2.2.0,<3`), which pins linker-lw-v0 2.0.0, the files with LW-v0's O30 hands.

You don't need to download these by hand. `uv run linker-sim-isaac gallery run ycb-grasp [--hand o6|o30]` downloads the chosen hand's files into `~/.cache/linker-sim-isaac/gallery/ycb-grasp/`, checks each sha256 and opens the scene. If you set `XDG_CACHE_HOME`, use that directory in place of `~/.cache`. On a machine without internet access, copy the hand's two files into that folder; see [docs/gallery.md](https://github.com/linker-bot/linker-sim-isaac/blob/main/docs/gallery.md).

| File | Hand | Contents | sha256 |
|---|---|---|---|
| `policy.npz` | O6 | PointNet actor weights (0.3.0's, unchanged) | `f189597121e44d1c2526364417f45e2325303d61933b81d0b7dbc965e42f4c67` |
| `objects.npz` | O6 | 31 YCB objects and their resting poses (0.3.0's, unchanged) | `9e39a4a3c63e7d4a7699584af9aba48a67439fdf249a9fc86ee6dd6f69dc30a1` |
| `policy_o30.npz` | O30 | PointNet actor weights and the O30's demonstration | `afd45e746c0deba1f3e47c9ef70ca8e26a8f5514859209baf256982c011713b6` |
| `objects_o30.npz` | O30 | 33 YCB objects and their resting poses (55 poses) | `acf07e39be37c6fbe24640b9338073d9ce1fbcfeeb34852d56d64cd33a1f4ddf` |

The O30 policy: the O6 policy's recipe (one-step PPO, a PointNet actor, 3,200 training objects anywhere in the drop region x 0.2-0.62 m, y 0-0.56 m, 2,000 updates) on LW-v0 with O30 hands and the hand motor `geared-shaft-v2`. Deterministic evaluation over the region: 95.3% of training objects and 80.8% of all YCB objects (the O6 policy: 91.4% and 76.8%, on the O6's first motor model `geared-shaft-v1`, on which it was trained and its objects selected). Its objects are the YCB objects and resting poses that evaluation grasped in at least 95% of trials, the rule of 0.3.0's. In this repository's GPU check, every O30 object comes to rest, and six objects, three drops each, were grasped in 18 of 18 drops (the test requires at least 16).

**Licences.** Policy weights: research use only (non-commercial); trained on DexGraspNet objects (CC BY-NC 4.0). Objects: YCB Object and Model Set, CC BY 4.0 (Calli et al., "The YCB Object and Model Set", IEEE Robotics & Automation Magazine, 2015).

# Checkpoints and data

GitHub hosts the source code. A single Hugging Face **dataset** repository is planned for the weights and research data. The files and public access details will be added when that deposit is ready. Paths below are relative to a local snapshot of the dataset repository.

## Checkpoint identity

| Profile | Inference weight path | Order of evidence |
| --- | --- | --- |
| Panda simulation | `weights/sim_panda_original_r60c/taskgeo_sim_panda_r60c.pt` | Original `bf32e48e…`, unified epoch 60. Matches the run locks for the PyBullet and Isaac grasp comparisons and the Isaac fingertip experiment. |
| Platform 1, B601-RS and custom gripper | `weights/platform1_custom_gripper_rich30/taskgeo_platform1_custom_gripper_rich30.pt` | Original `e049fb9b…`, unified epoch 30. Bound to the Platform 1 deployment snapshot. |
| Platform 2, Hans E03 and PGI-140-80 | `weights/platform2_pgi14080_rich30/taskgeo_platform2_pgi14080_rich30.pt` | Original `ef75b7eb…`, unified epoch 30. Bound to the training archive and historical on-robot planning. The published-scene logs do not support a per-action weight match. |
| Panda scorer calibration | `weights/calibration/panda_geometry_e60.pt` | Geometry-head initialization dependency for the Panda grasp scorer. |

Each hardware profile uses its matching `gripper.json` beside the weight file. The inference copies keep the original model tensors and inference settings. The dataset provenance index records the historical and packaged SHA-256s, geometry fingerprints and evidence scope. The full simulator lock still needs its original files.

Fig. 4 head-clearance and insertion additionally use a task-specific continuation checkpoint. See the [task-constraint ledger](simulation/task_constraints/README.md) for those input identities.

## Data layout

| Path | Content |
| --- | --- |
| `training/<model-id>/` | Training logs and split metadata, organized by simulation and hardware profiles. Training pair and label shards require separate verification before release. |
| `evaluation/simulation/` | PyBullet and Isaac grasp outcomes, push and press records, and frozen task-constraint candidates. |
| `evaluation/hardware/platform1_custom_gripper/` | Log-linked grasp actions. |
| `evaluation/hardware/platform2_pgi14080/` | Available video-derived action records. |
| `source_data/manuscript/` | Panel and table source values and cross-platform summaries. |
| `shared/fixtures/` and `shared/panda_collision/` | Saved observations and versioned runtime mesh paths. Redistribution of original assets follows upstream terms. |

Some original per-attempt records are missing. Four PyBullet setting cells are represented by aggregate counts, and Platform 2 scene summaries have mixed video and aggregate provenance. See [simulation](simulation/README.md) and [physical grasping](real_robot/README.md) for the corresponding checks.

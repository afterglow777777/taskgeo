# Checkpoints and data

Download the [TaskGeo dataset](https://huggingface.co/datasets/Afterglow777/taskgeo) from Hugging Face. It contains the three platform checkpoints, available evaluation and training records, and manuscript source values. The command below pins the data revision used with these instructions.

```bash
hf download Afterglow777/taskgeo --repo-type dataset \
  --revision 77ae6ce8a79d7728be7d401a7c832a1fdb9b5c7f --local-dir taskgeo-artifacts
(cd taskgeo-artifacts && sha256sum -c SHA256SUMS)
```

| Profile | Weight path | Data path |
| --- | --- | --- |
| `sim` · Panda simulation | `sim/sim.pt` | `sim/data/` |
| `platform1` · B601-RS and custom gripper | `platform1/platform1.pt` | `platform1/data/` |
| `platform2` · Hans E03 and PGI-140-80 | `platform2/platform2.pt` | `platform2/data/` |

Each hardware planner needs the `gripper.json` beside its checkpoint. The Panda grasp planner also uses `sim/calibration.pt`. The benchmark source values grouped across platforms are in `shared/source_data/`. Shared simulation meshes and the offline grasping fixture are under `sim/assets/`.

The artifact `provenance/checkpoint_provenance.json` records original and packaged SHA-256s and their scopes. The archived Panda file `bf32e48e…` matches the simulation grasp and fingertip run locks. The Platform 1 file `e049fb9b…` matches the deployment snapshot. The Platform 2 file `ef75b7eb…` matches its training archive and recorded on-site planning. The per-action weight identity for the published Platform 2 scenes remains unverified. Each inference copy preserves the original tensors. The archive's original byte-level solver lock needs the historical checkpoint. Fig. 4 head-clearance and insertion used a task-specific continuation checkpoint. See the [task-constraint ledger](simulation/task_constraints/README.md).

The training folders contain summaries and the available split metadata. Four PyBullet settings have aggregate counts. The available Platform 2 records include video-coded actions and scene summaries. See the [deposit coverage](https://huggingface.co/datasets/Afterglow777/taskgeo/blob/77ae6ce8a79d7728be7d401a7c832a1fdb9b5c7f/provenance/coverage.md) for the available files.

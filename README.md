# TaskGeo

Code for **Task-guided attention for generalized robotic manipulation** by Xingyu Chen, Senyuan Mu, Zhengrong Ling and Yajing Shen.

TaskGeo generates contact-conditioned shape and action pairs, learns task-relevant geometry from partial point clouds, and combines learned geometry with analytical checks to select actions. A candidate action $\psi$ specifies a tool pose and a 12-component query $q_\psi$. The network predicts retained and completed geometry, observed-point normals and contact weights, and candidate-level margins.

## Installation and first check

The repository contains source code, configurations and tests. Full inference and experiment replay require external checkpoints, observations and simulator assets. The [artifact index](ARTIFACTS.md) gives the checkpoint identities and planned dataset layout.

Use Python 3.9 or later. The module READMEs describe the dependencies for CPU verification, CUDA inference, training and simulator execution.

```bash
cd simulation/push_press
python -B -m unittest discover -s tests -v
```

This CPU check uses deterministic synthetic inputs to exercise the fingertip parser and candidate ranking. Install NumPy and SciPy in the active Python environment before running it.

## Repository guide

| Task | Entry point |
| --- | --- |
| Generate contact-conditioned examples, labels and unified models | [Training pipeline](train_pipeline/README.md) |
| Plan a grasp from a saved RGB-D point cloud | [Panda and RGI grasp planners](deploy_inference/README.md) |
| Recalculate and replay simulation grasp evaluation | [PyBullet](simulation/pybullet_grasp/README.md) and [Isaac Sim](simulation/isaac_grasp/README.md) |
| Inspect and verify the simulated fingertip experiments | [Isaac Sim pushing and pressing](simulation/push_press/README.md) |
| Recompute head-clearance, insertion and lever choices | [Task constraints](simulation/task_constraints/README.md) |
| Inspect the Platform 1 grasping and decluttering adapter | [Physical grasping](real_robot/README.md) |

The fingertip code follows the execution-locked Panda `original_r60c` experiment. It uses gated completion and predicted contact geometry, local physical checks and the three learned friction, support and clearance margins. Push candidates are ordered by contact height, then by contact score. Press candidates are ordered by contact score. [Fingertip implementation and protocol](simulation/push_press/README.md)

## Citation and assets

Use [CITATION.cff](CITATION.cff) to cite the software and manuscript. See [artifact coverage](ARTIFACTS.md) for data and checkpoints, and [source notices](THIRD_PARTY_NOTICES.md) for upstream code and assets.

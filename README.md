# TaskGeo

Code for **Task-guided attention for generalized robotic manipulation**. TaskGeo learns action-conditioned geometry from partial observations and ranks grasp and fingertip candidates using geometric and physical checks.

## Dependencies

- The planner needs Python 3.9 or later, NumPy 1.x, SciPy, scikit-image and PyTorch. Install the planner with the editable package below.
- The CPU demo uses PyBullet for physics and rendering and OpenCV for MP4 encoding. It runs without a robot or a GPU.
- The default data-generation and training workflow uses Linux, CUDA PyTorch, Warp and a persistent workspace. See the [training environment instructions](train_pipeline/README.md).

## Installation and single-object grasp demo

Clone the repository and run:

```bash
git clone https://github.com/afterglow777777/taskgeo.git
cd taskgeo
conda create -n taskgeo-demo -c conda-forge python=3.9 "numpy<2" pybullet
conda activate taskgeo-demo
python -m pip install torch "opencv-python<4.12" huggingface_hub
python -m pip install -e deploy_inference
hf download Afterglow777/taskgeo --repo-type dataset --revision 77ae6ce8a79d7728be7d401a7c832a1fdb9b5c7f --local-dir taskgeo-artifacts
python -B examples/single_object_grasp.py --sim-dir taskgeo-artifacts/sim --output runs/single-object
```

The demo captures a simulated depth observation of one box, plans with the published Panda checkpoint and executes the grasp with a floating Panda gripper. It writes `grasp.mp4`, `result.json` and `trace.json` under `runs/single-object`. The success check requires a sustained lift with two-finger contact. See the [download and input details](ARTIFACTS.md).

## Generate data

Prepare and verify a workspace using the [training instructions](train_pipeline/README.md). From the repository root, point `RUN` to the workspace prepared in the training guide and generate the grasp and fingertip labels:

```bash
cd train_pipeline
RUN=../../taskgeo-run
python -B -m taskgeo_train run "$RUN" --stage generate --foreground
python -B -m taskgeo_train verify "$RUN" data
```

## Train a model

From `train_pipeline`, use the same workspace after the data checks pass:

```bash
python -B -m taskgeo_train run "$RUN" --stage train --foreground
python -B -m taskgeo_train verify "$RUN" model
```

The final checkpoint path and verification results are in `$RUN/RUN_SUMMARY.json`.

## Test and evaluate

- **Inference on a saved point cloud.** The [grasp planner guide](deploy_inference/README.md) has commands for Panda and the two hardware profiles. Supply the matching checkpoint and gripper JSON for each hardware profile.
- **Fingertip parser tests.** From the repository root, run `(cd simulation/push_press && python -B -m unittest discover -s tests -v)`.
- **Published evaluation records.** Recompute simulation results with `python -B simulation/summarize.py taskgeo-artifacts/sim/data/evaluation`. See the module instructions for [PyBullet grasping](simulation/pybullet_grasp/README.md), [Isaac grasping](simulation/isaac_grasp/README.md), [pushing and pressing](simulation/push_press/README.md) and [workspace task constraints](simulation/task_constraints/README.md) for the corresponding runtime and benchmark inputs.
- **Physical grasping and decluttering.** See the [hardware adapter guide](real_robot/README.md) for the separate robot setup.

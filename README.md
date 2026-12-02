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

From the repository root, create a fresh Platform 1 workspace and check its configuration.

```bash
cd train_pipeline
RUN=../../taskgeo-run
python -B example_gripper_cheap.py "$RUN"
python -B -m taskgeo_train verify "$RUN" config
```

Set up CUDA and the workspace inputs using the [training guide](train_pipeline/README.md). Then generate and verify the grasp and fingertip labels.

```bash
python -B -m taskgeo_train run "$RUN" --stage generate --foreground
python -B -m taskgeo_train verify "$RUN" data
```

## Train a model

From the repository root, use the same workspace after the data checks pass.

```bash
cd train_pipeline
RUN=../../taskgeo-run
python -B -m taskgeo_train run "$RUN" --stage train --foreground
python -B -m taskgeo_train verify "$RUN" model
```

The final checkpoint path and verification results are in `$RUN/RUN_SUMMARY.json`.

## Test and evaluate

From the repository root, run offline grasp planning on the downloaded point-cloud example. The command prints the number of ranked candidates and the selected TCP pose.

```bash
SIM=taskgeo-artifacts/sim
python -B deploy_inference/examples/quickstart.py --planner panda --device cpu \
  --checkpoint "$SIM/sim.pt" --calibration "$SIM/calibration.pt" \
  --panda-mesh-dir "$SIM/assets/panda_collision/inference" \
  --observation "$SIM/assets/fixtures/grasp_observation.npz"
```

Run the fingertip parser tests and recompute the PyBullet grasping and push/press summaries from the published records.

```bash
(cd simulation/push_press && python -B -m unittest discover -s tests -v)
python -B simulation/summarize.py taskgeo-artifacts/sim/data/evaluation
```

See the [grasp planner guide](deploy_inference/README.md) for the two hardware checkpoints and the [hardware adapter guide](real_robot/README.md) for physical execution. Each simulation module lists the environment and inputs for a benchmark run. [PyBullet grasping](simulation/pybullet_grasp/README.md) · [Isaac grasping](simulation/isaac_grasp/README.md) · [Pushing and pressing](simulation/push_press/README.md) · [Workspace task constraints](simulation/task_constraints/README.md)

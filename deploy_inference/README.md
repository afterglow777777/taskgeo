# Offline grasp planning

`taskgeo_backend.rgi.FastRGIPlanner` is the batched RGI solver. `taskgeo_backend.Backend` implements the Panda-oriented path. Use Python 3.9 or later, NumPy 1.x, SciPy 1.9 or later, scikit-image and a PyTorch 2.x build appropriate for the selected device. The CLI runs from the source tree. An editable installation is also supported with `python -m pip install -e deploy_inference`.

## Inputs

The `.npz` observation contains `cloud_world` of shape `[N, 3]` in metres and `camera_extrinsic`, the homogeneous world-to-camera transform. For the RGI example the world frame is passed as the planner base frame. The CLI supplies the inverse transform to the solver. Set `--table-z-m` to the corresponding table height.

With an externally provided [artifact snapshot](../ARTIFACTS.md), run from the repository root:

```bash
A=/path/to/taskgeo-artifacts
python -B deploy_inference/examples/quickstart.py --planner rgi --device cpu \
  --checkpoint "$A/platform1/platform1.pt" \
  --geometry "$A/platform1/gripper.json" \
  --observation "$A/sim/assets/fixtures/grasp_observation.npz"

python -B deploy_inference/examples/quickstart.py --planner panda --device cpu \
  --checkpoint "$A/sim/sim.pt" \
  --calibration "$A/sim/calibration.pt" \
  --panda-mesh-dir "$A/sim/assets/panda_collision/inference" \
  --observation "$A/sim/assets/fixtures/grasp_observation.npz"
```

For Platform 2, use the corresponding checkpoint and geometry pair from `platform2/`. RGI validates the geometry digest recorded in the network configuration. The RGI result gives a base-frame pad-centre pose. The Panda result gives a world-frame TCP pose. Both are offline planning outputs.

Use `--device cuda` with a compatible PyTorch build. For direct Python calls to the RGI API, set `TASKGEO_FROZEN_ROOT` and `RGI14_GEOMETRY_CONFIG` before importing the planner. For the Panda API, set `TASKGEO_PANDA_MESH_DIR` and pass `calibration` to `Backend.from_checkpoint`.

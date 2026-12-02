# Platform 1 grasping adapter

This source release covers Platform 1 camera-based grasp selection, single-object grasping and repeated table clearing. It contains no sensor captures, weights or deployment-specific calibration.

- `camtest.py` prepares RGB-D observations and ranks grasp candidates.
- `grasp_single.py` and `clear_table.py` implement the single-grasp and clearing workflows. `clear/` contains the persistent perception worker and TSDF service.
- `vendor/` contains the accompanying TaskGeo adapter code and the custom gripper design geometry.
- `config_examples/` contains redacted configuration examples with inactive or missing device calibration fields.

## Source provenance

The sources were recovered from the robot workspace. The latest surviving sessions in that workspace date to 20 November 2026. Three sessions from that date fingerprint the shared `camtest.py` source and the selected gripper checkpoint. That match establishes the presence of the shared source in those sessions. The single-grasp and clearing wrappers are from the retrieved tree. No 29 November retest record was located that fingerprints these files.

`SOURCE_SHA256.json` records hashes for the recovered original robot files where available and for all published adapter and example files. The publication copy relocates the robot deployment root and the TSDF runtime paths. Its comments, documentation and operator messages are in English.

## External runtime

The original hardware deployment uses Linux, a compatible robot SDK and description, the platform executor and session recorder, a RealSense camera runtime, and the frozen PGI planner. TSDF fusion also requires its external fusion implementation. Set `TASKGEO_ROBOT_DEPLOYMENT_ROOT` to the prepared deployment root containing `real_robot/`. Without an override, the launchers resolve `hardware_runtime/` beside this README. `CAMTEST_PY` selects the Python interpreter. `TASKGEO_TSDF_PYTHON` and `TASKGEO_TSDF_SOURCE` select the TSDF runtime.

The redacted examples document configuration fields. Live use requires an independently verified setup with complete hand–eye, TCP, gripper, camera, workspace and motion configuration. This code release was checked offline.

## Checkpoint

The historical Platform 1 checkpoint is the custom-gripper Rich30 model. Its original SHA-256 is `e049fb9b62cececc540bd58b62147307de068dce43d281dae06a671c006b7f0e`. Its [Hugging Face dataset](https://huggingface.co/datasets/Afterglow777/taskgeo) path is `platform1/platform1.pt`. The adapter expects a compatible deployment copy at `vendor/models/gripper_cheap/final.pt`, alongside the included gripper geometry. The publication checkpoint may have a different file hash due to metadata cleaning.

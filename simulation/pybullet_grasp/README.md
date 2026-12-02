# PyBullet grasp benchmark

The archived runner hash matches all 1,950 available shard manifests. The packaged wrapper/settings pair matches 1,456 manifests, including all 330 available TaskGeo shard manifests. Five other wrapper/settings pairs are recorded in the baseline manifests. This release copy externalizes environment paths and local service authentication. The grasp execution loop, input taps and metrics are preserved.

Each setting comprises 100 seeded rounds. The six layout/object groups are GIGA packed, EGAD pile, GNU pile and packed, and GSO pile and packed. The camera polar angles are 0°, 30° and 60° from vertical. The runner acquires a fresh observation for each planning call and applies one selected grasp. Successful objects are removed. A round ends when all objects are removed, the planner produces no candidate, or two consecutive executed grasps fail. For the main TaskGeo result use `ours_depthpc_v2`, which back-projects the observed depth into a dense point cloud and segments the table plane. The historical `ours` setting provides TSDF surface samples. Baseline transports choose their configured native inputs.

## Checks

From this directory, run:

```sh
python -B siwrap.py --help
python -B -c "import si_common as c; print(c.check_pin('runner')[1]); print(c.OURS_CHECKPOINT)"
```

These commands need NumPy. The official frozen runtime uses Linux Python 3.10, NumPy, Open3D, PyBullet and PyTorch. The shard script checks the hashes of the simulator, runtime packages, and reference inputs.

## Full run prerequisites

The shard interface additionally requires the frozen NeuGraspNet-derived simulator source and its Panda/table assets, the suite's object URDFs and scene references, the frozen IPC and physics identity files, the camera overrides and a running compatible method service. The unified service identity can report the archived checkpoint or the tensor-identical inference copy. The per-attempt receipt records whichever digest the service reports. They are external to this directory. Point `TASKGEO_PYBULLET_RUNTIME` to the historical runtime tree, `TASKGEO_PYBULLET_SIM` to the simulator root and `TASKGEO_PYBULLET_EVAL` to the benchmark data root. See `si_common.py` for exact input paths and published source hashes. The `camera_polar_v1/camera.py` file belongs beside the wrapper under that relative path. The name and hash are recorded, and its source is absent from this package.

The historical service processes communicate over localhost. Configure matching local service and client keys via `TASKGEO_PYBULLET_RUNNER_AUTH`, `TASKGEO_PYBULLET_SI_AUTH` or `TASKGEO_PYBULLET_GRASPGEN_AUTH` as applicable. Supply the selected method's service port and identity through the shard CLI. Method services, baseline weights and third-party meshes are external and subject to their respective upstream licenses or data access terms.

Historical identities before portability edits:

| Source | SHA-256 |
| --- | --- |
| Physics runner | `a1e6f3ed4e89fa0b3fe0612393f3222e2ae6dcaaeb34715bf7b44d661faa1972` |
| Shard wrapper | `fd9d32e9e24c21b7df9a397750dc42538f1d1a7cfc7a64293e1550d64120bbbe` |
| Shard settings | `853374d955ecfe092257bbc558a8bae4b644e1cb993f6fe1eebdea6abf03564d` |

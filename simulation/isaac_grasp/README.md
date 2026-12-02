# Fig. 3 Isaac grasp benchmark

This is the frozen nine-method Panda grasping comparison. The 160 jointly valid scenes cover GIGA, EGAD, GSO and GraspNet, with 20 scenes for each dataset and layout combination. Each scene starts with five objects and is evaluated by every method. The archive contains 1,440 scene evaluations and 8,317 decision records. A decision with no feasible candidate contributes no physical attempt.

## Recalculate the published summary

Run from this directory with Python 3.9 or later. The calculation uses the standard library and reads the episode CSV supplied in the external [artifact snapshot](../../ARTIFACTS.md).

```bash
python summarize.py --episodes "$ARTIFACTS/sim/data/evaluation/isaac/episodes.csv" \
  --reference "$ARTIFACTS/sim/data/evaluation/isaac/official_breakdown.json"
```

Set ARTIFACTS to the root of the separate bundle. The check verifies the paired design and compares the entire result with `official_breakdown.json`. The four metrics are first-decision grasp success, success per physical grasp attempt, objects cleared per initial object, and fully cleared scenes per evaluated scene. TaskGeo cleared 715 of 800 objects and fully cleared 122 of 160 scenes.

## Archived simulation implementation

- The relocated source copy of the historical benchmark entry point is `frozen_sources/isaac_panda_ours_repair_20261025/benchmark20/code/run_scene.py`. The same directory contains the frozen 400 Hz executor, observation code, episode policy, and local controller. The adjacent `config/methods/` contains all nine service configurations with their deployment paths relocated.
- The original bytes of 158 project files were recovered and verified against the historical source lock. The public candidate includes 156 of these files covering the shared runtime, observations, method adapters, and TaskGeo inference snapshot. Deployment paths were relocated in 52 files. English documentation, report labels, and ASCII spelling of legacy exception matches account for additional byte differences. Two historical deployment administration scripts are retained with the private originals. `source_fingerprints.json` records historical and candidate SHA-256 values for the included files.
- The external `sim/data/evaluation/isaac/runtime_receipts.json` gives execution receipts restricted to provenance fields, one for each method on the same archived scene. Each sample binds the original plan, source lock, executor, and scene snapshot. `protocol.json` gives the historical protocol and lock fingerprints. The simulation used Isaac Sim 5.1.0, Isaac Lab 0.54.3, 400 Hz physics, and 20 Hz control.
- The candidate Python sources resolve deployment paths under `TASKGEO_ISAAC_ARTIFACT_ROOT`, defaulting to an `artifacts/` directory under the working directory. The candidate controller expands the same root in method configurations. The historical lock still requires original bytes and the historical environment. A simulation rerun also needs Linux Isaac, scene snapshots, simulator assets, and each method's upstream environment. The remaining 705 lock entries are indexed in `source_fingerprints.json`. The candidate has been checked offline. No Isaac trials were launched.

## Models

`checkpoint_fingerprints.json` records the historical model lock for all nine methods. Fifteen of its 17 files had byte-identical copies in the workspace. The two GraspGen weight binaries were identified by the original lock and a sampled runtime receipt. Third-party weights are distributed by their respective providers and are outside this directory.

The run identified the TaskGeo checkpoint as `rich60c/final.pt`, SHA-256 `bf32e48eb5de06c3ce663f44b6007e31ec841bf27e7366d318d0e98114ee690c`. The artifact bundle's `sim/sim.pt` is a tensor-equivalent inference copy with cleaned metadata. See the [artifact index](../../ARTIFACTS.md) for both fingerprints. The original executor's byte-for-byte lock requires the historical file when reproducing the archived deployment.

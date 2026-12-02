# Isaac Sim push and press

The original r60 continuation archive's physical execution gate binds the parser sources and shared Panda checkpoint. The parser uses the raw world-frame point cloud and view direction, the table height, the declared task direction and the 12-component local tool query. Coordinates are in metres. A press also has a preregistered lateral site and tool window. The TaskGeo and Direct branches use a common nominal pool and common local analytic checks. TaskGeo adds batch network predictions to rank candidates. The separate full-mesh reference uses complete geometry.

`parsers/planner.py` exports `plan_both` and `plan_truth`. The TaskGeo/Direct entry point accepts a CUDA predictor providing `predict_batch` and mode-2 queries. Push ranks eligible candidates by increasing contact height and breaks ties by descending frozen score and candidate index. Press ranks eligible candidates by decreasing frozen score. Global push toppling and press equilibrium quantities are recorded for diagnosis. The local parser determines candidate admissibility and scoring. Each method has a common maximum of three planned attempts.

The archived push execution uses ideal simulator centre-of-mass tracking. It targets 30 mm in the declared horizontal direction with at most 60 mm of hand travel. Final-state success requires 25–35 mm forward displacement, at most 10 mm lateral displacement, at most 30° tilt, maintained support, and no execution violation. Yaw is free. The press uses an instrumented spring platform, a mass-scaled target force of twice the object's weight, 8 seconds of acquisition and a 0.5-second hold. The supplied runtime files contain the exact push goal accounting and press protocol constants. The published paired metrics are recomputed by the root simulation checker.

## CPU check

From this directory:

```sh
python -B -m unittest discover -s tests -v
```

The test suite uses NumPy and SciPy. It covers projection, parser gates, local scoring, observed versus hidden fields, and predictor batch dispatch on deterministic fixtures. It uses a mock predictor. Geometry sweep beyond these fixtures also needs trimesh and locally supplied Panda collision assets under `geometry_snapshot/multitask/vendor/panda_collision/`. To use a matching frozen geometry snapshot already on disk, set `TASKGEO_SNAPSHOT` to its root containing the `multitask/` package. The query configuration includes just the input fields read from the verified generator settings. The loader validates the English release copy of the frozen support kernel. The historical source digest appears next to the release digest in the loader. The release path adapter and query configuration avoid dependence on the original project layout.

## Full run status

A physical replay also needs the original simulator SDK adapters, the approved scene/job inputs, collision assets, a CUDA predictor implementing the archived inference contract, and compatible Isaac Sim/PhysX components. The historical worker entry point is `python -B -m runtime.worker --job JOB_JSON --out OUTPUT_DIR`. It loads the frozen native scene adapters and validates a job against its physical execution gate. The trace verifiers are in `evaluation/evidence.py`; the worker lets the Isaac Sim installation manage its license acceptance. With PyTorch installed and ARTIFACTS pointing to a separately supplied [artifact snapshot](../../ARTIFACTS.md), run:

```sh
python -B -m inference.predictor --device cpu --checkpoint \
  "$ARTIFACTS/sim/sim.pt"
```

`TipPredictor.load()` loads the shared Panda inference checkpoint and defaults to CUDA for planning. It binds the network and inference implementation to their original source hashes and applies the archived fingertip batch. A local CPU check found the archive and inference copy returned exactly equal values for all 14 output fields on a fixed synthetic fingertip window. CUDA planning, native replay, and physical equivalence of the release runtime remain unverified. Vendor simulator code, Panda meshes and GIGA object shapes are supplied separately under their upstream terms.

## TaskGeo prediction inputs

TaskGeo and Direct share the candidate pool, raw-observation sweeps, local checks and controller. TaskGeo uses retained and position-corrected observations, gated completion, predicted normals and contact weights to build a fingertip patch. Three learned margins enter the score. The solver requires a raw tool stop and checks collision, clearance and the known local friction and support margins. Missing patch evidence gives zero patch quality and can retain ordering eligibility when the hard checks pass. The diagnostic tipping margin, press equilibrium LP and centre of pressure are recorded separately. The scene declaration uses a quasi-static condition when admitting push directions.

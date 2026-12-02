# Simulation

## Verify supplementary results

From the repository root, run the following command with Python 3.9 or later:

```sh
python -B simulation/summarize.py "$ARTIFACTS/evaluation/simulation"
```

The checker uses only the Python standard library. Set ARTIFACTS to an external artifact snapshot. The checker reads its evaluation tables. For PyBullet it needs `pybullet/per_setting_counts.csv` and `pybullet/rounds.csv`; for push and press it needs the scene and candidate-attempt CSVs under `push_press/`. The full data include 162 PyBullet setting cells and 15,800 raw rounds. The NeuGraspNet and VGN GIGA packed 60° and EGAD pile 30° cells are represented by aggregate counts.

PyBullet DR is the number of successful removals divided by the initial object count within a setting. GSR is the number of successful removals divided by the number of executed grasps. The output reports equal-weight means of cell rates, the harmonic DR, and pooled rates. TaskGeo gives 82.4% harmonic DR, 83.1% mean DR and 80.2% mean GSR.

The push and press summary reports candidate coverage, scenes with at least one successful attempt, and first-attempt metrics where both TaskGeo and Direct have a valid first attempt. The verified archive contains 90 push scenes and 28 press scenes. Candidates were available to TaskGeo, Direct and the full-mesh reference in 32, 27 and 74 push scenes, and in 17, 17 and 27 press scenes. There are 27 paired push scenes on 15 objects and 17 paired press scenes. Mean TaskGeo slip on the paired press scenes is 0.037680 mm.

## Shared Panda checkpoint

The inference checkpoint path in the separate artifact bundle is `weights/sim_panda_original_r60c/taskgeo_sim_panda_r60c.pt`. The archived checkpoint used by the paper's PyBullet TaskGeo grasp and Isaac Sim push/press experiments has SHA-256 `bf32e48eb5de06c3ce663f44b6007e31ec841bf27e7366d318d0e98114ee690c`. The PyBullet run uses the unified r60 checkpoint and the push/press experiment records the same archived bytes under its original r60 continuation designation. The inference copy contains the same 96 state tensors and has SHA-256 `bfcbc425835080081db327a067a41f9326a2347100e719ecf966364fad83089e`. See the [artifact index](../ARTIFACTS.md) for the checkpoint audit and data paths.

- [PyBullet grasp benchmark](pybullet_grasp/README.md)
- [Isaac Sim push and press](push_press/README.md)
- [Isaac Sim grasp benchmark](isaac_grasp/README.md)
- [Fig. 4 task constraints](task_constraints/README.md)

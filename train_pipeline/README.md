# Contact-conditioned generation and unified training

This directory packages the November 8 training pipeline, including the contact diversity patches, the Warp implicit-field option and batched fingertip generation in `taskgeo_train/tip_fast.py`. The source files under `source/` are prepared by the workspace builder. It copies the retained source tree, applies the gripper-specific settings and resolves the geometry and label contracts in the output workspace.

## Prepare a workspace

From this directory:

```bash
python -B example_gripper_cheap.py ../../taskgeo-run
python -B -m taskgeo_train verify ../../taskgeo-run config
python -B -m unittest discover -s tests -v
```

The built-in profile describes the paper's custom Platform 1 gripper. The released gripper JSON binds to its checkpoint. Use a fresh output directory. For a new gripper, run `python -B -m taskgeo_train init` to generate editable settings and see the corresponding build command. Existing workspaces are preserved by `build`. The tests cover configuration and geometry derivation, workspace construction and the batched fingertip patch. Four legacy regression tests require the author's original deployment test fixture and are skipped when it is absent.

## Environment for generation and training

Use Linux, a persistent workspace volume and CUDA. The generated `env_setup.sh` lists the scientific Python packages, Warp and the applicable CUDA check. Install a CUDA-enabled PyTorch build compatible with your driver. The default recipe checks for about 24 GB of free GPU memory at training admission. Place the matching Panda collision assets from the artifact snapshot's `sim/assets/panda_collision/training` in the generated workspace's fingertip snapshot at `taskgeo_push_press_physics_20261008_01a101bd/multitask_fullscale_20261011_v1/snapshot/multitask/vendor/panda_collision` for any path that loads the frozen Panda geometry. Use the same workspace for both stages.

```bash
python -B -m taskgeo_train run ../../taskgeo-run --stage generate --foreground
python -B -m taskgeo_train verify ../../taskgeo-run data
```

## Train from the generated data

After the data verification completes, run:

```bash
python -B -m taskgeo_train run ../../taskgeo-run --stage train --foreground
python -B -m taskgeo_train verify ../../taskgeo-run model
```

Generation writes grasp and fingertip pairs with labels. Training verifies those outputs and produces the unified model. It writes the realized train and held-out row counts and checkpoint verification results to the workspace. The Platform 1 archive contains 182,436 grasp pairs and 130,188 fingertip pairs for training. It used 30 epochs from a cold start with batch size 192. The external [artifact index](../ARTIFACTS.md) maps the reported counts and archived training records. The historical Panda benchmark checkpoint was trained for 60 epochs in stages, using a distinct Panda profile and split. This workspace builder provides the November retargeting workflow. Exact historical training replay requires the historical input splits and staged training state.

## Geometry and labels

The protected region $\mathcal{R}_\psi$ is defined for the nominal action. Nominal and intervened queries use seed-derived surfaces for $F_\psi$; perturbed queries recompute the local task surface from the full object. The generator emits support data, visibility and retained-point targets, and candidate-level margin values and masks. The certificate defines those labels. The network learns margin values and the observation and completion predictions. Generation and network implementation are in the bundled source tree.

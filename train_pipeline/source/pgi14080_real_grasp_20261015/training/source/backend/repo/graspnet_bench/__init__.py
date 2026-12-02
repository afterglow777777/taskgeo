"""graspnet_bench: run our grasp-selection pipeline on real GraspNet-1Billion
scenes and produce predictions in the official graspnetAPI dump format.

This package is intentionally self-contained and does not import or modify
any module from the parent ``grasp_pipeline_20260921`` repo. It only depends
on numpy/scipy for the core pipeline; graspnetAPI, open3d, etc. are imported
lazily (guarded) only where strictly required (NMS, official evaluation),
so the rest of the pipeline (frame conversion, candidate proposal, hooks,
timing) can be unit-tested without those heavy/fragile dependencies
installed.

See docs/graspnet_protocol.md (repo root) for the verified GraspNet grasp
representation, gripper constants, AP procedure and dataset layout this
package targets.

Stages (each timed, see graspnet_bench.timing):
    1. scene_loader   -- build scene point cloud from depth + intrinsics
    2. candidates     -- GPD-style candidate parallel-jaw grasp proposal
    3. frames          -- local window crop + our-frame <-> GraspNet-frame conversion
    4. hooks.Reducer   -- reduce(window_points, query) -> points   (identity default)
    5. hooks.Scorer    -- score(reduced_points, full_scene_points, grasp) -> ScoreResult
                          (placeholder antipodal default; graspnet_criterion.py
                          plugs in here later, see hooks.load_scorer)
    6. output          -- GraspGroup array assembly, NMS, dump to official layout
    7. evaluation      -- graspnetAPI GraspNetEval wrapper, AP/AP0.8/AP0.4
    8. pipeline/timing -- orchestration + per-stage timing CSV
"""

from .gripper import GripperParams
from .frames import (
    Grasp,
    grasp_to_graspnet_row,
    graspnet_row_to_grasp,
    grasp_to_graspnet_params,
    graspnet_params_to_grasp,
)
from .hooks import (
    ScoreResult,
    IdentityReducer,
    PlaceholderAntipodalScorer,
    load_reducer,
    load_scorer,
)

__all__ = [
    "GripperParams",
    "Grasp",
    "grasp_to_graspnet_row",
    "graspnet_row_to_grasp",
    "grasp_to_graspnet_params",
    "graspnet_params_to_grasp",
    "ScoreResult",
    "IdentityReducer",
    "PlaceholderAntipodalScorer",
    "load_reducer",
    "load_scorer",
]

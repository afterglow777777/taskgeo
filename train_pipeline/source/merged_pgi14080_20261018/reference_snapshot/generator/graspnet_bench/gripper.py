"""Gripper geometric constants, as verified against graspnetAPI's own
collision-checking code (docs/graspnet_protocol.md, section 2).

These are the ONLY four geometric constants that affect the official AP
number (collision box + width clip): finger thickness, finger cross-section
height, the fixed body offset behind the grasp origin ("depth_base"), and
the max opening width the evaluator will score before clipping.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class GripperParams:
    """Official GraspNet-1Billion evaluator gripper constants.

    Source: docs/graspnet_protocol.md section 2, citing
    graspnetAPI/utils/eval_utils.py:213-215 (collision_detection).
    """

    finger_height: float = 0.02
    """Fixed z-extent (in the grasp's local frame, GraspNet 'height' axis)
    of the finger collision boxes. Always 0.02 m in official labels and
    ignored by the evaluator regardless of a prediction's own `height`
    field (eval_utils.py never reads grasps[:, 2])."""

    finger_thickness: float = 0.01
    """Finger thickness along the closing axis (GraspNet local y)."""

    depth_base: float = 0.02
    """Fixed distance the (rigid) gripper body extends behind the grasp's
    `translation` origin, opposite the approach direction. NOT a per-grasp
    value -- it is a fixed constant of the evaluator's collision geometry."""

    max_width: float = 0.1
    """Predicted widths are clipped into [0, max_width] by
    GraspNetEval.eval_scene(..., max_width=0.1) before scoring (default of
    the standard/official evaluation protocol)."""

    depth_bins: tuple = (0.01, 0.02, 0.03, 0.04)
    """Fixed discrete set official ground-truth labels draw `depth` from
    (CVPR20 paper: 4 bins). Predictions are not required to obey this, but
    our own candidate proposal samples from it by default so behaviour is
    directly comparable to the official label distribution."""

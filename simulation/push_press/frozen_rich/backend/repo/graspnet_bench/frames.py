"""Our canonical grasp frame <-> GraspNet grasp frame, exact bidirectional
conversion, plus the local-window crop used before reduction/scoring.

======================================================================
GraspNet frame (docs/graspnet_protocol.md section 1, verified against
graspnetAPI/utils/rotation.py:matrix_to_dexnet_params and
graspnetAPI/utils/eval_utils.py:collision_detection):

    R_gn columns  = (approach, closing/binormal, height-axis)
                     R_gn[:, 0] = approach direction
                     R_gn[:, 1] = closing (jaw-opening) direction
                     R_gn[:, 2] = remaining out-of-plane axis
                     (right-handed: R_gn[:,2] = R_gn[:,0] x R_gn[:,1])
    translation   = "origin of gripper frame" (grasp_array[13:16])
    depth         = distance from `translation` FORWARD along the approach
                     axis to the fingertip: fingertip = translation + depth * R_gn[:,0]
    depth_base    = 0.02 m fixed, gripper body extends this far BEHIND
                     translation (opposite the approach direction)
    width         = local-y (closing axis) opening, i.e. finger separation
    height        = local-z half-extent of the finger boxes; always 0.02 m
                     in official labels, ignored by the evaluator's own
                     collision geometry regardless of what a prediction puts
                     here (eval_utils.py never reads grasps[:, 2])

======================================================================
Our frame (task spec):

    x = closing axis   (fingers move toward each other along x)
    y = pad width axis (the finger pad's own flat-face extent; this is the
                         axis GraspNet calls "height" -- 0.02 m fixed finger
                         cross-section -- we just name it by what it
                         physically is: the width of the finger pad face)
    z = approach axis  (gripper travels toward the object along z)
    origin (t)          = TCP, "between the contacts": the fingertip point,
                           i.e. t_ours = translation_gn + depth * approach

So R_ours columns = (R_gn[:,1], R_gn[:,2], R_gn[:,0])  -- a fixed cyclic
column permutation, which is right-handed (proof: for orthonormal columns
with R_gn[:,2] = R_gn[:,0] x R_gn[:,1], using the vector triple product
a x (b x a) = b(a.a) - a(a.b) = b for orthonormal a,b, one gets
R_gn[:,1] x R_gn[:,2] = R_gn[:,1] x (R_gn[:,0] x R_gn[:,1]) = R_gn[:,0],
i.e. R_ours[:,0] x R_ours[:,1] = R_ours[:,2] holds exactly).

The permutation is its own well-defined inverse permutation (not
self-inverse as a cycle, but a fixed different cyclic permutation):
    forward (GraspNet -> ours):  ours columns <- gn columns [1, 2, 0]
    inverse (ours -> GraspNet):  gn columns   <- ours columns [2, 0, 1]

translation_gn = t_ours - depth * approach_axis, where
approach_axis = R_ours[:, 2]  (== R_gn[:, 0], the same vector, same frame).

This is an EXACT (non-lossy, up to floating point) bijection: `depth` is
carried explicitly on our Grasp object (it is a candidate-proposal
parameter, not something recoverable from TCP position alone -- one vector
equation, two unknowns (translation, depth) otherwise). See
tests/test_graspnet_bench.py::test_frame_round_trip for the numerical
round-trip check this module is designed to pass exactly.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .gripper import GripperParams

# Column index permutations, see module docstring.
_GN_TO_OURS = (1, 2, 0)  # ours[:, i] = gn[:, _GN_TO_OURS[i]]
_OURS_TO_GN = (2, 0, 1)  # gn[:, i]   = ours[:, _OURS_TO_GN[i]]

GRASP_ARRAY_LEN = 17  # graspnetAPI grasp.py:10


@dataclass
class Grasp:
    """A grasp in OUR canonical frame.

    Attributes:
        R: (3,3) rotation, columns = (closing x, pad-width y, approach z),
           expressed in the same frame the scene point cloud is in
           (camera frame, for predictions on a GraspNet scene).
        tcp: (3,) TCP position ("between the contacts" / fingertip point)
             in the same frame as R's columns.
        width: gripper opening width (m), same physical quantity as
               GraspNet's width field, unchanged by the axis relabeling.
        depth: GraspNet-style approach engagement depth (m) -- required to
               exactly recover GraspNet's `translation` on the inverse
               conversion (see module docstring). This is a candidate
               proposal parameter, not derived from geometry.
        height: half-extent placeholder for GraspNet's `height` field.
                Always 0.02 m officially and ignored by the evaluator's
                collision geometry; kept for exact array round-tripping.
        score: grasp quality score, higher-is-better (GraspNet convention).
        obj_id: target object id, -1/unused allowed (evaluator reassigns
                by nearest point regardless of what is stored here).
    """

    R: np.ndarray
    tcp: np.ndarray
    width: float
    depth: float
    height: float = 0.02
    score: float = 0.0
    obj_id: int = -1
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.tcp = np.asarray(self.tcp, dtype=np.float64).reshape(3)

    @property
    def closing_axis(self) -> np.ndarray:
        return self.R[:, 0]

    @property
    def pad_width_axis(self) -> np.ndarray:
        return self.R[:, 1]

    @property
    def approach_axis(self) -> np.ndarray:
        return self.R[:, 2]


def _check_rotation(R: np.ndarray, atol: float = 1e-6) -> None:
    R = np.asarray(R)
    if R.shape != (3, 3):
        raise ValueError(f"rotation matrix must be (3,3), got {R.shape}")
    should_be_I = R.T @ R
    if not np.allclose(should_be_I, np.eye(3), atol=atol):
        raise ValueError("rotation matrix is not orthonormal (R^T R != I)")
    det = np.linalg.det(R)
    if not np.isclose(det, 1.0, atol=1e-4):
        raise ValueError(f"rotation matrix is not proper (det={det!r}, expected +1)")


def grasp_to_graspnet_params(grasp: Grasp, validate: bool = True):
    """Ours -> GraspNet. Returns (R_gn, translation, width, depth, height).

    Exact, closed-form:
        R_gn columns        <- grasp.R columns permuted by _OURS_TO_GN
        translation         = grasp.tcp - grasp.depth * grasp.approach_axis
    """
    if validate:
        _check_rotation(grasp.R)
    R_gn = grasp.R[:, list(_OURS_TO_GN)]
    approach = grasp.approach_axis  # == R_gn[:, 0], same vector either way
    translation = grasp.tcp - grasp.depth * approach
    return R_gn, translation, grasp.width, grasp.depth, grasp.height


def graspnet_params_to_grasp(
    R_gn: np.ndarray,
    translation: np.ndarray,
    width: float,
    depth: float,
    height: float = 0.02,
    score: float = 0.0,
    obj_id: int = -1,
    validate: bool = True,
) -> Grasp:
    """GraspNet -> ours. Exact, closed-form:

        R_ours columns <- R_gn columns permuted by _GN_TO_OURS
        tcp             = translation + depth * approach   (approach = R_gn[:,0])
    """
    R_gn = np.asarray(R_gn, dtype=np.float64).reshape(3, 3)
    if validate:
        _check_rotation(R_gn)
    translation = np.asarray(translation, dtype=np.float64).reshape(3)
    approach = R_gn[:, 0]
    tcp = translation + depth * approach
    R_ours = R_gn[:, list(_GN_TO_OURS)]
    return Grasp(R=R_ours, tcp=tcp, width=float(width), depth=float(depth),
                 height=float(height), score=float(score), obj_id=int(obj_id))


def grasp_to_graspnet_row(grasp: Grasp) -> np.ndarray:
    """Ours -> a single official 17-float GraspNet row:
    [score, width, height, depth, R(9, row-major), t(3), obj_id]."""
    R_gn, t, width, depth, height = grasp_to_graspnet_params(grasp)
    row = np.empty(GRASP_ARRAY_LEN, dtype=np.float64)
    row[0] = grasp.score
    row[1] = width
    row[2] = height
    row[3] = depth
    row[4:13] = R_gn.reshape(-1)  # row-major flatten, matches grasp.py:113-134
    row[13:16] = t
    row[16] = grasp.obj_id
    return row


def graspnet_row_to_grasp(row: np.ndarray, validate: bool = True) -> Grasp:
    """A single official 17-float GraspNet row -> ours."""
    row = np.asarray(row, dtype=np.float64).reshape(-1)
    if row.shape[0] != GRASP_ARRAY_LEN:
        raise ValueError(f"expected a length-{GRASP_ARRAY_LEN} row, got {row.shape[0]}")
    score, width, height, depth = row[0], row[1], row[2], row[3]
    R_gn = row[4:13].reshape(3, 3)
    t = row[13:16]
    obj_id = int(row[16])
    return graspnet_params_to_grasp(R_gn, t, width, depth, height, score, obj_id,
                                     validate=validate)


def grasps_to_graspgroup_array(grasps) -> np.ndarray:
    """List[Grasp] -> (N, 17) float64 array (see output.py for the dump
    helper that writes this to the official `dump/scene_%04d/{cam}/%04d.npy`
    layout)."""
    if len(grasps) == 0:
        return np.zeros((0, GRASP_ARRAY_LEN), dtype=np.float64)
    return np.stack([grasp_to_graspnet_row(g) for g in grasps], axis=0)


# ---------------------------------------------------------------------------
# Local window crop
# ---------------------------------------------------------------------------

def world_to_grasp_frame(points_world: np.ndarray, grasp: Grasp) -> np.ndarray:
    """(N,3) points in the scene/camera frame -> (N,3) points in OUR grasp
    frame (origin = grasp.tcp, axes = grasp.R columns)."""
    points_world = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    return (points_world - grasp.tcp) @ grasp.R


def grasp_frame_to_world(points_local: np.ndarray, grasp: Grasp) -> np.ndarray:
    """Inverse of world_to_grasp_frame."""
    points_local = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    return points_local @ grasp.R.T + grasp.tcp


def crop_local_window(
    points_world: np.ndarray,
    grasp: Grasp,
    gripper: Optional[GripperParams] = None,
    depth_margin: float = 0.0,
    lateral_margin: float = 0.0,
    return_indices: bool = False,
):
    """Crop the scene point cloud to the local window around `grasp`, in
    OUR canonical grasp frame (see module docstring for axis meaning).

    Window bounds mirror the official collision geometry
    (docs/graspnet_protocol.md section 2), permuted onto our axes:
        x (closing)  in [-(width/2 + finger_thickness + lateral_margin),
                          +(width/2 + finger_thickness + lateral_margin)]
        y (pad width) in [-(finger_height/2 + lateral_margin),
                           +(finger_height/2 + lateral_margin)]
        z (approach) in [-(depth_base + depth_margin), depth + depth_margin]

    Returns the cropped points in the local grasp frame (so a Reducer can
    operate directly on them), or (points, indices) if return_indices.
    """
    if gripper is None:
        gripper = GripperParams()
    local = world_to_grasp_frame(points_world, grasp)
    half_x = grasp.width / 2.0 + gripper.finger_thickness + lateral_margin
    half_y = gripper.finger_height / 2.0 + lateral_margin
    z_lo = -gripper.depth_base - depth_margin
    z_hi = grasp.depth + depth_margin
    mask = (
        (local[:, 0] >= -half_x) & (local[:, 0] <= half_x) &
        (local[:, 1] >= -half_y) & (local[:, 1] <= half_y) &
        (local[:, 2] >= z_lo) & (local[:, 2] <= z_hi)
    )
    cropped = local[mask]
    if return_indices:
        return cropped, np.nonzero(mask)[0]
    return cropped


# ---------------------------------------------------------------------------
# Observation-based collision filter (GraspNet-1Billion test_novel pipeline)
# ---------------------------------------------------------------------------
#
# Replicates graspnetAPI's own official collision geometry
# (docs/graspnet_protocol.md section 2, graspnetAPI/utils/eval_utils.py:
# collision_detection, lines 253-266), permuted onto OUR axis convention
# (x=closing, y=pad-width, z=approach -- vs. GraspNet's own x=approach,
# y=closing, z=height). This is run against the FULL OBSERVED scene cloud
# ("collision is always on the observation, never on model output" --
# candidate proposal must reject/flag physically-colliding grasps using the
# raw depth-camera point cloud, never a reducer's or a learned scorer's own
# reconstructed/synthesized points). It is a PRE-FILTER to avoid wasting
# scoring compute and to keep obviously-infeasible grasps out of the dump;
# it is not a substitute for the official evaluator's own collision check
# during eval_scene, which remains authoritative for AP.
#
# GraspNet-native box bounds (local frame, origin=translation = tcp - depth*approach):
#   left finger:  x in (-depth_base, depth), y in (-(w/2+ft), -w/2), z in (-h/2, h/2)
#   right finger: x in (-depth_base, depth), y in (w/2, w/2+ft),     z in (-h/2, h/2)
#   back bar:     x in (-(depth_base+ft), -depth_base), y in (-(w/2+ft), w/2+ft), z in (-h/2,h/2)
#   inner region: x in (-depth_base, depth), y in (-w/2, w/2), z in (-h/2, h/2) (empty check)
# permuted to ours (x_ours=y_gn, y_ours=z_gn, z_ours=x_gn):
#   left finger:  z in (-depth_base, depth), x in (-(w/2+ft), -w/2), y in (-h/2, h/2)
#   right finger: z in (-depth_base, depth), x in (w/2, w/2+ft),     y in (-h/2, h/2)
#   back bar:     z in (-(depth_base+ft), -depth_base), x in (-(w/2+ft), w/2+ft), y in (-h/2,h/2)
#   inner region: z in (-depth_base, depth), x in (-w/2, w/2), y in (-h/2, h/2)

@dataclass
class CollisionResult:
    colliding: bool         # any scene point inside the left/right finger or back-bar box
    empty: bool             # fewer than empty_thresh points in the inner (between-finger) region
    n_inner: int
    n_left: int
    n_right: int
    n_back: int


def check_collision(
    points_world: np.ndarray,
    grasp: Grasp,
    gripper: Optional[GripperParams] = None,
    empty_thresh: int = 10,
) -> CollisionResult:
    """Official-geometry collision/empty check of `grasp` against the FULL
    observed scene cloud `points_world` (camera frame), permuted to our
    axis convention. See module-level comment block above for the box
    bounds this mirrors."""
    if gripper is None:
        gripper = GripperParams()
    # The box bounds are GraspNet-native, i.e. relative to the gripper ORIGIN
    # (`translation` = tcp - depth * approach), not to our TCP (the fingertip
    # line): the fingers span z in (-depth_base, depth) from the origin, which
    # is (-(depth_base + depth), 0) from the TCP.
    local = world_to_grasp_frame(points_world, grasp)
    local[:, 2] += grasp.depth
    x, y, z = local[:, 0], local[:, 1], local[:, 2]
    half_w = grasp.width / 2.0
    ft = gripper.finger_thickness
    half_h = gripper.finger_height / 2.0
    db = gripper.depth_base
    d = grasp.depth

    in_z_fingers = (z > -db) & (z < d)
    in_y_fingers = (y > -half_h) & (y < half_h)
    left = in_z_fingers & (x > -(half_w + ft)) & (x < -half_w) & in_y_fingers
    right = in_z_fingers & (x > half_w) & (x < half_w + ft) & in_y_fingers
    back = ((z > -(db + ft)) & (z < -db)
            & (x > -(half_w + ft)) & (x < half_w + ft) & in_y_fingers)
    inner = in_z_fingers & (x > -half_w) & (x < half_w) & in_y_fingers

    n_left, n_right, n_back, n_inner = int(left.sum()), int(right.sum()), int(back.sum()), int(inner.sum())
    return CollisionResult(
        colliding=bool(n_left > 0 or n_right > 0 or n_back > 0),
        empty=bool(n_inner < empty_thresh),
        n_inner=n_inner, n_left=n_left, n_right=n_right, n_back=n_back,
    )

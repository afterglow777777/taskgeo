"""sim_bench.frames: convert between VGN/GIGA's grasp-pose convention and
ours (graspnet_bench.frames.Grasp-style: R columns = closing x, pad-width y,
approach z; tcp = fingertip/contact-line point).

VERIFIED (2026-09-27, against GIGA (upstream GIGA source) and
GIGA/scripts/generate_data_parallel.py -- this used to be an open question,
see sim_bench/PROTOCOL.md item #1 in earlier notes, now resolved):

1. Closing axis = VGN rotation's column 1 (0-indexed). hand.urdf's
   panda_finger_joint1 has <axis xyz="0 1 0"/> (and joint2 mirrors it with
   axis "0 -1 0", mimicking joint1) -- fingers translate along the BODY
   frame's local y-axis, which is R_sim[:, 1]. Approach axis is column 2
   (z_axis = -normal in generate_data_parallel.py's evaluate_grasp_point,
   used directly as the rotation's 3rd column).

2. VGN's grasp.pose.translation (what GIGA calls the "TCP", carrying the
   Gripper class's internal T_body_tcp=[0,0,0.022] offset baked in) is
   ALREADY the intended fingertip/contact point -- NOT the panda_hand link
   origin, and no extra along-approach offset is needed when converting our
   own tcp (contact-line-center) into a VGN grasp.pose.translation.
   Evidence: generate_data_parallel.py's sample_grasp_point() picks `point`
   directly off the observed surface point cloud, offsets it by
   `grasp_depth` along the approach normal (grasp_depth ranges over roughly
   [0, finger_depth], mirroring our own candidate `depth` parameter in
   graspnet_bench.candidates), and evaluate_grasp_point() then does
   `Grasp(Transform(ori, pos), width=...)` -- `pos` goes straight into
   `grasp.pose.translation`, which simulation.py's execute_grasp() feeds
   unmodified into Gripper.reset() as `T_world_tcp`. I.e. VGN's own
   ground-truth generation treats "surface contact point + depth along
   approach" as directly usable as the pose translation, exactly the same
   role our own `tcp` (surface contact point already offset by our own
   candidate `depth`) plays. So: t_sim = our tcp, no extra shift. The
   T_body_tcp=0.022 constant is purely an artifact of where the Gripper's
   URDF-root link (panda_hand) needs to sit to realize that target point --
   it is internal to Gripper.reset()/execute_grasp() and irrelevant to
   grasp-frame semantics.

The remaining piece (which sim column is "closing" vs "pad-width", i.e.
column 0 vs column 1) still uses a module-level flag `_VGN_CLOSING_COLUMN`
so a test can exercise both hypotheses algebraically; the verified value is
column 1, and that's the default here.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Verified default: fingers translate along the sim body frame's local
# y-axis (hand.urdf panda_finger_joint1 axis="0 1 0") => column 1.
_VGN_CLOSING_COLUMN = 1


def _check_rotation(R: np.ndarray, atol: float = 1e-6) -> None:
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"expected a (3,3) rotation matrix, got shape {R.shape}")
    if not np.allclose(R.T @ R, np.eye(3), atol=atol):
        raise ValueError("matrix is not orthonormal (R^T R != I)")
    det = np.linalg.det(R)
    if not np.isclose(det, 1.0, atol=atol * 10):
        raise ValueError(f"matrix is not a proper rotation (det={det:.6f} != 1)")


@dataclass
class Grasp:
    """A grasp in OUR canonical frame (see graspnet_bench.frames.Grasp for
    the sibling definition this mirrors -- same convention, kept as an
    independent lightweight copy here so sim_bench has no import-time
    dependency on graspnet_bench)."""

    R: np.ndarray
    tcp: np.ndarray
    jaw_width_m: float

    def __post_init__(self):
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.tcp = np.asarray(self.tcp, dtype=np.float64).reshape(3)
        self.jaw_width_m = float(self.jaw_width_m)

    @property
    def closing_axis(self) -> np.ndarray:
        return self.R[:, 0]

    @property
    def pad_width_axis(self) -> np.ndarray:
        return self.R[:, 1]

    @property
    def approach_axis(self) -> np.ndarray:
        return self.R[:, 2]

    @property
    def p1(self) -> np.ndarray:
        return self.tcp - 0.5 * self.jaw_width_m * self.closing_axis

    @property
    def p2(self) -> np.ndarray:
        return self.tcp + 0.5 * self.jaw_width_m * self.closing_axis

    def to_gp(self) -> dict:
        return {
            "R": self.R,
            "tcp": self.tcp,
            "jaw_width_m": self.jaw_width_m,
            "p1": self.p1,
            "p2": self.p2,
        }

    @classmethod
    def from_gp(cls, gp: dict) -> "Grasp":
        return cls(R=gp["R"], tcp=gp["tcp"], jaw_width_m=gp["jaw_width_m"])


def sim_to_ours(R_sim: np.ndarray, t_sim: np.ndarray, width: float) -> Grasp:
    """VGN/GIGA (R_sim, t_sim=grasp.pose.translation, width) -> our Grasp.

    t_sim is used as-is for tcp (see module docstring, point 2: no extra
    along-approach offset). R_sim's column layout is permuted so that our
    convention (closing=col0, pad-width=col1, approach=col2) holds, fixing
    up the determinant with a sign flip on the axis whose physical sign is
    unconstrained for a symmetric parallel-jaw gripper (pad-width) whenever
    a column swap is needed.
    """
    R_sim = np.asarray(R_sim, dtype=np.float64)
    _check_rotation(R_sim)
    cc = _VGN_CLOSING_COLUMN
    pw_col = 1 - cc
    closing = R_sim[:, cc].copy()
    pad_width = R_sim[:, pw_col].copy()
    approach = R_sim[:, 2].copy()
    if cc == 1:
        # columns 0/1 swapped relative to sim -> flip one to keep det=+1.
        pad_width = -pad_width
    R_ours = np.column_stack([closing, pad_width, approach])
    return Grasp(R=R_ours, tcp=np.asarray(t_sim, dtype=np.float64), jaw_width_m=width)


def ours_to_sim(grasp: Grasp):
    """Inverse of sim_to_ours: our Grasp -> (R_sim, t_sim, width)."""
    cc = _VGN_CLOSING_COLUMN
    closing = grasp.R[:, 0].copy()
    pad_width = grasp.R[:, 1].copy()
    approach = grasp.R[:, 2].copy()
    if cc == 1:
        pad_width = -pad_width
    R_sim = np.zeros((3, 3), dtype=np.float64)
    R_sim[:, cc] = closing
    R_sim[:, 1 - cc] = pad_width
    R_sim[:, 2] = approach
    return R_sim, grasp.tcp.copy(), grasp.jaw_width_m


def graspgen_to_ours(T_bl: np.ndarray, gripper_depth_m: float, max_open_m: Optional[float] = None) -> Grasp:
    """GraspGen 4x4 base_link pose -> our Grasp. GraspGen's own column
    convention already matches ours (x=closing, z=approach), so R passes
    through unchanged; only the origin moves (base_link -> tcp = base_link
    + depth * approach). `depth` is passed explicitly by the caller (not
    hard-coded here), per-grasp width isn't carried in the 4x4 pose so the
    gripper's max opening is used as a stand-in width."""
    T_bl = np.asarray(T_bl, dtype=np.float64)
    R = T_bl[:3, :3]
    t_bl = T_bl[:3, 3]
    if max_open_m is None:
        raise ValueError("graspgen_to_ours: width not provided and max_open_m is None")
    approach = R[:, 2]
    tcp = t_bl + gripper_depth_m * approach
    return Grasp(R=R, tcp=tcp, jaw_width_m=max_open_m)


def ours_to_graspgen(grasp: Grasp, gripper_depth_m: float) -> np.ndarray:
    """Inverse of graspgen_to_ours: our Grasp -> GraspGen 4x4 base_link pose."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = grasp.R
    T[:3, 3] = grasp.tcp - gripper_depth_m * grasp.approach_axis
    return T

"""GraspGen (Franka-Panda) pose -> VGN/GIGA TCP pose convention transform.

===========================================================================
Derivation (see report for the exact source lines this is grounded in)
===========================================================================
GraspGen side (NVlabs/GraspGen, config/grippers/franka_panda.yaml +
grasp_gen/robot.py):
  - `get_canonical_gripper_control_points(w, d)` docstring states outright:
    "Convention assumes approach direction is z-positive and contact
    direction is along x." The control points it returns are
        right_front=[ w/2, 0, d/2]   left_front=[-w/2, 0, d/2]
        right_back =[ w/2, 0, d ]    left_back =[-w/2, 0, d ]
    i.e. the pose origin (0,0,0) is the gripper base_link, +z is the
    approach axis, +x is the closing/contact axis, and at z=d (=depth) the
    two contact points sit at x=+-w/2 -- exactly the two fingertip pad
    locations, symmetric about x=0. This is GraspGen's own analogue of "the
    TCP between the fingertips".
  - `get_gripper_info()` (grasp_gen/robot.py) confirms: when a gripper
    module does not override `get_transform_from_base_link_to_tool_tcp`
    (franka_panda.py does not), the base_link -> tool TCP transform
    defaults to `translation_matrix([0, 0, abs(depth)])` -- a pure
    translation of `depth` along the pose's own local +z. `depth` is read
    from franka_panda.yaml: depth = 0.10527314 m. This is the SAME `depth`
    used to place the canonical fingertip control points above, so
    GraspGen's own "tool TCP" and its own fingertip-contact convention
    coincide by construction -- both at local z = depth.
  - Verified independently: `scripts/inference_graspgen.py` passes the raw
    4x4 pose returned by `GraspGenSampler.run_inference` directly as the
    `transform` argument to `visualize_grasp(...)`, which places the FIXED
    canonical control-point wireframe (`load_control_points_for_visualization`,
    itself built from the same w/d) at that transform with no extra offset.
    So the raw predicted pose is, without any adjustment, already expressed
    in the base_link frame described above (+z approach, +x contact).
  - franka_panda.yaml: `transform_offset_from_asset_to_graspgen_convention`
    is the identity (zero translation, identity quaternion) for this
    gripper, and `symmetric_antipodal: True` (the gripper has a mirror
    symmetry about a 180-degree rotation around its approach axis, so a
    +90-degree vs. -90-degree axis re-labelling below are physically
    equivalent grasps).

VGN/GIGA side (GIGA/src/vgn/simulation.py, GIGA/scripts/generate_data_parallel.py):
  - `evaluate_grasp_point()`: `R = Rotation.from_matrix(np.vstack((x_axis,
    y_axis, z_axis)).T)`, with `z_axis = -normal` (surface normal points OUT
    of the object; the gripper approaches along -normal) -- so column index
    2 (0-indexed) of R is the approach axis, matching the task brief's
    "approach axis = column 2".
  - `ClutterRemovalSim.execute_grasp()`: `approach =
    T_world_grasp.rotation.as_matrix()[:, 2]` -- same convention, confirms
    column 2 = approach for the pose actually consumed by the simulator.
  - `Gripper.__init__`/`reset()`/hand.urdf (GIGA/data/urdfs/panda/hand.urdf):
    the two finger joints (`panda_finger_joint1/2`) both use `axis xyz="0 1
    0"` / `"0 -1 0"` in the panda_hand link frame, i.e. the fingers open and
    close along the *local y axis* of the pose frame the URDF root is placed
    at -- matching the task brief's "closing axis = column 1".
  - `grasp.pose` (as passed to `vgn.grasp.Grasp` and consumed by
    `Gripper.reset(T_world_tcp)`/`move_tcp_xyz`) IS the TCP frame directly;
    no further offset is applied inside the sim to the pose we hand it.

===========================================================================
The transform
===========================================================================
Both frames share the SAME approach axis (local +z, unchanged) -- so step 1
is a pure translation along that shared axis, and step 2 is a pure
rotation *about* that same axis (a local-frame axis relabelling), applied
in either order (they commute here because the translation is along the
very axis the rotation fixes).

Step 1 (base_link -> TCP, GraspGen's own convention):
    t_tcp = t_gg + R_gg @ [0, 0, depth]           depth = 0.10527314 m
    (rotation unchanged: R_tcp_in_gg_axes = R_gg)

Step 2 (re-label GraspGen axes (x=closing,z=approach) as VGN axes
(y=closing,z=approach), same origin/TCP, same approach axis):
  Let x_gg, y_gg, z_gg be R_gg's columns (approach = z_gg, closing = x_gg).
  We want new axes x_v, y_v, z_v with y_v = x_gg (closing), z_v = z_gg
  (approach, unchanged), and x_v chosen so (x_v, y_v, z_v) stays a
  right-handed frame:
      x_v x y_v = z_v  =>  x_v = y_v^-1 need x_v s.t. x_v x x_gg = z_gg
      using x_gg x y_gg = z_gg (right-handed GraspGen frame)
      => x_gg x z_gg = -y_gg  (cyclic identity)  => x_v = -y_gg
  So: x_v = -y_gg, y_v = x_gg, z_v = z_gg. In matrix form this is a local
  rotation P (R_vgn = R_gg @ P), with P's columns expressed in the GraspGen
  local basis:
      P = [[ 0, 1, 0],
           [-1, 0, 0],
           [ 0, 0, 1]]
  which is exactly Rz(-90 deg) about the shared approach axis. (Because
  `symmetric_antipodal: True`, Rz(+90 deg) is an equally valid, physically
  identical alternative -- it only swaps which finger is labelled "left".)

Net result:
    R_vgn = R_gg @ P
    t_vgn = t_gg + R_gg @ [0, 0, depth]      (P does not move the origin)

Width: GraspGen's official Franka-Panda checkpoint (diffusion-discriminator,
grasp_repr=r3_so3) does not output a per-grasp width -- confirmed by reading
`GraspGenSampler.run_inference`/`grasp_server.py::sample()`, whose returned
tuple is `(grasps: (K,4,4), grasp_conf: (K,))` only, and by the ZMQ server
(`grasp_gen/serving/zmq_server.py`) response schema, which likewise has no
width field. So every converted grasp uses the fixed Panda max opening,
`WIDTH_DEFAULT_M = 0.08` (matches `vgn.simulation.Gripper.max_opening_width`),
per the task brief's explicit fallback rule.
"""
from __future__ import annotations

import numpy as np

# GraspGen's own base_link -> tool_tcp depth for franka_panda, read from
# GraspGenModels/checkpoints/graspgen_franka_panda.yml / GraspGen/config/
# grippers/franka_panda.yaml ("depth:" field). Same number used internally
# by grasp_gen.robot.get_gripper_info()'s default
# get_transform_from_base_link_to_tool_tcp and by
# get_canonical_gripper_control_points() to place the fingertip contacts.
GRASPGEN_PANDA_DEPTH_M = 0.10527314

# VGN/GIGA Panda hand default max opening width (vgn.simulation.Gripper).
WIDTH_DEFAULT_M = 0.08

# Local-frame axis relabelling GraspGen(x=closing,z=approach)
# -> VGN(y=closing,z=approach) = Rz(-90 deg) about the shared approach axis.
_P_GG_TO_VGN = np.array(
    [
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)


def graspgen_pose_to_vgn_tcp(
    T_gg: np.ndarray, depth: float = GRASPGEN_PANDA_DEPTH_M
) -> np.ndarray:
    """Convert a GraspGen Franka-Panda pose (base_link/canonical frame) to a
    VGN/GIGA TCP pose (the frame `vgn.grasp.Grasp(Transform(R, t), width)`
    expects: closing axis = column 1, approach axis = column 2, origin =
    TCP between the fingertips).

    Args:
        T_gg: (4,4) or (N,4,4) pose(s) in GraspGen's own convention, as
            returned by `GraspGenSampler.run_inference` (approach=+z,
            contact/closing=+x, origin=base_link).
        depth: base_link -> tool_tcp offset along GraspGen's local +z.
            Defaults to the official franka_panda.yaml value.

    Returns:
        Same shape as T_gg: pose(s) in VGN's TCP convention.
    """
    T_gg = np.asarray(T_gg, dtype=np.float64)
    single = T_gg.ndim == 2
    if single:
        T_gg = T_gg[None]

    R_gg = T_gg[:, :3, :3]
    t_gg = T_gg[:, :3, 3]

    # Step 1: base_link -> TCP, translate along local +z by `depth`.
    approach_world = R_gg[:, :, 2]  # local z column, expressed in world
    t_tcp = t_gg + depth * approach_world

    # Step 2: re-label axes (rotate the local frame about its own,
    # now-shared, approach axis -- does not move the origin).
    R_vgn = R_gg @ _P_GG_TO_VGN

    T_vgn = np.tile(np.eye(4), (len(T_gg), 1, 1))
    T_vgn[:, :3, :3] = R_vgn
    T_vgn[:, :3, 3] = t_tcp

    return T_vgn[0] if single else T_vgn


# ---------------------------------------------------------------------------
# Unit test
# ---------------------------------------------------------------------------
def _rotation_about_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _random_rotation(rng: np.random.RandomState) -> np.ndarray:
    """A random proper rotation matrix (via QR of a random Gaussian matrix)."""
    A = rng.randn(3, 3)
    Q, R = np.linalg.qr(A)
    # fix determinant sign so Q is a proper rotation (det=+1)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def _self_test():
    rng = np.random.RandomState(0)
    w, d = 0.10537486, GRASPGEN_PANDA_DEPTH_M  # yaml width/depth

    n_ok = 0
    for trial in range(200):
        R_gg = _random_rotation(rng)
        # also mix in pure-yaw cases (about the eventual approach axis),
        # since those are the cases evaluate_grasp_point() actually samples.
        if trial % 3 == 0:
            R_gg = R_gg @ _rotation_about_z(rng.uniform(0, 2 * np.pi))
        t_gg = rng.uniform(-0.2, 0.2, size=3)
        T_gg = np.eye(4)
        T_gg[:3, :3] = R_gg
        T_gg[:3, 3] = t_gg

        T_vgn = graspgen_pose_to_vgn_tcp(T_gg)
        R_vgn, t_vgn = T_vgn[:3, :3], T_vgn[:3, 3]

        # (1) R_vgn must be a proper rotation.
        assert np.allclose(R_vgn.T @ R_vgn, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R_vgn), 1.0, atol=1e-9)

        # (2) approach axis (col 2) is unchanged by the conversion.
        assert np.allclose(R_vgn[:, 2], R_gg[:, 2], atol=1e-9)

        # (3) VGN's closing axis (col 1) equals GraspGen's contact axis
        #     (col 0), up to the gripper's own left/right mirror symmetry.
        assert np.allclose(R_vgn[:, 1], R_gg[:, 0], atol=1e-9)

        # (4) Geometric ground truth: transform GraspGen's own canonical
        #     control points (the two fingertip contacts, at local z=d,
        #     x=+-w/2) into world using T_gg, and check they are
        #     equidistant from t_vgn, lie in the plane through t_vgn
        #     perpendicular to the approach axis, and are separated along
        #     R_vgn's closing axis (col 1) by exactly w -- i.e. t_vgn truly
        #     is "the TCP between the fingertips".
        fingertip_r_local = np.array([w / 2, 0.0, d])
        fingertip_l_local = np.array([-w / 2, 0.0, d])
        fp_r = t_gg + R_gg @ fingertip_r_local
        fp_l = t_gg + R_gg @ fingertip_l_local

        midpoint = (fp_r + fp_l) / 2
        assert np.allclose(midpoint, t_vgn, atol=1e-9), (midpoint, t_vgn)

        closing_axis = R_vgn[:, 1]
        approach_axis = R_vgn[:, 2]
        sep_vec = fp_r - fp_l
        # separation should be entirely along the closing axis, magnitude w
        assert np.isclose(np.linalg.norm(sep_vec), w, atol=1e-9)
        assert np.isclose(abs(np.dot(sep_vec, closing_axis)), w, atol=1e-9)
        # and have (near) zero component along the approach axis
        assert np.isclose(np.dot(sep_vec, approach_axis), 0.0, atol=1e-9)

        n_ok += 1

    print(f"[gripper_convention] _self_test: {n_ok}/200 trials passed.")


if __name__ == "__main__":
    _self_test()

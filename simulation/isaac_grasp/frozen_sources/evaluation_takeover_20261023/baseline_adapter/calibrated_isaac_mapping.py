"""Geometry-calibrated GraspGen pose handoff to the frozen Panda simulator.

The historical wrapper maps raw GraspGen base poses to a VGN-shaped pose
before returning them. Its orientation uses local Rz(-90 degrees), and its
translation treats GraspGen's control-point tool TCP (+0.10527314 m) as the
simulator TCP. Full hand collision mesh alignment requires local Rz(+90
degrees) and the simulator TCP at +0.062 m from the same GraspGen base.
This module changes only that final frame handoff; native ranking, clustering,
sampling, collision filtering, and confidence scores stay in the old wrapper.
"""
import numpy as np

from gripper_convention import GRASPGEN_PANDA_DEPTH_M


PANDA_BASE_TO_SIM_TCP_M = 0.04 + 0.022
OLD_LOCAL_YAW = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
CALIBRATED_LOCAL_YAW = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def legacy_vgn_pose_to_panda_sim_tcp(legacy_pose):
    """Undo the historical final mapping, then align the actual hand meshes."""
    poses = np.asarray(legacy_pose, dtype=np.float64)
    single = poses.ndim == 2
    if single:
        poses = poses[None]
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError("legacy GraspGen pose must be finite (4,4) or (N,4,4)")
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("legacy GraspGen pose has invalid homogeneous last row")
    old_rotation = poses[:, :3, :3]
    if not np.allclose(old_rotation @ np.swapaxes(old_rotation, 1, 2), np.eye(3), atol=1e-4) \
            or not np.allclose(np.linalg.det(old_rotation), 1, atol=1e-4):
        raise ValueError("legacy GraspGen rotation is not proper")
    raw_rotation = old_rotation @ OLD_LOCAL_YAW.T
    approach = raw_rotation[:, :, 2]
    raw_base = poses[:, :3, 3] - GRASPGEN_PANDA_DEPTH_M * approach
    output = poses.copy()
    output[:, :3, :3] = raw_rotation @ CALIBRATED_LOCAL_YAW
    output[:, :3, 3] = raw_base + PANDA_BASE_TO_SIM_TCP_M * approach
    return output[0] if single else output

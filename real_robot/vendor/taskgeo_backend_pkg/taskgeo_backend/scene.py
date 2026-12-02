# -*- coding: utf-8 -*-
"""Scene preprocessing identical to CompactPlanner.plan_from_points (lines 263-289).

World frame convention of the frozen planner (GIGA simulation): table plane at
``table_height`` (0.05 m), object points are those above
``table_height + object_margin`` (0.058 m), and a 40x40 synthetic table grid
(clipped to [0, size]) is added for collision checks.  ``camera_extrinsic`` is
world->camera (4x4), as in the frozen planner.
"""
from dataclasses import dataclass

import numpy as np

from . import _frozen

_frozen.setup()

TABLE_HEIGHT_M = 0.05
OBJECT_POINT_MARGIN_M = 0.008


@dataclass
class Scene:
    pts_world: np.ndarray
    T_cam_world: object        # vgn Transform (world -> camera)
    T_world_cam: object
    obj_pts_cam: np.ndarray
    full_pts_cam: np.ndarray   # object points + table grid, camera frame
    up_cam: np.ndarray
    reason: str = ''


def prepare_scene(pts_world, camera_extrinsic, size=0.3, table_height=TABLE_HEIGHT_M,
                  object_margin=OBJECT_POINT_MARGIN_M, table_grid=40, table_pad=0.02):
    import compact_patch_planner as cpp
    pts_world = np.asarray(pts_world, dtype=np.float64)
    if camera_extrinsic is None:
        raise ValueError('camera_extrinsic (world->camera 4x4) is required: view directions, '
                         'the approach side test and the occlusion demotion all use it')
    T_cam_world = cpp._actual_camera(camera_extrinsic)
    T_world_cam = T_cam_world.inverse()
    if pts_world.shape[0] == 0:
        return Scene(pts_world, T_cam_world, T_world_cam, None, None, None, 'empty_cloud')
    pts_cam = T_cam_world.rotation.apply(pts_world) + T_cam_world.translation
    obj_mask = pts_world[:, 2] > (table_height + object_margin)
    obj_pts_world, obj_pts_cam = pts_world[obj_mask], pts_cam[obj_mask]
    if obj_pts_world.shape[0] == 0:
        return Scene(pts_world, T_cam_world, T_world_cam, obj_pts_cam, None, None, 'no_object_points')
    lo, hi = obj_pts_world[:, :2].min(axis=0), obj_pts_world[:, :2].max(axis=0)
    pad = table_pad
    gx, gy = np.meshgrid(np.clip(np.linspace(lo[0] - pad, hi[0] + pad, table_grid), 0.0, size),
                         np.clip(np.linspace(lo[1] - pad, hi[1] + pad, table_grid), 0.0, size))
    table_world = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, table_height)], axis=1)
    table_cam = T_cam_world.rotation.apply(table_world) + T_cam_world.translation
    full_pts_cam = np.concatenate([obj_pts_cam, table_cam], axis=0)
    up_cam = T_cam_world.rotation.apply(np.array([0.0, 0.0, 1.0]))
    up_cam /= np.linalg.norm(up_cam)
    return Scene(pts_world, T_cam_world, T_world_cam, obj_pts_cam, full_pts_cam, up_cam)

"""Exact broad phase only: discard points outside every hand collision hull."""
from collections import OrderedDict
import numpy as np
from scipy.spatial import cKDTree
import realchain_motion as motion

original_check = motion._check_pose
original_hulls = motion._hulls
trees = OrderedDict()
hull_cache = OrderedDict()


def cached_hulls(geometry, opening):
    key = (id(geometry), float(opening))
    if key not in hull_cache:
        hull_cache[key] = original_hulls(geometry, opening)
        if len(hull_cache) > 512:
            hull_cache.popitem(last=False)
    else:
        hull_cache.move_to_end(key)
    return hull_cache[key]


def fast_check(pose, points, mask, geometry, opening, table_z, hulls, **kwargs):
    if not len(points):
        return original_check(pose, points, mask, geometry, opening, table_z, hulls, **kwargs)
    key = id(points)
    if key not in trees:
        trees[key] = (points, cKDTree(points))
        if len(trees) > 6:
            trees.popitem(last=False)
    else:
        trees.move_to_end(key)
    hand = geometry.pgi_grasp_to_hand_pose(pose)
    radius = max(float(np.linalg.norm(vertices, axis=1).max()) for vertices, _ in hulls.values()) + 1e-6
    ids = np.asarray(trees[key][1].query_ball_point(hand[:3,3], radius), dtype=np.int64)
    return original_check(pose, points[ids], mask[ids], geometry, opening, table_z, hulls, **kwargs)


def install():
    motion._hulls = cached_hulls
    motion._check_pose = fast_check

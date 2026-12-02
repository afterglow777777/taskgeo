"""Cached convex-hull versus exact OBB separating-axis queries.

The returned signed separation gap is an SAT projection gap, NOT Euclidean
distance. Positive means separated; zero means touching; negative is the
least translation to separate along the enumerated unit SAT axes. Full-rank
polyhedra use face normals, box axes and hull-edge/box-edge cross products.
Degenerate points, line segments and planar polygons retain their exact
lower-dimensional hull. Only machine precision handles numerical rank and
parallel axes; there is no physical collision tolerance or fitted constant.
"""
import numpy as np
from scipy.spatial import ConvexHull

from task_params import apply, invert, transform


def _unit_rows(rows):
    rows = np.asarray(rows, float).reshape(-1, 3)
    lengths = np.linalg.norm(rows, axis=1)
    use = lengths > 128*np.finfo(float).eps
    return rows[use]/lengths[use, None]


def prepare_hull(points):
    """Build once in the input coordinates, then cache topology and axes.

    Translation-independent vertices, normal and edge directions are mapped
    by ``delta`` on every query. Empty/nonfinite geometry fails loudly.
    """
    values = np.asarray(points, float)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Hull points must be nonempty finite Nx3')
    values = np.unique(values, axis=0)
    center = values.mean(axis=0)
    _, singular, directions = np.linalg.svd(values-center, full_matrices=True)
    epsilon = 128*np.finfo(float).eps*max(1., float(np.max(np.abs(values))))
    rank = int(np.count_nonzero(singular > epsilon))
    edges = np.empty((0, 2), int)
    normals = np.empty((0, 3))
    equations = np.empty((0, 4))
    if rank == 3:
        hull = ConvexHull(values)
        selected = hull.vertices
        # Include triangulation diagonals too: any valid separating axis is
        # safe, and the necessary physical edges remain in the cached union.
        faces = hull.simplices
        edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                                 faces[:, [2, 0]])), axis=1), axis=0)
        normals = hull.equations[:, :3]
        equations = hull.equations.copy()
    elif rank == 2:
        basis = directions[:2].T
        polygon = ConvexHull((values-center) @ basis)
        selected = polygon.vertices
        edges = np.column_stack((selected, np.roll(selected, -1)))
        normals = directions[2:3]
    elif rank == 1:
        locations = (values-center) @ directions[0]
        selected = np.unique([np.argmin(locations), np.argmax(locations)])
        edges = selected.reshape(1, 2)
    else:
        selected = np.array([0])
    edge_directions = _unit_rows(values[edges[:, 1]]-values[edges[:, 0]]) if len(edges) else np.empty((0, 3))
    vertices = values[selected]
    return {'vertices': vertices, 'face_normals': _unit_rows(normals), 'equations': equations,
            'edge_directions': edge_directions, 'dimension': rank,
            'aabb_min': vertices.min(axis=0), 'aabb_max': vertices.max(axis=0),
            'axis_semantics': 'unit SAT signed separation, not Euclidean distance'}


def _box(obstacle):
    if obstacle.get('kind', obstacle.get('type')) != 'box':
        raise ValueError('hull_box_gap requires an exact box')
    low = np.asarray(obstacle.get('lo', obstacle.get('min')), float).reshape(3)
    high = np.asarray(obstacle.get('hi', obstacle.get('max')), float).reshape(3)
    if not np.isfinite([low, high]).all() or not np.all(high > low):
        raise ValueError('Positive finite OBB bounds required')
    if 'world_to_box' in obstacle:
        world_to_box = transform(obstacle['world_to_box'])
    else:
        world_to_box = invert(obstacle.get('pose', np.eye(4)))
    return low, high, world_to_box


def hull_box_gap(prepared, delta, obstacle):
    """Return a signed SAT separation gap for transformed hull versus OBB.

    The world AABB rejection returns a positive separation LOWER BOUND. With
    AABB overlap the complete SAT is evaluated. Exact shape bounds must be
    passed by the caller; Bullet box margins are not independently inflated
    here because Bullet's box support extents already contain their margin.
    """
    delta = transform(delta)
    low, high, world_to_box = _box(obstacle)
    vertices_world = apply(delta, prepared['vertices'])
    box_to_world = invert(world_to_box)
    box_center = apply(box_to_world, (low+high)/2)
    box_half_world = np.abs(box_to_world[:3, :3]) @ ((high-low)/2)
    aabb_gap = np.maximum(box_center-box_half_world-vertices_world.max(axis=0),
                          vertices_world.min(axis=0)-box_center-box_half_world)
    if np.max(aabb_gap) > 0:
        return float(np.max(aabb_gap))
    local = apply(world_to_box, vertices_world)
    local_rotation = world_to_box[:3, :3] @ delta[:3, :3]
    face_axes = prepared['face_normals'] @ local_rotation.T
    edge_axes = prepared['edge_directions'] @ local_rotation.T
    cross_axes = np.cross(edge_axes[:, None, :], np.eye(3)[None, :, :]).reshape(-1, 3)
    axes = np.vstack((np.eye(3), face_axes, _unit_rows(cross_axes)))
    projections = local @ axes.T
    center, half = (low+high)/2, (high-low)/2
    box_mid = axes @ center
    box_radius = np.abs(axes) @ half
    gaps = np.maximum(box_mid-box_radius-projections.max(axis=0),
                      projections.min(axis=0)-box_mid-box_radius)
    return float(gaps.max())


def signed_hull_point_gaps(prepared, delta, scene):
    """Signed unit-plane gaps for rank3; nonnegative distance if degenerate.

    Negative max halfspace distance is the closest-face interior depth.
    Positive exterior values are a lower bound on Euclidean distance. This
    permits the existing observed-cloud rule: count gaps < -2mm, not points
    whose positive Euclidean separation happens to be smaller than 2mm.
    Degenerate hulls have no 3D interior and never invent deep points.
    """
    values = np.asarray(scene, float)
    if values.size == 0:
        return np.empty(0)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Scene points must be finite Nx3')
    local = apply(invert(delta), values)
    if prepared['dimension'] == 3:
        equations = prepared['equations']
        return np.max(local @ equations[:, :3].T+equations[:, 3], axis=1)
    vertices = prepared['vertices']
    if prepared['dimension'] == 0:
        return np.linalg.norm(local-vertices[0], axis=1)
    start = vertices if prepared['dimension'] == 2 else vertices[:1]
    end = np.roll(vertices, -1, axis=0) if prepared['dimension'] == 2 else vertices[1:2]
    segments = end-start
    vectors = local[:, None, :]-start[None, :, :]
    fractions = np.einsum('nec,ec->ne', vectors, segments)/np.sum(segments**2, axis=1)
    closest = start[None, :, :]+np.clip(fractions, 0., 1.)[:, :, None]*segments[None, :, :]
    boundary_distance = np.linalg.norm(local[:, None, :]-closest, axis=2).min(axis=1)
    if prepared['dimension'] == 1:
        return boundary_distance
    normal = prepared['face_normals'][0]
    signs = np.einsum('nec,c->ne', np.cross(segments[None, :, :], vectors), normal)
    inside_projection = np.all(signs >= 0, axis=1) | np.all(signs <= 0, axis=1)
    plane_distance = np.abs((local-vertices[0]) @ normal)
    return np.where(inside_projection, plane_distance, boundary_distance)

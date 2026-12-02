"""Common convex-hull, gravity-driven, no-slip quasistatic settling.

Only floating-point roundoff is tolerated in support queries. This is a
geometric prediction, not a dynamics simulation: impacts, inertia, frictional
sliding, nonconvex contact and true mass distribution are not represented.
The estimated solid hull and its COM are shared by all candidate grasps.
"""
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from task_params import apply, invert, rotate_about, transform, translate


def _points(value, name):
    points = np.asarray(value, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f'{name} must be nonempty finite Nx3')
    return points


def _plane(value):
    point = np.asarray(value['point'], dtype=float).reshape(3)
    normal = np.asarray(value['normal'], dtype=float).reshape(3)
    if not np.isfinite(point).all() or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
        raise ValueError('Finite support point and nonzero normal required')
    normal = normal / np.linalg.norm(normal)
    if normal[2] <= 0:
        raise ValueError('Support plane must have an upward normal under world gravity')
    return point, normal


def _roundoff(points):
    return 128 * np.finfo(float).eps * max(1., float(np.max(np.abs(points))))


def _plane_basis(normal):
    axis = np.eye(3)[int(np.argmin(np.abs(normal)))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    return np.column_stack((u, np.cross(normal, u)))


def _support(points, com, plane_point, normal, eps):
    distance = (points - plane_point) @ normal
    indices = np.flatnonzero(np.abs(distance) <= eps)
    if not len(indices):
        raise ValueError('Numerical loss of all support points')
    basis = _plane_basis(normal)
    support = points[indices]
    xy = (support - plane_point) @ basis
    # Gravity-line projection rather than orthogonal projection on an incline.
    projected = com - np.array([0., 0., 1.]) * (np.dot(com-plane_point, normal) / normal[2])
    cxy = (projected - plane_point) @ basis
    center = xy.mean(axis=0)
    _, singular, directions = np.linalg.svd(xy-center, full_matrices=False)
    dimension = int(np.count_nonzero(singular > eps))
    if dimension == 0:
        closest = xy[0]
        stable = np.linalg.norm(cxy-closest) <= eps
        pivot = support[0]
        axis = np.cross(com-pivot, [0., 0., -1.])
    elif dimension == 1:
        direction = directions[0]
        location = (xy-center) @ direction
        lo, hi = int(np.argmin(location)), int(np.argmax(location))
        along = np.dot(cxy-center, direction)
        closest = center + np.clip(along, location[lo], location[hi]) * direction
        stable = np.linalg.norm(cxy-closest) <= eps
        # Beyond a segment endpoint the actual pivot is a point, not its line.
        off_line = np.linalg.norm(cxy-center-along*direction)
        if off_line <= eps and (along < location[lo]-eps or along > location[hi]+eps):
            pivot = support[lo if along < location[lo] else hi]
            axis = np.cross(com-pivot, [0., 0., -1.])
        else:
            pivot = support[lo]
            axis = support[hi]-pivot
    else:
        polygon = ConvexHull(xy)
        signed = polygon.equations[:, :2] @ cxy + polygon.equations[:, 2]
        edge = int(np.argmax(signed))
        stable = signed[edge] <= eps
        endpoints = polygon.simplices[edge]
        pivot = support[endpoints[0]]
        axis = support[endpoints[1]]-pivot
    if not stable:
        length = np.linalg.norm(axis)
        if length <= eps:
            raise ValueError('Undefined unstable support torque')
        axis = axis / length
        torque = np.cross(com-pivot, [0., 0., -1.])
        if np.dot(axis, torque) < 0:
            axis = -axis
    return stable, dimension, indices, pivot, axis, projected


def _first_contact_angle(points, pivot, axis, plane_point, normal, eps):
    """First descending zero of n.(R_axis(theta)(v-p)+p-plane).

    Each vertex distance is A cos(theta)+B sin(theta)+C. Analytic
    intersections avoid a time step or an angular geometry tolerance.
    """
    q = points-pivot
    parallel = np.outer(q @ axis, axis)
    A = (q-parallel) @ normal
    B = np.cross(axis, q) @ normal
    C = parallel @ normal + np.dot(pivot-plane_point, normal)
    candidates = []
    angle_eps = 128*np.finfo(float).eps
    for index, (a, b, c) in enumerate(zip(A, B, C)):
        radius = np.hypot(a, b)
        if radius <= eps:
            continue  # Vertices on the hinge remain on the support plane.
        if abs(c) > radius+eps:
            continue
        phase = np.arctan2(b, a)
        offset = np.arccos(np.clip(-c/radius, -1., 1.))
        for root in (phase-offset, phase+offset):
            angle = float(root % (2*np.pi))
            if angle <= angle_eps or 2*np.pi-angle <= angle_eps:
                continue
            derivative = -a*np.sin(angle)+b*np.cos(angle)
            if derivative < -eps:
                candidates.append((angle, index))
    if not candidates:
        raise ValueError('No descending next hull contact')
    return min(candidates)


def predict_settle(points_world, com_world, delta_world, support_plane):
    """Land the transformed hull and roll about support edges/points to rest.

    ``settled_delta_world`` acts on the original points, so callers obtain the
    predicted object pose as settled_delta_world @ object0_world. A finite
    hull-size-dependent loop guard is a numerical failure status, never a
    successful truncated prediction. Inclined-plane sliding remains unknown.
    """
    points0 = _points(points_world, 'points_world')
    com0 = np.asarray(com_world, dtype=float).reshape(3)
    if not np.isfinite(com0).all():
        raise ValueError('Finite COM required')
    delta = transform(delta_world).copy()
    plane_point, normal = _plane(support_plane)
    points = apply(delta, points0)
    result = {'settled_delta_world': delta.tolist(), 'settled_points_world': points.tolist(),
              'stable': False, 'status': 'invalid_hull', 'roll_events': [],
              'model_assumptions': ['convex solid hull with supplied estimated COM',
                                    'world gravity; quasistatic no-slip pivots; no impact/inertia',
                                    'other obstacles checked separately'],
              'inclined_plane_sliding_unmodelled': bool(normal[2] < 1.-128*np.finfo(float).eps)}
    try:
        hull = ConvexHull(points0)
    except QhullError:
        result['status'] = 'degenerate_hull'
        return result
    # Downward free landing establishes contact without changing orientation.
    gap = float(np.min((points-plane_point) @ normal))
    landing = translate([0., 0., -gap/normal[2]])
    delta = landing @ delta
    vertices0 = points0[hull.vertices]
    previous_height = float(apply(delta, com0)[2])
    for _ in range(4*len(hull.simplices)+1):
        vertices = apply(delta, vertices0)
        com = apply(delta, com0)
        eps = _roundoff(np.vstack((vertices, com, plane_point)))
        try:
            stable, dimension, indices, pivot, axis, projected = _support(
                vertices, com, plane_point, normal, eps)
            if stable:
                result.update(stable=True, status='stable' if dimension == 2 else 'stable_degenerate_support',
                              support_dimension=dimension, support_points_world=vertices[indices].tolist(),
                              projected_com_world=projected.tolist(), settled_com_world=com.tolist())
                break
            angle, hit = _first_contact_angle(vertices, pivot, axis, plane_point, normal, eps)
            step = rotate_about(axis, pivot, angle)
            next_delta = step @ delta
            next_vertices = apply(next_delta, vertices0)
            # Only compensate accumulated machine precision in the landing.
            gap = float(np.min((next_vertices-plane_point) @ normal))
            if abs(gap) > 8*eps:
                result['status'] = 'numerical_contact_failure'
                break
            next_delta = translate([0., 0., -gap/normal[2]]) @ next_delta
            height = float(apply(next_delta, com0)[2])
            if height > previous_height+8*eps:
                result['status'] = 'non_descending_roll'
                break
            result['roll_events'].append({'pivot_world': pivot.tolist(), 'axis_world': axis.tolist(),
                                          'angle_rad': angle, 'support_dimension_before': dimension,
                                          'support_vertex_indices': hull.vertices[indices].tolist(),
                                          'new_contact_vertex_index': int(hull.vertices[hit]),
                                          'com_height_before_m': previous_height,
                                          'com_height_after_m': height})
            delta = next_delta
            previous_height = height
        except (ValueError, QhullError) as error:
            result['status'] = 'numerical_support_failure'
            result['diagnostic'] = str(error)
            break
    else:
        result['status'] = 'roll_guard_exhausted'
    result.update(settled_delta_world=delta.tolist(), settled_points_world=apply(delta, points0).tolist(),
                  landing_translation_world_m=landing[:3, 3].tolist())
    return result


def _tilt_rotvec(actual_rotation, goal_rotation):
    """SO(3)/SO(2) swing: ignore left rotations about the frame's vertical.

    Relative rotvec x/y alone is NOT yaw invariant. Remove the yaw gauge by
    comparing inverse images of vertical, and express the shortest swing in
    the goal's frame. It exactly vanishes for actual=Rz(yaw) @ goal.
    """
    vertical = np.array([0., 0., 1.])
    actual_up = actual_rotation.T @ vertical
    goal_up = goal_rotation.T @ vertical
    cross = np.cross(actual_up, goal_up)
    sine = np.linalg.norm(cross)
    cosine = np.clip(np.dot(actual_up, goal_up), -1., 1.)
    if sine <= 128*np.finfo(float).eps:
        if cosine > 0:
            return np.zeros(3)
        # Antipodal tilt has no unique swing axis; deterministic goal-frame x.
        return np.array([np.pi, 0., 0.])
    return goal_rotation @ (cross/sine*np.arctan2(sine, cosine))


def evaluate_goal(actual_pose_world, object_vertices_world, goal, object0_world,
                  frame='world', support_contact=True):
    """Shared acceptance using real collision vertices and positive support.

    Region membership has ZERO geometric tolerance. ``support_contact`` is a
    bool already derived from positive normal force, or that measured force
    itself; absent/supportless goals do not invent a support requirement.
    """
    if frame not in ('world', 'object0'):
        raise ValueError('frame must be world or fixed object0')
    actual_world = transform(actual_pose_world)
    frame_world = np.eye(4) if frame == 'world' else transform(object0_world)
    actual = invert(frame_world) @ actual_world
    goal = goal or {}
    target = transform(goal.get('pose', actual))
    translation = actual[:3, 3]-target[:3, 3]
    axes = list(goal.get('rotation_axes', []))
    translation_axes = list(goal.get('translation_axes', []))
    if any(a not in (0, 1, 2) for a in axes+translation_axes):
        raise ValueError('Goal axes must be 0, 1 or 2')
    if sorted(axes) == [0, 1]:
        rotation = _tilt_rotvec(actual[:3, :3], target[:3, :3])
        definition = 'SO(3)/SO(2) shortest tilt swing; frame-vertical yaw ignored'
    else:
        rotation = Rotation.from_matrix(actual[:3, :3] @ target[:3, :3].T).as_rotvec()
        definition = 'frame relative rotation vector'
    angle_tol = np.asarray(goal.get('angle_tolerances_rad', []), float)
    position_tol = np.asarray(goal.get('position_tolerances_m', []), float)
    if angle_tol.shape != (len(axes),) or position_tol.shape != (len(translation_axes),):
        raise ValueError('Goal axes and tolerances must align')
    if (not np.isfinite(angle_tol).all() or not np.isfinite(position_tol).all()
            or np.any(angle_tol <= 0) or np.any(position_tol <= 0)):
        raise ValueError('Positive finite goal tolerances required')
    rotation_ok = bool(np.all(np.abs(rotation[axes]) < angle_tol))
    position_ok = bool(np.all(np.abs(translation[translation_axes]) < position_tol))
    region = {'required': 'region' in goal, 'inside': True}
    if 'region' in goal:
        spec = goal['region']
        vertices = _points(object_vertices_world, 'object_vertices_world')
        region_pose_world = frame_world @ transform(spec.get('pose', np.eye(4)))
        local = apply(invert(region_pose_world), vertices)
        lo, hi = np.asarray(spec['min'], float).reshape(3), np.asarray(spec['max'], float).reshape(3)
        region_axes = list(spec.get('axes', [0, 1, 2]))
        if (any(a not in (0, 1, 2) for a in region_axes) or not np.isfinite(lo).all()
                or not np.isfinite(hi).all() or not np.all(hi > lo)):
            raise ValueError('Finite positive region extents and valid axes required')
        inside = bool(np.all(local[:, region_axes] >= lo[region_axes])
                      and np.all(local[:, region_axes] <= hi[region_axes]))
        region.update(inside=inside, minimum_local=local.min(axis=0).tolist(),
                      maximum_local=local.max(axis=0).tolist(), axes=region_axes,
                      geometry_tolerance_m=0., vertex_count=len(vertices))
    support_ok = bool(support_contact > 0) if 'support_plane' in goal else True
    errors = {'rotation_vector_rad': rotation.tolist(), 'rotation_definition': definition,
              'translation_vector_m': translation.tolist(), 'rotation_axes': axes,
              'translation_axes': translation_axes, 'rotation_ok': rotation_ok,
              'position_ok': position_ok, 'support_required': 'support_plane' in goal,
              'positive_support_contact': support_ok}
    return {'success': rotation_ok and position_ok and region['inside'] and support_ok,
            'errors': errors, 'region': region}

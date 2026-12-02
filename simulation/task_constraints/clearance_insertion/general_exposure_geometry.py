"""R31 static half-hull exposure checks; no dynamics or hand pose edits."""
import numpy as np
from scipy.spatial import ConvexHull

from bullet_geometry import PARTS


def _points(value, name, allow_empty=False):
    result = np.asarray(value, dtype=float)
    if result.size == 0 and allow_empty:
        result = result.reshape(0, 3)
    if (result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all()
            or (not allow_empty and len(result) == 0)):
        raise ValueError(name + ' must be finite ' + ('possibly empty ' if allow_empty else 'nonempty ') + 'Nx3')
    return result


def _plane(point, normal):
    point, normal = np.asarray(point, float), np.asarray(normal, float)
    if point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all():
        raise ValueError('Plane point and normal must be finite length-three vectors')
    length = float(np.linalg.norm(normal))
    if not np.isfinite(length) or length == 0:
        raise ValueError('Plane normal must be nonzero')
    return point, normal / length


def _topology(points):
    """Exact hull topology up to numerical rank; never joggle the geometry."""
    values = np.unique(points, axis=0)
    centered = values - values.mean(axis=0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    tolerance = max(centered.shape) * np.finfo(float).eps * (singular[0] if len(singular) else 0.)
    dimension = int(np.count_nonzero(singular > tolerance))
    if dimension == 3:
        hull = ConvexHull(centered)
        faces = hull.simplices
        # The union contains every physical hull edge. Face triangulation
        # diagonals only add interior cut points, removed by the final hull.
        edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                                  faces[:, [2, 0]])), axis=1), axis=0)
        selected = hull.vertices
    elif dimension == 2:
        hull = ConvexHull(centered @ directions[:2].T)
        selected = hull.vertices
        edges = np.column_stack((selected, np.roll(selected, -1)))
    elif dimension == 1:
        locations = centered @ directions[0]
        selected = np.unique([np.argmin(locations), np.argmax(locations)])
        edges = selected.reshape(1, 2)
    else:
        selected, edges = np.array([0]), np.empty((0, 2), int)
    return values, selected, edges, dimension


def clip_hull_halfspace(points_world, point_world, normal_world):
    """Vertices of convex(points) intersect {x: (x-point).normal >= 0}.

    All hull edges contribute their crossing points, including the cut face.
    Lower-dimensional intersections are retained without fabricated thickness.
    """
    points = _points(points_world, 'points_world')
    point, normal = _plane(point_world, normal_world)
    values, selected, edges, _ = _topology(points)
    distances = (values - point) @ normal
    retained = list(values[selected[distances[selected] >= 0]])
    for first, second in edges:
        a, b = distances[first], distances[second]
        if (a < 0 < b) or (b < 0 < a):
            crossing = values[first] + (a / (a - b)) * (values[second] - values[first])
            # Remove only arithmetic residual in constructing the cut plane;
            # no contact band or geometric inflation is introduced.
            crossing -= np.dot(crossing - point, normal) * normal
            retained.append(crossing)
    if not retained:
        return np.empty((0, 3), float)
    values, selected, _, _ = _topology(np.asarray(retained))
    return values[selected].copy()


def query_exposure(points_world, point_world, normal_world, bullet_geometry,
                   contact_points_world, object_margin_m=0.):
    """Check an already positioned native hand against the exposed half.

    Zero margin: exactly the clipped estimated convex hull (including cut face).
    Positive margin: clip at signed distance -margin, then apply that margin in
    Bullet. This is a conservative superset of (hull + margin ball) intersect
    the positive halfspace. It can reject a hand near the negative-side cut
    face; it cannot certify the omitted rounded fringe of clip-then-inflate.
    Contacts are caller-supplied *all* patch/actual contact points, not samples;
    bilateral provenance remains the caller's responsibility.
    """
    points = _points(points_world, 'points_world')
    contacts = _points(contact_points_world, 'contact_points_world', allow_empty=True)
    point, normal = _plane(point_world, normal_world)
    margin = float(object_margin_m)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('object_margin_m must be finite and nonnegative')
    signed_contacts = (contacts - point) @ normal
    contact_success = bool(len(contacts) and np.all(signed_contacts < 0))
    shadow = clip_hull_halfspace(points, point - margin * normal, normal)
    p, hand = bullet_geometry.p, bullet_geometry.hand
    native_margins = {name: float(p.getDynamicsInfo(hand, link)[11]) for link, name in PARTS.items()}
    if not all(np.isfinite(value) and value >= 0 for value in native_margins.values()):
        raise ValueError('Native hand margins must be finite and nonnegative')
    gaps, searches = {}, {}
    if len(shadow):
        center = shadow.mean(axis=0)
        shape = p.createCollisionShape(p.GEOM_MESH, vertices=(shadow - center).tolist())
        if shape < 0:
            raise ValueError('Bullet could not create half-hull collision shape')
        uid = p.createMultiBody(baseMass=0., baseCollisionShapeIndex=shape, basePosition=center.tolist())
        if uid < 0:
            raise ValueError('Bullet could not create temporary half-hull body')
        try:
            p.changeDynamics(uid, -1, collisionMargin=margin)
            actual_margin = float(p.getDynamicsInfo(uid, -1)[11])
            if actual_margin != margin:
                raise ValueError('Bullet half-hull margin differs from declared object margin')
            hand_vertices = bullet_geometry.hand_vertices_world()
            object_radius = float(np.linalg.norm(shadow - center, axis=1).max()) + margin
            for link, name in PARTS.items():
                vertices = _points(hand_vertices[name], 'native hand vertices ' + name)
                # Triangle inequality bounds every pairwise separation. Thus
                # missing closest-point data cannot be treated as infinite gap.
                search = float(np.nextafter(np.linalg.norm(vertices - center, axis=1).max()
                                            + object_radius + native_margins[name], np.inf))
                closest = p.getClosestPoints(hand, uid, search, linkIndexA=link)
                if not closest:
                    raise ValueError('Missing bounded Bullet closest points for ' + name)
                gap = min(float(contact[8]) for contact in closest)
                if not np.isfinite(gap):
                    raise ValueError('Nonfinite Bullet exposure clearance for ' + name)
                gaps[name], searches[name] = gap, search
        finally:
            p.removeBody(uid)
    else:
        gaps = {name: float('inf') for name in PARTS.values()}
    clearance = min(gaps.values())
    free = bool(clearance > 0)
    reasons = []
    if not free:
        reasons.append('hand_intersects_exposed_half')
    if not len(contacts):
        reasons.append('missing_contact_points')
    elif not contact_success:
        reasons.append('contact_not_strictly_other_half')
    return {'feasible': bool(free and contact_success),
            'free_halfspace_clearance_m': clearance,
            'contact_other_half_success': contact_success,
            'diag': {'free_halfspace_success': free, 'per_link_clearance_m': gaps,
                     'per_link_search_distance_m': searches, 'native_hand_margins_m': native_margins,
                     'object_margin_m': margin, 'half_hull_vertex_count': len(shadow),
                     'half_hull_vertices_world': shadow.tolist(),
                     'plane_point_world': point.tolist(), 'unit_normal_world': normal.tolist(),
                     'contact_count': len(contacts), 'contact_signed_distances_m': signed_contacts.tolist(),
                     'contact_source_contract': 'caller supplies all contacts; bilateral provenance not inferred',
                     'shape_formulation': ('convex_hull_intersect_closed_positive_halfspace; zero_margin'
                                           if margin == 0 else
                                           'convex_hull_intersect_distance_ge_minus_margin_then_native_margin'),
                     'margin_conservative_superset': bool(margin > 0),
                     'cut_face_negative_extension_bound_m': 2 * margin,
                     'strict_positive_gap': True, 'strict_negative_contact_side': True,
                     'physics_steps': 0, 'hand_pose_or_joint_edits': 0, 'rejection_reasons': reasons}}

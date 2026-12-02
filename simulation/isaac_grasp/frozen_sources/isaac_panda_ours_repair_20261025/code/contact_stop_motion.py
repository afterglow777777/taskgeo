"""Common contact-terminated approach, using observations only for static checks.

An unvisited command suffix cannot invalidate an approach that terminates on contact.
Table and neighbour collisions remain failures. The actual stop must be rechecked
before closure; its lift/carry trajectory is built from the measured stop pose.
"""
import numpy as np
import realchain_motion as m


def post_poses(stop, observed_top):
    stop = np.asarray(stop, float)
    lift = m._translated(stop, np.array([0., 0., m.LIFT_M]))
    return {'contact': stop.copy(), 'lift': lift}


def finish_poses(stop, observed_top, geometry, opening):
    poses = post_poses(stop, observed_top)
    rise = max(0., observed_top + m.HOVER_ABOVE_OBSERVATION_M + .001
               - geometry.lowest_collision_point_world(poses['lift'], opening))
    poses['carry_raise'] = m._translated(poses['lift'], np.array([0., 0., rise]))
    poses['carry'] = poses['carry_raise'].copy()
    poses['carry'][:2, 3] = m.RELEASE_XY_M
    poses['release'] = poses['carry'].copy()
    return poses


def check_after_stop(stop, width, points, target_mask, geometry, table_z):
    """Check closure and post-stop travel; never use hidden mesh labels here."""
    opening = min(geometry.max_effective_opening_m, float(width) + m.OPEN_EXTRA_M)
    pts = np.asarray(points, float)
    mask = np.asarray(target_mask, bool)
    neighbours = pts[~mask]
    none = np.zeros(len(neighbours), bool)
    for gap in np.linspace(opening, 0., max(2, int(np.ceil(opening/.002))+1)):
        verdict = m._check_pose(stop, neighbours, none, geometry, float(gap), table_z,
                                m._hulls(geometry, float(gap)), phase='closing_neighbour_sweep')
        if not verdict['allowed']:
            return dict(allowed=False, reason='closing_neighbour_collision', failure=verdict)
    poses = finish_poses(stop, float(pts[:,2].max()), geometry, opening)
    hulls = m._hulls(geometry, opening)
    for label, start, end in [('contact_to_lift', poses['contact'], poses['lift']),
                              ('lift_to_carry_height', poses['lift'], poses['carry_raise']),
                              ('carry_to_release', poses['carry_raise'], poses['carry'])]:
        for index, count, pose in m._waypoints(start, end):
            verdict = m._check_pose(pose, pts, mask, geometry, opening, table_z, hulls,
                                    phase=label, ignore_target=True)
            if not verdict['allowed']:
                return dict(allowed=False, reason=verdict['reason'], failure=verdict,
                            failed_sample_index=index, phase=label)
    return dict(allowed=True, reason='post_stop_path_clear', poses=poses)


def plan_contact_stop(contact_tcp, width, points, target_mask, geometry, table_z):
    contact = m._pose(contact_tcp)
    pts = np.asarray(points, float)
    mask = np.asarray(target_mask)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError('finite observed Nx3 cloud required')
    if mask.dtype != np.bool_ or mask.shape != (len(pts),) or not mask.any():
        raise ValueError('observed target mask required')
    if not np.isfinite(width) or not 0 < width <= geometry.max_effective_opening_m:
        return dict(allowed=False, reason='invalid_panda_width')
    if not (m.WORKSPACE_X_M[0] <= contact[0,3] <= m.WORKSPACE_X_M[1] and
            m.WORKSPACE_Y_M[0] <= contact[1,3] <= m.WORKSPACE_Y_M[1]):
        return dict(allowed=False, reason='contact_outside_workspace')
    opening = min(geometry.max_effective_opening_m, float(width)+m.OPEN_EXTRA_M)
    pre = m._translated(contact, -m.APPROACH_M*contact[:3,2])
    top = float(pts[:,2].max())
    hover = m._translated(pre, np.array([0.,0.,max(.05, top+m.HOVER_ABOVE_OBSERVATION_M+.001
                                      -geometry.lowest_collision_point_world(pre, opening))]))
    hulls = m._hulls(geometry, opening)
    neighbours, target_points = pts[~mask], pts[mask]
    predicted_stop = None
    checked = []
    for phase, start, end in [('hover_to_pre', hover, pre), ('pre_to_contact', pre, contact)]:
        for index, count, pose in m._waypoints(start, end):
            # Check table and neighbours first, so neither can trigger an accepted stop.
            safe = m._check_pose(pose, neighbours, np.zeros(len(neighbours),bool), geometry,
                                 opening, table_z, hulls, phase=phase)
            if not safe['allowed']:
                return dict(allowed=False, reason=safe['reason'], failure=safe,
                            phase=phase, failed_sample_index=index)
            target = m._check_pose(pose, target_points, np.ones(len(target_points),bool),
                                   geometry, opening, table_z, hulls, phase=phase)
            if target['penetrating_points_by_body']:
                if phase != 'pre_to_contact':
                    return dict(allowed=False, reason='target_contact_before_approach', failure=target)
                predicted_stop = dict(pose=pose, phase=phase, sample_index=index,
                                      bodies=target['penetrating_points_by_body'])
                break
        checked.append(dict(phase=phase, checked_samples=index+1, intended_samples=count+1))
        if predicted_stop is not None:
            break
    predicted_pose = contact if predicted_stop is None else predicted_stop['pose']
    post = check_after_stop(predicted_pose, width, pts, mask, geometry, table_z)
    if not post['allowed']:
        return dict(allowed=False, reason=post['reason'], failure=post,
                    predicted_first_contact=predicted_stop)
    # 'contact' remains the requested limit. Runtime closure uses actual measured stop.
    poses = dict(hover=hover, pre=pre, **finish_poses(contact, top, geometry, opening))
    return dict(allowed=True, reason='contact_terminated_approach_clear',
                original_contact_tcp=contact, open_gap_m=opening, close_goal_gap_m=0.,
                poses=poses, reset_pose=hover, segments=checked,
                predicted_first_contact=predicted_stop, required_table_clearance_m=m.TABLE_CLEARANCE_M,
                execution_semantics='first_object_contact_stops_final_approach; measured_stop_rechecked_before_close',
                endpoint_is_motion_limit=True, candidate_pose_adjustment=False)

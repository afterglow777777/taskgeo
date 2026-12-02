"""R18 frozen rich-contact certificate recomputed at predicted native stop.

The original model output is only rigidly re-expressed. Frozen contact and
patch functions supply all physical thresholds. A patch is not intersected
with the previous first-touch distance band, which discarded its area.
"""
import numpy as np

from candidate_geometry import _representatives


def _points(value, name):
    result = np.asarray(value, float)
    if result.size == 0:
        result = result.reshape(0, 3)
    if result.ndim != 2 or result.shape[1] != 3 or not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite Nx3')
    return result


def _pose(value, name):
    result = np.asarray(value, float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), rtol=0, atol=1e-6)
            or not np.isclose(np.linalg.det(result[:3, :3]), 1., rtol=0, atol=1e-6)):
        raise ValueError(f'{name} must be a proper finite SE(3) transform')
    return result


def contact_patch(candidate, arrays, object_points_world, stop, constants):
    """Return <=12 representatives per jaw from the frozen certificate patch.

    Production requires full frozen raw/corrected/relevance/normal/contact-
    weight arrays, captured without modifying inference. Legacy reconstructed
    inputs are opt-in for diagnostics only and marked explicitly.
    ``object_points_world`` is checked but cannot invent extra contacts.
    """
    from panda_contact import pad_masks
    from prob_patch import BOX_M, _jaw_patch
    from rich_contact import contacts_from_predictions

    _points(object_points_world, 'object_points_world')
    index = int(candidate['index'])
    initial = _pose(candidate['T_world_canonical'], 'T_world_canonical')
    grasp = _pose(candidate['T_world_grasp'], 'T_world_grasp')
    stop_pose = _pose(stop['T_world_stop'] if isinstance(stop, dict) else stop, 'T_world_stop')
    canonical = stop_pose @ np.linalg.inv(grasp) @ initial
    R, t = canonical[:3, :3], canonical[:3, 3]
    R0, t0 = initial[:3, :3], initial[:3, 3]

    def get(name):
        key = f'{index}_{name}'
        if key not in arrays:
            raise KeyError(f'frozen full prediction array missing: {key}')
        return np.asarray(arrays[key], float)

    def reframe(points):
        return (_points(points, 'frozen points') @ R0.T + t0 - t) @ R

    required = ['full_raw_local', 'full_corrected_local', 'full_keep_prob',
                'full_normals_local', 'full_contact_weight']
    missing = [name for name in required if f'{index}_{name}' not in arrays]
    legacy = bool(missing)
    if legacy:
        if not constants.get('allow_legacy_contact_diagnostics', False):
            raise KeyError(f'R18 needs full frozen prediction arrays, missing: {missing}')
        C = reframe(get('patch_points_local'))
        P = C.copy()
        p = get('keep_prob').reshape(-1)
        cw = get('patch_weights')
        normal = None
    else:
        P, C = reframe(get('full_raw_local')), reframe(get('full_corrected_local'))
        p = get('full_keep_prob').reshape(-1)
        cw = get('full_contact_weight')
        normal = _points(get('full_normals_local'), 'full_normals_local') @ R0.T @ R
    if len(P) != len(C) or p.shape != (len(C),) or cw.shape != (len(C), 2):
        raise ValueError('frozen rich-contact arrays must be aligned')
    if not np.isfinite(p).all() or not np.isfinite(cw).all():
        raise ValueError('frozen relevance and contact weights must be finite')
    capture = float(candidate['capture_radius_m'])
    if not np.isfinite(capture) or capture < 0:
        raise ValueError('capture_radius_m must be finite and nonnegative')
    limit = constants['patch_representatives_per_jaw']
    if type(limit) is not int or limit != 12:
        raise ValueError('R18 uses the locked maximum of 12 representatives per jaw')
    # The value comes from the unchanged frozen scorer; the function default
    # remains applicable for diagnostic calls before a constant file is loaded.
    kwargs = ({'keep_thresh': constants['frozen_keep_thresh']}
              if 'frozen_keep_thresh' in constants else {})
    raw = contacts_from_predictions({'capture_radius': capture}, P, C, p,
                                    normal, cw if normal is not None else None, **kwargs)
    keep_thresh = kwargs.get('keep_thresh', contacts_from_predictions.__defaults__[-1])
    selected = p >= keep_thresh
    X = C[selected]
    rel = np.clip(p[selected, None] * cw[selected], 0., 1.)
    mult = np.ones(len(X))
    virtual_key = f'{index}_completion_local'
    n_virtual = 0
    virtual_mass = float(candidate.get('completion_mass_for_geometry_only', 0.))
    if virtual_key in arrays and virtual_mass > 0:
        V = reframe(get('completion_local'))
        confidence = get('completion_conf').reshape(-1)
        if confidence.shape != (len(V),) or not np.isfinite(confidence).all():
            raise ValueError('completion confidence must align')
        X = np.concatenate([X, V])
        rel = np.concatenate([rel, np.repeat(confidence[:, None], 2, axis=1)])
        mult = np.concatenate([mult, np.full(len(V), virtual_mass)])
        n_virtual = len(V)
    anchors = np.asarray(raw['contacts'], float)
    mid = float(anchors[:, 0].mean()) if np.isfinite(anchors).all() else 0.
    masks = pad_masks(X)
    points, normals, jaws, diagnostics = [], [], [], []
    for jaw in (0, 1):
        certificate = _jaw_patch(X, rel[:, jaw], mult, anchors[jaw], jaw, mid,
                                 raw['jaw_alpha'][jaw], raw['panda_capture_radius'])
        # These are exactly _jaw_patch's membership operations. Calling the
        # unchanged function above also retains its robust-fit/effective-mass
        # degeneracy decisions; the mask below only extracts its geometry.
        delta = X - anchors[jaw]
        mask = (np.all(np.abs(delta) <= BOX_M, axis=1) & masks[jaw]
                & (np.abs(delta[:, 0]) <= raw['panda_capture_radius']))
        mask &= (X[:, 0] <= mid) if jaw == 0 else (X[:, 0] >= mid)
        mask &= rel[:, jaw] > 0
        patch = np.unique(X[mask], axis=0)
        n = np.asarray(raw['jaw_normals'][jaw], float)
        valid = (not certificate['degenerate'] and np.isfinite(n).all()
                 and np.linalg.norm(n) > 0 and n[0] != 0)
        reps = _representatives(patch, limit) if valid else np.empty((0, 3))
        if valid:
            n = n / np.linalg.norm(n)
            if n[0] * (1 if jaw == 0 else -1) < 0:
                n = -n
        if len(reps):
            points.append(reps @ R.T + t)
            normals.append(np.tile(n @ R.T, (len(reps), 1)))
            jaws.append(np.full(len(reps), jaw, int))
        diagnostics.append({'jaw_id': jaw, 'n_patch_unique': len(patch),
                            'n_representatives': len(reps), 'normal_valid': bool(valid),
                            'certificate': certificate,
                            'pad_extent_yz_m': np.ptp(patch[:, 1:3], axis=0).tolist()
                            if len(patch) else [0., 0.]})
    width = (float(np.clip(abs(anchors[1, 0] - anchors[0, 0]), 0., .08))
             if np.isfinite(anchors).all() else .08)
    return {'points_world': np.concatenate(points) if points else np.empty((0, 3)),
            'normals_world': np.concatenate(normals) if normals else np.empty((0, 3)),
            'jaw_ids': np.concatenate(jaws) if jaws else np.empty(0, int),
            'closed_width_m': width, 'reference_point_world': t.copy(),
            'diagnostics': {'candidate_index': index, 'per_jaw': diagnostics,
                            'n_completion': n_virtual, 'legacy_reconstruction': legacy,
                            'full_frozen_predictions': not legacy,
                            'frozen_keep_thresh': float(keep_thresh),
                            'capture_radius_m': float(raw['panda_capture_radius']),
                            'T_world_stop_canonical': canonical.tolist(),
                            'both_jaws_with_patches': all(d['n_representatives'] > 0 for d in diagnostics),
                            'contact_function': 'rich_contact.contacts_from_predictions',
                            'patch_function': 'prob_patch._jaw_patch',
                            'bilateral_force_unverified': True}}

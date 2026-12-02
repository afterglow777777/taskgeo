"""Per-link, per-object live PhysX contact reports for the common executor."""
from __future__ import annotations

import numpy as np

BODIES = {**{f'link{i}': f'arm/elfin_link{i}' for i in range(1, 7)},
          'hand': 'panda/panda_hand', 'left': 'panda/panda_leftfinger',
          'right': 'panda/panda_rightfinger'}
SLOTS = tuple(f'bank_{i:02d}' for i in range(5))
CONTACT_PHASES = frozenset(('contact', 'close', 'lift', 'carry', 'release'))
AUDIT_POLICY = 'per_point_separation_and_force_v9'


def configure_contact_audit_cfg(cfg):
    from isaaclab.sensors import ContactSensorCfg
    cfg.scene.robot.spawn.activate_contact_sensors = True
    root = cfg.scene.robot.prim_path
    filters = [f'{{ENV_REGEX_NS}}/o_{name}' for name in SLOTS]
    for label, relative in BODIES.items():
        sensor = ContactSensorCfg(prim_path=f'{root}/{relative}', update_period=0.0,
                                  history_length=0, debug_vis=False,
                                  filter_prim_paths_expr=filters,
                                  track_contact_points=True,
                                  max_contact_data_count_per_prim=256)
        setattr(cfg.scene, 'benchmark_contact_' + label, sensor)
    return cfg


def _numpy(value):
    if value is None:
        raise RuntimeError('PhysX filtered contact buffer is absent')
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _contact_buffers(sensor):
    try:
        raw = sensor.contact_physx_view.get_contact_data(dt=sensor._sim_physics_dt)
    except Exception as exc:
        raise RuntimeError('PhysX detailed contact buffer unavailable') from exc
    if not isinstance(raw, (tuple, list)) or len(raw) != 6:
        raise RuntimeError('PhysX detailed contact buffer must have six arrays')
    forces, points, normals, separations, counts, starts = map(_numpy, raw)
    n = len(forces)
    if (forces.shape != (n, 1) or points.shape != (n, 3) or
            normals.shape != (n, 3) or separations.shape != (n, 1) or
            counts.shape != (1, len(SLOTS)) or starts.shape != counts.shape or
            not np.isfinite(counts).all() or not np.isfinite(starts).all() or
            np.any(counts < 0) or np.any(starts < 0) or
            np.any(counts != np.floor(counts)) or np.any(starts != np.floor(starts)) or
            np.any(counts + starts > n)):
        raise RuntimeError('PhysX detailed contact buffer shape/count/start is malformed')
    return forces, points, normals, separations, counts.astype(int), starts.astype(int)


def classify_contact(label, name, phase, target, buffers, index):
    forces, points, normals, separations, counts, starts = buffers
    count, start = int(counts[0, index]), int(starts[0, index])
    if count == 0:
        return None
    sl = slice(start, start + count)
    force = forces[sl, 0]
    point = points[sl]
    normal = normals[sl]
    separation = separations[sl, 0]
    if (not np.isfinite(force).all() or not np.isfinite(point).all() or
            not np.isfinite(normal).all() or not np.isfinite(separation).all()):
        raise RuntimeError('PhysX active contact data is malformed/nonfinite')
    pair_force = (force[:, None] * normal).sum(axis=0)
    actual = bool(np.any(separation <= 0.) or np.any(np.abs(force) > 1e-5) or
                  np.linalg.norm(pair_force) > 1e-5)
    allowed = label in ('left', 'right') and name == target and phase in CONTACT_PHASES
    return {'body': label, 'object': name, 'phase': phase,
            'classification': 'contact' if actual else 'near_contact',
            'force_world_N': pair_force.tolist(),
            'contact_position_world_m': point.mean(axis=0).tolist(),
            'pair_contact_count': count, 'pair_contact_start_index': start,
            'point_normal_forces_N': force.tolist(),
            'point_separations_m': separation.tolist(),
            'point_positions_world_m': point.tolist(),
            'allowed_target_finger_contact': allowed}


def install_contact_audit(demo):
    sensors = {}
    for label, relative in BODIES.items():
        sensor = demo.u.scene.sensors['benchmark_contact_' + label]
        if list(sensor.body_names) != [relative.rsplit('/', 1)[1]]:
            raise RuntimeError(f'contact body mapping mismatch: {label}, {sensor.body_names}')
        if sensor.contact_physx_view.filter_count != len(SLOTS):
            raise RuntimeError('contact object filter coverage is not five objects')
        _contact_buffers(sensor)  # Fail at installation if the live PhysX API shape differs.
        sensors[label] = sensor

    def poll(current_demo, phase, target, names):
        if current_demo is not demo:
            raise RuntimeError('contact callback reused across different scene instances')
        contacts, proximity_contacts = [], []
        for label, sensor in sensors.items():
            buffers = _contact_buffers(sensor)
            for index, name in enumerate(SLOTS):
                row = classify_contact(label, name, phase, target, buffers, index)
                if row is not None:
                    (contacts if row['classification'] == 'contact' else proximity_contacts).append(row)
        return {'available': True, 'audit_policy': AUDIT_POLICY,
                'raw_contact_count': len(contacts) + len(proximity_contacts),
                'contacts': contacts, 'proximity_contacts': proximity_contacts,
                'forbidden_contacts': [row for row in contacts if
                                       not row['allowed_target_finger_contact']]}
    return poll

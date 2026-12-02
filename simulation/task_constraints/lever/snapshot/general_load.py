"""G2 fixed-gravity, shared-normal-budget soft-finger capacity LP.

Normals point into the object. All wrenches use one world reference point.
The rolling disk is an inscribed regular ``cone_edges``-gon, not independent
tangent-component boxes. Spinning and rolling share each point's normal
force, but do not use a fitted force/torque weighted sum.
"""
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


BULLET_COMBINER_URL = ('https://github.com/bulletphysics/bullet3/blob/master/'
                       'src/BulletCollision/CollisionDispatch/btManifoldResult.cpp')


def combined_friction(finger, object_material):
    """Bullet default material combiner; keys lateral, spinning, rolling.

    Read actual material values from simulation/metadata before this call.
    The coefficients alone do not reproduce Bullet's impulse saturation.
    """
    a = np.array([finger[k] for k in ('lateral', 'spinning', 'rolling')], float)
    b = np.array([object_material[k] for k in ('lateral', 'spinning', 'rolling')], float)
    if not np.isfinite(a).all() or not np.isfinite(b).all() or min(a.min(), b.min()) < 0:
        raise ValueError('material coefficients must be finite and nonnegative')
    return {'mu': float(np.clip(a[0] * b[0], -10, 10)),
            'gamma_s': float(np.clip(a[1] * b[0] + b[1] * a[0], -10, 10)),
            'gamma_r': float(np.clip(a[2] * b[0] + b[2] * a[0], -10, 10)),
            'source_url': BULLET_COMBINER_URL}


def _array(value, shape, name):
    result = np.asarray(value, float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return result


def _run_lp(objective, equality, target, limits, bounds):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='(Unrecognized options detected|Unknown solver options).*',
                                category=OptimizeWarning)
        return linprog(objective, A_ub=limits[0], b_ub=limits[1],
                       A_eq=equality, b_eq=target, bounds=bounds,
                       method='highs', options={'threads': 1})


def solve_capacity(points, normals, jaw_ids, gravity_wrench6, unit_load_wrench6,
                   total_normal_budget_N, mu, gamma_s, gamma_r, reference_point,
                   cone_edges=8):
    """Maximize lambda with Gf + gravity + lambda*unit_load = 0.

    First certify lambda=0: a load opposing gravity cannot rescue an already
    unholdable initial state. Zero unit load returns infinity only if gravity
    is feasible. No contacts are synthesized, including for gravity failure.
    ``gamma_s`` and ``gamma_r`` have lever-arm units in this static model.
    """
    points = np.asarray(points, float)
    if points.size == 0:
        points = points.reshape(0, 3)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('points must be finite Nx3')
    n = len(points)
    normals = _array(np.asarray(normals).reshape(n, 3), (n, 3), 'normals')
    jaws = np.asarray(jaw_ids)
    if jaws.shape != (n,) or not np.isin(jaws, (0, 1)).all():
        raise ValueError('jaw_ids must be an N-vector of 0 or 1')
    gravity = _array(gravity_wrench6, (6,), 'gravity_wrench6')
    load = _array(unit_load_wrench6, (6,), 'unit_load_wrench6')
    reference = _array(reference_point, (3,), 'reference_point')
    for name, value in [('total_normal_budget_N', total_normal_budget_N),
                        ('mu', mu), ('gamma_s', gamma_s), ('gamma_r', gamma_r)]:
        if not np.isscalar(value) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if type(cone_edges) is not int or not 3 <= cone_edges <= 8:
        raise ValueError('cone_edges must be an integer from 3 through 8')
    if n and np.any(np.linalg.norm(normals, axis=1) == 0):
        raise ValueError('contact normals must be nonzero')

    def empty(status, gravity_feasible, rho=0.):
        return {'rho': rho, 'lp_status': status, 'gravity_feasible': gravity_feasible,
                'jaw_normal_force': [0., 0.], 'point_normal_force': [],
                'total_normal_force_N': 0., 'total_normal_budget_N': float(total_normal_budget_N),
                'residual': None, 'rolling_model': 'inscribed_regular_polygon'}

    if not n or total_normal_budget_N == 0:
        feasible = not np.any(gravity)
        if not feasible:
            return empty('gravity_infeasible', False)
        return empty('zero_load' if not np.any(load) else 'no_capacity', True,
                     float('inf') if not np.any(load) else 0.)

    unit = normals / np.linalg.norm(normals, axis=1)[:, None]
    helper = np.eye(3)[np.argmin(np.abs(unit), axis=1)]
    t1 = np.cross(unit, helper)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(unit, t1)
    angles = 2 * np.pi * np.arange(cone_edges) / cone_edges
    tangents = (np.cos(angles)[None, :, None] * t1[:, None, :]
                + np.sin(angles)[None, :, None] * t2[:, None, :])
    rays = unit[:, None, :] + mu * tangents
    force_columns = np.concatenate([rays, np.cross((points - reference)[:, None, :], rays)],
                                   axis=2).reshape(-1, 6).T
    columns = [force_columns]
    force_count = n * cone_edges
    spin_start = force_count
    if gamma_s > 0:
        columns.append(np.vstack([np.zeros((3, n)), unit.T]))
    roll_start = force_count + (n if gamma_s > 0 else 0)
    if gamma_r > 0:
        columns.append(np.vstack([np.zeros((3, force_count)), tangents.reshape(-1, 3).T]))
    matrix = np.column_stack(columns)
    count = matrix.shape[1]
    # Force-ray coefficient sums are the normal forces (rays have unit normal).
    limits = np.zeros((1 + (2 * n if gamma_s > 0 else 0)
                       + (n if gamma_r > 0 else 0), count))
    limits[0, :force_count] = 1.
    target_limits = np.zeros(len(limits))
    target_limits[0] = float(total_normal_budget_N)
    row = 1
    for j in range(n):
        normal_slice = slice(j * cone_edges, (j + 1) * cone_edges)
        if gamma_s > 0:
            for sign in (-1., 1.):
                limits[row, normal_slice] = -gamma_s
                limits[row, spin_start + j] = sign
                row += 1
        if gamma_r > 0:
            limits[row, normal_slice] = -gamma_r
            limits[row, roll_start + j * cone_edges:roll_start + (j + 1) * cone_edges] = 1.
            row += 1
    bounds = ([(0, None)] * force_count + ([(None, None)] * n if gamma_s > 0 else [])
              + ([(0, None)] * force_count if gamma_r > 0 else []))
    initial = _run_lp(np.zeros(count), matrix, -gravity, (limits, target_limits), bounds)
    if initial.status == 2:
        return empty('gravity_infeasible', False)
    if not initial.success:
        raise RuntimeError(f'initial-gravity LP failed ({initial.status}): {initial.message}')
    if not np.any(load):
        solution = initial.x
        rho, status = float('inf'), 'zero_load'
    else:
        equality = np.column_stack([matrix, load])
        objective = np.r_[np.zeros(count), -1.]
        result = _run_lp(objective, equality, -gravity,
                         (np.column_stack([limits, np.zeros(len(limits))]), target_limits),
                         bounds + [(0, None)])
        if result.status == 3:
            return empty('unbounded', True, float('inf'))
        if not result.success:
            raise RuntimeError(f'capacity LP failed ({result.status}): {result.message}')
        solution, rho, status = result.x[:-1], float(max(0., result.x[-1])), 'optimal'
    fn = solution[:force_count].reshape(n, cone_edges).sum(axis=1)
    spinning = solution[spin_start:spin_start + n] if gamma_s > 0 else np.zeros(n)
    rolling = (np.sum(solution[roll_start:].reshape(n, cone_edges)[:, :, None] * tangents, axis=1)
               if gamma_r > 0 else np.zeros((n, 3)))
    residual = matrix @ solution + gravity + (rho * load if np.any(load) else 0.)
    return {'rho': rho, 'lp_status': status, 'gravity_feasible': True,
            'jaw_normal_force': [float(fn[jaws == j].sum()) for j in (0, 1)],
            'point_normal_force': fn.tolist(), 'total_normal_force_N': float(fn.sum()),
            'total_normal_budget_N': float(total_normal_budget_N),
            'point_spinning_torque_Nm': spinning.tolist(),
            'point_rolling_torque_world_Nm': rolling.tolist(),
            'residual': float(np.max(np.abs(residual))),
            'rolling_model': 'inscribed_regular_polygon', 'cone_edges': cone_edges}

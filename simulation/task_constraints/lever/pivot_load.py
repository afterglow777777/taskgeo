"""Pivot LP: one-axis moment balance for a body on a fixed revolute joint.

Pure NumPy/SciPy; does not import Isaac or modify the source-locked snapshot.
The pivot carries the other five wrench components, so only the moment about
the pivot axis is balanced:

    a . sum_i (p_i - o) x f_i  +  M_gravity  +  rho * tau_req  =  0,

with f_i in the linearized friction cone of point i (cone edges built exactly
as in snapshot/general_load.py), each jaw's normal-force sum fixed at
``per_jaw_normal_N`` and gamma_spin = gamma_roll = 0. Normals are the force
directions applied to the object (into the object), as in general_load.
Maximize rho; predicted torque capacity = rho * tau_req.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog


def _cone_rays(normals, mu, cone_edges):
    unit = normals / np.linalg.norm(normals, axis=1)[:, None]
    helper = np.eye(3)[np.argmin(np.abs(unit), axis=1)]
    t1 = np.cross(unit, helper)
    t1 /= np.linalg.norm(t1, axis=1)[:, None]
    t2 = np.cross(unit, t1)
    angles = 2 * np.pi * np.arange(cone_edges) / cone_edges
    tangents = (np.cos(angles)[None, :, None] * t1[:, None, :]
                + np.sin(angles)[None, :, None] * t2[:, None, :])
    return unit[:, None, :] + mu * tangents


def gravity_moment(com_world, mass_kg, pivot_point_world, axis_world, g=9.81):
    """Moment of the body's weight about the pivot axis (signed along axis)."""
    axis = np.asarray(axis_world, float) / np.linalg.norm(axis_world)
    weight = np.array([0., 0., -float(mass_kg) * g])
    return float(axis @ np.cross(np.asarray(com_world, float) - np.asarray(pivot_point_world, float), weight))


def solve_pivot_capacity(points, normals, jaw_ids, pivot_point_world, axis_world,
                         gravity_moment_Nm, required_torque_Nm, mu,
                         per_jaw_normal_N=20., cone_edges=8):
    """Return rho, capacity and LP status for one candidate's predicted patch."""
    points = np.asarray(points, float).reshape(-1, 3)
    n = len(points)
    normals = np.asarray(normals, float).reshape(n, 3)
    jaws = np.asarray(jaw_ids).reshape(n)
    axis = np.asarray(axis_world, float)
    origin = np.asarray(pivot_point_world, float)
    for name, value in (("mu", mu), ("per_jaw_normal_N", per_jaw_normal_N),
                        ("required_torque_Nm", required_torque_Nm), ("gravity_moment_Nm", gravity_moment_Nm)):
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite scalar")
    if mu < 0 or per_jaw_normal_N <= 0 or required_torque_Nm <= 0:
        raise ValueError("mu must be nonnegative; per-jaw normal and required torque positive")
    if (not np.isfinite(points).all() or not np.isfinite(normals).all() or axis.shape != (3,)
            or not np.isclose(np.linalg.norm(axis), 1., atol=1e-9) or origin.shape != (3,)):
        raise ValueError("invalid points/normals/axis/pivot")
    if type(cone_edges) is not int or not 3 <= cone_edges <= 8:
        raise ValueError("cone_edges must be an integer from 3 through 8")
    base = dict(per_jaw_normal_N=float(per_jaw_normal_N), mu=float(mu), cone_edges=cone_edges,
                gravity_moment_Nm=float(gravity_moment_Nm), required_torque_Nm=float(required_torque_Nm),
                model="pivot_axis_moment_only_fixed_per_jaw_normal")
    if not n or not np.isin(jaws, (0, 1)).all() or not all(np.any(jaws == j) for j in (0, 1)):
        return dict(base, rho=None, capacity_Nm=None, lp_status="missing_bilateral_patch")
    if np.any(np.linalg.norm(normals, axis=1) == 0):
        raise ValueError("contact normals must be nonzero")
    rays = _cone_rays(normals, float(mu), cone_edges)                     # (n, k, 3)
    moments = np.einsum("j,nkj->nk", axis, np.cross((points - origin)[:, None, :], rays))
    count = n * cone_edges
    # Variables: ray coefficients (>= 0) then rho (>= 0). Ray coefficient sums are normal forces.
    a_eq = np.zeros((3, count + 1))
    b_eq = np.zeros(3)
    a_eq[0, :count] = moments.reshape(-1)
    a_eq[0, count] = float(required_torque_Nm)
    b_eq[0] = -float(gravity_moment_Nm)
    for j in (0, 1):
        a_eq[1 + j, :count] = np.repeat(jaws == j, cone_edges).astype(float)
        b_eq[1 + j] = float(per_jaw_normal_N)
    objective = np.zeros(count + 1)
    objective[-1] = -1.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        result = linprog(objective, A_eq=a_eq, b_eq=b_eq, bounds=[(0, None)] * (count + 1), method="highs")
    if result.status == 2:
        return dict(base, rho=None, capacity_Nm=None, lp_status="infeasible")
    if result.status == 3:
        return dict(base, rho=float("inf"), capacity_Nm=float("inf"), lp_status="unbounded")
    if not result.success:
        raise RuntimeError(f"pivot LP failed ({result.status}): {result.message}")
    x = result.x
    rho = float(max(0., x[-1]))
    fn = x[:count].reshape(n, cone_edges).sum(axis=1)
    residual = a_eq @ x - b_eq
    return dict(base, rho=rho, capacity_Nm=rho * float(required_torque_Nm), lp_status="optimal",
                jaw_normal_force_N=[float(fn[jaws == j].sum()) for j in (0, 1)],
                contact_moment_Nm=float(a_eq[0, :count] @ x[:count]),
                residual=float(np.max(np.abs(residual))))

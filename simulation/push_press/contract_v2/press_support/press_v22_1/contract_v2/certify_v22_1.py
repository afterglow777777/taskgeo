"""Press v2.2.1: a finite patch of unilateral frictional point contacts.

v2.1 replaces the patch by one averaged normal and one application point. A
rigid fingertip actually has several contacts: its resultant force is a positive
combination of their friction cones, and separated points carry a moment. This
is the standard multi-contact statics/wrench-cone construction also used for
grasp force closure. It is an existence certificate, not a compliance model.

Forces are measured in mg units. Each outward-normal cone uses 16 tangent
half-spaces and mu*cos(pi/16), an inner approximation of the circular cone.
LP1 keeps every local cone unilateral. A nonnegative local clearance r_i is
bounded by every cone facet's force slack. The total clearance sum(r_i)/F*
and the net support-friction slack/F* bound m_fric. This sum is invariant to
splitting an identical contact into duplicate force variables; it does not
force unused points to carry equal loads. Negative m_fric denotes the best
support-friction relaxation; m_fric >= 0 certifies all hard force constraints.
LP2 imposes the hard force constraints and maximises the support CoP inward
distance. CoP*N = com_xy + sum(p_xy*(-f_z) + h*f_xy), N=1+F*.

The user-approved 2026-10-13 sampling fallback is
gap <= max(load_gap, min(patch_gap)+1e-4), only inside a nonempty legal patch.
It matches v2.1 push; it is not independently physically validated.
The user-approved constants are otherwise unchanged: load gap 0.7 mm, at most 32
deterministic farthest points, mu=mu_s=0.4, F*=2mg, pose allowance 1 mm.
LP feasibility tolerances (1e-9) only control numerical precision, well below
the metre-scale pose allowance; they were set before development replay.
Push delegates directly to the frozen v2.1 certificate, including its version.
"""
import numpy as np
from scipy.optimize import linprog

from .certify_v21 import PARAMS_V21, REASON_ORDER, _patch, _tangents, certify_v21
from .tools import unit

VERSION = "contract_v2.2.1"
PARAMS_V22 = dict(PARAMS_V21, max_load_points=32)
LP_OPTIONS = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)


def farthest_contact_indices(points, normals, limit=32):
    """FPS with lexicographic start/ties, independent of incoming point order."""
    points = np.asarray(points, float).reshape(-1, 3)
    normals = np.asarray(normals, float).reshape(-1, 3)
    if len(points) != len(normals) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("contact points/normals must be finite matching arrays")
    if int(limit) < 1:
        raise ValueError("contact limit must be positive")
    if not len(points):
        return np.empty(0, dtype=np.int64)
    order = np.lexsort(tuple(np.column_stack((points, normals))[:, j] for j in range(5, -1, -1)))
    x = points[order]
    used = np.zeros(len(x), bool)
    distance = np.full(len(x), np.inf)
    selected = []
    index = 0
    for _ in range(min(int(limit), len(x))):
        selected.append(index)
        used[index] = True
        distance = np.minimum(distance, np.sum((x - x[index])**2, axis=1))
        distance[used] = -np.inf
        index = int(np.argmax(distance))
    return order[np.asarray(selected)]


def _force_system(normals, p):
    count = len(normals)
    k = int(p["cone_facets"])
    mu_c = float(p["mu"]) * np.cos(np.pi / k)
    mu_s = float(p["mu_support"]) * np.cos(np.pi / k)
    F, N = float(p["force_ratio"]), 1. + float(p["force_ratio"])
    cone, compression, support = [], [], []
    owner = []
    for i, normal in enumerate(normals):
        n = unit(normal)
        if np.linalg.norm(n) < .5:
            raise ValueError("contact normal must be nonzero")
        for tangent in _tangents(n, k):
            row = np.zeros(3 * count)
            row[3*i:3*i+3] = tangent + mu_c * n
            cone.append(row)
            owner.append(i)
        row = np.zeros(3 * count)
        row[3*i:3*i+3] = n
        compression.append(row)  # f_i dot n_i <= 0: no adhesive/tensile force
    for angle in 2 * np.pi * np.arange(k) / k:
        row = np.tile([np.cos(angle), np.sin(angle), 0.], count)
        support.append(row)
    eq = np.zeros((1, 3 * count))
    eq[0, 2::3] = 1.
    return np.asarray(cone), np.asarray(owner), np.asarray(compression), np.asarray(support), eq, F, N, mu_s


def press_equilibrium_multi(points, normals, com, table_z, hull, p=PARAMS_V22):
    """Return (m_fric, m_cop, note), with no artificial individual-force cap."""
    points = np.asarray(points, float).reshape(-1, 3)
    normals = np.asarray(normals, float).reshape(-1, 3)
    com = np.asarray(com, float)
    if len(points) != len(normals) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError("contact points/normals must be finite matching arrays")
    if not len(points):
        return None, None, "no_load_points"
    cone, owner, compression, support, eq, F, N, mu_s = _force_system(normals, p)
    count, nf = len(points), 3 * len(points)
    # LP1 variables: all forces, local cone clearances r_i >= 0, total margin s.
    local_slack = np.eye(count)[owner]
    rows = [np.column_stack((cone, local_slack, np.zeros(len(cone)))),
            np.column_stack((compression, np.zeros((count, count + 1)))),
            np.column_stack((support, np.zeros((len(support), count)), np.full(len(support), F))),
            np.r_[np.zeros(nf), -np.ones(count), F][None]]
    rhs = np.r_[np.zeros(len(cone) + count), np.full(len(support), mu_s*N), 0.]
    obj = np.r_[np.zeros(nf + count), -1.]
    eq1 = np.column_stack((eq, np.zeros((1, count + 1))))
    r1 = linprog(obj, A_ub=np.vstack(rows), b_ub=rhs, A_eq=eq1, b_eq=[-F],
                 bounds=[(None, None)] * nf + [(0., None)] * count + [(None, None)],
                 method="highs", options=LP_OPTIONS)
    if r1.status != 0:
        return None, None, "force_lp_status:" + str(r1.status)
    m_fric = float(-r1.fun)
    if hull is None or m_fric < 0:
        return m_fric, None, None
    heq = np.asarray(hull.equations)
    if np.any(heq[:, :2] @ com[:2] + heq[:, 2] > 1e-12):
        return m_fric, None, "com_outside_support"
    # LP2 variables: all forces, CoP inward distance t (metres).
    h = points[:, 2] - float(table_z)
    cop = np.zeros((len(heq), nf + 1))
    for i, point in enumerate(points):
        cop[:, 3*i:3*i+2] = heq[:, :2] * (h[i] / N)
        cop[:, 3*i+2] = -(heq[:, :2] @ point[:2]) / N
    cop[:, -1] = 1.
    cop_rhs = -heq[:, 2] - (heq[:, :2] @ com[:2]) / N
    hard = np.vstack((cone, compression, support))
    hard_rhs = np.r_[np.zeros(len(cone) + count), np.full(len(support), mu_s*N)]
    r2 = linprog(np.r_[np.zeros(nf), -1.],
                 A_ub=np.vstack((np.column_stack((hard, np.zeros(len(hard)))), cop)),
                 b_ub=np.r_[hard_rhs, cop_rhs], A_eq=np.column_stack((eq, [0.])), b_eq=[-F],
                 bounds=[(None, None)] * (nf + 1), method="highs", options=LP_OPTIONS)
    if r2.status != 0:
        return m_fric, None, "cop_lp_status:" + str(r2.status)
    return m_fric, float(-r2.fun) - p["sigma_pose"], None


def certify_v22_1(query, scene, p=PARAMS_V22):
    if query.task == "push":
        return certify_v21(query, scene, p)
    # Reuse the frozen sweep/patch and access rules, without changing their source.
    result = certify_v21(query, scene, p)
    result["version"] = VERSION
    if result["tcp_stop"] is None:
        return result
    diag, margins = result["diagnostics"], result["margins"]
    diag["v21_friction"], diag["v21_cop"] = margins["friction"], margins["cop"]
    diag.pop("press_note", None)
    idx, _, _, gap = _patch(query, scene, np.asarray(result["tcp_stop"]), p)
    loaded = idx[gap <= max(p["load_gap"], float(gap.min()) + 1e-4)] if len(idx) else np.empty(0, dtype=np.int64)
    chosen = farthest_contact_indices(scene.points[loaded], scene.normals[loaded], p["max_load_points"])
    selected = loaded[chosen]
    diag.update(loaded_points=int(len(loaded)), lp_points=int(len(selected)),
                lp_point_indices=selected.tolist(), load_gap_m=float(p["load_gap"]),
                force_margin_definition="aggregate_local_cone_clearance_and_net_support_slack_over_F")
    margins["friction"], margins["cop"], note = press_equilibrium_multi(
        scene.points[selected], scene.normals[selected], scene.com, scene.table_z, scene.support_hull, p)
    if note:
        diag["press_note"] = note
    required = ("access", "friction", "cop")
    negative = [k for k in REASON_ORDER if k in required and margins[k] is not None and margins[k] < 0]
    if negative and negative[0] == "access":
        state, reason = "invalid", "access:" + str(result["access_component"])
    elif not len(selected):
        state, reason = "invalid", "no_patch"
    elif negative:
        state, reason = "invalid", negative[0]
    elif any(margins[k] is None for k in required):
        state, reason = "unknown", "missing:" + ",".join(k for k in required if margins[k] is None)
    else:
        state, reason = "valid", None
    terms = [margins[k] / p["sigma_mu" if k == "friction" else "sigma_pose"]
             for k in ("friction", "cop") if margins[k] is not None]
    if result["access_component"] in ("palm", "table") and margins["access"] is not None:
        terms.append(margins["access"] / p["sigma_pose"])
    result.update(state=state, reason=reason, score=float(min(terms)) if terms else None)
    return result

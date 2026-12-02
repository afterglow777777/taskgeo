"""Contract v2.1 certificate (2026-10-12), revised after the physics_v2 validation.

certify.py (v2) is kept unchanged so earlier runs stay reproducible. Changes:

1. access:start_inside -- the hand already intersects the object at the sweep
   start pose; it is a separate reason (the nominal approach does not exist).
2. Push m_line uses the load-bearing footprint: patch points whose gap to the
   tool face is <= load_gap. load_gap is calibrated so the geometric footprint
   matches the simulator's contact footprint (physics_v2 CONTACT_FOOTPRINT.md),
   never against task success.
3. Press friction and CoP follow the actual executor: the wrist is a stiff
   lateral position servo, so the fingertip acts as a frictional fixture point.
   A press is statically valid iff some lateral contact force f exists with
     (a) the finger force inside the contact friction cone (no fingertip slip),
     (b) |f| <= mu_s (mg + F*)  (object does not slide on the support),
     (c) support CoP = (mg com + F* c + h f) / (mg + F*) inside the support hull.
   m_fric = max_f of the smallest normalised slack of (a), (b)   [dimensionless, like mu - tan]
   m_cop  = max_f of the CoP inside-distance subject to (a), (b), minus sigma_pose  [m]
   Both are small linear programs (polyhedral cones, K facets, inner approximation).
4. Score: the finger's own clearance beyond the 1.5 mm border is a gate only;
   palm/table clearance and the task margins enter the min score.
5. cells (>= 4 contact cells) and edge (pressure centre inside the patch hull) are
   recorded but no longer gate: the stiff-wrist LP models the finger as a point force,
   and push rotation is decided by m_line on the load-bearing footprint.
"""
import numpy as np
from scipy.optimize import linprog

from .certify import ray_to_hull
from .sweep import sweep
from .tools import UP, hull_edge_margin, load_collision_source, unit

PARAMS_V21 = dict(mu=.4, mu_support=.4, sigma_pose=.001, sigma_mu=.1, contact_band=.0012,
                  edge_allowance=.0005, cell=.002, min_cells=4, force_ratio=2.,
                  # Load-bearing gap: calibrated on even-numbered public objects so the
                  # geometric footprint width matches Isaac's contact manifold (median
                  # ratio 0.985 push / 1.000 both tasks), checked on odd objects (0.99);
                  # physics_v2/runs/phys003/CONTACT_FOOTPRINT.md. Never fitted to success.
                  load_gap=.0007,
                  cone_facets=16)
REASON_ORDER = ("access", "cells", "friction", "edge", "line", "tip", "cop")
VERSION = "contract_v2.1"


def _patch(query, scene, tcp_stop, p):
    face = query.tool.face
    local = (scene.points - tcp_stop) @ query.rotation
    triangles = face.triangles.reshape(-1, 3)
    pad = p["contact_band"] + p["sigma_pose"]
    near = np.all((local >= triangles.min(0) - pad) & (local <= triangles.max(0) + pad), axis=1)
    idx = np.flatnonzero(near)
    if not len(idx):
        return idx, None, None, None
    gap = load_collision_source().surface_distance(local[idx], triangles, np.arange(len(triangles)).reshape(-1, 3))
    inside = face.projected_inside(local[idx], p["edge_allowance"])
    opposition = -(scene.normals[idx] @ query.rotation) @ face.normal
    keep = inside & (gap <= p["contact_band"]) & (opposition > 0)
    uv = (local[idx[keep]] - face.center) @ np.column_stack((face.u, face.v))
    weight = np.exp(-(gap[keep] / p["contact_band"])**2) * opposition[keep]
    return idx[keep], uv, weight, gap[keep]


def _tangents(n, k):
    a = np.array([1., 0., 0.]) if abs(n[0]) < .9 else np.array([0., 1., 0.])
    t1 = unit(np.cross(n, a)); t2 = np.cross(n, t1)
    ang = 2 * np.pi * np.arange(k) / k
    return np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2


def press_equilibrium(normal, contact, com, table_z, hull, p):
    """Static equilibrium LPs for a stiff-wrist press. Units: mg = 1, F* = rho."""
    k = int(p["cone_facets"]); rho = float(p["force_ratio"])
    mu_c = p["mu"] * np.cos(np.pi / k); mu_s = p["mu_support"] * np.cos(np.pi / k)
    n = unit(normal); F = rho; N = 1. + rho
    rows, rhs = [], []
    for t in _tangents(n, k):            # F_obj=(fx,fy,-F); F_obj.t <= mu_c * F_obj.(-n)
        rows.append([t[0] + mu_c * n[0], t[1] + mu_c * n[1]]); rhs.append(F * t[2] + mu_c * F * n[2])
    for a in 2 * np.pi * np.arange(k) / k:  # |f| <= mu_s N  (support no-slide)
        rows.append([np.cos(a), np.sin(a)]); rhs.append(mu_s * N)
    A, b = np.asarray(rows), np.asarray(rhs)
    bound = [(-3 * N, 3 * N)] * 2
    # (1) force feasibility: maximise s with A f + s F <= b
    r1 = linprog([0., 0., -1.], A_ub=np.column_stack((A, np.full(len(A), F))), b_ub=b,
                 bounds=bound + [(None, 1.)], method="highs")
    m_fric = float(-r1.fun) if r1.status == 0 else None
    m_cop = None
    if hull is not None and m_fric is not None and m_fric >= 0:
        eq = hull.equations
        if np.any(eq[:, :2] @ com[:2] + eq[:, 2] > 1e-12):
            return m_fric, None, "com_outside_support"
        h = float(contact[2] - table_z)
        base = (com[:2] + F * contact[:2]) / N
        cop_rows = np.column_stack((eq[:, :2] * h / N, np.ones(len(eq))))
        cop_rhs = -eq[:, 2] - eq[:, :2] @ base
        # t is unbounded below, so this LP is always feasible once (a),(b) are: a negative
        # optimum is the best achievable (signed) CoP distance, i.e. the press tips.
        r2 = linprog([0., 0., -1.], A_ub=np.vstack((np.column_stack((A, np.zeros(len(A)))), cop_rows)),
                     b_ub=np.r_[b, cop_rhs], bounds=bound + [(None, 1.)], method="highs")
        m_cop = float(-r2.fun) - p["sigma_pose"] if r2.status == 0 else None
    return m_fric, m_cop, None


def certify_v21(query, scene, p=PARAMS_V21):
    sw = sweep(query, scene)
    margins = dict.fromkeys(REASON_ORDER)
    diag = {}
    result = dict(version=VERSION, query=query.as_dict(), sweep=sw, margins=margins, diagnostics=diag,
                  state=None, reason=None, score=None, n_contact=0, tcp_stop=None, contact_center=None)
    if sw["s_tool"] is None:
        result.update(state="invalid", reason="no_tool_contact")
        return result
    s = sw["s_tool"]
    start_inside = s <= 1e-6 or (sw["s_nontool"] is not None and sw["s_nontool"] <= 1e-6
                                 and str(sw.get("nontool_source", "")).startswith("initial"))
    others = [(x, c) for x, c in ((sw["s_nontool"], sw["nontool_component"]), (sw["s_table"], "table")) if x is not None]
    first_other = min(others, default=(sw["search_m"], None))
    margins["access"] = first_other[0] - s - p["sigma_pose"]
    access_component = "start_inside" if start_inside else first_other[1]
    if start_inside:
        margins["access"] = -p["sigma_pose"]

    tcp_stop = query.tcp + query.direction * (s - query.approach_m)
    result["tcp_stop"] = tcp_stop.tolist()
    idx, uv, weight, gap = _patch(query, scene, tcp_stop, p)
    result["n_contact"] = int(len(idx))
    if not len(idx):
        margins["cells"] = -float(p["min_cells"])
    else:
        margins["cells"] = float(len(np.unique(np.floor(uv / p["cell"]).astype(np.int64), axis=0)) - p["min_cells"])
        normal_world = unit(weight @ scene.normals[idx])
        aligned = float(-(normal_world @ query.rotation) @ query.tool.face.normal)
        fric_v2 = (p["mu"] - np.sqrt(max(1 - aligned**2, 0.)) / aligned) if aligned > 1e-8 else -p["mu"]
        hull = hull_edge_margin(uv, uv.mean(0))
        margins["edge"] = -p["sigma_pose"] if hull is None else hull[0] - p["sigma_pose"]
        c = scene.points[idx].mean(0)
        result["contact_center"] = c.tolist()
        if query.task == "push":
            margins["friction"] = fric_v2
            lateral = unit(np.cross(UP, query.direction))
            loaded = gap <= max(p["load_gap"], float(gap.min()) + 1e-4)   # never empty
            lat = scene.points[idx[loaded]] @ lateral
            e = float(scene.com @ lateral)
            margins["line"] = min(e - lat.min(), lat.max() - e) - p["sigma_pose"]
            all_lat = scene.points[idx] @ lateral
            diag["line_v2_band"] = min(e - all_lat.min(), all_lat.max() - e) - p["sigma_pose"]
            diag["loaded_points"] = int(loaded.sum())
            if scene.support_hull is not None:
                lead = ray_to_hull(scene.support_hull, scene.com[:2], unit(query.direction[:2]))
                if lead is not None:
                    margins["tip"] = lead - p["mu_support"] * (c[2] - scene.table_z) - p["sigma_pose"]
        else:
            diag["friction_v2"] = fric_v2
            m_fric, m_cop, note = press_equilibrium(normal_world, c, scene.com, scene.table_z, scene.support_hull, p)
            margins["friction"], margins["cop"] = m_fric, m_cop
            if note:
                diag["press_note"] = note
            if scene.support_hull is not None:
                eq = scene.support_hull.equations; rho = p["force_ratio"]
                total = (scene.com[:2] + rho * c[:2]) / (1 + rho)
                diag["cop_v2"] = float(-np.max(eq[:, :2] @ total + eq[:, 2])) - p["sigma_pose"]

    # cells and edge are recorded but are not gates in v2.1: with a stiff wrist the press LP
    # already treats the finger force as a point force at the contact (a patch could only add
    # moment capacity), and push rotation is decided by m_line on the load-bearing footprint.
    # An empty patch still blocks certification (no contact normal can be estimated).
    required = ["access", "friction"] + (["line", "tip"] if query.task == "push" else ["cop"])
    negative = [k for k in REASON_ORDER if k in required and margins[k] is not None and margins[k] < 0]
    if negative and negative[0] == "access":
        state, reason = "invalid", f"access:{access_component}"
    elif not len(idx):
        state, reason = "invalid", "no_patch"
    elif negative:
        state, reason = "invalid", negative[0]
    elif any(margins[k] is None for k in required):
        state, reason = "unknown", "missing:" + ",".join(k for k in required if margins[k] is None)
    else:
        state, reason = "valid", None
    scale = dict(friction=p["sigma_mu"], edge=p["sigma_pose"], line=p["sigma_pose"],
                 tip=p["sigma_pose"], cop=p["sigma_pose"], access=p["sigma_pose"])
    terms = [margins[k] / scale[k] for k in required if k not in ("cells", "access") and margins[k] is not None]
    if access_component in ("palm", "table") and margins["access"] is not None:
        terms.append(margins["access"] / scale["access"])
    result.update(state=state, reason=reason, score=float(min(terms)) if terms else None,
                  access_component=access_component)
    return result

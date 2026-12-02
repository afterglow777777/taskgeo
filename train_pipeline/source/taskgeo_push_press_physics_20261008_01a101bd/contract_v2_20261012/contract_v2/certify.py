"""Contract v2 certificate: one access rule and physically derived task margins.

All margins are signed lengths (m) or friction-coefficient differences; any
known negative margin makes the query invalid. See CONTRACT_V2.md section 3.
"""
import numpy as np

from .sweep import sweep
from .tools import UP, hull_edge_margin, load_collision_source, unit

PARAMS = dict(mu=.4, mu_support=.4, sigma_pose=.001, sigma_mu=.1, contact_band=.0012,
              edge_allowance=.0005, cell=.002, min_cells=4, force_ratio=2.)
REASON_ORDER = ("access", "cells", "friction", "edge", "line", "tip", "cop")


def ray_to_hull(hull, origin, direction):
    """Distance from an interior point along a planar unit direction to the hull boundary."""
    eq = hull.equations                      # n.x + off <= 0 inside, n outward
    if np.any(eq[:, :2] @ origin + eq[:, 2] > 1e-12):
        return None                          # COM projection outside support: not statically stable
    rate = eq[:, :2] @ direction
    ahead = rate > 1e-12
    if not ahead.any():
        return None
    return float(np.min(-(eq[ahead, :2] @ origin + eq[ahead, 2]) / rate[ahead]))


def contact_patch(query, scene, tcp_stop, p=PARAMS):
    face = query.tool.face
    local = (scene.points - tcp_stop) @ query.rotation
    triangles = face.triangles.reshape(-1, 3)
    pad = p["contact_band"] + p["sigma_pose"]
    near = np.all((local >= triangles.min(0) - pad) & (local <= triangles.max(0) + pad), axis=1)
    idx = np.flatnonzero(near)
    if not len(idx):
        return idx, None, None
    pc = load_collision_source()
    distance = pc.surface_distance(local[idx], triangles, np.arange(len(triangles)).reshape(-1, 3))
    inside = face.projected_inside(local[idx], p["edge_allowance"])
    opposition = -(scene.normals[idx] @ query.rotation) @ face.normal
    keep = inside & (distance <= p["contact_band"]) & (opposition > 0)
    uv = (local[idx[keep]] - face.center) @ np.column_stack((face.u, face.v))
    # Pressure proxy: closer and more opposed samples carry more of the normal load.
    weight = np.exp(-(distance[keep] / p["contact_band"])**2) * opposition[keep]
    return idx[keep], uv, weight


def certify(query, scene, p=PARAMS):
    sw = sweep(query, scene)
    margins = dict.fromkeys(("access", "cells", "friction", "edge", "line", "tip", "cop"))
    result = dict(query=query.as_dict(), sweep=sw, margins=margins, state=None, reason=None,
                  score=None, n_contact=0, coverage=None, tcp_stop=None, contact_center=None)
    if sw["s_tool"] is None:
        result.update(state="invalid", reason="no_tool_contact")
        return result
    s = sw["s_tool"]
    others = [(sw["s_nontool"], sw["nontool_component"]), (sw["s_table"], "table")]
    others = [(x, c) for x, c in others if x is not None]
    first_other = min(others, default=(sw["search_m"], None))
    margins["access"] = first_other[0] - s - p["sigma_pose"]
    access_component = first_other[1]

    tcp_stop = query.tcp + query.direction * (s - query.approach_m)
    result["tcp_stop"] = tcp_stop.tolist()
    idx, uv, weight = contact_patch(query, scene, tcp_stop, p)
    result["n_contact"] = int(len(idx))
    if not len(idx):
        margins["cells"] = -float(p["min_cells"])
    else:
        cells = len(np.unique(np.floor(uv / p["cell"]).astype(np.int64), axis=0))
        margins["cells"] = float(cells - p["min_cells"])
        # Resultant contact normal = pressure-weighted mean outward normal of the patch.
        resultant = unit(weight @ scene.normals[idx]) @ query.rotation
        aligned = float(-resultant @ query.tool.face.normal)
        margins["friction"] = (p["mu"] - np.sqrt(max(1 - aligned**2, 0.)) / aligned) if aligned > 1e-8 else -p["mu"]
        hull = hull_edge_margin(uv, uv.mean(0))
        margins["edge"] = -p["sigma_pose"] if hull is None else hull[0] - p["sigma_pose"]
        if hull is not None:   # recorded only; v2 has no coverage gate
            tri = query.tool.face.triangles
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()
            result["coverage"] = float(hull[1] / area)
        c = scene.points[idx].mean(0)
        result["contact_center"] = c.tolist()
        com_xy, c_xy = scene.com[:2], c[:2]
        if query.task == "push":
            lateral = unit(np.cross(UP, query.direction))
            lat = scene.points[idx] @ lateral
            e = float(scene.com @ lateral)
            margins["line"] = min(e - lat.min(), lat.max() - e) - p["sigma_pose"]
            if scene.support_hull is not None:
                lead = ray_to_hull(scene.support_hull, com_xy, unit(query.direction[:2]))
                if lead is not None:
                    margins["tip"] = lead - p["mu_support"] * (c[2] - scene.table_z) - p["sigma_pose"]
        elif query.task == "press" and scene.support_hull is not None:
            rho = p["force_ratio"]
            total = (com_xy + rho * c_xy) / (1 + rho)
            if not np.any(scene.support_hull.equations[:, :2] @ com_xy + scene.support_hull.equations[:, 2] > 1e-12):
                margins["cop"] = float(-np.max(scene.support_hull.equations[:, :2] @ total
                                               + scene.support_hull.equations[:, 2])) - p["sigma_pose"]

    required = ["access", "cells", "friction", "edge"] + (["line", "tip"] if query.task == "push" else ["cop"])
    negative = [k for k in REASON_ORDER if k in required and margins[k] is not None and margins[k] < 0]
    if negative:
        state, reason = "invalid", negative[0]
        if reason == "access":
            reason = f"access:{access_component}"
        if reason == "cells" and not len(idx):
            reason = "cells:no_patch"
    elif any(margins[k] is None for k in required):
        state, reason = "unknown", "missing:" + ",".join(k for k in required if margins[k] is None)
    else:
        state, reason = "valid", None
    scale = dict(access=p["sigma_pose"], friction=p["sigma_mu"], edge=p["sigma_pose"],
                 line=p["sigma_pose"], tip=p["sigma_pose"], cop=p["sigma_pose"])
    terms = [margins[k] / scale[k] for k in required if k != "cells" and margins[k] is not None]
    result.update(state=state, reason=reason, score=float(min(terms)) if terms else None,
                  access_component=access_component)
    return result

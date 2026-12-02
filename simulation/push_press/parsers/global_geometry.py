"""Shared complete-observation global quantities, never network features.

The user-approved segmentation is the largest 3-mm, 26-neighbor raw
foreground component plus near-table raw points associated within 3 mm.
No GT segmentation, clean cloud, object COM or support-mask field is accepted.
Its COM/hull are computable visible estimates, not complete physical proofs.
Missing geometry, noise and near-table association can change either sign.
"""
from itertools import product
import numpy as np
from scipy.spatial import cKDTree, ConvexHull
from scipy.spatial.qhull import QhullError
from .frozen import nomination, contract, pressure_lp


def validate_observation(observation):
    if set(observation) != {"points_world", "view_dir_world"}:
        raise ValueError("only full raw points_world and view_dir_world are accepted")
    points = np.asarray(observation["points_world"], float)
    view = np.asarray(observation["view_dir_world"], float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("finite, nonempty raw Nx3 points required")
    if view.shape != (3,) or not np.isfinite(view).all() or not np.isclose(np.linalg.norm(view), 1., atol=1e-6):
        raise ValueError("finite unit camera view required")
    return points, view


def observation_global(observation, table_z):
    points, _ = validate_observation(observation)
    if not np.isfinite(table_z):
        raise ValueError("known table plane required")
    config = nomination().CONFIG
    voxel = config["site_voxel_m"]
    foreground = np.flatnonzero(points[:, 2] > table_z + config["table_point_exclusion_m"])
    out = dict(com=None, support_hull=None, object_indices=np.empty(0, np.int64),
               support_indices=np.empty(0, np.int64), note="no_raw_foreground",
               source="shared_raw_cluster_and_near_table_association",
               evidence_scope="visible_COM_and_associated_support_estimates_not_true_mass_COM_or_full_support")
    if not len(foreground):
        return out
    cells = {}
    for index, key in zip(foreground, np.floor(points[foreground] / voxel).astype(np.int64)):
        cells.setdefault(tuple(key), []).append(int(index))
    unseen, groups = set(cells), []
    offsets = [d for d in product((-1, 0, 1), repeat=3) if d != (0, 0, 0)]
    while unseen:
        first = min(unseen)
        todo, group = [first], []
        unseen.remove(first)
        while todo:
            key = todo.pop()
            group.extend(cells[key])
            for delta in offsets:
                neighbor = tuple(a + b for a, b in zip(key, delta))
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    todo.append(neighbor)
        groups.append((len(group), first, sorted(group)))
    foreground = np.asarray(sorted(groups, key=lambda row: (-row[0], row[1]))[0][2], np.int64)
    # Exact prior user decision, not GT support_mask and not the whole tray hull.
    near = np.flatnonzero(np.abs(points[:, 2] - table_z) <= .0015)
    dist = cKDTree(points[foreground]).query(points[near], k=1)[0] if len(near) else np.empty(0)
    support = near[dist <= voxel]
    obj = np.union1d(foreground, support)
    hull, note = None, "insufficient_observed_support"
    xy = np.unique(points[support, :2], axis=0)
    if len(xy) >= 3:
        try:
            hull = ConvexHull(xy)
            note = None
        except QhullError:
            pass
    out.update(com=points[obj].mean(0), support_hull=hull, object_indices=obj,
               support_indices=support, note=note)
    return out


def _evidence(context,margins,known,note=None,**extra):
    complete=context.get("source")=="upperbound_only_complete_geometry"
    # LP1's force-cone slack is independent of COM/hull (v22.1 lines103-118).
    # Only complete-GT support/COM can participate in existing tip/CoP hard
    # rules. Observed finite values, including positives, are estimates only.
    hard=[k for k in margins if k=="equilibrium_friction" or complete]
    return dict(margins=margins,known=known,note=note,hard_margin_names=hard,
                evidence_source=context.get("source","unlabelled_global_estimate"),
                is_estimate=not complete,positive_estimate_is_stability_proof=False,**extra)


def global_push(query, contact_world, context):
    """Leading-edge tipping only. No COM-line/yaw condition exists here."""
    com, hull = context.get("com"), context.get("support_hull")
    if com is None or hull is None or contact_world is None:
        return _evidence(context,{"tip": None},False,context.get("note") or "global_unobserved")
    equations = np.asarray(hull.equations)
    signed = -(equations[:, :2] @ np.asarray(com)[:2] + equations[:, 2])
    if signed.min() < -1e-12:
        return _evidence(context,{"tip": float(signed.min())},True,"computed_com_outside_support")
    d = np.asarray(query.direction, float)[:2]
    d /= np.linalg.norm(d)
    lead = contract("certify").ray_to_hull(hull, np.asarray(com)[:2], d)
    if lead is None:
        return _evidence(context,{"tip": None},False,"leading_edge_unknown")
    p = pressure_lp().PARAMS_V22
    margin = float(lead - p["mu_support"] * (np.asarray(contact_world)[2] - query.table_z) - p["sigma_pose"])
    return _evidence(context,{"tip": margin},True)


def global_press(query, load_points_world, load_normals_world, context):
    """Literal v22.1 LP, with observation CoP estimates kept as ranking only."""
    lp = pressure_lp()
    com, hull = context.get("com"), context.get("support_hull")
    points = np.asarray(load_points_world, float).reshape(-1, 3)
    normals = np.asarray(load_normals_world, float).reshape(-1, 3)
    if com is None or hull is None or not len(points):
        return _evidence(context,{"equilibrium_friction": None, "cop": None},False,
                         context.get("note") or "global_unobserved")
    signed = -(hull.equations[:, :2] @ np.asarray(com)[:2] + hull.equations[:, 2])
    if signed.min() < -1e-12:
        return _evidence(context,{"equilibrium_friction": None, "cop": float(signed.min())},
                         False,"computed_com_outside_support")
    index = lp.farthest_contact_indices(points, normals, lp.PARAMS_V22["max_load_points"])
    friction, cop, note = lp.press_equilibrium_multi(points[index], normals[index], com,
                                                   query.table_z, hull, lp.PARAMS_V22)
    return _evidence(context,{"equilibrium_friction": friction, "cop": cop},
                     friction is not None and cop is not None,note,load_point_count=len(index))

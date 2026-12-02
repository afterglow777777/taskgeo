"""Mode 2 replaces only task seed/protection/contact geometry, never frozen files."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import (AREA_MIN_M2, CELL_M, CONTACT_TOLERANCE_M, MU,
                       TOOL_BORDER_M, load_tip_geometry, support_from_heightmap)
from .reference import load_generator, source_settings
from .pgi_geometry import JAW_M

CONTACT_RADIUS_M = .0025
CORE_RADIUS_M = .005
BLOCKER_MARGIN_M = .0005
APPROACH_M = .05
OPERATORS = ("carve_contact", "bump_contact", "groove_contact", "tilt_contact", "block_approach")
OPERATOR_STREAM = {"carve_contact": 0, "bump_contact": 1, "groove_contact": 2,
                   "tilt_contact": 3, "block_approach": 6}


def axis_sampling_plan():
    # These are dimensionless half-axis/full-pad ratios in the S1 source's
    # _seed_template_once B/C draws. Intersection keeps both sides inside
    # the inherited ranges; D7 allocates six strata to each side of 1.
    low = max(2 * .35, 2 * .4)
    high = min(2 * .9375, 2 * (13 / 12))
    return {"relative_half_axis_range": [low, high], "split": 1., "strata": 12,
            "partial_even_stratum": True, "certificate_rejection_sampling": False,
            "source": "S1 inverse_pipeline._seed_template_once B/C dimensionless ranges",
            "derivation": "intersection([2*.35,2*.9375],[2*.4,2*(13/12)])"}


def seed_template(cfg, rng, index, geometry=None):
    inv = load_generator()
    geometry = geometry or load_tip_geometry()
    old_cfg = deepcopy(cfg)
    old_cfg["sampling"]["task"] = "pinch"
    old_cfg["sampling"]["contact_core_v1"] = False
    original, old_gp, old_root, kind = inv._seed_template_once(old_cfg, rng, index)
    # The contact-core warp/rejection sampler would conflict with the exact
    # -z pole and D7's no certificate redraw. It is retained only in grasp.
    p0 = original.positive[0]
    ax = np.asarray(p0["axes"], float)
    front_xy = geometry.tool.face.triangles[..., :2].reshape(-1, 2)
    half = np.ptp(front_xy, axis=0) / 2
    plan = axis_sampling_plan()
    stratum = int(index) % plan["strata"]
    partial = stratum % 2 == 0
    rank = stratum // 2
    lo, hi = ((plan["relative_half_axis_range"][0], 1.) if partial
              else (1., plan["relative_half_axis_range"][1]))
    edges = np.linspace(np.log(lo), np.log(hi), plan["strata"] // 2 + 1)
    ratios = np.exp(rng.uniform(edges[rank], edges[rank + 1], size=2))
    scale = np.array([1., half[0] * ratios[0] / ax[1], half[1] * ratios[1] / ax[2]])
    # Right-handed cyclic permutation: old closing -> tool z, old y -> tool x.
    Q = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    pole = geometry.contact_point
    translation = pole + np.array([0., 0., ax[0]])
    solid = original.clone()
    for primitive in solid.positive + solid.negative:
        if primitive["kind"] != "superquadric":
            raise RuntimeError("Unwarped frozen seed acquired an unreviewed primitive")
        primitive["axes"] = (np.asarray(primitive["axes"]) * scale).tolist()
        primitive["center"] = (np.asarray(primitive["center"]) * scale @ Q.T + translation).tolist()
        primitive["R"] = Q.tolist()
    # Lateral rescaling changes the implicit field's dimensional prefactor.
    # Repeat the SAME deterministic seam-clearance construction as the
    # frozen seed, before Grower installs blend; this consumes no RNG and is
    # neither a pad-certificate redraw nor a distribution repair.
    required = float(cfg.get("growth", {}).get("blend_mm", inv.GrowthConfig().blend_mm)) / 1000 + 1e-7
    shrink_count = 0
    for rear in solid.positive[1:]:
        for _ in range(64):
            if float(inv.field_value(rear, pole[None])[0]) >= required: break
            rear["axes"][0] *= .85
            shrink_count += 1
        else: raise RuntimeError("Scaled rear seed lost the frozen smooth-union pole guard")
    root = np.asarray(old_root) * scale @ Q.T + translation
    gp = dict(R=np.eye(3), tcp=np.zeros(3), p1=pole.copy(), p2=pole.copy(),
              contact_point=pole.copy(), jaw_width_m=JAW_M, approach_ok=True,
              spec=old_gp["spec"], pregrasp_dist_m=APPROACH_M)
    if float(solid.value(root[None])[0]) >= 0:
        raise RuntimeError("Tip seed growth root is not interior")
    normal = inv.field_normal(solid, pole)
    if normal is None or not np.allclose(normal, [0., 0., -1.], rtol=0, atol=1e-12):
        raise RuntimeError("Tip pole lost the prescribed -z normal")
    return solid, gp, root, {"family": kind, "partial_contact_seed": bool(partial),
                            "side_half_axis_ratios": ratios.tolist(), "stratum": stratum,
                            "seed_axis_permutation": Q.tolist(), "warp_and_rejection": False,
                            "deterministic_frozen_seam_guard_shrinks": shrink_count,
                            "pole_m": pole.tolist(), "axis_sampling": plan}


def protect_region(geometry=None):
    inv = load_generator()
    geometry = geometry or load_tip_geometry()
    # The frozen growth guard uses finger_width/4 (5.25 mm for Panda).
    # The 2.5 mm contact ROLE radius is a separate label convention.
    spec = inv.rs.spec_from_config(source_settings()[0]["config"])
    contact_protection_radius = spec.finger_width_m / 4
    boxes = []
    for component in geometry.component_names:
        vertices, _ = geometry.tool.meshes[component]
        lo, hi = vertices.min(0), vertices.max(0)
        boxes.append(inv.rs.Box(tuple(lo), tuple(hi), "finger_" + component))
        pre = lo.copy(); pre[2] -= APPROACH_M
        boxes.append(inv.rs.Box(tuple(pre), tuple(hi), "approach_" + component))
    return inv.rs.ProtectEnvelope(tuple(boxes), (tuple(geometry.contact_point),), contact_protection_radius)


def classify_roles(points, gp, geometry=None):
    geometry = geometry or load_tip_geometry()
    local = (np.asarray(points) - gp["tcp"]) @ gp["R"]
    pole = geometry.contact_point
    roles = np.full(len(local), 4, np.int16)
    core = (np.linalg.norm(local[:, :2] - pole[:2], axis=1) <= CORE_RADIUS_M) & (local[:, 2] >= pole[2])
    roles[core] = 2
    roles[protect_region(geometry).mask(local, margin_m=BLOCKER_MARGIN_M)] = 3
    roles[np.linalg.norm(local - pole, axis=1) <= CONTACT_RADIUS_M] = 0
    return roles, local


def query_vector(gp, cfg):
    q = load_generator().query_vector(gp, cfg).copy()
    q[0], q[11] = JAW_M, 2.
    return q


def _column_solid(solid, geometry, gp):
    """Frozen lower-bound culling, adapted only to the tip's projected columns."""
    inv = load_generator()
    lo = geometry.tool.face.triangles.reshape(-1, 3).min(0)
    hi = geometry.tool.face.triangles.reshape(-1, 3).max(0)
    keep = []
    for primitive in solid.positive + solid.negative:
        kap = inv._field_lower_bound_factor(primitive)
        from solid_growth import bounds
        blo, bhi = bounds(primitive)
        corners = np.array([[a, b, c] for a in (blo[0], bhi[0]) for b in (blo[1], bhi[1])
                            for c in (blo[2], bhi[2])])
        local = (corners - gp["tcp"]) @ gp["R"]
        blo, bhi = local.min(0), local.max(0)
        gap = np.linalg.norm(np.maximum(np.maximum(lo[:2] - bhi[:2], blo[:2] - hi[:2]), 0.))
        noise = float(primitive.get("noise") or 0.) if solid.noise_scale > 0 else 0.
        keep.append(kap <= 0 or gap <= (2 * solid.blend + noise) / kap + 1e-4)
    n = len(solid.positive)
    out = solid.clone()
    out.positive = [p for p, yes in zip(solid.positive, keep[:n]) if yes]
    out.negative = [p for p, yes in zip(solid.negative, keep[n:]) if yes]
    return out


def field_heightmap(solid, gp, geometry=None):
    """Exact CSG first hits on 3x3 sub-rays; fixed 0.5 mm front cells."""
    geometry = geometry or load_tip_geometry()
    inv = load_generator()
    grid = geometry.front_grid(CELL_M)
    offsets = ((np.arange(3) + .5) / 3 - .5) * CELL_M
    shift = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), -1).reshape(-1, 2)
    xy = (grid["xy"][:, None] + shift).reshape(-1, 2)
    fz, owners = geometry.front_projection(xy)
    value = _column_solid(solid, geometry, gp)
    from solid_growth import bounds
    all_bounds = []
    for primitive in value.positive + value.negative:
        lo, hi = bounds(primitive)
        kappa = inv._field_lower_bound_factor(primitive)
        if kappa <= 0:
            raise ValueError("No frozen field-distance bound for this tip ray primitive")
        noise = float(primitive.get("noise") or 0.) if value.noise_scale > 0 else 0.
        # Same conservative material-bound dilation as the frozen pad-column
        # helper: smooth union bulges by blend/4, noise shifts the field by amp.
        dilate = (value.blend / 4 + noise) / kappa + 1e-5
        all_bounds.append((lo - dilate, hi + dilate))
    if not all_bounds:
        raise ValueError("Empty material in tip columns")
    world_corners = np.array([[x, y, z] for lo, hi in all_bounds
                             for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    local_corners = (world_corners - gp["tcp"]) @ gp["R"]
    start = max(float(local_corners[:, 2].min()) - .0004, float(np.nanmin(fz)) - APPROACH_M)
    end = float(local_corners[:, 2].max()) + .0004
    step = max(1e-4, float(gp["spec"].max_open_m) / 200.)
    hits = np.full(len(xy), np.nan)
    active = np.flatnonzero(owners.any(1))
    z = start
    while len(active) and z <= end:
        positions = np.c_[xy[active], np.full(len(active), z)]
        inside = value.value(positions @ gp["R"].T + gp["tcp"]) <= 0
        got = active[inside]
        if len(got):
            lo, hi = np.full(len(got), z - step), np.full(len(got), z)
            for _ in range(16):
                mid = (lo + hi) / 2
                inside_mid = value.value(np.c_[xy[got], mid] @ gp["R"].T + gp["tcp"]) <= 0
                hi = np.where(inside_mid, mid, hi); lo = np.where(inside_mid, lo, mid)
            hits[got] = (lo + hi) / 2
        active = active[~inside]
        z += step
    gaps = (hits - fz).reshape(-1, 9)
    chosen = np.argmin(np.where(np.isfinite(gaps), gaps, np.inf), axis=1)
    rows = np.arange(len(grid["xy"])) * 9 + chosen
    return {"side": -1, "h": -hits[rows], "y": xy[rows, 0], "z": xy[rows, 1],
            "front_z": fz[rows], "cell_m": CELL_M, "cell_yz_m": (CELL_M, CELL_M),
            "source": "exact_field", "saturated": False, "rays_per_cell": 9}


def sweep_check(points, gp, stop_m, geometry=None, solid=None):
    """Actual frozen finger surface samples swept through exact CSG; no palm/table.

    The protected boxes remain conservative growth guards. Treating their
    empty curved-tip corners as occupied hand material would falsely veto
    a plane supported by the real front, so they are not collision shapes.
    """
    if solid is None: raise ValueError("Exact-field sweep requires the actual solid")
    geometry = geometry or load_tip_geometry()
    local = (np.asarray(points) - gp["tcp"]) @ gp["R"]
    from scipy.spatial import cKDTree
    tree = cKDTree(local)
    blocked, clearance = False, np.inf
    if stop_m < -APPROACH_M: return True, 0.
    n = max(1, int(np.ceil((APPROACH_M + stop_m) / CELL_M)))
    travel = np.linspace(-APPROACH_M, float(stop_m), n + 1)
    for _, samples, is_tool in geometry.finger_surface_samples():
        samples = samples[~is_tool]
        if not len(samples): continue
        for offset in travel:
            swept = samples + np.array([0., 0., offset])
            inside = solid.value(swept @ gp["R"].T + gp["tcp"]) < 0
            if inside.any():
                blocked, clearance = True, 0.
                break
            if len(local): clearance = min(clearance, float(tree.query(swept, k=1)[0].min()))
        if blocked: break
    return bool(blocked), None if not np.isfinite(clearance) else float(clearance)


def tip_certificate(solid, gp, cfg, points, geometry=None):
    geometry = geometry or load_tip_geometry()
    inv = load_generator()
    crit = replace(inv.rs.criteria_from_config(cfg), mu=MU, contact_tolerance_m=CONTACT_TOLERANCE_M,
                   area_min_m2=AREA_MIN_M2, pad_cell_m=CELL_M)
    hm = field_heightmap(solid, gp, geometry)
    support = support_from_heightmap(hm, inv.gm, crit)
    stop = support["contact_gap_m"]
    blocked, clearance = sweep_check(points, gp, stop or 0., geometry, solid)
    area, angle = support["area_m2"], support["normal_angle_deg"]
    reasons = []
    if blocked: reasons.append("sweep_blocked")
    if area < AREA_MIN_M2: reasons.append("support_insufficient")
    if angle is not None and angle > np.degrees(np.arctan(MU)): reasons.append("normal_outside_cone")
    if stop is None: reasons.append("face_unobserved")
    state = "invalid" if reasons else "valid"
    normal = inv.field_normal(solid, np.asarray(gp["contact_point"]))
    pole_mu = None if normal is None else float(MU - np.linalg.norm(normal - np.dot(normal, gp["R"][:, 2]) * gp["R"][:, 2]) / max(abs(np.dot(normal, gp["R"][:, 2])), 1e-15))
    margins = {"m_mu": None if angle is None else float(MU - np.tan(np.radians(angle))),
               "m_support": float(area / AREA_MIN_M2 - 1), "m_clearance": clearance}
    return {"state": state, "geometric_state": state, "reasons": reasons,
            "contact_model": "tip_front_pad_support_v1", "support": support,
            "margins": margins, "pole_mu_margin": pole_mu, "stop_m": stop,
            "load_state": "unknown", "width_state": "unknown",
            "scope": "local tip projected union; exact CSG first hits; frozen triangle/edge finger surface samples swept at 0.5mm; no global load"}


def damage(solid, gp, mode, rng, geometry=None, *, placement="nominated", anchor_solid=None,
           radius_m=None, anchor=None, outward_fraction=0.):
    geometry = geometry or load_tip_geometry()
    inv = load_generator()
    R = np.asarray(gp["R"])
    edit = dict(gp, R=np.column_stack((R[:, 2], R[:, 1], -R[:, 0])))
    edit["p1"] = edit["p2"] = np.asarray(gp["contact_point"])
    if placement == "valid_control" and anchor is None:
        seed = anchor_solid or solid
        from solid_growth import bounds
        lo, hi = bounds(seed.positive[0])
        origin = (lo + hi) / 2
        anchor = inv._surface_hit(seed, origin, R[:, 2], .08)
        if anchor is None:
            raise ValueError("No material-side control surface within original 80 mm search")
    result, params = inv.damage(solid, edit, mode, rng, placement=placement,
                                anchor_solid=anchor_solid, radius_m=radius_m,
                                anchor=anchor, outward_fraction=outward_fraction)
    if mode == "block_approach":
        # Preserve the frozen random reach/radius draw, replace only the
        # task corridor direction (the old editor has a grasp-axis corridor).
        p = result.positive[-1]
        a = np.asarray(p["a"]); b = np.asarray(p["b"])
        old_origin = a if placement == "valid_control" else np.asarray(gp["tcp"])
        reach = float(np.linalg.norm(b - old_origin))
        p["b"] = (a + R[:, 2] * reach * (1 if placement == "valid_control" else -1)).tolist()
        params["add"][-1] = deepcopy(p)
    return result, params


def perturbed_queries(gp, count, seed, geometry=None):
    """Original bounded pose perturbations; the closed 2 mm jaw stays fixed."""
    geometry = geometry or load_tip_geometry()
    selected = []
    for kind, amount, old in load_generator().perturbed_queries(gp, count + 2, seed):
        if kind == "jaw": continue
        q = dict(old, jaw_width_m=JAW_M)
        q["contact_point"] = q["tcp"] + q["R"] @ geometry.contact_point
        q["p1"] = q["p2"] = q["contact_point"].copy()
        selected.append((kind, amount, q))
        if len(selected) == count: break
    if len(selected) != count:
        raise RuntimeError("Frozen query list did not supply the declared count")
    return selected

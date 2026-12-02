"""Contract-v2 candidate nomination, start-pose prequalification and observed stop.

ONE module for data generation (generate.py) and the v2 inference planner, which
must import it unchanged:

    from nominate import nominate, prequalify, observed_stop

Inputs are the observed cloud, the camera view direction and the known table
plane only (no hidden geometry). Kept from the frozen sampler
(mixed_r310_joint96_demo_v1/push_fresh_v3/sampler.py): 3mm site voxels,
24-neighbour PCA normals oriented to the camera, table point exclusion 2mm,
push sites >= 15mm high with |n_z| <= .70, press sites with n_z >= .50,
64 candidates per task with site+pose farthest-point thinning.

Contract v2 rules (revision r3, 2026-10-12):
  * push: roll 0 (contract_v2 'D_push_roll0'); horizontal direction d.
    Friction-cone screen (the parser's own constraint): a (site, d) pair is
    kept only if the angle between the horizontal part of -n_PCA and d is
    <= atan(mu) + 10 deg = 21.8 + 10 = 31.8 deg (mu = 0.4; 10 deg allows for
    the PCA normal estimation error), and n.d < 0.
      - direction=None (data generation, and inference without a task
        direction): each site gets one alpha from {0, +-10, +-20, +-30} deg,
        d = Rz(alpha)(-n_xy), by a fixed-seed balanced draw (a fresh
        permutation per block of 7 sites);
      - direction=d* (inference with the protocol's task direction): d = d*,
        sites kept by the same friction-cone screen.
  * press: fingertips down, yaw 0 / 90 ('B_press_down').
  * prequalification for BOTH tasks at the approach start pose
    (tcp - d*approach): observed_pregrasp's intrusion rule (reject if >= 3
    observed points lie inside a hand mesh deeper than 1mm) and the contract
    v2 table rule (every hand vertex at or above the table: clearance >= 0;
    the frozen pregrasp allowed 1mm).
  * all candidates are prequalified first, then thinned to the budget by
    farthest-point coverage of site + pose, STRATIFIED by pose class (push:
    alpha in sector mode, press: yaw) with equal quotas, so that farthest-point
    selection cannot favour the extreme poses (+-60 deg).
"""
import numpy as np
from scipy.spatial import cKDTree

CONFIG = dict(schema='visible_pca_contract_v2_r3', source_schema='visible_pca_prequalified_roll64_v3',
              max_candidates_per_task=64, normal_neighbors=24, minimum_normal_neighbors=8,
              site_voxel_m=.003, table_point_exclusion_m=.002, minimum_push_site_height_m=.015,
              maximum_push_abs_normal_z=.70, minimum_press_normal_z=.50,
              press_yaws_deg=(0., 90.), push_alpha_deg=(-30., -20., -10., 0., 10., 20., 30.),
              mu=.4, normal_error_deg=10.,
              push_friction_limit_deg=float(np.degrees(np.arctan(.4)))+10.,   # 31.8 deg
              direction_seed=20261012, coverage_pose_weight_m=.003,
              prequal=dict(table_clearance_min_m=0., intrusion_depth_m=.001, intrusion_min_points=3))


def spread_indices(points, count, start_scores):
    """Deterministic maximum-distance coverage (verbatim from the frozen sampler)."""
    points = np.asarray(points, float)
    if not len(points):
        return []
    first = int(np.argmax(start_scores))
    chosen = [first]
    distance = np.sum((points-points[first])**2, axis=1)
    distance[first] = -np.inf
    for _ in range(min(int(count), len(points))-1):
        nxt = int(np.argmax(distance))
        chosen.append(nxt)
        distance = np.minimum(distance, np.sum((points-points[nxt])**2, axis=1))
        distance[chosen] = -np.inf
    return chosen


def allocate(budget, sizes):
    """Equal quotas per class (sorted keys), capped by class size, leftovers redistributed."""
    quota = {k: 0 for k in sorted(sizes)}
    remaining = int(budget)
    open_ = [k for k in sorted(sizes) if sizes[k] > 0]
    while remaining > 0 and open_:
        share = max(remaining // len(open_), 1)
        for k in list(open_):
            take = min(share, sizes[k]-quota[k], remaining)
            quota[k] += take
            remaining -= take
            if quota[k] >= sizes[k]:
                open_.remove(k)
            if remaining == 0:
                break
    return quota


def stratified_spread(classes, features, scores, budget):
    """Farthest-point coverage with ONE distance field over all candidates and equal class quotas.

    Starts at the highest score; each next pick comes from the most under-filled
    class and is that class's candidate farthest from everything chosen so far,
    so classes stay balanced while sites stay spread (a site is reused in another
    class only once the spacing reaches the pose weight).
    """
    classes = list(classes)
    if len(classes) <= budget:
        return list(range(len(classes)))
    if all(c is None for c in classes):
        return spread_indices(features, budget, scores)
    features = np.asarray(features, float)
    keys = sorted(set(classes))
    cls = np.array([keys.index(c) for c in classes])
    quota = allocate(budget, {k: classes.count(k) for k in keys})
    q = np.array([quota[k] for k in keys])
    count = np.zeros(len(keys), int)
    first = int(np.argmax(scores))
    chosen = [first]
    count[cls[first]] += 1
    dist = np.sum((features-features[first])**2, axis=1)
    dist[first] = -np.inf
    while len(chosen) < budget:
        open_ = np.flatnonzero(count < q)
        k = open_[np.argmin(count[open_]/q[open_])]
        candidates = np.flatnonzero((cls == k) & np.isfinite(dist))
        i = int(candidates[np.argmax(dist[candidates])])
        chosen.append(i)
        count[k] += 1
        dist = np.minimum(dist, np.sum((features-features[i])**2, axis=1))
        dist[chosen] = -np.inf
    return chosen


def balanced_alphas(count, seed=CONFIG['direction_seed'], alphas=CONFIG['push_alpha_deg']):
    """Fixed-seed balanced draw: every block of len(alphas) sites receives each alpha once."""
    rng = np.random.default_rng(seed)
    blocks = -(-int(count) // len(alphas))
    return np.concatenate([np.asarray(alphas)[rng.permutation(len(alphas))] for _ in range(blocks)])[:int(count)] \
        if count else np.zeros(0)


def rotate_xy(vector, degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([c*vector[0]-s*vector[1], s*vector[0]+c*vector[1], 0.])


def push_reference(normal):
    """-n_xy, the alpha = 0 push direction of a site with outward normal `normal`."""
    base = -np.array([normal[0], normal[1], 0.])
    return base/np.linalg.norm(base)


def signed_angle_deg(a, b):
    return float(np.degrees(np.arctan2(a[0]*b[1]-a[1]*b[0], a[0]*b[0]+a[1]*b[1])))


def friction_admissible(normal, d):
    """Friction-cone screen: angle(horizontal -n, d) <= atan(mu) + normal error, and n.d < 0."""
    return (abs(signed_angle_deg(push_reference(normal), d)) <= CONFIG['push_friction_limit_deg']+1e-9
            and float(np.dot(normal, d)) < 0)


def push_direction(normal, alpha_deg):
    d = rotate_xy(push_reference(normal), alpha_deg)
    return d if friction_admissible(normal, d) else None


def table_clearance(query):
    """Lowest hand vertex above the known table at the approach start pose (pose + table only)."""
    origin = query.tcp-query.direction*query.approach_m
    return float(min(np.min((v@query.rotation.T+origin)[:, 2]) for v, _ in query.tool.meshes.values())-query.table_z)


def visible_sites(points, view, table_z):
    points = np.asarray(points, np.float64)
    view = np.asarray(view, np.float64).reshape(3)
    view = view/np.linalg.norm(view)
    eligible = np.flatnonzero(points[:, 2] > float(table_z)+CONFIG['table_point_exclusion_m'])
    if len(eligible) < CONFIG['minimum_normal_neighbors']:
        return None
    surface = points[eligible]
    _, representatives = np.unique(np.floor(surface/CONFIG['site_voxel_m']).astype(np.int64),
                                   axis=0, return_index=True)
    representatives = np.sort(representatives)
    sites = surface[representatives]
    tree = cKDTree(surface)
    neighbors = tree.query(sites, k=min(CONFIG['normal_neighbors'], len(surface)))[1]
    normal = np.empty_like(sites)
    flatness = np.zeros(len(sites))
    for i, ids in enumerate(neighbors):
        patch = surface[np.atleast_1d(ids)]
        values, vectors = np.linalg.eigh(np.cov((patch-patch.mean(0)).T))
        n = vectors[:, 0]
        normal[i] = -n if n@view < 0 else n
        flatness[i] = 1-values[0]/max(float(values.sum()), 1e-15)
    return dict(sites=sites, normal=normal, flatness=flatness, index=eligible[representatives],
                object_points=int(len(surface)))


def prequalify(query, points):
    """observed_pregrasp intrusion rule + contract-v2 strict table rule at the approach start pose."""
    from contract_v2.tools import load_collision_source
    pc = load_collision_source()
    p = CONFIG['prequal']
    origin = query.tcp-query.direction*query.approach_m
    local = (np.asarray(points, float)-origin)@query.rotation
    components, table_fail, intrusion_fail = {}, False, False
    for name, (v, f) in query.tool.meshes.items():
        inside = pc.points_inside_mesh(local, v, f)
        depth = pc.surface_distance(local[inside], v, f) if inside.any() else np.zeros(0)
        deep = int((depth > p['intrusion_depth_m']).sum())
        clearance = float(np.min((v@query.rotation.T+origin)[:, 2]-query.table_z))
        components[name] = dict(observed_deep_intrusion=deep, table_clearance_m=clearance)
        table_fail |= clearance < p['table_clearance_min_m']
        intrusion_fail |= deep >= p['intrusion_min_points']
    return dict(reject=bool(table_fail or intrusion_fail), table=bool(table_fail), intrusion=bool(intrusion_fail),
                components=components, unobserved_geometry='unknown')


def nominate(points, view, table_z, task, direction=None):
    """Prequalified contract-v2 candidates (<= 64) from one observed cloud."""
    from contract_v2.tools import make_query
    found = visible_sites(points, view, table_z)
    if found is None:
        return [], dict(reason='too_few_visible_object_points')
    sites, normal, flatness = found['sites'], found['normal'], found['flatness']
    queries, provenance = [], []
    if task == 'push':
        good = np.flatnonzero((np.abs(normal[:, 2]) <= CONFIG['maximum_push_abs_normal_z'])
                              & (sites[:, 2]-table_z >= CONFIG['minimum_push_site_height_m']))
        if direction is None:
            alphas = balanced_alphas(len(good))
            choices = [(i, push_direction(normal[i], a), float(a)) for i, a in zip(good, alphas)]
        else:
            d = np.array([direction[0], direction[1], 0.])
            d /= np.linalg.norm(d)
            choices = []
            for i in good:
                if friction_admissible(normal[i], d):
                    choices.append((i, d, signed_angle_deg(push_reference(normal[i]), d)))
        built = []
        for i, d, a in choices:
            if d is not None:
                built.append((i, make_query('D_push_roll0', sites[i], 0., table_z, push_direction=d), a))
    elif task == 'press':
        good = np.flatnonzero(normal[:, 2] >= CONFIG['minimum_press_normal_z'])
        built = [(i, make_query('B_press_down', sites[i], yaw, table_z), None)
                 for i in good for yaw in CONFIG['press_yaws_deg']]
    else:
        raise ValueError(task)
    rows = [prequalify(q, points) for _, q, _ in built]
    keep = np.array([k for k, row in enumerate(rows) if not row['reject']], int)
    stats = dict(raw=len(built), rejected=int(len(built)-len(keep)),
                 rejected_table=int(sum(r['table'] for r in rows)),
                 rejected_intrusion=int(sum(r['intrusion'] for r in rows)),
                 eligible_sites=int(len(good)), direction_mode='sector_balanced' if direction is None else 'given')
    if len(keep) > CONFIG['max_candidates_per_task']:
        features = np.array([np.r_[sites[built[k][0]], built[k][1].rotation.reshape(-1)*CONFIG['coverage_pose_weight_m']]
                             for k in keep])
        classes = [pose_class(task, built[k][1], built[k][2], direction) for k in keep]
        keep = keep[stratified_spread(classes, features, flatness[[built[k][0] for k in keep]],
                                      CONFIG['max_candidates_per_task'])]
    for k in keep:
        i, q, a = built[k]
        queries.append(q)
        provenance.append(dict(source_observed_index=int(found['index'][i]), contact_site=sites[i].tolist(),
                               pca_normal=normal[i].tolist(), pca_flatness=float(flatness[i]),
                               pose_variant_deg=float(q.variant), push_alpha_deg=a,
                               table_clearance_m=min(c['table_clearance_m'] for c in rows[k]['components'].values())))
    stats.update(candidate_count=len(queries), object_point_count=found['object_points'])
    return queries, dict(stats, nominations=provenance, config=CONFIG)


def pose_class(task, query, alpha, direction=None):
    """Stratification class: push alpha (sector mode only), press yaw modulo 180 deg."""
    if task == 'push':
        return None if direction is not None else float(alpha)
    R = query.rotation
    return float(round(np.degrees(np.arctan2(R[1, 0], R[0, 0]))) % 180.)


def observed_stop(query, points):
    """Contract-v2 sweep of the hand against observed points + the known table plane.

    The stop an observation-only planner predicts: rays from observed points
    against the real hand meshes, tool = tool triangle or <= 1.5mm border,
    table as the exact plane (points within 2mm of it are left to the plane).
    The effective (network input) query is the nominal one moved to s_tool.
    """
    from contract_v2.certify import PARAMS
    from contract_v2.sweep import EXTRA_SEARCH_M, TOOL_BORDER_M, _segment_box_overlap, _tool_distance, hand_scenes
    t = query.tool
    R, d = query.rotation, query.direction
    start = query.tcp-d*query.approach_m
    window = query.approach_m+query.overshoot_m
    reach = window+EXTRA_SEARCH_M
    pts = np.asarray(points, float)
    pts = pts[pts[:, 2] > query.table_z+CONFIG['table_point_exclusion_m']]
    local = (pts-start)@R
    relative = -(R.T@d)
    s_tool, s_other, other, initial = np.inf, np.inf, None, False
    for component, hand_mesh in hand_scenes(t.family, t.jaw).items():
        lo, hi = hand_mesh.bounds[0]-1e-3, hand_mesh.bounds[1]+1e-3
        ids = np.flatnonzero(_segment_box_overlap(local, local+reach*relative, lo, hi))
        if not len(ids):
            continue
        Lk = local[ids]
        if hand_mesh.contains(Lk).any():
            initial, s_other, other = True, 0., component
        loc, ray_index, tri_index = hand_mesh.ray.intersects_location(
            Lk, np.repeat(relative[None], len(Lk), 0), multiple_hits=False)
        if not len(ray_index):
            continue
        dist = np.einsum('ij,j->i', loc-Lk[ray_index], relative)
        ok = (dist >= -1e-9) & (dist <= reach)
        flag = t.tool_mask[component][tri_index].copy()
        if component != 'palm':
            flag |= _tool_distance(t, loc) <= TOOL_BORDER_M
        if np.any(ok & flag & (dist <= window)):
            s_tool = min(s_tool, float(max(dist[ok & flag & (dist <= window)].min(), 0.)))
        if np.any(ok & ~flag):
            value = float(max(dist[ok & ~flag].min(), 0.))
            if value < s_other:
                s_other, other = value, component
    for component, (v, _) in t.meshes.items():
        z = (v@R.T+start)[:, 2].min()
        value = 0. if z < query.table_z-1e-9 else ((z-query.table_z)/(-d[2]) if d[2] < -1e-12 else np.inf)
        if value <= reach and value < s_other:
            s_other, other = float(value), 'table'
    if not np.isfinite(s_tool):
        status = 'initial_penetration' if initial else 'no_visible_tool_contact'
        return dict(status=status, s_tool=None, s_other=None if not np.isfinite(s_other) else s_other,
                    other=other, m_access=None)
    m_access = (s_other if np.isfinite(s_other) else reach)-s_tool-PARAMS['sigma_pose']
    if initial:
        status = 'initial_penetration'
    elif s_other <= s_tool:
        status = 'nontool_first'
    elif m_access < 0:
        status = 'access_within_sigma'
    else:
        status = 'tool_first'
    return dict(status=status, s_tool=s_tool, s_other=None if not np.isfinite(s_other) else s_other,
                other=other, m_access=float(m_access))

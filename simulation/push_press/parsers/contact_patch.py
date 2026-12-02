"""Real two-front union contact evidence, with frozen grasp patch formulas.

Kernel axes are transported once: grasp (closing,pad-width,approach) maps
to fingertip (tool-z,tool-y,tool-x). SIGMA/BOX/mass/spread/IRLS/completion
constants come from frozen prob_patch, never from public task outcomes.
Completion may support contact geometry, but is never sent to raw sweep.
"""
import math
import numpy as np
from scipy.spatial import cKDTree
from .frozen import patch_reference, support_reference

KEEP_THRESHOLD = .7  # frozen rich_contact.contacts_from_predictions default
CONTACT_TOLERANCE_M = .0003
AREA_MIN_M2 = .000004


def _arrays(raw, prediction, normals):
    raw = np.asarray(raw, float).reshape(-1, 3)
    if prediction is None:
        return raw, np.ones(len(raw)), np.asarray(normals, float), np.ones((len(raw), 2))
    corrected = np.asarray(prediction["observed_points"], float)
    keep = np.asarray(prediction["keep_prob"], float)
    normal = np.asarray(prediction["normal"], float)
    weight = np.asarray(prediction["contact_weight"], float)
    if corrected.shape != raw.shape or keep.shape != (len(raw),) or normal.shape != raw.shape or weight.shape != (len(raw), 2):
        raise ValueError("rich point outputs must retain all original raw input indices")
    if not all(np.isfinite(x).all() for x in (corrected, keep, normal, weight)):
        raise ValueError("rich contact outputs must be finite")
    return corrected, np.clip(keep, 0., 1.), normal, np.clip(weight, 0., 1.)


def virtual_evidence(prediction, raw_local, keep):
    if prediction is None:
        return np.empty((0, 3)), np.empty(0), 0.
    # Use the actual frozen helper, including source-1, near8mm and mass-cap .2.
    return patch_reference().completion_points(prediction, raw_local, keep, 1.)


def _cell_support(points, geometry, weights=None, cell_m=.0005):
    """Same gap tolerance, union grid and support-plane fit as generation.

    Front itself is curved. Gap heights select load cells; absolute object-z
    fits the object normal. Fitting gap heights would fit away tool curvature.
    """
    grid = geometry.front_grid(cell_m)
    if not len(points) or not len(grid["xy"]):
        return dict(area_m2=0., normal=np.array([0., 0., -1.]),
                    supported_indices=np.empty(0, np.int64), gap=np.empty(0), cells=0)
    from generation.geometry import support_from_heightmap
    hm = geometry.heightmap_points(points, weights=weights, cell_m=cell_m)
    gm = support_reference()
    support = support_from_heightmap(hm, gm, gm.DEFAULT)
    front_z, owners = geometry.front_projection(np.asarray(points)[:, :2])
    gap = np.asarray(points)[:, 2] - front_z
    finite = owners.any(1) & np.isfinite(gap)
    if weights is not None:finite &= np.asarray(weights)>0
    loaded = np.flatnonzero(finite & (gap <= max(.0007, float(gap[finite].min())+1e-4))) if finite.any() else np.empty(0,np.int64)
    normal=np.array([0.,0.,-1.]) if support.get("normal") is None else np.asarray(support["normal"])
    return dict(area_m2=float(support["area_m2"]), normal=normal,
                supported_indices=loaded, gap=gap[loaded], cells=int(support["n_cells"]),
                normal_angle_deg=support.get("normal_angle_deg"),line_contact=bool(support["line_contact"]),grid_count=len(grid["xy"]))


def _weighted_patch(X, relevance, mult, normal, anchor, member, capture, reference):
    # Exact frozen Gaussian/BOX/IRLS formulas with axis mapping documented above.
    order = np.array([2, 1, 0])
    delta = (X-anchor)[:, order]
    use = member & np.all(np.abs(delta) <= reference.BOX_M, axis=1)
    use &= np.abs(delta[:, 0]) <= capture
    if use.sum() < 4:
        return dict(S=0., mu=None, normal=None, n_eff=0., indices=np.flatnonzero(use), degenerate=True)
    K = np.exp(-.5*np.sum((delta[use]/reference.SIGMA_M)**2, axis=1)) * mult[use]
    rel = np.clip(relevance[use], 0., 1.)
    w0 = K*rel
    mass, pmass = float(K.sum()), float(w0.sum())
    if mass < 1e-9 or pmass < 1e-9:
        return dict(S=0., mu=None, normal=None, n_eff=0., indices=np.flatnonzero(use), degenerate=True)
    P, w = X[use], w0.copy()
    eig = fitted = None
    for _ in range(reference.IRLS_ITERS):
        center = np.average(P, axis=0, weights=w)
        covariance = ((P-center)*w[:, None]).T@(P-center)/w.sum()
        eig, vectors = np.linalg.eigh(covariance)
        fitted = vectors[:, 0]
        residual = np.abs((P-center)@fitted)
        w = w0/(1.+(residual/reference.ROBUST_TAU_M)**2)
        if w.sum() < 1e-12:
            break
    effective = float(w0.sum()**2/max(float(w0@w0), 1e-12))
    if effective < 4.:
        return dict(S=0., mu=None, normal=None, n_eff=effective, indices=np.flatnonzero(use), degenerate=True)
    N = np.asarray(normal)[use]
    predicted_valid = np.linalg.norm(N, axis=1) > .5
    nw = w0*predicted_valid
    normal_effective = float(nw.sum()**2/max(float(nw@nw), 1e-12))
    # Same undirected-normal nn^T aggregation as frozen rich_contact.
    predicted_used = int(np.count_nonzero(nw)) if normal_effective >= 4. and nw.sum() > 1e-9 else 0
    if predicted_used:
        unit = N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-8)
        fitted = np.linalg.eigh((unit*nw[:, None]).T@unit/nw.sum())[1][:, -1]
    if fitted[2] > 0:
        fitted = -fitted
    cosine = max(float(-fitted[2]), 1e-6)
    demand = math.sqrt(max(0., 1.-cosine*cosine))/cosine
    spread = math.sqrt(max(float(eig[1]), 0.))
    S = (pmass/mass)*min(1., mass/reference.MASS_REF)*min(1., spread/reference.SPREAD_REF_M)
    return dict(S=float(S), mu=float(demand), normal=fitted, n_eff=effective,
                indices=np.flatnonzero(use), degenerate=False, predicted_normals_used=predicted_used,
                relevance=float(pmass/mass), kmass=mass, spread_m=spread)


def contact_patch(raw_local, geometry, prediction=None, direct_normals=None):
    raw = np.asarray(raw_local, float).reshape(-1, 3)
    corrected, keep, normals, cw = _arrays(raw, prediction, direct_normals)
    membership = np.asarray(geometry.contact_membership(corrected, border=.0015), bool)
    raw_membership = np.asarray(geometry.contact_membership(raw, border=.0015), bool)
    if membership.shape != (len(raw), 2) or raw_membership.shape != membership.shape or normals.shape != raw.shape:
        raise ValueError("two real front memberships and matching normals required")
    # Raw observed material anchors the contact. Corrections fit its layer.
    eligible = raw_membership.any(axis=1) & (keep >= KEEP_THRESHOLD)
    if not eligible.any():
        return dict(margins={"mu": None, "support": None}, geometric_quality=0.,
                    area_m2=0., contact_local=None, load_points_local=np.empty((0,3)),
                    load_normals_local=np.empty((0,3)), note="face_unobserved", observed_anchor=False)
    anchor_id = int(np.argmin(np.where(eligible, raw[:, 2], np.inf)))
    anchor = corrected[anchor_id]
    # Frozen capture rule: 2mm default clipped to [1,4]mm.
    capture = float(np.clip(.002, .001, .004))
    reference = patch_reference()
    virtual, confidence, mass = virtual_evidence(prediction, raw, keep)
    X = np.concatenate((corrected, virtual))
    mult = np.r_[np.ones(len(raw)), np.full(len(virtual), mass)]
    full_membership = np.asarray(geometry.contact_membership(X, border=.0015), bool)
    # Each component's cw is only applied on its own actual front footprint.
    rel_obs = np.max(keep[:, None]*cw*membership, axis=1)
    relevance = np.r_[rel_obs, confidence]
    full_normals = np.vstack((normals, np.zeros((len(virtual), 3))))
    patch = _weighted_patch(X, relevance, mult, full_normals, anchor,
                            full_membership.any(axis=1), capture, reference)
    geometry_use = full_membership.any(axis=1)
    geometry_use[:len(raw)] &= keep >= KEEP_THRESHOLD
    geometry_use[len(raw):] &= (confidence > 0) & (mass > 0)
    ids = np.flatnonzero(geometry_use)
    support = _cell_support(X[ids], geometry, relevance[ids]*mult[ids])
    loaded = ids[support["supported_indices"]]
    fitted = patch.get("normal")
    if fitted is None:
        fitted = support["normal"]
    cosine = float(-fitted[2])
    demand = math.sqrt(max(0., 1.-cosine*cosine))/cosine if cosine > 1e-8 else float("inf")
    margin_mu = .4-demand if np.isfinite(demand) else -.4
    # Only total union area matters. One supported fingertip is sufficient.
    support_margin = float(support["area_m2"]/AREA_MIN_M2-1.)
    quality = float(patch["S"]*np.clip(1.1-demand, 0., .9))
    loaded_normals = np.tile(fitted, (len(loaded), 1))
    observed_loaded = loaded < len(raw)
    if observed_loaded.any():
        N = normals[loaded[observed_loaded]].copy()
        length = np.linalg.norm(N, axis=1)
        valid = length > .5
        N[valid] /= length[valid, None]
        N[N[:, 2] > 0] *= -1
        loaded_normals[np.flatnonzero(observed_loaded)[valid]] = N[valid]
    contact = np.average(X[loaded], axis=0, weights=np.maximum(relevance[loaded]*mult[loaded], 1e-12)) if len(loaded) else anchor
    return dict(margins={"mu": float(margin_mu), "support": support_margin},
                geometric_quality=quality, area_m2=support["area_m2"], contact_local=contact,
                load_points_local=X[loaded], load_normals_local=loaded_normals,
                front_counts=[int(full_membership[loaded, j].sum()) for j in (0,1)],
                support_cells=support["cells"], weighted_support=float(patch["S"]),
                predicted_normals_used=int(patch.get("predicted_normals_used",0)),
                contact_weights_used=int(np.count_nonzero(rel_obs)), virtual_used=len(virtual),
                virtual_mass=float(mass), patch_n_eff=patch["n_eff"], observed_anchor=True,
                collision_geometry="complete_raw_observation_only", note=None)

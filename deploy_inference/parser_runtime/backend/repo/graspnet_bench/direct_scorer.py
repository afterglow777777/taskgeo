"""Stage-5 'direct' scorer for the GraspNet-1Billion test_novel run:
pad-support verdict (grasp_metrics.pad_support_evaluate, via the same
recipe window_pair.geometry_verdict(contact_model='pad') and
realcad.common.pad_verdict use) on an SOR+MLS-denoised local window,
gripper spec/criteria taken from configs/graspnet_eval.json.

This module IMPORTS grasp_metrics.py / window_pair.py / rgi14_spec.py /
realcad/common.py READ-ONLY (nothing here edits those files -- the task
that produced this module was explicitly told not to touch them). It is
the "direct" scorer: real pad-support geometry, not a placeholder and not
a learned model, runnable tonight with zero checkpoints.

Frame contract (load-bearing, verified against three independent sources
that all agree): graspnet_bench.frames' canonical grasp frame (x=closing,
y=pad width, z=approach, origin=TCP) is BYTE-IDENTICAL in convention to
(a) rgi14_spec.CoreEnvelope's docstring ("夹爪坐标系...x = 闭合，y = 指垫
横向，z = 接近"), (b) realcad/common.py's module docstring ("canonical
GRASP frame (x = closing, y = pad width, z = approach, TCP at the
origin)"), and (c) grasp_metrics.py's PAD_SIDES convention (side -1 = p1
at local x=-w/2, side +1 = p2 at local x=+w/2). Because of this, the
window graspnet_bench.pipeline hands to a Scorer (via
frames.crop_local_window's default output) is ALREADY in the frame
grasp_metrics/window_pair expect -- so this scorer builds an IDENTITY
`gp` (R=eye(3), tcp=0) rather than re-deriving the world-frame pose, and
the pad geometry never needs the grasp's real camera-frame R/tcp at all.

Score formula: see score_from_pad_result (three tiers -- both pads
certified, pads certified only on the observed side, the rest; within the
certified tiers lower required friction ranks higher, as in the GraspNet
convention s = 1.1 - mu).
The score only ranks grasps; the OFFICIAL evaluator scores them downstream.
"""
import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .hooks import ScoreResult, register_scorer
from .visibility import build_visibility_index, occluded_fraction, apply_visibility

FRICTION_LIST = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
PAD_AREA_REF_M2 = 0.02 * 0.04   # configs/graspnet_eval.json pad 20 mm x 40 mm (tie-break scale only)
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "graspnet_eval.json"


def smallest_friction_ge(mu_req: float) -> Optional[float]:
    candidates = [f for f in FRICTION_LIST if f >= mu_req - 1e-9]
    return min(candidates) if candidates else None


def view_dir_in_grasp_frame(grasp) -> np.ndarray:
    """Unit vector from the grasp TCP toward the camera, expressed in the
    grasp's OWN local frame (R columns). The scene/camera frame has the
    camera at the origin (graspnet_bench.scene_loader's pinhole
    back-projection puts the camera at (0,0,0)), so the world-frame
    direction tcp->camera is simply `-grasp.tcp` normalized; rotating a
    free vector into the grasp frame is `world_dir @ R` (no translation
    term), matching frames.world_to_grasp_frame's point convention."""
    world_dir = -np.asarray(grasp.tcp, dtype=np.float64)
    n = np.linalg.norm(world_dir)
    if n < 1e-12:
        return np.zeros(3)
    return (world_dir / n) @ grasp.R


def observed_sides_from_view_dir(gp_local: dict, view_dir_local) -> dict:
    """Mirrors grasp_metrics.pad_certificate_from_points' / realcad.common.
    _observed_sides' visibility rule (duplicated here as five lines rather
    than importing a leading-underscore symbol across modules): side s is
    observed iff s * (closing_axis . view_dir) > 0, all in the SAME frame
    as gp_local (identity here, so closing_axis is simply (1,0,0))."""
    import grasp_metrics as gm
    observed = {s: True for s in gm.PAD_SIDES}
    v = None if view_dir_local is None else np.asarray(view_dir_local, dtype=np.float64).reshape(3)
    if v is not None and np.linalg.norm(v) > 1e-12:
        v = v / np.linalg.norm(v)
        xdir = np.asarray(gp_local["R"], dtype=np.float64)[:, 0]
        for s in gm.PAD_SIDES:
            observed[s] = bool(s * float(xdir @ v) > 0.0)
    return observed


def score_from_pad_result(res: dict) -> ScoreResult:
    """Shared scoring tail applied to a `grasp_metrics.pad_support_evaluate`
    result dict. Shared between DirectPadSupportScorer and
    taskgeo_scorer.TaskGeoPadSupportScorer so the two scorers only ever
    differ in WHAT point set they feed into pad_support_evaluate, never in
    how a result is turned into a score.

    Every collision-free candidate is ranked, in three tiers (single-view
    scenes put one pad on a face the camera never sees, which
    pad_support_evaluate reports as unknown / pad_face_unobserved):
      tier 1  state 'valid' -- both pads certified;       score 3.3 - mu_hit in [2.1, 3.1]
      tier 2  'unknown' whose ONLY reason is pad_face_unobserved: every
              observed pad passed, nothing observed blocks the sweep;
              mu from the observed pad(s) only;           score 2.2 - mu_hit in [1, 2]
      tier 3  everything else;                            score in [0, 0.9] by the
              observed pads' mean support area (fraction of the pad)
    mu_hit = smallest official friction value >= tan(max pad normal angle).
    Tiers 1-2 break ties by mean support area (< 1e-3). Ranking the
    uncertified rest last is what every GraspNet method does with its
    list; under the official precision@k it can only add hits below the
    certified grasps, never displace them."""
    import grasp_metrics as gm

    state, reasons = res.get("state"), list(res.get("reasons") or [])
    sides_info = res.get("sides") or {}
    observed = [s for s in gm.PAD_SIDES if str(s) in sides_info
                and sides_info[str(s)].get("observed", True)]
    area_mean = (sum(float(sides_info[str(s)].get("area_m2") or 0.0) for s in observed) / len(observed)
                 if observed else 0.0)
    area_frac = min(1.0, area_mean / PAD_AREA_REF_M2)

    def tier3(reason):
        return ScoreResult(score=0.9 * area_frac, valid=True,
                           info={"tier": 3, "reason": reason, "pad_state": state, "pad_reasons": reasons})

    if state == "valid":
        tier, sides = 1, list(gm.PAD_SIDES)
    elif state == "unknown" and reasons == ["pad_face_unobserved"] and observed:
        tier, sides = 2, observed
    else:
        return tier3(reasons[0] if reasons else state)

    angles_deg = [sides_info[str(s)]["normal_angle_deg"] for s in sides]
    if any(a is None for a in angles_deg):
        return tier3("missing_normal_angle")
    mu_req = math.tan(math.radians(max(angles_deg)))
    mu_hit = smallest_friction_ge(mu_req)
    if mu_hit is None:
        return tier3("mu_req_exceeds_friction_list")
    score = (3.3 if tier == 1 else 2.2) - mu_hit + 1e-3 * area_frac
    return ScoreResult(score=float(score), valid=True,
                        info={"tier": tier, "mu_req": mu_req, "mu_hit": mu_hit,
                              "area_m2_mean": area_mean, "pad_state": state})


# Our local grasp frame is x = closing, y = pad width (GraspNet "height"),
# z = approach, origin = TCP (fingertip line). As a graspnet_criterion.Grasps:
# R columns (approach, closing, height) and origin = TCP - depth * approach.
_R_LOCAL_GN = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def official_on_points(points_local, scene_local, width: float, depth: float,
                       view_dir_local=None, capture_radius=None) -> dict:
    """The GraspNet-1Billion criterion as ported in graspnet_criterion.py
    (verified against the official dex-net evaluator, E18 / C11) applied to a
    local window: jaw contacts and antipodal force closure over the official
    friction sweep on `points_local`; official finger-box collision against
    `scene_local` (None skips it). Per jaw: whether it found a contact, the
    contact's angle to the closing axis, and whether the face it presses is
    seen from `view_dir_local` (jaw 1 presses the x<0 face, jaw 2 the x>0 face;
    a face on side s is seen iff s * view_x > 0; None = both seen)."""
    import graspnet_criterion as gc
    from rgi_geometry import MAX_GAP

    P = np.unique(np.asarray(points_local, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(P) < 12:
        return {"found": False, "mu": -1.0, "collision": False, "reason": "too_few_points",
                "jaw_found": [False, False], "jaw_alpha": [np.nan, np.nan], "jaw_seen": [True, True]}
    g = gc.Grasps(_R_LOCAL_GN[None].copy(), np.array([[0.0, 0.0, -float(depth)]]),
                  np.array([min(max(float(width), 0.0), MAX_GAP)]), np.array([float(depth)]))
    S = None
    if scene_local is not None:
        S = np.unique(np.asarray(scene_local, dtype=np.float64).reshape(-1, 3), axis=0)
    out = gc.score_grasps(g, P, scene_points=S, capture_radius=capture_radius)
    cp = np.asarray(out["contact_points"][0], dtype=np.float64)
    nrm = np.asarray(out["contact_normals"][0], dtype=np.float64)
    jaw_found = [bool(np.all(np.isfinite(cp[j]))) for j in (0, 1)]
    # angle between the contact normal and the closing axis (x): the dex-net
    # contacts lie on the axis, so this is the antipodal angle when the other
    # contact is also on it
    jaw_alpha = []
    for j in (0, 1):
        norm = np.linalg.norm(nrm[j])
        if not jaw_found[j] or not np.isfinite(norm) or norm <= 1e-12:
            jaw_alpha.append(np.nan)
        else:
            cos_alpha = np.clip(abs(nrm[j, 0]) / norm, 0.0, 1.0)
            jaw_alpha.append(float(np.degrees(np.arccos(cos_alpha))))
    v = None if view_dir_local is None else np.asarray(view_dir_local, dtype=np.float64).reshape(3)
    seen = [True, True] if v is None or np.linalg.norm(v) < 1e-12 else [bool(-v[0] > 0), bool(v[0] > 0)]
    return {"found": bool(out["found"][0]), "mu": float(out["mu"][0]),
            "collision": bool(out["collision"][0]) if S is not None else False,
            "empty": bool(out["empty"][0]) if S is not None else False,
            "contacts": cp, "jaw_found": jaw_found, "jaw_alpha": jaw_alpha, "jaw_seen": seen,
            "capture_radius": float(out["capture_radius"])}


#: Evidence (observed region, judged points) is voxelized to this pitch before
#: denoising and the criterion -- ~3x faster, still finer than the 8 mm voxels
#: the official evaluator collides against. Same for direct and TaskGeo.
EVIDENCE_VOXEL_M = 0.002


def evidence(points_local, denoise: bool = True) -> np.ndarray:
    """Voxelize (EVIDENCE_VOXEL_M) then optionally SOR+MLS denoise."""
    from .candidates import voxel_downsample
    P = voxel_downsample(np.asarray(points_local, dtype=np.float64).reshape(-1, 3), EVIDENCE_VOXEL_M)
    if denoise and len(P) >= 12:
        from realcad.common import denoise as _denoise
        P = _denoise(P)
    return P


def official_region(points_local, width: float, depth: float, margin: float = 0.005) -> np.ndarray:
    """Points (our grasp frame, origin on the tip line, z = approach) inside
    the official gripper's reach: both fingers and the back bar
    (z in (-(depth_base + depth + thickness), 0)) plus a margin, and 10 mm past
    the tip line for the contact normals."""
    from .gripper import GripperParams
    gr = GripperParams()
    L = np.asarray(points_local, dtype=np.float64).reshape(-1, 3)
    m = ((np.abs(L[:, 0]) <= width / 2 + gr.finger_thickness + margin)
         & (np.abs(L[:, 1]) <= gr.finger_height / 2 + margin)
         & (L[:, 2] >= -(gr.depth_base + depth + gr.finger_thickness + margin))
         & (L[:, 2] <= 0.01))
    return L[m]


def official_region_from_scene(scene_points, tree, grasp) -> np.ndarray:
    """`official_region` of the scene around `grasp` (ball query first)."""
    from .gripper import GripperParams
    gr = GripperParams()
    r = float(np.sqrt((grasp.width / 2 + gr.finger_thickness + 0.005) ** 2
                      + (gr.finger_height / 2 + 0.005) ** 2
                      + (gr.depth_base + grasp.depth + gr.finger_thickness + 0.005) ** 2)) + 1e-3
    P = np.asarray(scene_points)[tree.query_ball_point(grasp.tcp, r)]
    return official_region((P - grasp.tcp) @ grasp.R, grasp.width, grasp.depth)


def score_from_official(res: dict) -> ScoreResult:
    """Ranks every candidate from an `official_on_points` result
    (docs/GRASPNET_DESIGN_20260926.md section 3):
      tier 1  both contacts found, force closure, no collision, not empty
                                                   score 3 + (1.1 - mu*) in [2.9, 3.9]
      tier 2  one contact found and within the friction cone, the other
              jaw's face NOT seen by the camera (single view), no collision,
              not empty -- certified on the seen side, the hidden side assumed
                                                   score 2 + (1.1 - mu_seen) in [1.9, 2.9]
      tier 3  force closure but material in a finger box, or fewer than 10
              points between the fingers (official "empty")
                                                   score 1 + (1.1 - mu*) in [0.9, 1.9]
      tier 4  the rest;                            0.5 if any jaw touched, else 0
    (1.1 - mu is the official GraspNet score.) A ranking estimate on local
    geometry; the official evaluator stays the only judge."""
    clean = not res["collision"] and not res.get("empty", False)
    fc = res["found"] and res["mu"] > 0
    jf, ja, js = (res.get("jaw_found", [False, False]), res.get("jaw_alpha", [np.nan, np.nan]),
                  res.get("jaw_seen", [True, True]))
    single = [j for j in (0, 1) if jf[j] and not jf[1 - j] and not js[1 - j]]
    mu_seen = None
    if single and np.isfinite(ja[single[0]]):
        mu_seen = smallest_friction_ge(math.tan(math.radians(ja[single[0]])))
    # Pilot: preserve the official discrete tier, but rank within it by the
    # continuous normal-angle friction demand on the judged local geometry.
    import os
    use_cont = os.environ.get("EGAD_CONTINUOUS_RANK") == "1"
    mu_rank = res["mu"]
    if use_cont and fc and all(np.isfinite(ja)):
        mu_rank = float(np.clip(math.tan(math.radians(max(ja))), 0.2, 1.2))
    mu_seen_rank = mu_seen
    if use_cont and mu_seen is not None:
        mu_seen_rank = float(np.clip(math.tan(math.radians(ja[single[0]])), 0.2, 1.2))
    if fc and clean:
        tier, score = 1, 3.0 + (1.1 - mu_rank)
    elif mu_seen is not None and clean:
        tier, score = 2, 2.0 + (1.1 - mu_seen_rank)
    elif fc:
        tier, score = 3, 1.0 + (1.1 - res["mu"])
    else:
        tier, score = 4, 0.5 if any(jf) else 0.0
    return ScoreResult(score=float(score), valid=True,
                       info={"tier": tier, "mu": res["mu"], "mu_rank": mu_rank, "collision": res["collision"],
                             "empty": res.get("empty", False), "jaw_found": list(jf),
                             "jaw_alpha": list(ja),
                             "criterion": "official"})


def pad_support_on_points(points_local, width: float, spec, crit, view_dir_local=None,
                           sweep_points_local=None):
    """Run pad_support_evaluate on `points_local` (already in the identity/
    local grasp frame -- see module docstring's frame contract), returning
    the raw result dict (state/sides/reasons/...). `sweep_points_local`
    defaults to `points_local` itself (collision/sweep evidence should stay
    on the real observation -- callers substituting model-predicted contact
    points for `points_local` should still pass the true observed window as
    `sweep_points_local`)."""
    import grasp_metrics as gm

    P = np.unique(np.asarray(points_local, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(P) < 12:
        return {"state": "unknown", "reasons": ["insufficient_unique_observations"], "sides": {}}
    gp = local_gp(width)
    observed = observed_sides_from_view_dir(gp, view_dir_local)
    sweep = P if sweep_points_local is None else np.asarray(sweep_points_local, dtype=np.float64).reshape(-1, 3)
    c = gm.pad_cell_for_points(P, crit)
    heightmaps = {s: gm.pad_heightmap_from_points(P, gp, spec, s, c) for s in gm.PAD_SIDES}
    return gm.pad_support_evaluate(heightmaps, gp, spec, crit, sweep_points=sweep, observed=observed)


def local_gp(width: float) -> dict:
    """The identity-frame `gp` dict for a window already expressed in our
    canonical grasp frame (see module docstring's frame-contract note)."""
    half = width / 2.0
    return {
        "R": np.eye(3), "tcp": np.zeros(3),
        "p1": np.array([-half, 0.0, 0.0]), "p2": np.array([half, 0.0, 0.0]),
        "jaw_width_m": width,
    }


class DirectPadSupportScorer:
    """The 'direct' Scorer: real pad-support geometry on an SOR+MLS
    denoised window. `graspnet_bench.hooks.Scorer`-compatible
    (`__call__(reduced_points, full_scene_points, grasp) -> ScoreResult`);
    load it via `graspnet_bench.hooks.load_scorer("graspnet_bench.direct_scorer:DirectPadSupportScorer")`.
    """

    def __init__(self, config_path=None, denoise: bool = True, use_view_dir: bool = True,
                 criterion: str = "official", search: str = "none", visibility: str = "none"):
        import rgi14_spec as rs
        cfg = rs.load_config(str(config_path) if config_path else str(DEFAULT_CONFIG_PATH))
        self.cfg = cfg
        self.spec = rs.spec_from_config(cfg)
        self.crit = rs.criteria_from_config(cfg)
        self.denoise = denoise
        self.use_view_dir = use_view_dir
        #: "official": graspnet_criterion (GraspNet evaluator port, the criterion for
        #: GraspNet comparisons); "pad": our pad-support model.
        if criterion not in ("official", "pad"):
            raise ValueError(f"unknown criterion {criterion!r}")
        self.criterion = criterion
        #: "prob": probability-guided local search (prob_search.py) around every
        #: candidate, which may move the candidate; for direct every observed
        #: point has p = 1 (the control for TaskGeo's search). Official criterion only.
        if search not in ("none", "prob"):
            raise ValueError(f"unknown search {search!r}")
        if search == "prob" and criterion != "official":
            raise ValueError("search='prob' needs criterion='official'")
        self.search = search
        #: "none" (default, byte-identical to before this option existed):
        #: "rank"/"demote" discount a tier 1-3 official-criterion score by
        #: how much of the finger box sits in space the single view never
        #: actually saw (graspnet_bench/visibility.py). Official criterion,
        #: non-search path only (DirectPadSupportScorer.__call__ below).
        if visibility not in ("none", "rank", "demote"):
            raise ValueError(f"unknown visibility {visibility!r}")
        self.visibility = visibility

    def _scene_tree(self, full_scene_points):
        from scipy.spatial import cKDTree
        key = id(full_scene_points)
        if getattr(self, "_tree_key", None) != key:
            self._tree_key, self._tree = key, cKDTree(np.asarray(full_scene_points, dtype=np.float64))
            self._tree_pts = np.asarray(full_scene_points, dtype=np.float64)
        return self._tree_pts, self._tree

    def _visibility_index(self, visibility_points):
        """Cached (dir_tree, ranges) for `visibility_points` (see
        visibility.build_visibility_index), keyed by object identity like
        `_scene_tree` above -- rebuilt only when the caller hands in a
        different array (a new frame), not on every candidate grasp."""
        key = id(visibility_points)
        if getattr(self, "_vis_key", None) != key:
            self._vis_key = key
            self._vis_tree, self._vis_ranges = build_visibility_index(visibility_points)
        return self._vis_tree, self._vis_ranges

    def _official_region(self, full_scene_points, grasp):
        pts, tree = self._scene_tree(full_scene_points)
        return official_region_from_scene(pts, tree, grasp)

    def __call__(self, reduced_points, full_scene_points, grasp, collision_points=None,
                 visibility_points=None) -> ScoreResult:
        """`collision_points` (search only): the full observation incl. the table,
        for the collision / empty check of moved candidates; default = scene.
        `visibility_points` (official, non-search path only, when
        `self.visibility != "none"`): the full observation incl. the table,
        used to discount/demote the tier 1-3 score by how occluded the
        finger box is (graspnet_bench/visibility.py). Ignored entirely when
        `self.visibility == "none"` -- default behaviour is unchanged."""
        pts = np.asarray(reduced_points, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] < 12:
            return ScoreResult(score=0.0, valid=False,
                                info={"reason": "insufficient_unique_observations",
                                      "n": int(pts.shape[0])})
        if self.denoise:
            from realcad.common import denoise as _denoise
            pts = _denoise(pts)
            if pts.shape[0] < 12:
                return ScoreResult(score=0.0, valid=False,
                                    info={"reason": "insufficient_points_after_denoise",
                                          "n": int(pts.shape[0])})

        if self.criterion == "official" and self.search == "prob":
            from .prob_search import DEFAULT_DEPTHS_M, apply_variant, search, search_region
            dmax = max(max(DEFAULT_DEPTHS_M), grasp.depth)
            spts, tree = self._scene_tree(full_scene_points)
            region = evidence(search_region(spts, tree, grasp, dmax), self.denoise)
            if len(region) < 12:
                return ScoreResult(score=0.0, valid=False,
                                   info={"reason": "insufficient_unique_observations", "n": int(len(region))})
            coll = region
            if collision_points is not None:                      # objects + table
                from scipy.spatial import cKDTree
                cp = np.asarray(collision_points, dtype=np.float64).reshape(-1, 3)
                coll = evidence(search_region(cp, cKDTree(cp), grasp, dmax), self.denoise)
            vd = view_dir_in_grasp_frame(grasp) if self.use_view_dir else None
            variant, result = search(region, None, coll, grasp.width, grasp.depth, vd)
            apply_variant(grasp, variant)
            return result
        if self.criterion == "official":
            # same evidence region as the TaskGeo scorer's collision check: the
            # whole official finger/back-bar reach, observed and denoised
            region = evidence(self._official_region(full_scene_points, grasp), self.denoise)
            if len(region) < 12:
                return ScoreResult(score=0.0, valid=False,
                                   info={"reason": "insufficient_unique_observations", "n": int(len(region))})
            vd = view_dir_in_grasp_frame(grasp) if self.use_view_dir else None
            raw_res = official_on_points(region, region, grasp.width, grasp.depth, vd)
            result = score_from_official(raw_res)
            if os.environ.get("EGAD_PATCH_RANK") == "1":   # attribution control: same patch ranking, p = 1
                from .patch_rank import score_patch
                result = score_patch(result, raw_res, region, None, uniform=True)
            if self.visibility != "none" and visibility_points is not None:
                tree, ranges = self._visibility_index(visibility_points)
                occ = occluded_fraction(grasp, tree, ranges)
                result = apply_visibility(result, occ, self.visibility)
            return result
        view_dir = view_dir_in_grasp_frame(grasp) if self.use_view_dir else None
        res = pad_support_on_points(pts, grasp.width, self.spec, self.crit, view_dir_local=view_dir)
        result = score_from_pad_result(res)
        if result.valid:
            result.info["DIRECT_NOT_PLACEHOLDER"] = True
        return result


# Registers under the short name "direct" (graspnet_bench.hooks.load_scorer
# ("direct")) as soon as this module is imported -- importing it has no
# heavy/optional dependency (grasp_metrics/window_pair/rgi14_spec/
# realcad.common are plain numpy+scipy), so it is safe to import
# unconditionally from graspnet_bench.cli.
register_scorer("direct", DirectPadSupportScorer)



class SamplerOnlyScorer:
    """Control row: every collision-free candidate of the sampler, ranked at
    random (seeded by the grasp pose, so reruns agree). Whatever AP the
    direct / TaskGeo rankings gain over this comes from the ranking, not
    from the candidate sampler."""

    def __call__(self, reduced_points, full_scene_points, grasp) -> ScoreResult:
        key = tuple(np.round(np.r_[grasp.tcp, grasp.R.ravel(), grasp.depth], 6))
        score = np.random.default_rng(hash(key) & 0xFFFFFFFF).random()
        return ScoreResult(score=float(score), valid=True, info={"tier": 3, "reason": "sampler_only"})


register_scorer("sampler_only", SamplerOnlyScorer)

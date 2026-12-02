"""Stage-5 'taskgeo' scorer: same pad-support scoring formula as
direct_scorer.DirectPadSupportScorer, but the CONTACT evidence fed into
`grasp_metrics.pad_support_evaluate` comes from a learned model
(`models/taskgeo.py`'s `TaskGeoPredictor`, being written in parallel by
another agent) instead of the observed window.

Raw vs. denoised input (resolved 2026-09-25 after another agent flagged an
inconsistency with realcad/eval_realcad.py -- see its
`taskgeo_predict_all` docstring, which this mirrors exactly):
  - TaskGeoPredictor.predict() gets the RAW (un-denoised) window.
    TaskGeo is trained with online Gaussian noise on raw inputs and does
    its own bounded-offset denoising internally; pre-denoising with SOR+MLS
    would shift its input distribution away from training conditions.
  - The finger-sweep/collision check inside pad_support_evaluate ALWAYS
    runs on the DENOISED full observation (never raw, never the model's
    output) -- "task protocol #2" in eval_realcad.py's terms. A model can
    hallucinate contact support; it must never be allowed to hallucinate
    away a real collision, and raw sensor noise must never manufacture a
    spurious one either.
  - The `direct` scorer's own contact geometry (direct_scorer.py) is
    unaffected by this note: it always uses the denoised window for BOTH
    contact and sweep (no model in the loop there).

Guarded/pluggable: `models/taskgeo.py` does not exist yet at the time this
module was written. Importing `graspnet_bench.taskgeo_scorer` is always
safe (no import-time dependency on models.taskgeo); only instantiating
`TaskGeoPadSupportScorer` without a working `TaskGeoPredictor` raises
`TaskGeoUnavailable` with an actionable message. This mirrors how
`graspnet_bench.hooks.load_scorer` was designed from the start to let a
scorer module be dropped in later without editing this package -- once
`models/taskgeo.py` exists and exposes `TaskGeoPredictor.load(ckpt,
device).predict(points_grasp, query12, view_dir_grasp, n_queries=...,
keep_thresh=..., surf_thresh=...)` (kwarg names and defaults verified
against realcad/eval_realcad.py's own call site and its `--taskgeo-*`
argparse defaults), this file should just work; if its actual signature/
return keys differ from what was specified when this was written,
`predict()` is the only call site that needs adjusting (see the one line
below, clearly marked).
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from .hooks import ScoreResult, register_scorer
from .direct_scorer import (
    DirectPadSupportScorer,
    score_from_pad_result,
    official_on_points,
    official_region,
    evidence,
    score_from_official,
    view_dir_in_grasp_frame,
    observed_sides_from_view_dir,
    local_gp,
)
from .visibility import occluded_fraction, apply_visibility


class TaskGeoUnavailable(RuntimeError):
    pass


def _import_taskgeo_predictor():
    try:
        from models.taskgeo import TaskGeoPredictor  # noqa
        return TaskGeoPredictor
    except Exception as exc:  # pragma: no cover - exercised only once taskgeo.py exists
        raise TaskGeoUnavailable(
            "models/taskgeo.py (TaskGeoPredictor) is not available yet. Run the "
            "test_novel pipeline with --scorer direct (DirectPadSupportScorer) "
            "tonight; retry --scorer taskgeo --taskgeo-ckpt <path> once a "
            "GraspNet-scale checkpoint exists."
        ) from exc


def build_query12(grasp, cfg, jaw_width=None) -> np.ndarray:
    """The same 12-float query vector inverse_pipeline.query_vector builds
    from (gp, cfg), so TaskGeoPredictor sees the same gripper-conditioning
    features the rest of the repo's generator/reducer pipeline uses.
    inverse_pipeline.query_vector only reads gp['jaw_width_m'] and cfg, so a
    minimal gp suffices."""
    import inverse_pipeline as ip
    return ip.query_vector({"jaw_width_m": grasp.width if jaw_width is None else jaw_width}, cfg)


#: Our GraspNet grasp frame has z = approach (pointing INTO the object), origin
#: on the contact line. The generator's frame depends on the gripper profile:
#:  - "graspnet_eval" (all GraspNet-scale data): back bar at z in (-30, -20) mm,
#:    seeds built to clear it (tests/test_graspnet_generation_geometry.py), so
#:    the gripper sits at -z and z is the approach direction -- same as ours;
#:  - RGI profile: the fingers come in along -z ("接近段沿 -z 移入"), i.e. the
#:    gripper sits at +z; a 180 deg turn about x maps it onto ours (flip y, z).
FLIP_YZ = np.array([1.0, -1.0, -1.0])


def generator_frame_sign(cfg) -> np.ndarray:
    """Per-axis sign taking our GraspNet grasp frame to the generator's."""
    if cfg.get("gripper", {}).get("collision_geometry") in ("graspnet_eval", "graspnet_eval_tip"):
        return np.ones(3)
    return FLIP_YZ


def train_window(scene_points, tree, grasp, cfg, spec, window_scale: float = 1.6):
    """The TaskGeo input window exactly as the generator cut it for training
    (inverse_pipeline: visible points inside
    protection_for_grasp(gp, spec).window_box(window_scale), expressed in the
    generator grasp frame). Returns (points in the generator frame, jaw width
    used for the envelope and the query)."""
    import grasp_metrics as gm
    jaw = float(grasp.info.get("jaw_span", grasp.width))
    jaw = float(np.clip(jaw, spec.min_open_m, spec.max_open_m))
    env = gm.protection_for_grasp({"R": np.eye(3), "tcp": np.zeros(3), "jaw_width_m": jaw}, spec)
    box = env.window_box(window_scale)
    lo, hi = np.asarray(box.lo), np.asarray(box.hi)
    radius = float(np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)))) + 1e-3
    P = scene_points[tree.query_ball_point(grasp.tcp, radius)]
    L = ((P - grasp.tcp) @ grasp.R) * generator_frame_sign(cfg)
    return L[box.mask(L)], jaw


class TaskGeoPadSupportScorer(DirectPadSupportScorer):
    """Pluggable 'taskgeo' Scorer. Identical scoring tail to
    DirectPadSupportScorer (score_from_pad_result); only the point set fed
    into pad_support_evaluate differs (model-predicted contact geometry
    instead of the raw denoised window).

    Load via graspnet_bench.hooks.load_scorer(
        "graspnet_bench.taskgeo_scorer:TaskGeoPadSupportScorer",
        checkpoint=<path>, device="cuda")
    """

    def __init__(self, checkpoint, device: str = "cuda", config_path=None,
                 denoise: bool = True, use_view_dir: bool = True,
                 n_queries: int = 2048, keep_thresh: float = 0.5, surf_thresh: float = 0.8,
                 chunk_size: int = 128, score_workers: int = 1, virtual_evidence: bool = False,
                 criterion: str = "official", window: str = "train", use_completed: bool = False,
                 search: str = "none", visibility: str = "none"):
        # `denoise` here controls only the sweep/collision check's input
        # (always denoised when True, per module docstring) -- it no longer
        # controls what TaskGeoPredictor.predict() sees, which is always raw.
        super().__init__(config_path=config_path, denoise=denoise, use_view_dir=use_view_dir,
                         criterion=criterion, visibility=visibility)
        TaskGeoPredictor = _import_taskgeo_predictor()
        self.predictor = TaskGeoPredictor.load(checkpoint, device)
        self.n_queries = n_queries
        self.keep_thresh = keep_thresh
        self.surf_thresh = surf_thresh
        #: items per TaskGeoPredictor.predict_batch() call (GPU chunk size).
        #: models/taskgeo.py's own infer_items further sub-batches the
        #: actual forward pass at its own internal max_batch (default 16);
        #: this flag bounds how many windows we hand it -- and thus how many
        #: windows' worth of numpy arrays sit in the outer Python list/IPC
        #: at once -- per call, independent of that inner GPU-tensor size.
        self.chunk_size = max(1, int(chunk_size))
        #: worker processes for the CPU-side pad-support scoring pass that
        #: follows batched model inference (1 = sequential, no subprocess
        #: overhead -- the safe default for tests / small candidate counts).
        self.score_workers = max(1, int(score_workers))
        #: False (default): model points only supply CONTACT evidence; the
        #: unseen pad can only pass (tier 1) or stay unknown, and the sweep
        #: uses the observation alone. True: the model's completed geometry
        #: also counts as evidence on the unseen pad and in the sweep, so a
        #: predicted hidden collision / bad back face demotes the grasp.
        self.virtual_evidence = bool(virtual_evidence)
        #: "train": TaskGeo sees the window the generator cut for training
        #: (train_window); "fingers": the pipeline's finger-box crop (legacy,
        #: much smaller than anything the model was trained on).
        if window not in ("train", "fingers"):
            raise ValueError(f"unknown window {window!r}")
        self.window = window
        #: False (default): the judgement uses only the observed points TaskGeo
        #: KEPT (source 0) -- TaskGeo simplifies, it does not complete; points
        #: it adds in unobserved space (source 1) are kept for diagnostics only.
        self.use_completed = bool(use_completed)
        #: "prob": probability-guided local search on each candidate's TaskGeo
        #: output (prob_search.py): one forward pass, a family of neighbouring
        #: grasps judged on the kept points, ranked with their keep probability;
        #: the best one replaces the candidate. Needs window="train" + official.
        if search not in ("none", "prob"):
            raise ValueError(f"unknown search {search!r}")
        if search == "prob" and (window != "train" or criterion != "official"):
            raise ValueError("search='prob' needs window='train' and criterion='official'")
        self.search = search

    def __call__(self, reduced_points, full_scene_points, grasp) -> ScoreResult:
        raw_pts = np.asarray(reduced_points, dtype=np.float64).reshape(-1, 3)
        if raw_pts.shape[0] < 12:
            return ScoreResult(score=0.0, valid=False,
                                info={"reason": "insufficient_unique_observations",
                                      "n": int(raw_pts.shape[0])})
        # Sweep/collision evidence: ALWAYS the denoised full observation
        # (eval_realcad.py's "task protocol #2"), never raw, never model output.
        sweep_pts = raw_pts
        if self.denoise:
            from realcad.common import denoise as _denoise
            sweep_pts = _denoise(raw_pts)

        view_dir = view_dir_in_grasp_frame(grasp) if self.use_view_dir else None
        view_dir_grasp = view_dir if view_dir is not None else np.zeros(3)  # matches eval_realcad.py's kwargs_list
        query12 = build_query12(grasp, self.cfg)

        # --- the one call site to adjust if TaskGeoPredictor's real
        # signature/return keys differ from what was specified: ---
        # points_grasp = RAW (un-denoised) window -- see module docstring.
        sign = generator_frame_sign(self.cfg)
        pred = self.predictor.predict(raw_pts * sign, query12, view_dir_grasp * sign,
                                       n_queries=self.n_queries, keep_thresh=self.keep_thresh,
                                       surf_thresh=self.surf_thresh)
        pred_points = np.asarray(pred["points"], dtype=np.float64).reshape(-1, 3) * sign
        if not self.use_completed and pred.get("source") is not None:
            src = np.asarray(pred["source"]).reshape(-1)
            if len(src) == len(pred_points):
                pred_points = pred_points[src < 0.5]
        if pred_points.shape[0] < 12:
            return ScoreResult(score=0.0, valid=False,
                                info={"reason": "taskgeo_too_few_points",
                                      "n": int(pred_points.shape[0])})

        res = _score_one_task((pred_points, sweep_pts, grasp.width, view_dir, self.spec, self.crit,
                               self.virtual_evidence, self.criterion, grasp.depth))
        result = score_from_official(res) if self.criterion == "official" else score_from_pad_result(res)
        if result.valid:
            result.info["TASKGEO_NOT_DIRECT"] = True
        result.info["taskgeo_source"] = pred.get("source")
        result.info["taskgeo_conf"] = pred.get("conf")
        result.info["taskgeo_n_virtual"] = pred.get("n_virtual")
        return result

    def score_batch(self, windows, full_scene_points, grasps, collision_points=None,
                     visibility_points=None) -> List[ScoreResult]:
        """Batched Scorer entry point (graspnet_bench.pipeline uses this
        instead of N calls to `__call__` when a scorer provides it -- see
        pipeline.run_scene_annotation's dispatch). `windows[i]` is the raw
        (un-denoised) local-frame crop for `grasps[i]` (frames.
        crop_local_window's output, after the pipeline's `reduce` stage,
        which is the identity for every reducer this task uses).

        1. Per-window sweep evidence (denoised) is computed up front on CPU
           -- cheap, no model involved (module docstring's raw/denoised split).
        2. All valid windows are sent to TaskGeoPredictor.predict_batch in
           GPU chunks of `self.chunk_size` items (model.taskgeo.py's own
           `infer_items` further sub-batches internally at its own
           `max_batch`; this chunk bounds how many raw windows are held/
           marshalled per predict_batch call).
        3. The CPU-only pad-support scoring pass that turns each prediction
           into a ScoreResult runs across `self.score_workers` processes
           when > 1 (falls back to sequential, with a warning, if process
           spawning fails -- e.g. inside some sandboxes)."""
        n = len(grasps)
        if n == 0:
            return []

        raw_list: List[Optional[np.ndarray]] = []
        sweep_list: List[Optional[np.ndarray]] = []
        view_dirs: List[np.ndarray] = []
        items = []
        item_index: List[int] = []  # items[k] corresponds to grasp item_index[k]
        tree = None
        sign = generator_frame_sign(self.cfg)
        if self.window == "train":
            from scipy.spatial import cKDTree
            full = np.asarray(full_scene_points, dtype=np.float64).reshape(-1, 3)
            tree = cKDTree(full)
            # search moves candidates: collide them with the full observation
            # (objects + table top); the model input stays objects-only
            coll_pts, coll_tree = full, tree
            if self.search == "prob" and collision_points is not None:
                coll_pts = np.asarray(collision_points, dtype=np.float64).reshape(-1, 3)
                coll_tree = cKDTree(coll_pts)
        for i, g in enumerate(grasps):
            vd = view_dir_in_grasp_frame(g) if self.use_view_dir else None
            vd = vd if vd is not None else np.zeros(3)
            view_dirs.append(vd)
            if tree is not None:
                # the model sees exactly its training window; nothing is gated
                # on the pipeline's small finger crop
                model_in, jaw = train_window(full, tree, g, self.cfg, self.spec)
                raw = model_in * sign                                  # our grasp frame
                query, vd_in = build_query12(g, self.cfg, jaw), vd * sign
                if self.search == "prob":                              # every variant's reach
                    from .prob_search import DEFAULT_DEPTHS_M, search_region
                    obs = search_region(coll_pts, coll_tree, g, max(max(DEFAULT_DEPTHS_M), g.depth))
                else:
                    obs = official_region(raw, g.width, g.depth)       # collision evidence
            else:
                raw = np.asarray(windows[i], dtype=np.float64).reshape(-1, 3)
                model_in, query, vd_in, obs = raw * sign, build_query12(g, self.cfg), vd * sign, raw
            if raw.shape[0] < 12:
                raw_list.append(None)
                sweep_list.append(None)
                continue
            raw_list.append(raw)
            if tree is not None:
                obs = evidence(obs, self.denoise)           # same evidence rule as direct
            elif self.denoise and len(obs) >= 12:
                from realcad.common import denoise as _denoise
                obs = _denoise(obs)
            sweep_list.append(obs)
            items.append({"points_grasp": model_in, "query12": query, "view_dir_grasp": vd_in,
                          "n_queries": self.n_queries, "keep_thresh": self.keep_thresh,
                          "surf_thresh": self.surf_thresh})
            item_index.append(i)

        pred_points: dict = {}
        pred_conf: dict = {}
        pred_support: dict = {}
        pred_extra: dict = {}
        for start in range(0, len(items), self.chunk_size):
            chunk = items[start:start + self.chunk_size]
            # --- the one call site to adjust if TaskGeoPredictor's real
            # signature/return keys differ from what was specified: ---
            outs = self.predictor.predict_batch(chunk)
            for local_i, out in zip(item_index[start:start + self.chunk_size], outs):
                pts = np.asarray(out["points"], dtype=np.float64).reshape(-1, 3)
                conf = out.get("conf")
                conf = (np.asarray(conf, dtype=np.float64).reshape(-1) if conf is not None
                        and np.size(conf) == len(pts) else np.ones(len(pts)))
                pts = pts * sign                                  # back to our grasp frame
                if not self.use_completed and out.get("source") is not None:
                    src = np.asarray(out["source"]).reshape(-1)
                    if len(src) == len(pts):
                        pts, conf = pts[src < 0.5], conf[src < 0.5]
                if tree is not None and self.search == "prob":
                    # same 2 mm voxel evidence, keeping each point's probability
                    from .candidates import voxel_downsample_indices
                    from .direct_scorer import EVIDENCE_VOXEL_M
                    keep_ix = voxel_downsample_indices(pts, EVIDENCE_VOXEL_M)
                    pts, conf = pts[keep_ix], conf[keep_ix]
                elif tree is not None:
                    import os
                    if os.environ.get("EGAD_PATCH_RANK") == "1":
                        # Keep probability weights aligned with the same 2 mm
                        # representative points used for the physical criterion.
                        from .candidates import voxel_downsample_indices
                        from .direct_scorer import EVIDENCE_VOXEL_M
                        keep_ix = voxel_downsample_indices(pts, EVIDENCE_VOXEL_M)
                        pts, conf = pts[keep_ix], conf[keep_ix]
                    else:
                        pts = evidence(pts, denoise=False)        # TaskGeo already denoised them
                pred_points[local_i] = pts
                pred_conf[local_i] = conf
                # closed-form centre / opening: every window point (our frame)
                # weighted by its continuous keep probability, when the model gives it
                kp = out.get("keep_prob")
                if self.search == "prob" and kp is not None and np.size(kp) == len(raw_list[local_i]):
                    pred_support[local_i] = (raw_list[local_i], np.asarray(kp, dtype=np.float64).reshape(-1))
                pred_extra[local_i] = out

        tasks = []
        task_index = []
        results: List[Optional[ScoreResult]] = [None] * n
        for i in range(n):
            if raw_list[i] is None:
                results[i] = ScoreResult(score=0.0, valid=False,
                                          info={"reason": "insufficient_unique_observations"})
                continue
            pts = pred_points.get(i)
            if pts is None or pts.shape[0] < 12:
                results[i] = ScoreResult(score=0.0, valid=False,
                                          info={"reason": "taskgeo_too_few_points",
                                                "n": 0 if pts is None else int(pts.shape[0])})
                continue
            if self.search == "prob":
                sup, sup_w = pred_support.get(i, (None, None))
                tasks.append((pts, pred_conf[i], sweep_list[i], grasps[i].width, grasps[i].depth,
                              view_dirs[i], sup, sup_w))
            else:
                tasks.append((pts, sweep_list[i], grasps[i].width, view_dirs[i], self.spec, self.crit,
                              self.virtual_evidence, self.criterion, grasps[i].depth))  # view dir: tier 2
            task_index.append(i)

        if tasks:
            if self.search == "prob":
                from .prob_search import apply_variant
                searched = _run_score_tasks(tasks, self.score_workers, fn=_search_one_task)
            else:
                scored = _run_score_tasks(tasks, self.score_workers)
            for k, i in enumerate(task_index):
                if self.search == "prob":
                    variant, result = searched[k]
                    apply_variant(grasps[i], variant)             # the candidate moves to the best variant
                else:
                    result = (score_from_official(scored[k]) if self.criterion == "official"
                              else score_from_pad_result(scored[k]))
                    # Isolated EGAD pilot: use probability-weighted local contact
                    # patches on TaskGeo's simplified observed geometry.
                    import os
                    if self.criterion == "official" and os.environ.get("EGAD_PATCH_RANK") == "1":
                        from .patch_rank import score_patch
                        raw_patch = np.asarray(raw_list[i], dtype=np.float64).reshape(-1, 3)
                        keep_prob = np.asarray(pred_extra[i].get("keep_prob"), dtype=np.float64).reshape(-1)
                        if len(keep_prob) != len(raw_patch):
                            raise ValueError("TaskGeo keep_prob must align with every raw observed point")
                        result = score_patch(result, scored[k], raw_patch, keep_prob,
                                             uniform=os.environ.get("EGAD_PATCH_UNIFORM") == "1",
                                             soft_contact=os.environ.get("EGAD_SOFT_CONTACT") == "1")
                    if self.criterion == "official" and self.visibility != "none" and visibility_points is not None:
                        tree, ranges = self._visibility_index(visibility_points)
                        occ = occluded_fraction(grasps[i], tree, ranges)
                        result = apply_visibility(result, occ, self.visibility)
                extra_i = pred_extra[i]
                if result.valid:
                    result.info["TASKGEO_NOT_DIRECT"] = True
                result.info["taskgeo_source"] = extra_i.get("source")
                result.info["taskgeo_conf"] = extra_i.get("conf")
                result.info["taskgeo_n_virtual"] = extra_i.get("n_virtual")
                results[i] = result

        return results


def _score_one_task(args):
    """Module-level (picklable) worker: one pad_support_evaluate + scoring
    tail. Must stay at module scope for ProcessPoolExecutor on Windows
    (spawn start method pickles the callable by import path)."""
    pred_points, sweep_points, width, view_dir, spec, crit, virtual_evidence, criterion, depth = args
    if criterion == "official":
        # contacts / force closure on TaskGeo's reduced geometry; collision and
        # "empty" on the observation (denoised, whole official finger reach).
        # Predicted points join the collision evidence only with virtual_evidence.
        scene = np.asarray(sweep_points, dtype=np.float64).reshape(-1, 3)
        if virtual_evidence:
            scene = np.r_[np.asarray(pred_points, dtype=np.float64).reshape(-1, 3), scene]
        return official_on_points(pred_points, scene, width, depth, view_dir)
    return _pad_support_on_predicted_points(pred_points, sweep_points, width, spec, crit, view_dir,
                                            virtual_evidence)


def _search_one_task(args):
    """Module-level (picklable) worker: prob_search.search on one candidate's
    kept points + keep probabilities; collision / empty on the observation."""
    from .prob_search import search
    pts, conf, obs, width, depth, view_dir, sup, sup_w = args
    return search(pts, conf, obs, width, depth, view_dir, support=sup, support_weights=sup_w)


def _run_score_tasks(tasks, score_workers: int, fn=None):
    """Runs `fn` (default `_score_one_task`) over `tasks`, in parallel across
    `score_workers` processes when > 1. Falls back to a sequential loop
    (with a warning) if the process pool cannot be created -- some
    sandboxed/restricted environments disallow spawning subprocesses."""
    fn = _score_one_task if fn is None else fn
    if score_workers <= 1:
        return [fn(t) for t in tasks]
    try:
        with ProcessPoolExecutor(max_workers=score_workers) as pool:
            return list(pool.map(fn, tasks))
    except Exception as exc:  # pragma: no cover - environment-dependent
        import warnings
        warnings.warn(f"parallel CPU scoring unavailable ({type(exc).__name__}: {exc}); "
                       f"falling back to sequential pad-support scoring", RuntimeWarning)
        return [fn(t) for t in tasks]


def _pad_support_on_predicted_points(pred_points_local, sweep_points_local, width, spec, crit,
                                      view_dir_local, virtual_evidence: bool = False):
    """Like direct_scorer.pad_support_on_points, but explicit about the
    split: CONTACT evidence = model-predicted points, SWEEP/collision
    evidence = the real observed window. Kept as a separate function
    (rather than overloading pad_support_on_points' default) so the two
    point sets can never accidentally collapse to the same array by a
    missed default."""
    import grasp_metrics as gm

    P = np.unique(np.asarray(pred_points_local, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(P) < 12:
        return {"state": "unknown", "reasons": ["insufficient_unique_observations"], "sides": {}}
    gp = local_gp(width)
    observed = observed_sides_from_view_dir(gp, view_dir_local)
    sweep = np.asarray(sweep_points_local, dtype=np.float64).reshape(-1, 3)
    if virtual_evidence:
        observed = {s: True for s in gm.PAD_SIDES}
        sweep = np.r_[sweep, P]
    sweep = np.unique(sweep, axis=0)
    c = gm.pad_cell_for_points(P, crit)
    heightmaps = {s: gm.pad_heightmap_from_points(P, gp, spec, s, c) for s in gm.PAD_SIDES}
    return gm.pad_support_evaluate(heightmaps, gp, spec, crit, sweep_points=sweep, observed=observed)


# Registers under "taskgeo" (graspnet_bench.hooks.load_scorer("taskgeo",
# checkpoint=..., device=...)). Registering is always safe -- only
# instantiating (i.e. actually calling load_scorer("taskgeo", ...)) needs
# models/taskgeo.py to exist, and raises TaskGeoUnavailable with a clear
# message if it does not yet.
register_scorer("taskgeo", TaskGeoPadSupportScorer)

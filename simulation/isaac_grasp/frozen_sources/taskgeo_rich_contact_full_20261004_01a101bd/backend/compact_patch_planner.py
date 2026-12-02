"""compact / compact_patch planners (Panda geometry, GIGA physics track).

Own isolated copy under artifacts/compact_patch/. Nothing here edits
another agent's code: `repo/` is a read-only snapshot of
artifacts/v2_attr/repo, and gpu_kernel.py / panda_collision_check.py /
panda_collision/ are copies from artifacts/taskgeo_local_pilot_20260929.

Pipeline (identical for both methods up to the final ranking):
  1. Same camera frame, object mask, table grid and 256-candidate proposer as
     artifacts/giga/panda/ours_planner_panda.py (rng seed 0).
  2. GPU bilateral pad-occupancy prefilter (gpu_kernel.select_candidates):
     256 -> 64 candidates.
  3. One batched TaskGeo forward over the 64 full `train_window`s.
  4. Continuous keep_prob convolved with a finger-pad kernel
     (gpu_kernel.compact_contact_points): only region points go into the
     official contact analysis; fallback to all kept points if a side has
     < 12 points. Collision/"empty" evidence is the untouched denoised
     observed official region.
  5. Official GraspNet criterion -> score_from_official (tiers 1..4), then
     visibility "demote" (tier 1 with occ > 0.2 -> tier-2 band).
  6. Ranking (the only difference between the two methods):
       key = final score, sorted descending, ties -> proposal order.
       Tier bands are disjoint, so validity always dominates:
         tier 1 (force closure at some mu in the official friction list,
                 no finger-box collision, not empty, occ <= 0.2)  [3, 3.9]
         tier 2 (incl. demoted tier 1)                             [1.9, 2.9]
         tier 3 / tier 4                                           < 1.9
       compact:        tier-1 score = 3 + (1-occ) * (1.1 - mu_official)
       compact_patch:  tier-1 score = 3 + (1-occ) * Q,
                       Q = S * clip(1.1 - mu*, 0, 0.9)  (prob_patch.py: the
                       probability-aware extension of patch_rank.score_patch;
                       continuous keep_prob over ALL raw window points, pad
                       kernel K, robust p-weighted plane per jaw,
                       mu* = max_j mu_j, S = min_j S_j,
                       S_j = sum pK / sum K * mass/spread guards, capped
                       TaskGeo completion as contact evidence only).
                       Applied before visibility, as the EGAD_PATCH_RANK=1
                       path of taskgeo_scorer.py applies score_patch.
       Tiers 2-4 keep the official score in both methods.
  7. Panda pre-grasp veto (panda_collision_check.check_pregrasp, default
     thresholds): walk the ranked list, return the first candidate whose open
     Panda hand at the 50 mm pre-grasp pose has < 3 observed points deeper
     than 2 mm inside the hand/finger meshes. All rejected -> no grasp (same
     as eval49_panda_server --pregrasp-veto).
"""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import copy
import sys
import time
from math import cos, sin
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, f"{_ARTIFACT_ROOT}/giga/GIGA/src")
sys.path.insert(0, str(HERE / "repo"))
sys.path.insert(0, str(HERE))

from scipy.spatial import cKDTree  # noqa: E402

from vgn.grasp import Grasp as VGNGrasp  # noqa: E402
from vgn.utils.transform import Rotation as VGNRotation  # noqa: E402
from vgn.utils.transform import Transform  # noqa: E402

from graspnet_bench.candidates import propose_candidates_single_view  # noqa: E402
from graspnet_bench.gripper import GripperParams  # noqa: E402
from graspnet_bench.taskgeo_scorer import (  # noqa: E402
    TaskGeoPadSupportScorer, train_window, build_query12, generator_frame_sign,
    _score_one_task)
from graspnet_bench.direct_scorer import (  # noqa: E402
    evidence, official_region, score_from_official, view_dir_in_grasp_frame)
from graspnet_bench.visibility import (  # noqa: E402
    occluded_fraction, apply_visibility, build_visibility_index)
from graspnet_bench.hooks import ScoreResult  # noqa: E402
from models.taskgeo import infer_items  # noqa: E402
from sim_bench import frames as sim_frames  # noqa: E402

from gpu_kernel import select_candidates, compact_contact_points  # noqa: E402
from panda_collision_check import check_pregrasp  # noqa: E402
from prob_patch import completion_points, score_prob_patch  # noqa: E402
from panda_contact import repair_contacts  # noqa: E402

TABLE_HEIGHT_M = 0.05
OBJECT_POINT_MARGIN_M = 0.008
PANDA_MAX_WIDTH_M = 0.08
PANDA_GRIPPER = GripperParams(
    finger_height=0.021, finger_thickness=0.0264, depth_base=0.046, max_width=0.08,
    depth_bins=(0.01, 0.02, 0.03, 0.04),
)
CHECKPOINT = f"{_ARTIFACT_ROOT}/v2_night/panda/model/best.pt"
CONFIG_PATH = str(HERE / "panda_config" / "franka_panda.json")
METHODS = ("compact", "compact_patch")


def _camera_on_sphere(origin, radius, theta, phi):
    eye = np.r_[radius * sin(theta) * cos(phi), radius * sin(theta) * sin(phi),
                radius * cos(theta)]
    return Transform.look_at(eye, np.zeros(3), np.array([0.0, 0.0, 1.0])) * origin.inverse()


def _actual_camera(extrinsic):
    E = np.asarray(extrinsic, dtype=np.float64)
    if E.shape != (4, 4) or not np.all(np.isfinite(E)):
        raise ValueError("camera_extrinsic must be a finite 4x4 matrix")
    if not np.allclose(E[3], [0., 0., 0., 1.], atol=1e-8):
        raise ValueError("invalid camera homogeneous row")
    R = E[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1., atol=1e-6):
        raise ValueError("camera rotation must be proper orthonormal")
    return Transform(VGNRotation.from_matrix(R), E[:3, 3])


class CompactPlanner:
    def __init__(self, checkpoint=None, method="compact_patch", budget=64, model_batch=64,
                 pregrasp_veto=True, compaction=True, completion=True):
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        self.method = method
        self.completion = bool(completion)
        self.budget = int(budget)
        self.model_batch = int(model_batch)
        self.pregrasp_veto = bool(pregrasp_veto)
        self.compaction = bool(compaction)
        self.checkpoint = checkpoint or CHECKPOINT
        self.scorer = TaskGeoPadSupportScorer(
            checkpoint=self.checkpoint, device="cuda", config_path=CONFIG_PATH,
            keep_thresh=0.7, surf_thresh=0.8, window="train", criterion="official",
            visibility="demote")
        self.gripper = PANDA_GRIPPER

    # ------------------------------------------------------------------ scoring
    def _analyse(self, grasps, full_scene_points, visibility_points, times):
        """Steps 3-5 up to the official raw result per candidate (shared by
        both methods). Mirrors TaskGeoPadSupportScorer.score_batch for
        window='train', criterion='official', search='none'."""
        sc = self.scorer
        n = len(grasps)
        sign = generator_frame_sign(sc.cfg)
        full = np.asarray(full_scene_points, dtype=np.float64).reshape(-1, 3)
        tree = cKDTree(full)
        raw_list, sweep_list, view_dirs, items, item_index = [], [], [], [], []
        for g in grasps:
            vd = view_dir_in_grasp_frame(g) if sc.use_view_dir else None
            vd = vd if vd is not None else np.zeros(3)
            view_dirs.append(vd)
            model_in, jaw = train_window(full, tree, g, sc.cfg, sc.spec)
            raw = model_in * sign
            if raw.shape[0] < 12:
                raw_list.append(None)
                sweep_list.append(None)
                continue
            raw_list.append(raw)
            sweep_list.append(evidence(official_region(raw, g.width, g.depth), sc.denoise))
            items.append({"points_grasp": model_in, "query12": build_query12(g, sc.cfg, jaw),
                          "view_dir_grasp": vd * sign, "n_queries": sc.n_queries,
                          "keep_thresh": sc.keep_thresh, "surf_thresh": sc.surf_thresh})
            item_index.append(len(raw_list) - 1)
        times["window_s"] = time.perf_counter() - times["_t"]

        t = time.perf_counter()
        outs = []
        pred = sc.predictor
        # Same outer chunking as score_batch (chunk_size 128): infer_items seeds
        # its per-item rng by position inside each call.
        for start in range(0, len(items), sc.chunk_size):
            outs.extend(infer_items(pred.model, pred.cfg, items[start:start + sc.chunk_size],
                                    pred.device, n_queries=sc.n_queries,
                                    keep_thresh=sc.keep_thresh, surf_thresh=sc.surf_thresh,
                                    max_batch=self.model_batch))
        times["taskgeo_s"] = time.perf_counter() - t

        pred_points, pred_extra = {}, {}
        for i, out in zip(item_index, outs):
            pts = np.asarray(out["points"], dtype=np.float64).reshape(-1, 3) * sign
            src = out.get("source")
            if src is not None:
                src = np.asarray(src).reshape(-1)
                if len(src) == len(pts):
                    pts = pts[src < 0.5]
            pred_points[i] = evidence(pts, denoise=False)
            pred_extra[i] = out

        t = time.perf_counter()
        compaction_stats = {}
        if self.compaction and pred_points:
            pred_points, compaction_stats = compact_contact_points(
                raw_list, pred_extra, pred_points, grasps, sign)
        times["contact_region_s"] = time.perf_counter() - t

        t = time.perf_counter()
        # Fresh per request: DirectPadSupportScorer._visibility_index caches by
        # id(array), which can be recycled by the next request's array.
        vis_tree, vis_ranges = build_visibility_index(visibility_points)
        rows = [None] * n
        for i in range(n):
            if raw_list[i] is None:
                rows[i] = {"invalid": ScoreResult(score=0.0, valid=False,
                                                  info={"reason": "insufficient_unique_observations"})}
                continue
            pts = pred_points.get(i)
            if pts is None or pts.shape[0] < 12:
                rows[i] = {"invalid": ScoreResult(score=0.0, valid=False,
                                                  info={"reason": "taskgeo_too_few_points"})}
                continue
            res = _score_one_task((pts, sweep_list[i], grasps[i].width, view_dirs[i], sc.spec,
                                   sc.crit, sc.virtual_evidence, "official", grasps[i].depth))
            kp = np.asarray(pred_extra[i].get("keep_prob"), dtype=np.float64).reshape(-1)
            if len(kp) != len(raw_list[i]):
                raise ValueError("TaskGeo keep_prob must align with every raw observed point")
            res = repair_contacts(res, raw_list[i], kp, keep_thresh=sc.keep_thresh)
            rows[i] = {"res": res, "raw": raw_list[i], "keep_prob": kp, "pred": pred_extra[i],
                       "occ": occluded_fraction(grasps[i], vis_tree, vis_ranges)}
        times["analytic_s"] = time.perf_counter() - t
        return rows, compaction_stats

    def _final(self, rows, variant):
        """Final ScoreResult per candidate for `variant` (step 6)."""
        sign = generator_frame_sign(self.scorer.cfg)
        out = []
        for row in rows:
            if "invalid" in row:
                out.append(row["invalid"])
                continue
            base = score_from_official(row["res"])
            base.info.update(criterion="panda_contact_official_collision",
                             contact_geometry=row["res"]["contact_geometry"])
            if variant == "compact_patch" and base.info.get("tier") == 1:
                virtual = (completion_points(row["pred"], row["raw"], row["keep_prob"], sign)
                           if self.completion else None)
                base = score_prob_patch(base, row["res"], row["raw"], row["keep_prob"], virtual)
            out.append(apply_visibility(base, row["occ"], "demote"))
        return out

    @staticmethod
    def _order(results):
        idx = [i for i, r in enumerate(results) if r.valid]
        return sorted(idx, key=lambda i: results[i].score, reverse=True)  # stable ties

    def _to_vgn(self, g, T_world_cam):
        R_world = T_world_cam.rotation.as_matrix() @ g.R
        tcp_world = T_world_cam.rotation.apply(g.tcp) + T_world_cam.translation
        R_sim, t_sim, width = sim_frames.ours_to_sim(
            sim_frames.Grasp(R=R_world, tcp=tcp_world, jaw_width_m=g.width))
        width = float(np.clip(width, 0.0, PANDA_MAX_WIDTH_M))
        return VGNGrasp(Transform(VGNRotation.from_matrix(R_sim), t_sim), width)

    def _veto_walk(self, order, grasps, T_world_cam, pts_world, cache):
        """First rank (index into `order`) that passes the pre-grasp check."""
        n_rej = 0
        for rank, i in enumerate(order):
            if i not in cache:
                cache[i] = check_pregrasp(self._to_vgn(grasps[i], T_world_cam), pts_world)
            if not cache[i]["reject"]:
                return rank, n_rej
            n_rej += 1
        return None, n_rej

    # ------------------------------------------------------------------ planning
    def plan_from_points(self, pts_world, size=0.3, camera_extrinsic=None):
        """Returns (grasps, scores, t_plan_s, diag). Only the primary method's
        path is inside t_plan; the other variant is computed afterwards for
        the top-grasp agreement diagnostic."""
        t0 = time.perf_counter()
        times = {}
        pts_world = np.asarray(pts_world, dtype=np.float64)
        diag = {"method": self.method}
        if pts_world.shape[0] == 0:
            return [], [], time.perf_counter() - t0, dict(diag, reason="empty_cloud")

        origin = Transform(VGNRotation.identity(), np.r_[size / 2.0, size / 2.0, size / 3.0])
        if camera_extrinsic is None:
            raise ValueError("EGAD model comparison requires actual camera_extrinsic")
        T_cam_world = _actual_camera(camera_extrinsic)
        diag["camera_source"] = "request"
        T_world_cam = T_cam_world.inverse()
        pts_cam = T_cam_world.rotation.apply(pts_world) + T_cam_world.translation
        obj_mask = pts_world[:, 2] > (TABLE_HEIGHT_M + OBJECT_POINT_MARGIN_M)
        obj_pts_world, obj_pts_cam = pts_world[obj_mask], pts_cam[obj_mask]
        if obj_pts_world.shape[0] == 0:
            return [], [], time.perf_counter() - t0, dict(diag, reason="no_object_points")
        lo, hi = obj_pts_world[:, :2].min(axis=0), obj_pts_world[:, :2].max(axis=0)
        pad = 0.02
        gx, gy = np.meshgrid(np.clip(np.linspace(lo[0] - pad, hi[0] + pad, 40), 0.0, size),
                             np.clip(np.linspace(lo[1] - pad, hi[1] + pad, 40), 0.0, size))
        table_world = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, TABLE_HEIGHT_M)], axis=1)
        table_cam = T_cam_world.rotation.apply(table_world) + T_cam_world.translation
        full_pts_cam = np.concatenate([obj_pts_cam, table_cam], axis=0)
        up_cam = T_cam_world.rotation.apply(np.array([0.0, 0.0, 1.0]))
        up_cam /= np.linalg.norm(up_cam)

        batch = propose_candidates_single_view(
            obj_pts_cam, collision_points=full_pts_cam, n_points=300, n_angles=6,
            depths=(0.01, 0.02), gripper=self.gripper, width_margin_m=0.015,
            max_candidates=256, up=up_cam, rng=np.random.default_rng(0))
        proposed = list(batch.grasps)
        times["propose_s"] = time.perf_counter() - t0
        diag["n_proposed"] = len(proposed)
        if not proposed:
            return [], [], time.perf_counter() - t0, dict(diag, reason="no_candidates", times=times)

        t = time.perf_counter()
        if self.budget < len(proposed):
            sel, _ = select_candidates(proposed, full_pts_cam, self.gripper, budget=self.budget)
        else:
            sel = list(range(len(proposed)))
        grasps = [proposed[i] for i in sel]
        times["prefilter_s"] = time.perf_counter() - t
        diag["n_selected"] = len(grasps)

        times["_t"] = time.perf_counter()
        rows, cstats = self._analyse(grasps, obj_pts_cam, full_pts_cam, times)
        del times["_t"]
        diag["compaction_windows"] = len(cstats)
        diag["compaction_fallback"] = int(sum(bool(s["fallback"]) for s in cstats.values()))

        t = time.perf_counter()
        primary = self._final(rows, self.method)
        order = self._order(primary)
        times["rank_s"] = time.perf_counter() - t

        t = time.perf_counter()
        cache = {}
        if self.pregrasp_veto:
            pick, n_rej = self._veto_walk(order, grasps, T_world_cam, pts_world, cache)
        else:
            pick, n_rej = (0 if order else None), 0
        times["veto_s"] = time.perf_counter() - t
        if pick is None:
            out_g, out_s = [], []
        elif self.pregrasp_veto:
            i = order[pick]
            out_g, out_s = [self._to_vgn(grasps[i], T_world_cam)], [float(primary[i].score)]
        else:
            out_g = [self._to_vgn(grasps[i], T_world_cam) for i in order]
            out_s = [float(primary[i].score) for i in order]
        t_plan = time.perf_counter() - t0

        # ---- diagnostics (outside t_plan) ----
        alt_name = "compact" if self.method == "compact_patch" else "compact_patch"
        alt = self._final(rows, alt_name)
        alt_order = self._order(alt)
        if self.pregrasp_veto:
            alt_pick, alt_rej = self._veto_walk(alt_order, grasps, T_world_cam, pts_world, cache)
        else:
            alt_pick, alt_rej = (0 if alt_order else None), 0

        def summary(results, order_, pick_, n_rej_):
            top_pre = order_[0] if order_ else None
            top = order_[pick_] if pick_ is not None else None
            d = {"top_pre": None if top_pre is None else int(sel[top_pre]),
                 "top": None if top is None else int(sel[top]),
                 "pick_rank": pick_, "n_vetoed": int(n_rej_)}
            if top is not None:
                info = results[top].info
                d.update(score=float(results[top].score), tier=info.get("tier"),
                         mu=info.get("mu"), occ=info.get("occ"),
                         patch_mu=info.get("patch_mu"), patch_support=info.get("patch_support"),
                         patch_virtual=info.get("patch_virtual"),
                         patch_degenerate=info.get("patch_degenerate"))
            return d

        diag[self.method] = summary(primary, order, pick, n_rej)
        diag[alt_name] = summary(alt, alt_order, alt_pick, alt_rej)
        diag["n_valid"] = len(order)
        diag["n_tier1"] = int(sum(1 for r in primary if r.valid and r.info.get("tier") == 1))
        diag["same_top_pre"] = diag["compact"]["top_pre"] == diag["compact_patch"]["top_pre"]
        diag["same_top"] = diag["compact"]["top"] == diag["compact_patch"]["top"]
        diag["t_plan"] = float(t_plan)
        diag["times"] = {k: float(v) for k, v in times.items()}
        diag["candidates"] = []
        for i, result in enumerate(primary):
            info = result.info
            reasons = []
            if not result.valid:
                reasons.append(str(info.get("reason", "invalid_score")))
            if info.get("collision"):
                reasons.append("official_observed_collision")
            if info.get("empty"):
                reasons.append("official_empty")
            if i in cache and cache[i]["reject"]:
                reasons.extend(cache[i]["reasons"])
            diag["candidates"].append({"proposal_id": int(sel[i]), "score": float(result.score),
                                        "valid": bool(result.valid), "tier": info.get("tier"),
                                        "rejection_reasons": reasons})
        return out_g, out_s, t_plan, diag

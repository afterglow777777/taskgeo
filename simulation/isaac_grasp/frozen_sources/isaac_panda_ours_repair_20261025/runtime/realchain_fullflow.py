"""Score explicit real-code candidates with the locked Panda rich full flow.

Offline/Isaac adapter only. No candidate regeneration, centroid reranking, robot
commands, or pose correction occurs here. Candidate coordinates are camera metres
with closing +x, pad-width +y and approach +z; the origin is the contact centre.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


class RealChainFullFlow:
    def __init__(self, model_dir: Path, geometry, device="cuda:0"):
        from elfin_panda_model import NativePandaModel
        self.owner = NativePandaModel(model_dir, device, geometry, table_crop=False)
        self.planner = self.owner.planner
        self.geometry = geometry
        self.identity = dict(self.owner.identity)
        self.identity["candidate_source"] = "explicit_realchain_frontend_candidates"
        self.identity["selection"] = "native_fullflow_score_order_then_native_pregrasp_veto"

    def score(self, candidates, object_points_camera, scene_points_camera):
        from graspnet_bench.frames import Grasp
        import compact_patch_planner as cpp
        from panda_contact_origin import panda_contact_origin

        objects = np.asarray(object_points_camera, dtype=np.float64)
        scene = np.asarray(scene_points_camera, dtype=np.float64)
        for points in (objects, scene):
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError("finite camera-frame Nx3 cloud required")
        grasps = []
        for index, row in enumerate(candidates):
            T = np.asarray(row["camera_from_contact"], dtype=np.float64)
            if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
                raise ValueError("invalid candidate transform")
            if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-7) or np.linalg.det(T[:3, :3]) < .999999:
                raise ValueError("candidate rotation is not rigid")
            width = float(row["width_m"])
            depth = float(row["engagement_depth_m"])
            if not 0 < width <= self.geometry.max_effective_opening_m or not np.isfinite(depth) or depth <= 0:
                raise ValueError("candidate width/depth is outside the declared Panda contract")
            grasps.append(Grasp(R=T[:3, :3], tcp=T[:3, 3], width=width, depth=depth,
                                info={"jaw_span": width, "source_candidate_id": row.get("candidate_id", index)}))
        if not grasps:
            return dict(identity=self.identity, ranked=[], stages=[], reason="no_geometric_candidate")

        started = time.perf_counter()
        times = {"_t": started}
        planner = self.planner
        planner.denoise_stats = {}
        # The native scorer consumes camera coordinates. Identity makes native
        # pregrasp geometry use that same camera frame, without an Isaac ROI shift.
        camera_identity = cpp._actual_camera(np.eye(4))
        with panda_contact_origin(self.geometry) as origin:
            analyses, _ = planner._analyse(grasps, objects, scene, times)
            scores = planner._final(analyses, planner.method)
            order = planner._order(scores)
            veto = {}
            ranked = []
            for rank, index in enumerate(order, 1):
                pick, rejected = planner._veto_walk([index], grasps, camera_identity, scene, veto)
                if (pick is None) != bool(veto[index]["reject"]):
                    raise RuntimeError("native veto disagrees with its recorded decision")
                ranked.append(dict(candidate_index=index,
                    candidate_id=candidates[index].get("candidate_id", index), native_rank=rank,
                    score=float(scores[index].score), valid=bool(scores[index].valid),
                    native_pregrasp_rejected=bool(rejected),
                    pregrasp=veto[index], details=scores[index].info,
                    camera_from_contact=np.asarray(candidates[index]["camera_from_contact"]).tolist(),
                    width_m=float(candidates[index]["width_m"])))
            origin_receipt = origin.as_dict()

        stages = []
        for index, (row, score) in enumerate(zip(analyses, scores)):
            pred = row.get("pred", {})
            stages.append(dict(candidate_index=index, candidate_id=candidates[index].get("candidate_id", index),
                score=float(score.score), valid=bool(score.valid), details=score.info,
                raw_points=row.get("raw"), corrected_kept_points=row.get("corrected"),
                kept_probabilities=row.get("keep_prob"), kept_contact_weights=row.get("contact_weight"),
                prediction=pred, contact_analysis=row.get("res"), occlusion=row.get("occ")))
        chosen = next((r for r in ranked if not r["native_pregrasp_rejected"]), None)
        return dict(identity=self.identity, ranked=ranked, stages=stages,
                    selected_candidate_index=None if chosen is None else chosen["candidate_index"],
                    selected_native_rank=None if chosen is None else chosen["native_rank"],
                    candidate_origin=origin_receipt,
                    timing_seconds={k: float(v) for k, v in times.items() if k != "_t"},
                    elapsed_seconds=time.perf_counter()-started,
                    denoise=getattr(planner, "denoise_stats", {}),
                    all_candidate_poses_preserved=True, pose_height_projection=False,
                    centroid_reranking=False)

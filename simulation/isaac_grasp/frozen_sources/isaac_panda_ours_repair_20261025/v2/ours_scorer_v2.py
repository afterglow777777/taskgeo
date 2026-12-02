"""Ours v2 scoring + clutter ranking, shared by the in-process path and the GPU service (P1).

Scoring is v1 realchain_fullflow.RealChainFullFlow.score, called unchanged (r60c
checkpoint bf32e48e).  On top of its per-candidate (score, valid, native pregrasp veto)
this module applies the real clutter removal order (clutter_oneclick.run_step step 5)
and the real NMS to build the native candidate list for the common gate.

RealChainFullFlow only vetoes the candidates its planner marks valid; the real clutter
ranking also lists non-valid candidates after all valid ones.  For a non-valid candidate
reached by the walk, the identical native veto call (planner._veto_walk on the same
Grasp construction, camera-identity frame and Panda contact origin) is evaluated.
"""
from __future__ import annotations

import time

import numpy as np

from common_v2 import NATIVE_TOP_K, OURS_MODEL_DIR, L
from ours_clutter_v2 import clutter_order, nms_walk, tier1_valid

PANDA = L / "compat/assets/panda_urdf"


def panda_geometry():
    from panda_hand import PandaContactFrame
    return PandaContactFrame.from_assets(PANDA / "hand.urdf", PANDA / "meshes/collision/hand.obj",
                                         PANDA / "meshes/collision/finger.obj")


class ClutterScorer:
    def __init__(self, model_dir=OURS_MODEL_DIR, device="cuda:0", frontend=None, model_frame=None):
        import os
        from realchain_fullflow import RealChainFullFlow
        from ours_clutter_v2 import ClutterFrontend
        from ours_frame_v23 import REVISION, finger_midlength_shift_m
        self.geometry = panda_geometry()
        self.flow = RealChainFullFlow(model_dir, self.geometry, device)
        self.frontend = frontend or ClutterFrontend()
        self.nms = self.frontend.real["nms"]
        # v2.2 (default) = network in contact frame C; v2.3 = network at finger mid-length.
        self.model_frame = model_frame or os.environ.get("OURS_MODEL_FRAME", "v22")
        self.model_frame_shift_m = finger_midlength_shift_m(self.frontend.G)
        self.identity = dict(self.flow.identity)
        self.identity.update(candidate_source="clutter_oneclick_v2_panda_dz_shift",
                             selection="clutter_removal_order_then_native_veto_then_real_nms",
                             frontend=self.frontend.describe(),
                             model_frame=dict(mode=self.model_frame,
                                              revision=REVISION if self.model_frame == "v23" else "v2.2_contact_frame",
                                              shift_toward_palm_m=self.model_frame_shift_m if self.model_frame == "v23" else 0.0,
                                              derivation="s = -(G.finger_z[0] + G.finger_z[1]) / 2 from Panda collision mesh"))

    def _veto_one(self, cand, scene_points_camera):
        from graspnet_bench.frames import Grasp
        import compact_patch_planner as cpp
        from panda_contact_origin import panda_contact_origin
        T = np.asarray(cand["camera_from_contact"], dtype=np.float64)
        g = Grasp(R=T[:3, :3], tcp=T[:3, 3], width=float(cand["width_m"]),
                  depth=float(cand["engagement_depth_m"]),
                  info={"jaw_span": float(cand["width_m"]), "source_candidate_id": cand.get("candidate_id")})
        camera_identity = cpp._actual_camera(np.eye(4))
        cache = {}
        with panda_contact_origin(self.geometry):
            pick, _ = self.flow.planner._veto_walk([0], [g], camera_identity, scene_points_camera, cache)
        return pick is None, cache[0]

    def plan(self, request: dict) -> dict:
        import torch
        started = time.perf_counter()
        seed = int(request["seed"])
        cands = request["candidates"]
        objs = request["objects"]
        objects_pts = np.asarray(request["object_points_camera"], dtype=np.float64)
        scene_pts = np.asarray(request["scene_points_camera"], dtype=np.float64)
        top_k = int(request.get("top_k", NATIVE_TOP_K))
        # Same RNG discipline as v1: global numpy/torch seeded with the method stream seed
        # immediately before the native scorer runs.
        np.random.seed(seed)
        torch.manual_seed(seed)
        # Reject only candidates that cannot be executed by the declared Panda
        # contract. Keep original indices so every legal candidate follows the
        # same scoring, ranking and common-gate path.
        n = len(cands)
        retained, legal_indices, rejected_contract = [], [], []
        for i, row in enumerate(cands):
            width = float(row["width_m"]); depth = float(row["engagement_depth_m"])
            if (np.isfinite(width) and np.isfinite(depth)
                    and 0 < width <= self.geometry.max_effective_opening_m and depth > 0):
                retained.append(row); legal_indices.append(i)
            else:
                rejected_contract.append(dict(candidate_index=i,
                    candidate_id=row.get("candidate_id", i), width_m=width,
                    engagement_depth_m=depth))
        rejected_indices = {r["candidate_index"] for r in rejected_contract}
        from ours_frame_v23 import model_frame
        with model_frame(self.flow.planner, self.model_frame, self.model_frame_shift_m):
            scored = self.flow.score(retained, objects_pts, scene_pts)
        local_stages = scored.pop("stages")
        for row in scored.get("ranked", []):
            row["candidate_index"] = legal_indices[row["candidate_index"]]
        if scored.get("selected_candidate_index") is not None:
            scored["selected_candidate_index"] = legal_indices[scored["selected_candidate_index"]]
        stages = [dict(candidate_index=i, candidate_id=cands[i].get("candidate_id", i),
                       score=float("-inf"), valid=False, details=dict(contract_rejected=True))
                  for i in range(n)]
        for local, stage in enumerate(local_stages):
            stage["candidate_index"] = legal_indices[local]
            stages[legal_indices[local]] = stage
        scores = [float(stages[i]["score"]) for i in range(n)]
        valid = tier1_valid(scores, [bool(stages[i]["valid"]) for i in range(n)])
        scored["candidate_contract_filter"] = dict(
            n_input=n, n_retained=len(retained), n_rejected=len(rejected_contract),
            rejected=rejected_contract)
        known = {r["candidate_index"]: bool(r["native_pregrasp_rejected"]) for r in scored["ranked"]}
        extra_veto = {}

        def vetoed(i):
            if i in known:
                return known[i]
            rejected, detail = self._veto_one(cands[i], scene_pts)
            extra_veto[i] = dict(rejected=rejected, detail=detail)
            return rejected

        order, obj_rows = clutter_order(cands, objs, scores, valid, layer_m=self.frontend.LAYER_M)
        order = [i for i in order if i not in rejected_indices]
        picked, decisions = nms_walk(order, cands, self.nms, vetoed, top_k)
        native = [dict(native_rank=r + 1, candidate_index=i, candidate_id=cands[i].get("candidate_id", i),
                       obj=int(cands[i]["obj"]), score=scores[i], valid=valid[i],
                       camera_from_contact=np.asarray(cands[i]["camera_from_contact"]).tolist(),
                       width_m=float(cands[i]["width_m"]))
                  for r, i in enumerate(picked)]
        return dict(identity=self.identity, scored=scored, scores=scores, valid=valid,
                    clutter_order=order[:max(top_k * 20, 1000)], objects=obj_rows, native=native,
                    veto_decisions_walked={int(k): v for k, v in decisions.items()},
                    extra_veto={int(k): v for k, v in extra_veto.items()},
                    stages={int(i): stages[i] for i in picked[:top_k]},
                    n_candidates=n, n_valid=int(sum(valid)), seed=seed,
                    service_elapsed_s=time.perf_counter() - started)

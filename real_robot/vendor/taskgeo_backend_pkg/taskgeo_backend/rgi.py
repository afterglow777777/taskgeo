# -*- coding: utf-8 -*-
"""Fast, output-equivalent drop-in for the real-robot ``pgi_parser`` RGIPlanner.

The parser package (pgi_parser/package or PGI14080_TaskGeo_B310_E60_v1) is the
reference for real parallel grippers: any ``gripper.json`` (via
``RGI14_GEOMETRY_CONFIG``) + its checkpoint.  It must be the configured root,
and the geometry chosen, *before* this package is imported::

    import os
    os.environ['TASKGEO_FROZEN_ROOT'] = r'...\\pgi_parser\\package'      # parser code (read-only)
    os.environ['RGI14_GEOMETRY_CONFIG'] = r'...\\gripper.json'          # gripper geometry
    from taskgeo_backend.rgi import FastRGIPlanner
    planner = FastRGIPlanner('final.pt', device='cuda')
    result = planner.plan(points_base, T_base_camera, table_z_m=0.0, roi=None, return_candidates=True)

``FastRGIPlanner`` subclasses the parser's RGIPlanner (same constructor checks,
same model, same output dict) and changes only the execution of ``plan``:

* candidates: the exact GPU proposer in its pgi_parser variant (finger
  [d - L, d], TCP shifted by -Z_HI) -- bit-identical candidates;
* network: the two-phase rich inference (same batch size as the parser by
  default); the query/completion branch runs only for windows whose official
  tier is 1 and that survive the pregrasp check, the only rows whose score
  reads the virtual points (rich_patch_score returns non-tier-1 rows
  unchanged, pregrasp-rejected rows are dropped); batched GPU visibility gate;
* per-row analytic (the parser's own functions) in a thread pool.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _frozen

_frozen.setup()

import rgi_geometry as geo  # noqa: E402
from planner import RGIPlanner, crop_window, prefilter, rigid, finite_json  # noqa: E402
from graspnet_bench.candidates import voxel_downsample  # noqa: E402
from graspnet_bench.direct_scorer import official_on_points, score_from_official, view_dir_in_grasp_frame  # noqa: E402
from graspnet_bench.visibility import build_visibility_index, occluded_fraction, apply_visibility  # noqa: E402
from denoise import denoise  # noqa: E402

from .proposer import propose_candidates_single_view, propose_top_down, ProposalStats  # noqa: E402
from .inference import RichInference, prediction_dict  # noqa: E402
from .timing import Timer  # noqa: E402


class FastRGIPlanner(RGIPlanner):
    def __init__(self, checkpoint, device='cuda', model_batch=16, allow_reference_fixture=False, *,
                 threads=8, completion_subset=True, gpu_proposer=True, knn_batch=None, sync_timers=False):
        with _frozen.trusted_load():
            super().__init__(checkpoint, device, model_batch, allow_reference_fixture)
        gpu = str(device).startswith('cuda')
        self.inference = RichInference(self.model, self.cfg, self.device, max_batch=model_batch,
                                       n_queries=2048, keep_thresh=.7, surf_thresh=.8,
                                       knn_batch=knn_batch, gpu_visibility=gpu, threads=threads)
        self.threads, self.completion_subset = int(threads), bool(completion_subset)
        self.gpu_proposer = bool(gpu_proposer and gpu)
        self.sync_timers = sync_timers
        self._pool = ThreadPoolExecutor(max_workers=self.threads) if self.threads > 1 else None

    @staticmethod
    def _world_pose(T, g):
        """Camera-frame proposal -> T_world_grasp (the one matrix code for candidates and the filter)."""
        outT = np.eye(4)
        outT[:3, :3] = T[:3, :3] @ g.R
        outT[:3, 3] = T[:3, :3] @ g.tcp + T[:3, 3]
        return outT

    def _map(self, fn, xs):
        return list(self._pool.map(fn, xs)) if self._pool is not None else [fn(x) for x in xs]

    def plan(self, points_base, T_base_camera, *, table_z_m=0., roi=None, return_candidates=False,
             feasible=None, top_down=None):
        """Same as the parser's plan; two optional, default-off additions ([planner_20261112]):

        feasible: callable ``(T_world_grasp 4x4, width_m) -> (ok, reason)``. Applied to every
            proposal *before* the budget (64) selection, in the exact output convention of the
            ranked candidates (origin pad centre, x closing, z approach; same matrix code), so
            the budget is spent only on poses the caller's execution gates would accept.
        top_down: dict ``clearance_m`` (finger front above the table, required), ``max_depth_m``
            (optional cap, default Z_HI + PAD_DEPTH/2 = full pad engagement): adds top-down
            proposals (``proposer.propose_top_down``) to the antipodal ones. Both kinds then go
            through the same filter, prefilter, network and analytic ranking.
        None for both = the previous behaviour and output, bit for bit."""
        start = time.perf_counter()
        T_ = Timer(sync=self.sync_timers)
        stats = {}
        P = np.asarray(points_base, float)
        if P.ndim != 2 or P.shape[1] != 3 or not np.isfinite(P).all():
            raise ValueError('points must be finite Nx3 metres')
        T = rigid(T_base_camera)
        if not np.isfinite(table_z_m):
            raise ValueError('table_z_m must be finite')
        if roi is not None:
            roi = np.asarray(roi, float).reshape(2, 3)
            if not np.isfinite(roi).all() or not np.all(roi[1] > roi[0]):
                raise ValueError('ROI must be finite [lo_xyz,hi_xyz]')
            P = P[np.all((P >= roi[0]) & (P <= roi[1]), axis=1)]
        camera = (P - T[:3, 3]) @ T[:3, :3]
        objects = camera[P[:, 2] > table_z_m + geo.CONFIG['planner']['object_point_margin_m']]
        diag = {'checkpoint_sha256': self.checkpoint_sha, 'geometry_sha256': geo.geometry_sha256(),
                'geometry': geo.G.get('name', 'configured_parallel_gripper'), 'input_points': len(P),
                'geometry_status': geo.CONFIG.get('geometry_status'),
                'body_boxes_provided': bool(geo.CONFIG.get('body_boxes_m')),
                'generator_frame_sign': self.sign.tolist(), 'validation_scope': 'observed_proxy_geometry_only'}

        def none(reason):
            diag['acceleration'] = dict(times=dict(T_.times), stats=stats)
            return dict(schema='rgi14_grasp_result_v1', no_grasp=True, reason=reason,
                        elapsed_s=time.perf_counter() - start, diagnostics=diag)
        if len(objects) < 12:
            return none('insufficient_object_points')
        pcfg = geo.CONFIG['planner']
        with T_('propose'):
            st = ProposalStats()
            batch = propose_candidates_single_view(
                objects, collision_points=camera, n_points=pcfg['n_points'], n_angles=pcfg['n_angles'],
                depths=pcfg['depths_m'], gripper=self.gripper, width_margin_m=pcfg['width_margin_m'],
                min_width=pcfg['min_width_m'], voxel_m=pcfg['voxel_m'], seed_voxel_m=pcfg['seed_voxel_m'],
                max_candidates=pcfg['max_candidates'], up=T[:3, :3].T @ np.array([0., 0., 1.]),
                rng=np.random.default_rng(0), device=self.device if self.gpu_proposer else 'cpu',
                stats=st, finger_length=geo.PHYSICAL_FINGER_LENGTH, tcp_shift=geo.Z_HI)
            stats['proposer'] = dict(st)
            proposed = [g for g in batch.grasps if geo.MIN_GAP <= g.width <= geo.MAX_GAP]
            if top_down is not None:
                diag['n_proposed_antipodal'] = len(proposed)
                td_stats = {}
                td_cap = top_down.get('max_depth_m')
                td = propose_top_down(
                    objects, camera, T[:3, :3].T @ np.array([0., 0., 1.]), float(T[2, 3] - table_z_m),
                    gripper=self.gripper, finger_length=geo.PHYSICAL_FINGER_LENGTH, tcp_shift=geo.Z_HI,
                    clearance_m=float(top_down['clearance_m']),
                    max_depth_m=float(geo.Z_HI + geo.PAD_DEPTH / 2 if td_cap is None else td_cap),
                    n_angles=pcfg['n_angles'], seed_voxel_m=pcfg['seed_voxel_m'], voxel_m=pcfg['voxel_m'],
                    width_margin_m=pcfg['width_margin_m'], min_width=pcfg['min_width_m'],
                    max_candidates=pcfg['max_candidates'], stats=td_stats)
                td = [g for g in td if geo.MIN_GAP <= g.width <= geo.MAX_GAP]
                td_stats['n_in_gap'] = len(td)
                diag['top_down'] = dict(td_stats, clearance_m=float(top_down['clearance_m']))
                proposed = proposed + td
        diag['n_proposed'] = len(proposed)
        if not proposed:
            return none('no_candidates')
        if feasible is not None:
            with T_('feasibility'):
                kept, reasons = [], {}
                for g in proposed:
                    ok, why = feasible(self._world_pose(T, g), float(g.width))
                    if ok:
                        kept.append(g)
                    else:
                        key = '%s/%s' % (g.info.get('source', 'antipodal'), why)
                        reasons[key] = reasons.get(key, 0) + 1
                diag['feasibility'] = dict(n_in=len(proposed), n_kept=len(kept), rejected=reasons,
                                           n_kept_top_down=sum(g.info.get('source') == 'top_down' for g in kept))
                proposed = kept
            if not proposed:
                return none('no_feasible_candidates')
        with T_('prefilter'):
            grasps = prefilter(proposed, camera, pcfg['budget'])
        with T_('window'):
            wins = self._map(lambda g: crop_window(camera, g, self.sign), grasps)
            items, active = [], []
            for g, win in zip(grasps, wins):
                if len(win) > self.model.k:
                    jaw = np.clip(g.info.get('jaw_span', g.width), geo.MIN_GAP, geo.MAX_GAP)
                    items.append(dict(points_grasp=win, query12=geo.query12(jaw),
                                      view_dir_grasp=view_dir_in_grasp_frame(g) * self.sign))
                    active.append(g)
        diag['n_selected'] = len(items)
        if top_down is not None:
            diag['n_selected_top_down'] = sum(g.info.get('source') == 'top_down' for g in active)
        if not items:
            return none('no_resolved_windows')
        with T_('taskgeo'):
            prepared = self.inference.observe(items)
        with T_('analytic'):
            vtree, vranges = build_visibility_index(camera)

            def first(idx):
                g, item = active[idx], items[idx]
                pred = prediction_dict(prepared[idx])
                raw = item['points_grasp'] * self.sign
                C = np.asarray(pred['observed_points']) * self.sign
                p = np.asarray(pred['keep_prob'])
                keep = p >= .7
                corrected = voxel_downsample(C[keep], pcfg['evidence_voxel_m'])
                if len(corrected) < 12:
                    return None
                res = official_on_points(corrected, None, g.width, g.depth, view_dir_in_grasp_frame(g))
                all_local = (camera - g.tcp) @ g.R
                sweep = voxel_downsample(geo.collision_region(all_local, g.width), pcfg['evidence_voxel_m'])
                if len(sweep) >= 12:
                    sweep = denoise(sweep)
                coll = geo.collision_info(sweep, g.width)
                res.update(collision=coll['collision'], empty=coll['empty'])
                res = self.contacts(res, raw, C, p, np.asarray(pred['normal']) * self.sign,
                                    pred['contact_weight'], keep_thresh=.7)
                base = score_from_official(res)
                occ = occluded_fraction(g, vtree, vranges, gripper=self.gripper, margin_m=.005 * geo.SCALE)
                pre = geo.collision_info(all_local, g.width, pregrasp=True)
                return dict(g=g, C=C, p=p, keep=keep, res=res, base=base, occ=occ, pre=pre)
            rows = self._map(first, range(len(active)))
        with T_('completion'):
            need = [i for i, r in enumerate(rows) if r is not None
                    and (not self.completion_subset or (r['base'].info.get('tier') == 1
                                                        and not r['pre']['collision']))]
            if need:
                self.inference.complete(prepared, need)
            stats['completion_windows'] = len(need)
            stats.update({'inference_' + k: v for k, v in self.inference.stats.items()})
        with T_('rank'):
            ranked = []
            for idx, r in enumerate(rows):
                if r is None:
                    continue
                base = r['base']
                if idx in need:
                    pred = prediction_dict(prepared[idx])
                    C, p, keep = r['C'], r['p'], r['keep']
                    virtual = self.completion(pred, C[keep], p[keep], self.sign)
                    base = self.patch(base, r['res'], C[keep], p[keep],
                                      np.asarray(pred['contact_weight'])[keep], pred['candidate_margin'],
                                      virtual)
                base = apply_visibility(base, r['occ'], 'demote')
                if r['pre']['collision']:
                    continue
                if np.isfinite(base.score):
                    ranked.append((float(base.score), -idx, r['g'], base.info))
        diag['n_ranked'] = len(ranked)
        if top_down is not None:
            diag['n_ranked_top_down'] = sum(row[2].info.get('source') == 'top_down' for row in ranked)
        diag['acceleration'] = dict(times=dict(T_.times), stats=stats)
        if not ranked:
            return none('all_candidates_rejected')

        tagged = feasible is not None or top_down is not None

        def proposal(row):
            score, neg_idx, g, info = row
            outT = self._world_pose(T, g)
            out = dict(T_world_grasp=outT, T_base_grasp=outT, width_m=float(g.width), score=score,
                       score_details=info, selected_window_index=-neg_idx)
            if tagged:
                out.update(proposal_source=g.info.get('source', 'antipodal'), proposal_depth_m=float(g.depth))
            return out
        result = dict(schema='rgi14_grasp_result_v1', no_grasp=False,
                      **proposal(max(ranked, key=lambda row: (row[0], row[1]))),
                      frame='x_closing_y_pad_z_palm_to_object_origin_pad_center',
                      elapsed_s=time.perf_counter() - start, diagnostics=diag)
        if return_candidates:
            result['ranked_candidates'] = [dict(model_rank=i + 1, **proposal(row)) for i, row in
                                           enumerate(sorted(ranked, key=lambda row: (row[0], row[1]),
                                                            reverse=True))]
        return finite_json(result)

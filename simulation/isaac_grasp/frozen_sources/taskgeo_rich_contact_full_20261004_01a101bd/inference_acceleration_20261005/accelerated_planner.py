# -*- coding: utf-8 -*-
"""Isolated R implementation: same evidence, checkpoint, budgets and execution.

GPU switches are execution options, not algorithm ablations. All old files are
imported read-only; candidate dispatch is restored after each local plan call.
This process must not host or contact the formal execution service.
"""
from pathlib import Path
import functools
import sys
import time
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in (ROOT, ROOT/'backend', ROOT/'backend/repo', HERE):
    sys.path.insert(0, str(folder))
from rich_planner import ConnectedPlanner, infer_rich_items, contacts_from_predictions, rich_patch_score
import compact_patch_planner as cpp
from raw_scene_evidence import drop_in_score_one_task, score_scene_batch


class AcceleratedPlanner(ConnectedPlanner):
    def __init__(self, checkpoint, model_batch=64, **switches):
        super().__init__('R', checkpoint=checkpoint, model_batch=model_batch)
        self.switches = dict(scene_gpu=False, post_gpu=False, infer_gpu=False,
                             windows_gpu=False, denoise_gpu=False, candidates_gpu=False,
                             veto_gpu=False, spacing_gpu=False, visibility_gpu=False,
                             completion_gpu=False, occlusion_gpu=False, wide_knn=False,
                             candidate_pose_chunk=64)
        unknown = set(switches)-set(self.switches)
        if unknown:
            raise ValueError('Unknown acceleration switches: '+str(unknown))
        self.switches.update(switches)
        self.device = self.scorer.predictor.device

    def _analyse(self, grasps, full_scene_points, visibility_points, times):
        sc, opt = self.scorer, self.switches
        sign = cpp.generator_frame_sign(sc.cfg)
        full = np.asarray(full_scene_points, float).reshape(-1, 3)
        tree = cKDTree(full)
        if opt['windows_gpu']:
            from gpu_windows import window_batch
            windows = window_batch(full, tree, grasps, sc.cfg, sc.spec, device=self.device)
        else:
            windows = [cpp.train_window(full, tree, g, sc.cfg, sc.spec) for g in grasps]
        raw_list, sweep_list, view_dirs, items, indexes = [], [], [], [], []
        for i, (g, (model_in, jaw)) in enumerate(zip(grasps, windows)):
            vd = cpp.view_dir_in_grasp_frame(g) if sc.use_view_dir else None
            vd = vd if vd is not None else np.zeros(3)
            view_dirs.append(vd)
            raw = model_in * sign
            raw_list.append(raw if len(raw) >= 12 else None)
            # Same voxel representatives and SOR/MLS model, with an optional
            # batch linear-algebra port of the latter below.
            sweep_list.append(cpp.evidence(cpp.official_region(raw, g.width, g.depth),
                                          sc.denoise and not opt['denoise_gpu']))
            if len(raw) >= 12:
                items.append(dict(points_grasp=model_in, query12=cpp.build_query12(g, sc.cfg, jaw),
                                  view_dir_grasp=vd*sign))
                indexes.append(i)
        if opt['denoise_gpu'] and sc.denoise:
            from gpu_denoise import denoise_batch
            eligible = [i for i, P in enumerate(sweep_list) if len(P) >= 12]
            denoised = denoise_batch([sweep_list[i] for i in eligible], device=self.device)
            for i, P in zip(eligible, denoised):
                sweep_list[i] = P
            self.denoise_stats = dict(denoise_batch.last_stats)
        times['window_s'] = time.perf_counter()-times['_t']
        t = time.perf_counter()
        predictions = {}
        if items:
            outs = []
            for start in range(0, len(items), sc.chunk_size):
                part = items[start:start+sc.chunk_size]
                if opt['infer_gpu']:
                    from gpu_inference import infer_gpu_items
                    values = infer_gpu_items(sc.predictor.model, sc.predictor.cfg, part, self.device,
                                             n_queries=sc.n_queries, keep_thresh=sc.keep_thresh,
                                             surf_thresh=sc.surf_thresh, max_batch=self.model_batch,
                                             gpu_visibility=opt['visibility_gpu'],
                                             knn_batch=16 if opt['wide_knn'] else None)
                else:
                    values = infer_rich_items(sc.predictor.model, sc.predictor.cfg, part, self.device,
                                             n_queries=sc.n_queries, keep_thresh=sc.keep_thresh,
                                             surf_thresh=sc.surf_thresh, max_batch=self.model_batch)
                outs.extend(values)
            predictions = dict(zip(indexes, outs))
        times['taskgeo_s'] = time.perf_counter()-t
        t = time.perf_counter()
        if opt['occlusion_gpu']:
            from gpu_windows import occlusion_batch
            occs = occlusion_batch(grasps, visibility_points, self.device)
        else:
            vis_tree, vis_ranges = cpp.build_visibility_index(visibility_points)
            occs = [cpp.occluded_fraction(g, vis_tree, vis_ranges) for g in grasps]
        rows, args_list, row_ids = [], [], []
        for i, g in enumerate(grasps):
            P = raw_list[i]
            if P is None:
                rows.append({'invalid':cpp.ScoreResult(0., False, {'reason':'insufficient_unique_observations'})})
                continue
            pred = predictions[i]
            p = np.asarray(pred['keep_prob'], float)
            C = np.asarray(pred['observed_points'], float)*sign
            selected = p >= sc.keep_thresh
            geometry = cpp.evidence(C[selected], denoise=False)
            if len(geometry) < 12:
                rows.append({'invalid':cpp.ScoreResult(0., False, {'reason':'taskgeo_too_few_points'})})
                continue
            args = (geometry, sweep_list[i], g.width, view_dirs[i], sc.spec, sc.crit,
                    sc.virtual_evidence, 'official', g.depth)
            rows.append(dict(raw=P, corrected=C[selected], keep_prob=p[selected],
                             contact_weight=np.asarray(pred['contact_weight'], float)[selected],
                             pred=pred, occ=occs[i]))
            row_ids.append(i)
            args_list.append(args)
        if opt['scene_gpu']:
            results = score_scene_batch(args_list, device=self.device,
                                        spacing_device='cuda' if opt['spacing_gpu'] else 'cpu')
        else:
            results = [drop_in_score_one_task(a) for a in args_list]
        for i, res in zip(row_ids, results):
            rows[i]['res'] = res
        if opt['post_gpu']:
            from gpu_postprocess import contacts_batch
            contacts_batch(rows, sign, keep_thresh=sc.keep_thresh, device=self.device)
        else:
            for row in rows:
                if 'invalid' in row:
                    continue
                pred = row['pred']
                row['res'] = contacts_from_predictions(row['res'], row['raw'],
                    np.asarray(pred['observed_points'], float)*sign, pred['keep_prob'],
                    np.asarray(pred['normal'], float)*sign, pred['contact_weight'], keep_thresh=sc.keep_thresh)
        times['analytic_s'] = time.perf_counter()-t
        self.last_rows, self.analysis_grasps, self.scene_args = rows, list(grasps), args_list
        self.window_counts = dict(n_visible_window_points=sum(len(P) for P in raw_list if P is not None),
            n_kept_visible_window_points=sum(len(r['corrected']) for r in rows if 'invalid' not in r))
        return rows, {}

    def _final(self, rows, variant):
        if not self.switches['post_gpu']:
            results = super()._final(rows, variant)
        else:
            from gpu_postprocess import patch_batch
            sign = cpp.generator_frame_sign(self.scorer.cfg)
            results = []
            for row in rows:
                if 'invalid' in row:
                    results.append(row['invalid'])
                    continue
                base = cpp.score_from_official(row['res'])
                base.info.update(criterion='panda_contact_observed_collision',
                                 contact_geometry=row['res']['contact_geometry'])
                results.append(base)
            if variant == 'compact_patch':
                completion_fn = None
                if self.switches['completion_gpu']:
                    from gpu_windows import completion_points_gpu
                    completion_fn = functools.partial(completion_points_gpu, device=self.device)
                patch_batch(rows, results, sign, self.device, self.completion,
                            completion_fn=completion_fn)
                self.virtual_score_uses = sum(int(r.info.get('patch_virtual', 0)) for r in results)
            results = [cpp.apply_visibility(r, row.get('occ'), 'demote') if 'invalid' not in row else r
                       for row, r in zip(rows, results)]
        if variant == self.method:
            self.primary_scores = results
        return results

    def _veto_walk(self, order, grasps, T_world_cam, pts_world, cache):
        if not self.switches['veto_gpu']:
            return super()._veto_walk(order, grasps, T_world_cam, pts_world, cache)
        from gpu_pregrasp import check_pregrasp
        n_rej = 0
        for rank, i in enumerate(order):
            if i not in cache:
                cache[i] = check_pregrasp(self._to_vgn(grasps[i], T_world_cam), pts_world, device=self.device)
            if not cache[i]['reject']:
                return rank, n_rej
            n_rej += 1
        return None, n_rej

    def plan_from_points(self, *args, **kwargs):
        original = cpp.propose_candidates_single_view
        if self.switches['candidates_gpu']:
            from gpu_candidates import propose_candidates_single_view
            cpp.propose_candidates_single_view = functools.partial(propose_candidates_single_view, device=self.device,
                                          pose_chunk_size=self.switches['candidate_pose_chunk'])
        self.denoise_stats = {}
        try:
            output = super().plan_from_points(*args, **kwargs)
        finally:
            cpp.propose_candidates_single_view = original
        output[3]['acceleration'] = dict(self.switches)
        output[3]['denoise_gpu_stats'] = self.denoise_stats
        return output

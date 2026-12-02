"""Independent observed/direct, connected-geometry, and rich-contact planners."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
for folder in [ROOT / 'backend', ROOT / 'backend' / 'repo', ROOT]:
    sys.path.insert(0, str(folder))
import compact_patch_planner as cpp
from graspnet_bench.direct_scorer import DirectPadSupportScorer
from rich_inference import infer_rich_items
from rich_model import RichTaskGeoNet
from rich_contact import contacts_from_predictions, rich_patch_score


class ConnectedPlanner(cpp.CompactPlanner):
    def __init__(self, arm, checkpoint=None, model_batch=16):
        if arm not in ('D', 'G', 'R'):
            raise ValueError('ConnectedPlanner requires D/G/R')
        self.arm = arm
        if arm == 'D':
            # No neural model is constructed or evaluated in the direct arm.
            self.method = 'compact_patch'
            self.completion = False
            self.budget = 64
            self.model_batch = model_batch
            self.pregrasp_veto = True
            self.compaction = False
            self.checkpoint = None
            self.scorer = DirectPadSupportScorer(config_path=cpp.CONFIG_PATH,
                                                 criterion='official', visibility='demote')
            self.scorer.virtual_evidence = False
            self.scorer.keep_thresh = 0.
            self.gripper = cpp.PANDA_GRIPPER
        elif arm == 'G':
            super().__init__(checkpoint=checkpoint, method='compact_patch', budget=64,
                             model_batch=model_batch, pregrasp_veto=True,
                             compaction=False, completion=True)
        else:
            # Load the original scorer settings/calibration first, then replace
            # its predictor by the complete strict rich checkpoint.
            original = ROOT / 'checkpoint' / 'all310_cosine_final_e60.pt'
            super().__init__(checkpoint=str(original), method='compact_patch', budget=64,
                             model_batch=model_batch, pregrasp_veto=True,
                             compaction=False, completion=True)
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved.get('arm') != 'R' or saved.get('epoch') != 24 or saved.get('selection_use') is not False:
                raise ValueError('R requires the complete fixed final-epoch checkpoint')
            cfg = saved['config']
            spec = cfg['model']
            model = RichTaskGeoNet(k=spec['k'], edge_dims=tuple(spec['edge_dims']),
                                   q_k=spec['q_k'], q_feat=spec['q_feat'], local_geo=spec['local_geo'],
                                   margin_scales=cfg['rich_plan']['margin_scales'])
            model.load_state_dict(saved['state_dict'], strict=True)
            self.scorer.predictor.model = model.to(self.scorer.predictor.device).eval()
            self.scorer.predictor.cfg = cfg
            self.checkpoint = checkpoint

    def _analyse(self, grasps, full_scene_points, visibility_points, times):
        sc = self.scorer
        sign = cpp.generator_frame_sign(sc.cfg)
        full = np.asarray(full_scene_points, float).reshape(-1, 3)
        tree = cKDTree(full)
        raw_list, sweep_list, view_dirs, items, indexes = [], [], [], [], []
        for g in grasps:
            vd = cpp.view_dir_in_grasp_frame(g) if sc.use_view_dir else None
            vd = vd if vd is not None else np.zeros(3)
            view_dirs.append(vd)
            model_in, jaw = cpp.train_window(full, tree, g, sc.cfg, sc.spec)
            raw = model_in * sign
            raw_list.append(raw if len(raw) >= 12 else None)
            sweep_list.append(cpp.evidence(cpp.official_region(raw, g.width, g.depth), sc.denoise))
            if len(raw) >= 12 and self.arm != 'D':
                items.append({'points_grasp': model_in, 'query12': cpp.build_query12(g, sc.cfg, jaw),
                              'view_dir_grasp': vd * sign})
                indexes.append(len(raw_list) - 1)
        times['window_s'] = time.perf_counter() - times['_t']
        t = time.perf_counter()
        predictions = {}
        if items:
            pred = sc.predictor
            outs = []
            for start in range(0, len(items), sc.chunk_size):
                outs.extend(infer_rich_items(pred.model, pred.cfg, items[start:start + sc.chunk_size],
                                             pred.device, n_queries=sc.n_queries,
                                             keep_thresh=sc.keep_thresh, surf_thresh=sc.surf_thresh,
                                             max_batch=self.model_batch))
            predictions = dict(zip(indexes, outs))
        times['taskgeo_s'] = time.perf_counter() - t
        t = time.perf_counter()
        vis_tree, vis_ranges = cpp.build_visibility_index(visibility_points)
        rows = []
        for i, g in enumerate(grasps):
            P = raw_list[i]
            if P is None:
                rows.append({'invalid': cpp.ScoreResult(score=0., valid=False,
                                                        info={'reason': 'insufficient_unique_observations'})})
                continue
            if self.arm == 'D':
                p, C, prediction = np.ones(len(P)), P, {}
                selected = np.ones(len(P), bool)
                nr = cw = None
            else:
                prediction = predictions[i]
                p = np.asarray(prediction['keep_prob'], float)
                C = np.asarray(prediction['observed_points'], float) * sign
                selected = p >= sc.keep_thresh
                nr = np.asarray(prediction['normal'], float) * sign if self.arm == 'R' else None
                cw = np.asarray(prediction['contact_weight'], float) if self.arm == 'R' else None
            geometry = cpp.evidence(C[selected], denoise=False)
            if len(geometry) < 12:
                rows.append({'invalid': cpp.ScoreResult(score=0., valid=False,
                                                        info={'reason': 'taskgeo_too_few_points'})})
                continue
            res = cpp._score_one_task((geometry, sweep_list[i], g.width, view_dirs[i], sc.spec,
                                       sc.crit, sc.virtual_evidence, 'official', g.depth))
            res = contacts_from_predictions(res, P, C, p, nr, cw, keep_thresh=sc.keep_thresh)
            rows.append({'res': res, 'raw': P, 'corrected': C[selected], 'keep_prob': p[selected],
                         'contact_weight': cw[selected] if cw is not None else None,
                         'pred': prediction, 'occ': cpp.occluded_fraction(g, vis_tree, vis_ranges)})
        times['analytic_s'] = time.perf_counter() - t
        self.last_rows = rows
        self.window_counts = {
            'n_visible_window_points': int(sum(len(p) for p in raw_list if p is not None)),
            'n_kept_visible_window_points': int(sum(len(r['corrected']) for r in rows if 'invalid' not in r)),
        }
        return rows, {}

    def _final(self, rows, variant):
        sign = cpp.generator_frame_sign(self.scorer.cfg)
        results = []
        virtual_uses = 0
        for row in rows:
            if 'invalid' in row:
                results.append(row['invalid'])
                continue
            base = cpp.score_from_official(row['res'])
            base.info.update(criterion='panda_contact_observed_collision',
                             contact_geometry=row['res']['contact_geometry'])
            if variant == 'compact_patch' and base.info.get('tier') == 1:
                virtual = cpp.completion_points(row['pred'], row['corrected'], row['keep_prob'], sign) if self.completion else None
                if self.arm == 'R':
                    base = rich_patch_score(base, row['res'], row['corrected'], row['keep_prob'],
                                            row['contact_weight'], row['pred']['candidate_margin'], virtual)
                else:
                    base = cpp.score_prob_patch(base, row['res'], row['corrected'], row['keep_prob'], virtual)
                virtual_uses += int(base.info.get('patch_virtual', 0))
            results.append(cpp.apply_visibility(base, row['occ'], 'demote'))
        if variant == 'compact_patch':
            self.virtual_score_uses = virtual_uses
        return results

    def plan_from_points(self, pts_world, size=0.3, camera_extrinsic=None):
        self.last_rows = []
        self.window_counts = {'n_visible_window_points': 0, 'n_kept_visible_window_points': 0}
        self.virtual_score_uses = 0
        grasp, scores, seconds, diag = super().plan_from_points(pts_world, size, camera_extrinsic)
        totals = {'n_corrected_points_used': 0, 'n_predicted_normals_used': 0,
                  'n_contact_weights_used': 0, 'n_normal_fallbacks': 0,
                  'n_candidate_margins_used': 0, 'n_virtual_generated': 0}
        totals.update(self.window_counts, n_virtual_score_uses=self.virtual_score_uses)
        for row in self.last_rows:
            if 'invalid' in row:
                continue
            stats = row['res']['rich_counts']
            for source, dest in [('corrected_points_used', 'n_corrected_points_used'),
                                 ('predicted_normals_used', 'n_predicted_normals_used'),
                                 ('contact_weights_used', 'n_contact_weights_used'),
                                 ('normal_fallbacks', 'n_normal_fallbacks')]:
                if self.arm != 'D' or source != 'corrected_points_used':
                    totals[dest] += stats[source]
            totals['n_virtual_generated'] += int(row['pred'].get('n_virtual', 0))
            if self.arm == 'R':
                # All five margins enter the tier-1 ranking bottleneck.
                pre = cpp.score_from_official(row['res'])
                if pre.info['tier'] == 1:
                    totals['n_candidate_margins_used'] += 5
        diag.update(arm=self.arm, counts=totals, neural_inference=self.arm != 'D',
                    final_geometry='selected_corrected_visible' if self.arm != 'D' else 'all_raw_visible',
                    max_candidates=256, budget=64, model_batch=self.model_batch)
        return grasp, scores, seconds, diag

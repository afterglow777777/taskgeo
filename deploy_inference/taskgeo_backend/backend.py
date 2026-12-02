# -*- coding: utf-8 -*-
"""TaskGeo grasp back end: candidates -> windows -> rich network -> official
analytic verdict -> rich patch ranking -> visibility -> pregrasp veto.

Same algorithm, thresholds, budgets and model numerics as the frozen
``rich_planner.ConnectedPlanner('R')``; only the execution is different (see
the archived equivalence checks).  Typical use::

    from taskgeo_backend import Backend
    be = Backend.from_checkpoint('models/grasp_rich_R/final.pt', gripper='panda')
    result = be.plan(points_world, camera_extrinsic=T_world_to_cam)
    best = result.best            # None when nothing survives the veto
    best.pose_world, best.width, best.score, best.tier
"""
import copy
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import _frozen

_frozen.setup()

from .gripper import GripperSpec  # noqa: E402
from .scene import prepare_scene, Scene  # noqa: E402
from .timing import Timer  # noqa: E402

MARGIN_SCALES_PANDA = (0.4, 1.0, 0.002, 1.0, 0.01)


@dataclass
class Candidate:
    rank: Optional[int]           # position in the ranked list of valid candidates (None = invalid)
    proposal_id: int              # index into the proposer's (<=256) list
    window_id: int                # index into the prefiltered (<=64) list
    valid: bool
    tier: Optional[int]
    score: float
    pose_world: np.ndarray        # 4x4, columns (closing, pad width, approach), origin TCP, world frame
    pose_camera: np.ndarray       # same, camera frame
    pose_sim: np.ndarray          # 4x4 GIGA/VGN convention returned by the frozen planner
    width: float                  # opening (clipped to the gripper's max opening for pose_sim)
    depth: float
    jaw_span: float
    rejection_reasons: List[str] = field(default_factory=list)
    vetoed: Optional[bool] = None  # None = pregrasp check not run for this candidate
    info: dict = field(default_factory=dict)


@dataclass
class PlanResult:
    candidates: List[Candidate]   # valid candidates in rank order, then invalid ones
    best: Optional[Candidate]
    pick_rank: Optional[int]
    n_vetoed: int
    times: dict
    t_total: float
    stats: dict
    reason: str = ''

    def ranked(self):
        return [c for c in self.candidates if c.valid]


def _load_rich_model(checkpoint, device, margin_scales=None):
    """RichTaskGeoNet exactly as ConnectedPlanner('R') / the unified service builds it."""
    import torch
    from rich_model import RichTaskGeoNet
    saved = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    cfg = copy.deepcopy(saved['config'])
    kind = 'grasp_R' if saved.get('arm') == 'R' else saved.get('mode', 'unknown')
    if kind == 'grasp_R':
        if saved.get('epoch') != 24 or saved.get('selection_use') is not False:
            raise ValueError('R requires the complete fixed final-epoch checkpoint')
    elif kind == 'unified':
        if not (saved.get('complete') is True and saved.get('final_epoch_only') is True
                and saved.get('selection_use') is False):
            raise ValueError('unified checkpoint must be the complete fixed final epoch')
        scales = list(margin_scales or saved.get('margin_scales') or MARGIN_SCALES_PANDA)
        cfg['rich_plan'] = dict(margin_scales=scales)
    elif 'rich_plan' not in cfg:
        if margin_scales is None:
            raise ValueError('checkpoint has no rich_plan.margin_scales; pass margin_scales')
        cfg['rich_plan'] = dict(margin_scales=list(margin_scales))
    spec = cfg['model']
    model = RichTaskGeoNet(k=spec['k'], edge_dims=tuple(spec['edge_dims']), q_k=spec['q_k'],
                           q_feat=spec['q_feat'], local_geo=spec['local_geo'],
                           margin_scales=cfg['rich_plan']['margin_scales'])
    model.load_state_dict(saved['state_dict'], strict=True)
    identity = {k: saved.get(k) for k in ('arm', 'epoch', 'phase', 'mode')}
    return model.to(device).eval(), cfg, kind, identity


class Backend:
    """Holds the model, the scorer settings and the gripper; see module docstring."""

    def __init__(self, scorer, gripper: GripperSpec, device='cuda', model_batch=64,
                 knn_batch=16, gpu=True, completion_subset=True, alt_diagnostic=False,
                 proposal_seed=0, spacing_gpu=False, veto_gpu=False, sync_timers=True, threads=8):
        self.scorer, self.gripper, self.device = scorer, gripper, device
        self.model_batch, self.knn_batch = int(model_batch), knn_batch
        self.gpu, self.completion_subset = bool(gpu), bool(completion_subset)
        self.alt_diagnostic, self.proposal_seed = bool(alt_diagnostic), proposal_seed
        self.spacing_gpu, self.veto_gpu, self.sync_timers = spacing_gpu, veto_gpu, sync_timers
        self.threads = int(threads)
        from .inference import RichInference
        sc = scorer
        self.inference = RichInference(sc.predictor.model, sc.predictor.cfg, sc.predictor.device,
                                       max_batch=self.model_batch, n_queries=sc.n_queries,
                                       keep_thresh=sc.keep_thresh, surf_thresh=sc.surf_thresh,
                                       knn_batch=knn_batch, gpu_visibility=self.gpu,
                                       threads=self.threads)
        if not gripper.frozen_panda:
            from . import custom
            self.custom = custom.CustomGeometry(gripper, device)
        self.last = {}

    # ------------------------------------------------------------ construction
    @classmethod
    def from_checkpoint(cls, checkpoint, gripper='panda', device='cuda', calibration=None,
                        margin_scales=None, **options):
        """Load a rich TaskGeo checkpoint (grasp R or unified) behind the frozen scorer settings.

        ``calibration``: the E60 checkpoint ConnectedPlanner('R') first builds its
        scorer from (its network is replaced; defaults to the bundled
        all310_cosine_final_e60.pt).  ``gripper``: 'panda' or a gripper.json path.
        """
        from graspnet_bench.taskgeo_scorer import TaskGeoPadSupportScorer
        spec = GripperSpec.resolve(gripper)
        with _frozen.trusted_load():
            scorer = TaskGeoPadSupportScorer(
                checkpoint=str(calibration or _frozen.calibration_checkpoint()), device=device,
                config_path=spec.config_path, keep_thresh=0.7, surf_thresh=0.8, window='train',
                criterion='official', visibility='demote')
        scales = margin_scales if margin_scales is not None else (
            None if spec.frozen_panda else spec.margin_scales)
        model, cfg, kind, identity = _load_rich_model(checkpoint, scorer.predictor.device, scales)
        scorer.predictor.model, scorer.predictor.cfg = model, cfg
        be = cls(scorer, spec, device=device, **options)
        be.model_kind, be.model_identity, be.checkpoint = kind, identity, str(checkpoint)
        return be

    @classmethod
    def from_planner(cls, planner, **options):
        """Share an already constructed frozen ConnectedPlanner('R') (same model object)."""
        be = cls(planner.scorer, GripperSpec.panda(), device=str(planner.scorer.predictor.device),
                 **options)
        be.model_kind, be.model_identity, be.checkpoint = 'shared_frozen_planner', {}, planner.checkpoint
        return be

    # ------------------------------------------------------------ public API
    def plan(self, points_world, camera_extrinsic=None, size=0.3, **opts) -> PlanResult:
        """Full planning from a world-frame cloud (objects + table)."""
        t0 = time.perf_counter()
        T = Timer(sync=self.sync_timers)
        stats = {}
        with T('scene'):
            scene = prepare_scene(points_world, camera_extrinsic, size=size)
        if scene.reason:
            return PlanResult([], None, None, 0, T.times, time.perf_counter() - t0, stats, scene.reason)
        with T('propose'):
            proposed = self.propose(scene, seed=opts.get('proposal_seed', self.proposal_seed), stats=stats)
        if not proposed:
            return PlanResult([], None, None, 0, T.times, time.perf_counter() - t0, stats, 'no_candidates')
        with T('prefilter'):
            sel = self.prefilter(proposed, scene)
        grasps = [proposed[i] for i in sel]
        result = self.score_grasps(grasps, scene, timer=T, stats=stats, proposal_ids=sel)
        result.t_total = time.perf_counter() - t0
        return result

    def propose(self, scene: Scene, seed=0, stats=None):
        from .proposer import propose_candidates_single_view, ProposalStats
        g = self.gripper
        st = ProposalStats()
        batch = propose_candidates_single_view(
            scene.obj_pts_cam, collision_points=scene.full_pts_cam, n_points=g.n_points,
            n_angles=g.n_angles, depths=g.depths, gripper=g.proposal, width_margin_m=g.width_margin_m,
            min_width=g.min_width, voxel_m=g.voxel_m, seed_voxel_m=g.seed_voxel_m,
            max_candidates=g.max_candidates, up=scene.up_cam, rng=np.random.default_rng(seed),
            device=self.device if self.gpu else 'cpu', stats=st)
        if stats is not None:
            stats['proposer'] = dict(st)
            stats['n_proposed'] = len(batch.grasps)
        return list(batch.grasps)

    def prefilter(self, proposed, scene):
        from gpu_kernel import select_candidates
        g = self.gripper
        if g.budget < len(proposed):
            sel, _ = select_candidates(proposed, scene.full_pts_cam, g.proposal,
                                       budget=g.budget, device=self.device if self.gpu else 'cpu')
            return list(sel)
        return list(range(len(proposed)))

    def score_grasps(self, grasps, scene: Scene, timer=None, stats=None, proposal_ids=None,
                     veto=True) -> PlanResult:
        """Low-level entry: score caller-supplied candidates (graspnet_bench.frames.Grasp in
        the camera frame, ``info['jaw_span']`` optional) against one scene, then rank and veto.
        ``scene`` comes from ``taskgeo_backend.prepare_scene``.
        """
        import compact_patch_planner as cpp
        t0 = time.perf_counter()
        T = timer or Timer(sync=self.sync_timers)
        stats = stats if stats is not None else {}
        proposal_ids = list(range(len(grasps))) if proposal_ids is None else list(proposal_ids)
        sc = self.scorer
        sign = cpp.generator_frame_sign(sc.cfg)
        with T('window'):
            raw_list, sweep_list, view_dirs, items, indexes = self._windows(grasps, scene, sign, stats)
        with T('taskgeo'):
            prepared = self.inference.observe(items) if items else []
            predictions = dict(zip(indexes, prepared))
        with T('analytic'):
            rows = self._analytic(grasps, scene, raw_list, sweep_list, view_dirs, predictions, sign, stats)
            pre = [cpp.score_from_official(r['res']) if 'invalid' not in r else r['invalid'] for r in rows]
            tier1 = [i for i, (r, b) in enumerate(zip(rows, pre))
                     if 'invalid' not in r and b.info.get('tier') == 1]
        with T('completion'):
            want = tier1 if self.completion_subset else [i for i, r in enumerate(rows) if 'invalid' not in r]
            ids = [indexes.index(i) for i in want]
            if ids:
                self.inference.complete(prepared, ids)
            from .inference import prediction_dict
            for i in want:
                rows[i]['pred'] = prediction_dict(predictions[i])
            stats['completion_windows'] = len(ids)
            stats['tier1_windows'] = len(tier1)
            stats.update({'inference_' + k: v for k, v in self.inference.stats.items()})
        with T('rank'):
            results = self._final(rows, sign)
            stats['patch_backend'] = getattr(self, 'last_patch_backend', None)
            order = sorted([i for i, r in enumerate(results) if r.valid],
                           key=lambda i: results[i].score, reverse=True)
        cache = {}
        with T('veto'):
            pick, n_rej = (self._veto_walk(order, grasps, scene, cache) if veto
                           else ((0 if order else None), 0))
        if self.alt_diagnostic:
            with T('alt_diagnostic'):
                alt = [cpp.apply_visibility(cpp.score_from_official(r['res']), r['occ'], 'demote')
                       if 'invalid' not in r else r['invalid'] for r in rows]
                alt_order = sorted([i for i, r in enumerate(alt) if r.valid],
                                   key=lambda i: alt[i].score, reverse=True)
                alt_pick, alt_rej = self._veto_walk(alt_order, grasps, scene, cache)
                stats['alt_compact'] = {'top_pre': None if not alt_order else int(proposal_ids[alt_order[0]]),
                                        'top': None if alt_pick is None else int(proposal_ids[alt_order[alt_pick]]),
                                        'pick_rank': alt_pick, 'n_vetoed': alt_rej}
        with T('output'):
            cands = self._candidates(grasps, results, rows, order, cache, scene, proposal_ids)
        best = None if pick is None else next(c for c in cands if c.window_id == order[pick])
        stats['n_selected'] = len(grasps)
        stats['n_valid'] = len(order)
        stats['n_tier1'] = int(sum(1 for r in results if r.valid and r.info.get('tier') == 1))
        stats['counts'] = self._counts(rows, raw_list)
        self.last = dict(rows=rows, results=results, order=order, cache=cache, grasps=grasps)
        return PlanResult(cands, best, pick, n_rej, dict(T.times), time.perf_counter() - t0, stats)

    # ------------------------------------------------------------ stages
    def _windows(self, grasps, scene, sign, stats):
        import compact_patch_planner as cpp
        from scipy.spatial import cKDTree
        sc = self.scorer
        full = np.asarray(scene.obj_pts_cam, float).reshape(-1, 3)
        tree = cKDTree(full)
        if self.gpu:
            from gpu_windows import window_batch
            windows = window_batch(full, tree, grasps, sc.cfg, sc.spec, device=self.device)
        else:
            windows = [cpp.train_window(full, tree, g, sc.cfg, sc.spec) for g in grasps]
        region = cpp.official_region if self.gripper.frozen_panda else self.custom.official_region
        raw_list, sweep_list, view_dirs, items, indexes = [], [], [], [], []
        for i, (g, (model_in, jaw)) in enumerate(zip(grasps, windows)):
            vd = cpp.view_dir_in_grasp_frame(g) if sc.use_view_dir else None
            vd = vd if vd is not None else np.zeros(3)
            view_dirs.append(vd)
            raw = model_in * sign
            raw_list.append(raw if len(raw) >= 12 else None)
            sweep_list.append(cpp.evidence(region(raw, g.width, g.depth), sc.denoise and not self.gpu))
            if len(raw) >= 12:
                items.append(dict(points_grasp=model_in, query12=cpp.build_query12(g, sc.cfg, jaw),
                                  view_dir_grasp=vd * sign))
                indexes.append(i)
        if self.gpu and sc.denoise:
            from gpu_denoise import denoise_batch
            eligible = [i for i, P in enumerate(sweep_list) if len(P) >= 12]
            for i, P in zip(eligible, denoise_batch([sweep_list[i] for i in eligible], device=self.device)):
                sweep_list[i] = P
            stats['denoise'] = dict(denoise_batch.last_stats)
        return raw_list, sweep_list, view_dirs, items, indexes

    def _occlusion(self, grasps, scene):
        import compact_patch_planner as cpp
        if self.gpu:
            from .geometry import occlusion_batch
            return occlusion_batch(grasps, scene.full_pts_cam, self.device,
                                   gripper=None if self.gripper.frozen_panda else self.gripper.official)
        vis_tree, vis_ranges = cpp.build_visibility_index(scene.full_pts_cam)
        if self.gripper.frozen_panda:
            return [cpp.occluded_fraction(g, vis_tree, vis_ranges) for g in grasps]
        return [cpp.occluded_fraction(g, vis_tree, vis_ranges, gripper=self.gripper.official)
                for g in grasps]

    def _analytic(self, grasps, scene, raw_list, sweep_list, view_dirs, predictions, sign, stats):
        import compact_patch_planner as cpp
        sc = self.scorer
        occs = self._occlusion(grasps, scene)
        rows, args_list, row_ids = [], [], []
        for i, g in enumerate(grasps):
            P = raw_list[i]
            if P is None:
                rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'insufficient_unique_observations'})})
                continue
            from .inference import prediction_dict
            pred = prediction_dict(predictions[i])
            p = np.asarray(pred['keep_prob'], float)
            C = np.asarray(pred['observed_points'], float) * sign
            selected = p >= sc.keep_thresh
            geometry = cpp.evidence(C[selected], denoise=False)
            if len(geometry) < 12:
                rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'taskgeo_too_few_points'})})
                continue
            rows.append(dict(raw=P, corrected=C[selected], keep_prob=p[selected],
                             contact_weight=np.asarray(pred['contact_weight'], float)[selected],
                             pred=pred, occ=occs[i]))
            row_ids.append(i)
            args_list.append((geometry, sweep_list[i], g.width, view_dirs[i], sc.spec, sc.crit,
                              sc.virtual_evidence, 'official', g.depth))
        if self.gripper.frozen_panda:
            from raw_scene_evidence import score_scene_batch, drop_in_score_one_task
            if self.gpu and self.spacing_gpu:
                results = score_scene_batch(args_list, device=self.device, spacing_device='cuda')
            elif self.gpu:
                from .scene_batch import score_scene_batch as threaded_scene_batch
                results = threaded_scene_batch(args_list, device=self.device, threads=self.threads)
            else:
                results = [drop_in_score_one_task(a) for a in args_list]
            for i, res in zip(row_ids, results):
                rows[i]['res'] = res
            if self.gpu:
                import gpu_postprocess
                before = dict(gpu_postprocess.backend_counts)
                gpu_postprocess.contacts_batch(rows, sign, keep_thresh=sc.keep_thresh, device=self.device)
                stats['contacts_backend'] = {k: v - before[k] for k, v in gpu_postprocess.backend_counts.items()}
            else:
                from rich_contact import contacts_from_predictions
                for row in rows:
                    if 'invalid' in row:
                        continue
                    pred = row['pred']
                    row['res'] = contacts_from_predictions(
                        row['res'], row['raw'], np.asarray(pred['observed_points'], float) * sign,
                        pred['keep_prob'], np.asarray(pred['normal'], float) * sign,
                        pred['contact_weight'], keep_thresh=sc.keep_thresh)
        else:
            self.custom.scene_and_contacts(rows, row_ids, args_list, sign, sc.keep_thresh,
                                           gpu=self.gpu, stats=stats)
        return rows

    def _final(self, rows, sign):
        import compact_patch_planner as cpp
        results = []
        for row in rows:
            if 'invalid' in row:
                results.append(row['invalid'])
                continue
            base = cpp.score_from_official(row['res'])
            base.info.update(criterion='panda_contact_observed_collision',
                             contact_geometry=row['res']['contact_geometry'])
            results.append(base)
        if self.gripper.frozen_panda:
            if self.gpu:
                import functools
                import gpu_postprocess
                from gpu_windows import completion_points_gpu
                before = dict(gpu_postprocess.backend_counts)
                gpu_postprocess.patch_batch(rows, results, sign, self.device, True,
                                            completion_fn=functools.partial(completion_points_gpu,
                                                                            device=self.device))
                self.last_patch_backend = {k: v - before[k] for k, v in gpu_postprocess.backend_counts.items()}
            else:
                from rich_contact import rich_patch_score
                for k, (row, base) in enumerate(zip(rows, results)):
                    if 'invalid' in row or base.info.get('tier') != 1:
                        continue
                    virtual = cpp.completion_points(row['pred'], row['corrected'], row['keep_prob'], sign)
                    results[k] = rich_patch_score(base, row['res'], row['corrected'], row['keep_prob'],
                                                  row['contact_weight'], row['pred']['candidate_margin'],
                                                  virtual)
        else:
            self.custom.patch(rows, results, sign, gpu=self.gpu)
        return [cpp.apply_visibility(r, row['occ'], 'demote') if 'invalid' not in row else r
                for row, r in zip(rows, results)]

    def _to_sim(self, g, T_world_cam):
        """CompactPlanner._to_vgn with the gripper's max opening."""
        import compact_patch_planner as cpp
        from vgn.grasp import Grasp as VGNGrasp
        from vgn.utils.transform import Rotation as VGNRotation, Transform
        R_world = T_world_cam.rotation.as_matrix() @ g.R
        tcp_world = T_world_cam.rotation.apply(g.tcp) + T_world_cam.translation
        R_sim, t_sim, width = cpp.sim_frames.ours_to_sim(
            cpp.sim_frames.Grasp(R=R_world, tcp=tcp_world, jaw_width_m=g.width))
        width = float(np.clip(width, 0.0, self.gripper.max_open_m))
        return VGNGrasp(Transform(VGNRotation.from_matrix(R_sim), t_sim), width)

    def _veto_walk(self, order, grasps, scene, cache):
        n_rej = 0
        for rank, i in enumerate(order):
            if i not in cache:
                cache[i] = self._pregrasp(self._to_sim(grasps[i], scene.T_world_cam), scene.pts_world)
            if not cache[i]['reject']:
                return rank, n_rej
            n_rej += 1
        return None, n_rej

    def _pregrasp(self, vgn_grasp, pts_world):
        g = self.gripper
        if g.frozen_panda:
            if self.veto_gpu and self.gpu:
                from gpu_pregrasp import check_pregrasp
                return check_pregrasp(vgn_grasp, pts_world, device=self.device)
            from panda_collision_check import check_pregrasp
            return check_pregrasp(vgn_grasp, pts_world)
        from .geometry import check_pregrasp_meshes
        return check_pregrasp_meshes(vgn_grasp, pts_world, g.pregrasp_meshes, g.pregrasp_offset_m,
                                     table_z=g.table_z, initial_veto_points=g.pregrasp_veto_points,
                                     penetration_floor_m=g.penetration_floor_m)

    def _candidates(self, grasps, results, rows, order, cache, scene, proposal_ids):
        rank_of = {i: r for r, i in enumerate(order)}
        Tw = scene.T_world_cam
        Rw, tw = Tw.rotation.as_matrix(), Tw.translation
        out = []
        for i in list(order) + [i for i in range(len(grasps)) if i not in rank_of]:
            g, res = grasps[i], results[i]
            info = res.info
            reasons = []
            if not res.valid:
                reasons.append(str(info.get('reason', 'invalid_score')))
            if info.get('collision'):
                reasons.append('official_observed_collision')
            if info.get('empty'):
                reasons.append('official_empty')
            vetoed = None
            if i in cache:
                vetoed = bool(cache[i]['reject'])
                if vetoed:
                    reasons.extend(cache[i]['reasons'])
            pose_cam = np.eye(4)
            pose_cam[:3, :3], pose_cam[:3, 3] = g.R, g.tcp
            pose_world = np.eye(4)
            pose_world[:3, :3] = Rw @ g.R
            pose_world[:3, 3] = Tw.rotation.apply(g.tcp) + tw
            vgn = self._to_sim(g, Tw)
            pose_sim = np.eye(4)
            pose_sim[:3, :3] = vgn.pose.rotation.as_matrix()
            pose_sim[:3, 3] = vgn.pose.translation
            keep = {k: info.get(k) for k in ('mu', 'occ', 'patch_mu', 'patch_support', 'patch_Q',
                                            'patch_virtual', 'margin_gate', 'predicted_margins',
                                            'tier_before_visibility', 'collision', 'empty')
                    if k in info}
            out.append(Candidate(rank=rank_of.get(i), proposal_id=int(proposal_ids[i]), window_id=i,
                                 valid=bool(res.valid), tier=info.get('tier'), score=float(res.score),
                                 pose_world=pose_world, pose_camera=pose_cam, pose_sim=pose_sim,
                                 width=float(vgn.width), depth=float(g.depth),
                                 jaw_span=float(g.info.get('jaw_span', g.width)),
                                 rejection_reasons=reasons, vetoed=vetoed, info=keep))
        return out

    @staticmethod
    def _counts(rows, raw_list):
        out = {'n_visible_window_points': int(sum(len(p) for p in raw_list if p is not None)),
               'n_kept_visible_window_points': int(sum(len(r['corrected']) for r in rows if 'invalid' not in r)),
               'n_corrected_points_used': 0, 'n_predicted_normals_used': 0,
               'n_contact_weights_used': 0, 'n_normal_fallbacks': 0}
        for r in rows:
            if 'invalid' in r:
                continue
            c = r['res'].get('rich_counts', {})
            out['n_corrected_points_used'] += c.get('corrected_points_used', 0)
            out['n_predicted_normals_used'] += c.get('predicted_normals_used', 0)
            out['n_contact_weights_used'] += c.get('contact_weights_used', 0)
            out['n_normal_fallbacks'] += c.get('normal_fallbacks', 0)
        return out

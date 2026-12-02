"""v2.3 model-frame alignment: feed the network the frame it was trained in, keep physics physical.

Training labels (retrain_panda310_20260930 config_used.json, franka_panda.json) define the
Panda pad as the whole finger inner face, pad_depth 53.7 mm, centred on the model origin
(+-26.85 mm along the approach axis).  The sim scores candidates in the contact frame C
(origin = measured rubber inner-patch centre, approach +z), in which the physical collision
finger spans z in [G.finger_z[0], G.finger_z[1]] = [-47.2, +6.5] mm (RealchainFrontend.G,
measured from the asset-locked collision mesh).  panda_contact_origin rebases only the mesh
(points_or_query_transformed=False), so in v2.2 the network credits contact up to ~20 mm
beyond the real fingertip.

v2.3: the network's window, query and view direction are taken at

    tcp' = C - s * approach,   s = -(G.finger_z[0] + G.finger_z[1]) / 2   (~20.37 mm toward the palm)

so the network origin sits at the physical finger mid-length, as in training.  Every
mesh/physics quantity is computed exactly as in v2.2 at the physical pose C: the official
collision/empty sweep window and its depth, the analytic view direction, occlusion, Panda
pad triangles (panda_contact with the unchanged contact-origin rebase), contact repair and
the pregrasp veto (analysis grasps are the unchanged physical grasps).  Network outputs that
are positions ('observed_points', 'points') are translated from the tcp' frame back into
the C frame before any analytic use; directions, probabilities, weights and margins are
frame-translation invariant and pass through unchanged.

Grasp.depth (GraspNet engagement depth) enters only official_region/_score_one_task (the
official finger-box geometry), which keep the physical grasp and depth; it does not enter
train_window, build_query12 (jaw width + gripper config only) or any mesh placement, so it
needs no adjustment.
"""
from __future__ import annotations

from contextlib import contextmanager
import time
import types

import numpy as np

REVISION = "v2.3_model_frame_finger_midlength"


def finger_midlength_shift_m(G) -> float:
    fz0, fz1 = float(G["finger_z"][0]), float(G["finger_z"][1])
    return -(fz0 + fz1) / 2.0


def _net_grasp(g, shift):
    from graspnet_bench.frames import Grasp
    R = np.asarray(g.R, dtype=np.float64)
    return Grasp(R=R, tcp=np.asarray(g.tcp, dtype=np.float64) - shift * R[:, 2], width=g.width,
                 depth=g.depth, height=g.height, score=g.score, obj_id=g.obj_id, info=dict(g.info))


def analyse_v23(self, grasps, full_scene_points, visibility_points, times, *, shift):
    """AcceleratedPlanner._analyse with the network evaluated in the tcp' frame (see module doc)."""
    from scipy.spatial import cKDTree
    import compact_patch_planner as cpp
    from rich_planner import infer_rich_items, contacts_from_predictions
    from raw_scene_evidence import drop_in_score_one_task, score_scene_batch
    sc, opt = self.scorer, self.switches
    sign = cpp.generator_frame_sign(sc.cfg)
    # Translation tcp -> tcp' expressed in the generator frame: P_C = P_net - s*z (our frame).
    delta_gen = (np.array([0.0, 0.0, -shift]) * sign).astype(np.float64)
    full = np.asarray(full_scene_points, float).reshape(-1, 3)
    tree = cKDTree(full)
    net = [_net_grasp(g, shift) for g in grasps]
    if opt['windows_gpu']:
        from gpu_windows import window_batch
        windows = window_batch(full, tree, grasps, sc.cfg, sc.spec, device=self.device)
        windows_net = window_batch(full, tree, net, sc.cfg, sc.spec, device=self.device)
    else:
        windows = [cpp.train_window(full, tree, g, sc.cfg, sc.spec) for g in grasps]
        windows_net = [cpp.train_window(full, tree, g, sc.cfg, sc.spec) for g in net]
    raw_list, raw_net_list, sweep_list, view_dirs, items, indexes = [], [], [], [], [], []
    for i, (g, gn, (model_in, jaw), (model_in_net, jaw_net)) in enumerate(zip(grasps, net, windows, windows_net)):
        vd = cpp.view_dir_in_grasp_frame(g) if sc.use_view_dir else None            # analytic: physical
        vd = vd if vd is not None else np.zeros(3)
        vdn = cpp.view_dir_in_grasp_frame(gn) if sc.use_view_dir else None          # network: tcp' frame
        vdn = vdn if vdn is not None else np.zeros(3)
        view_dirs.append(vd)
        raw = model_in * sign
        ok = len(raw) >= 12 and len(model_in_net) >= 12
        raw_list.append(raw if ok else None)
        raw_net_list.append(((model_in_net + delta_gen) * sign) if ok else None)    # net points in C frame
        sweep_list.append(cpp.evidence(cpp.official_region(raw, g.width, g.depth),
                                      sc.denoise and not opt['denoise_gpu']))
        if ok:
            items.append(dict(points_grasp=model_in_net, query12=cpp.build_query12(g, sc.cfg, jaw_net),
                              view_dir_grasp=vdn * sign))
            indexes.append(i)
    if opt['denoise_gpu'] and sc.denoise:
        from gpu_denoise import denoise_batch
        eligible = [i for i, P in enumerate(sweep_list) if len(P) >= 12]
        denoised = denoise_batch([sweep_list[i] for i in eligible], device=self.device)
        for i, P in zip(eligible, denoised):
            sweep_list[i] = P
        self.denoise_stats = dict(denoise_batch.last_stats)
    times['window_s'] = time.perf_counter() - times['_t']
    t = time.perf_counter()
    predictions = {}
    if items:
        outs = []
        for start in range(0, len(items), sc.chunk_size):
            part = items[start:start + sc.chunk_size]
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
        for i, pred in zip(indexes, outs):
            pred = dict(pred)
            for key in ('observed_points', 'points'):          # positions: tcp' frame -> C frame
                if pred.get(key) is not None:
                    pred[key] = (np.asarray(pred[key], np.float64) + delta_gen).astype(np.asarray(pred[key]).dtype)
            pred['v23_model_frame_shift_m'] = shift
            predictions[i] = pred
    times['taskgeo_s'] = time.perf_counter() - t
    t = time.perf_counter()
    if opt['occlusion_gpu']:
        from gpu_windows import occlusion_batch
        occs = occlusion_batch(grasps, visibility_points, self.device)
    else:
        vis_tree, vis_ranges = cpp.build_visibility_index(visibility_points)
        occs = [cpp.occluded_fraction(g, vis_tree, vis_ranges) for g in grasps]
    rows, args_list, row_ids = [], [], []
    for i, g in enumerate(grasps):
        P = raw_net_list[i]
        if P is None:
            rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'insufficient_unique_observations'})})
            continue
        pred = predictions[i]
        p = np.asarray(pred['keep_prob'], float)
        C = np.asarray(pred['observed_points'], float) * sign
        selected = p >= sc.keep_thresh
        geometry = cpp.evidence(C[selected], denoise=False)
        if len(geometry) < 12:
            rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'taskgeo_too_few_points'})})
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
                np.asarray(pred['observed_points'], float) * sign, pred['keep_prob'],
                np.asarray(pred['normal'], float) * sign, pred['contact_weight'], keep_thresh=sc.keep_thresh)
    times['analytic_s'] = time.perf_counter() - t
    self.last_rows, self.analysis_grasps, self.scene_args = rows, list(grasps), args_list
    self.v23_debug = dict(sweep=sweep_list, occs=occs, view_dirs=view_dirs, n_window=[0 if r is None else len(r) for r in raw_list],
                          n_window_net=[0 if r is None else len(r) for r in raw_net_list])
    self.window_counts = dict(n_visible_window_points=sum(len(P) for P in raw_net_list if P is not None),
        n_kept_visible_window_points=sum(len(r['corrected']) for r in rows if 'invalid' not in r))
    return rows, {}


@contextmanager
def model_frame(planner, mode: str, shift: float):
    """Scope a v2.3 network frame on one planner instance (restored on exit)."""
    if mode == "v22":
        yield None
        return
    if mode != "v23":
        raise ValueError("model frame must be v22 or v23")
    if 'switches' not in vars(planner) or getattr(planner, 'arm', None) != 'R':
        raise RuntimeError("v2.3 frame expects the accelerated R planner")
    if not 0.010 < shift < 0.030:
        raise RuntimeError(f"implausible finger mid-length shift {shift}")
    if '_analyse' in vars(planner):
        raise RuntimeError("planner._analyse already overridden")
    planner._analyse = types.MethodType(lambda self, *a: analyse_v23(self, *a, shift=shift), planner)
    try:
        yield dict(revision=REVISION, shift_m=shift)
    finally:
        del planner._analyse

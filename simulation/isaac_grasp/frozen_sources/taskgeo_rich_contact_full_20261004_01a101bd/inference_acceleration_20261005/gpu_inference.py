# -*- coding: utf-8 -*-
"""Isolated GPU aggregation/normalization of frozen two-stage rich inference.

Derived from backend/repo/models/taskgeo.py infer_items (frozen E60).
Sampling, visibility gates, thresholds and bounded offsets are unchanged.
The additional heads share its existing encoded features. This independent
module does not change historical A inference.
"""
import sys
from pathlib import Path
from typing import Sequence,List,Tuple
import math
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'backend/repo/models'))
from taskgeo import (TaskGeoNet,scale_params,build_visibility_context,
    visibility_state_from_context,_chunk_indices,normalize_inputs,
    sample_inference_queries,VIS_UNKNOWN,VIS_FREE)

@torch.no_grad()
def _infer_gpu_core(model: TaskGeoNet, cfg: dict, items: Sequence[dict], device,
                n_queries: int = 2048, keep_thresh: float = 0.5, surf_thresh: float = 0.8,
                max_batch: int = 16, seed: int = 0, gpu_visibility=False, gpu_normalize=True) -> List[dict]:
    """Run batch inference on tool-frame points, queries, and view rays.

    Each item requires points_grasp, query12, and view_dir_grasp.
    Optional fields include vis_state, obs_spacing, and seed. The first
    completion pass samples the local region and space behind the observation.
    The second pass refines hits from the first. Queries require VIS_UNKNOWN,
    and the displaced point must remain outside VIS_FREE.
    """
    model.eval()
    rules = cfg.get('scale_rules', {})
    ns = float(cfg['norm_scale'])
    n_input = int(cfg.get('n_input', 2048))
    prepared = []
    for it_i, it in enumerate(items):
        P = np.asarray(it['points_grasp'], dtype=np.float64).reshape(-1, 3)
        q = np.asarray(it['query12'], dtype=np.float64).reshape(12)
        vd = np.asarray(it['view_dir_grasp'], dtype=np.float64).reshape(3)
        rng = np.random.default_rng(it.get('seed', seed + it_i))
        prm = scale_params(P, q, rules, obs_spacing=it.get('obs_spacing'))
        vis = it.get('vis_state')
        if vis is None:
            # v2_speed2: build the KD-tree/context once per item instead of
            # once per call. gated() below calls this closure twice per item
            # (stage1 + stage2) with the SAME P/vd/r/m -- only the queried
            # points change -- so the old per-call `visibility_state(...)`
            # rebuilt an identical cKDTree(P@B) a second time for nothing.
            # visibility_state_from_context(X, ctx) is bit-identical to
            # visibility_state(X, P, vd, r, m) for the same inputs (see
            # build_visibility_context docstring); only the redundant tree
            # build is removed.
            if gpu_visibility:
                from gpu_visibility import GPUVisibility
                vis = GPUVisibility(P, vd, prm['r'], prm['m'], device=device)
            else:
                _ctx = build_visibility_context(P, vd, prm['r'], prm['m'])
                vis = (lambda X, _ctx=_ctx: visibility_state_from_context(X, _ctx))
        chunks = _chunk_indices(len(P), n_input, rng) if len(P) > model.k else []
        prepared.append(dict(P=P, q=q, vd=vd, rng=rng, prm=prm, vis=vis, chunks=chunks,
                             x=_normalize_gpu(P, q, vd, ns, device) if gpu_normalize and len(P)
                               else (normalize_inputs(P, q, vd, ns) if len(P) else None)))

    # Backbone and observed-point heads
    jobs = [(i, c) for i, pr in enumerate(prepared) for c in range(len(pr['chunks']))]
    enc = {}
    offsets = np.r_[0, np.cumsum([len(pr['P']) for pr in prepared])]
    aggregate = torch.zeros((int(offsets[-1]), 9), dtype=torch.float64, device=device)
    count = torch.zeros(int(offsets[-1]), dtype=torch.float64, device=device)
    margin_sum = torch.zeros((len(prepared), 5), dtype=torch.float64, device=device)
    margin_count = torch.zeros(len(prepared), dtype=torch.float64, device=device)
    is_rich = hasattr(model, 'observed_rich')
    for s in range(0, len(jobs), max_batch):
        part = jobs[s:s + max_batch]
        if gpu_normalize:
            x = torch.stack([prepared[i]['x'][torch.as_tensor(prepared[i]['chunks'][c], device=device)]
                             for i, c in part])
        else:
            x = torch.from_numpy(np.stack([prepared[i]['x'][prepared[i]['chunks'][c]]
                                           for i, c in part])).to(device)
        dm = torch.tensor([prepared[i]['prm']['d_max'] / ns for i, _ in part],
                          dtype=torch.float32, device=device)
        cat, g, idx = model.encode(x)
        kl, oo = model.observed(x[..., :3], idx, cat, g, dm)
        kp = torch.sigmoid(kl)
        if is_rich:
            nr, cr = model.observed_rich(x[..., :3], idx, cat, g, dm, x=x)
            nr = nr * torch.where(nr[..., :1] < 0, -1., 1.)
            cp = torch.sigmoid(cr)
            ml = model._candidate_latent(cat, g)
        else:
            nr = torch.zeros((*kp.shape, 3), dtype=kp.dtype, device=device)
            cp = torch.zeros((*kp.shape, 2), dtype=kp.dtype, device=device)
        values = torch.cat([kp[..., None], oo * ns, nr, cp], dim=-1).double()
        ids = torch.as_tensor(np.concatenate([offsets[i] + prepared[i]['chunks'][c]
                                               for i, c in part]), device=device)
        aggregate.index_add_(0, ids, values.reshape(-1, 9))
        count.index_add_(0, ids, torch.ones(len(ids), dtype=torch.float64, device=device))
        if is_rich:
            item_ids = torch.tensor([i for i, c in part], device=device)
            margin_sum.index_add_(0, item_ids, ml.double())
            margin_count.index_add_(0, item_ids, torch.ones(len(part), dtype=torch.float64, device=device))
        for b, (i, c) in enumerate(part):
            if c == 0:
                enc[i] = (x[b, :, :3].clone(), cat[b].clone(), g[b].clone(), dm[b].clone())
    # One readback for all aggregated point heads, one for candidate margins.
    aggregate = (aggregate / count.clamp_min(1.)[:, None]).cpu().numpy()
    margins = (margin_sum / margin_count.clamp_min(1.)[:, None]).cpu().numpy()
    results = []
    for i, pr in enumerate(prepared):
        value = aggregate[offsets[i]:offsets[i+1]]
        pr['keep_prob'] = value[:, 0]
        pr['obs_off'] = value[:, 1:4]
        if is_rich:
            nr = value[:, 4:7]
            pr['normal'] = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
            pr['contact_weight'] = value[:, 7:9]
            pr['candidate_margin'] = np.sinh(np.clip(margins[i], -10, 10)) * np.asarray(model.margin_scales)
        pr['vq'] = []

    # Two completion passes
    def run_queries(batch_items: List[Tuple[int, np.ndarray]]):
        """Return probabilities and meter-valued offsets for equally sized query batches."""
        outs = []
        for s in range(0, len(batch_items), max_batch):
            part = batch_items[s:s + max_batch]
            pos = torch.stack([enc[i][0] for i, _ in part])
            cat = torch.stack([enc[i][1] for i, _ in part])
            g = torch.stack([enc[i][2] for i, _ in part])
            dm = torch.stack([enc[i][3] for i, _ in part])
            qq = torch.from_numpy(np.stack([Q / ns for _, Q in part]).astype(np.float32)).to(device)
            sl, qo = model.query(pos, cat, g, qq, dm)
            packed = torch.cat([torch.sigmoid(sl)[..., None], qo * ns], dim=-1).cpu().numpy()
            outs.extend([(packed[b, :, 0], packed[b, :, 1:]) for b in range(len(part))])
        return outs

    def gated(i, Q, prob):
        allow = np.asarray(prepared[i]['vis'](Q)) == VIS_UNKNOWN
        return np.where(allow, prob, 0.0)  # Gate queries outside unknown space.

    stage1 = []
    for i, pr in enumerate(prepared):
        if i not in enc:
            continue
        Q = sample_inference_queries(pr['P'], pr['q'], pr['vd'], n_queries, pr['prm'],
                                     pr['rng'], rules)
        if len(Q):
            stage1.append((i, Q))
    s1_out = run_queries(stage1) if stage1 else []
    stage2 = []
    for (i, Q), (prob, off) in zip(stage1, s1_out):
        prob = gated(i, Q, prob)
        prepared[i]['vq'].append((Q, prob, off))
        hit = np.flatnonzero(prob >= 0.5 * surf_thresh)
        n2 = n_queries // 2
        if len(hit) and n2 > 0:
            rng = prepared[i]['rng']
            seeds = Q[hit[rng.integers(0, len(hit), n2)]]
            Q2 = seeds + rng.normal(0.0, 0.5 * prepared[i]['prm']['r'], size=seeds.shape)
            stage2.append((i, Q2))
    s2_out = run_queries(stage2) if stage2 else []
    for (i, Q), (prob, off) in zip(stage2, s2_out):
        prepared[i]['vq'].append((Q, gated(i, Q, prob), off))

    # Assemble results
    for i, pr in enumerate(prepared):
        P = pr['P']
        kp = pr['keep_prob']
        keep = kp >= keep_thresh
        obs_pts = P[keep] + pr['obs_off'][keep]
        v_pts, v_conf = [np.zeros((0, 3))], [np.zeros(0)]
        for Q, prob, off in pr['vq']:
            sel = prob >= surf_thresh
            if sel.any():
                V = Q[sel] + off[sel]
                ok = np.asarray(pr['vis'](V)) != VIS_FREE  # Discard offsets ending in observed free space.
                v_pts.append(V[ok])
                v_conf.append(prob[sel][ok])
        V = np.concatenate(v_pts, axis=0)
        Vc = np.concatenate(v_conf, axis=0)
        pts = np.concatenate([obs_pts, V], axis=0).astype(np.float32)
        results.append({
            'points': pts,
            'source': np.concatenate([np.zeros(len(obs_pts), np.int8),
                                      np.ones(len(V), np.int8)]),
            'conf': np.concatenate([kp[keep], Vc]).astype(np.float32),
            'keep_prob': kp.astype(np.float32),
            'obs_off': pr['obs_off'].astype(np.float32),
            'observed_points': (P + pr['obs_off']).astype(np.float32),
            'normal': pr.get('normal'),
            'contact_weight': pr.get('contact_weight'),
            'candidate_margin': pr.get('candidate_margin'),
            'n_virtual': int(len(V)),
            'params': {k: float(v) for k, v in pr['prm'].items()},
        })
    return results



def _normalize_gpu(P, q, vd, ns, device):
    # Match the original float32 cast-before-division contract.
    # CUDA's float32 division uses a reciprocal implementation and can differ
    # by one ULP from NumPy's correctly rounded scalar division. Dynamic KNN
    # may amplify that difference. Divide float32 inputs in FP64, then round
    # once to float32, using the same float32 scalar as NumPy's ufunc.
    denominator = float(np.float32(ns))
    points = (torch.as_tensor(np.asarray(P, np.float32), device=device).double() / denominator).float()
    query = torch.as_tensor(np.asarray(q, np.float32), device=device).clone()
    query[:9] = (query[:9].double() / denominator).float()
    query[10] = (query[10].double() / 35.).float()
    unit = np.asarray(vd, np.float64)
    norm = float(np.linalg.norm(unit))
    unit = unit / norm if norm > 1e-9 else np.zeros(3)
    view = torch.as_tensor(unit.astype(np.float32), device=device)
    return torch.cat([points, query.expand(len(points), -1), view.expand(len(points), -1)], dim=1)


def infer_gpu_items(*args, knn_batch=None, **kwargs):
    """Increase only KNN's independent-sample CUDA launch batch if requested."""
    if knn_batch is None:
        return _infer_gpu_core(*args, **kwargs)
    if knn_batch < 1:
        raise ValueError('knn_batch must be positive')
    model = args[0] if args else kwargs['model']
    namespace = model.encode.__func__.__globals__
    old_graph, old_query = namespace['knn_graph'], namespace['query_knn']
    def graph(pos, k):
        out=[]
        for i in range(0, len(pos), knn_batch):
            P=pos[i:i+knn_batch]
            d=torch.cdist(P,P)
            out.append(d.topk(k+1,dim=-1,largest=False).indices[...,1:])
        return torch.cat(out)
    def query(queries,pos,k):
        out=[]
        for i in range(0,len(pos),knn_batch):
            d=torch.cdist(queries[i:i+knn_batch].float(),pos[i:i+knn_batch].float())
            out.append(d.topk(min(k,pos.shape[1]),dim=-1,largest=False).indices)
        return torch.cat(out)
    namespace['knn_graph'],namespace['query_knn']=graph,query
    try:
        return _infer_gpu_core(*args,**kwargs)
    finally:
        namespace['knn_graph'],namespace['query_knn']=old_graph,old_query

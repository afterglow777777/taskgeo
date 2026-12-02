"""Frozen two-stage TaskGeo inference, exposing corrected and rich evidence.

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
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'backend/repo/models'))
from taskgeo import (TaskGeoNet,scale_params,build_visibility_context,
    visibility_state_from_context,_chunk_indices,normalize_inputs,
    sample_inference_queries,VIS_UNKNOWN,VIS_FREE)

@torch.no_grad()
def infer_rich_items(model: TaskGeoNet, cfg: dict, items: Sequence[dict], device,
                n_queries: int = 2048, keep_thresh: float = 0.5, surf_thresh: float = 0.8,
                max_batch: int = 16, seed: int = 0) -> List[dict]:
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
            _ctx = build_visibility_context(P, vd, prm['r'], prm['m'])
            vis = (lambda X, _ctx=_ctx: visibility_state_from_context(X, _ctx))
        chunks = _chunk_indices(len(P), n_input, rng) if len(P) > model.k else []
        prepared.append(dict(P=P, q=q, vd=vd, rng=rng, prm=prm, vis=vis, chunks=chunks,
                             x=normalize_inputs(P, q, vd, ns) if len(P) else None))

    # Backbone and observed-point heads
    jobs = [(i, c) for i, pr in enumerate(prepared) for c in range(len(pr['chunks']))]
    enc = {}
    keep_sum = [np.zeros(len(pr['P'])) for pr in prepared]
    off_sum = [np.zeros((len(pr['P']), 3)) for pr in prepared]
    cnt = [np.zeros(len(pr['P'])) for pr in prepared]
    normal_sum = [np.zeros((len(pr['P']), 3)) for pr in prepared]
    contact_sum = [np.zeros((len(pr['P']), 2)) for pr in prepared]
    margin_sum = [np.zeros(5) for pr in prepared]
    margin_count = np.zeros(len(prepared))
    is_rich = hasattr(model, 'observed_rich')
    for s in range(0, len(jobs), max_batch):
        part = jobs[s:s + max_batch]
        x = torch.from_numpy(np.stack([prepared[i]['x'][prepared[i]['chunks'][c]]
                                       for i, c in part])).to(device)
        dm = torch.tensor([prepared[i]['prm']['d_max'] / ns for i, _ in part],
                          dtype=torch.float32, device=device)
        cat, g, idx = model.encode(x)
        kl, oo = model.observed(x[..., :3], idx, cat, g, dm)
        kp = torch.sigmoid(kl).cpu().numpy()
        oo = oo.cpu().numpy() * ns
        if is_rich:
            nr, cr = model.observed_rich(x[..., :3], idx, cat, g, dm, x=x)
            normals = nr.cpu().numpy()
            normals *= np.where(normals[..., :1] < 0, -1., 1.)
            cp = torch.sigmoid(cr).cpu().numpy()
            ml = model._candidate_latent(cat, g).cpu().numpy()
        for b, (i, c) in enumerate(part):
            ix = prepared[i]['chunks'][c]
            np.add.at(keep_sum[i], ix, kp[b])
            np.add.at(off_sum[i], ix, oo[b])
            np.add.at(cnt[i], ix, 1.0)
            if is_rich:
                np.add.at(normal_sum[i], ix, normals[b])
                np.add.at(contact_sum[i], ix, cp[b])
                margin_sum[i] += ml[b]
                margin_count[i] += 1
            if c == 0:  # Use the first chunk as query context, as in training.
                enc[i] = (x[b, :, :3].clone(), cat[b].clone(), g[b].clone(), dm[b].clone())

    results = []
    for i, pr in enumerate(prepared):
        c = np.maximum(cnt[i], 1.0)
        pr['keep_prob'] = keep_sum[i] / c
        pr['obs_off'] = off_sum[i] / c[:, None]
        if is_rich:
            nr = normal_sum[i] / c[:, None]
            pr['normal'] = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
            pr['contact_weight'] = contact_sum[i] / c[:, None]
            latent = margin_sum[i] / max(margin_count[i], 1.)
            pr['candidate_margin'] = np.sinh(np.clip(latent, -10, 10)) * np.asarray(model.margin_scales)
        pr['vq'] = []  # Store virtual points with their confidences.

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
            p = torch.sigmoid(sl).cpu().numpy()
            qo = qo.cpu().numpy() * ns
            outs.extend([(p[b], qo[b]) for b in range(len(part))])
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


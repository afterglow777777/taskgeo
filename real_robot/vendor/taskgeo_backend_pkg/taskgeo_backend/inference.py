# -*- coding: utf-8 -*-
"""Two-phase form of the frozen rich TaskGeo inference (rich_inference.infer_rich_items).

Phase A (``observe``) runs the backbone + observation/rich heads for every
window: keep_prob, observed-point offsets, normals, contact weights and
candidate margins.  Phase B (``complete``) runs the two-stage query branch and
assembles the virtual (completion) points, for a chosen subset of windows.

Why the split is output-equivalent
----------------------------------
In the R planner the query branch feeds only ``prediction['points'/'source'/
'conf']`` (virtual points), which are read by exactly one consumer:
``completion_points`` inside ``ConnectedPlanner._final`` -- and only for rows
whose official tier is 1 (rich_planner.py:143-147).  The tier itself is
computed from phase-A outputs and the observed scene alone.  Every window owns
an independent RNG ``default_rng(seed + item_index)`` (rich_inference.py:41)
that phase B continues from the state phase A left, so skipping phase B for a
window changes no other window's draws.  Hence running phase B only for tier-1
windows reproduces every final score, tier, order and veto; the only
difference is the diagnostic virtual-point count of non-tier-1 windows.

Numerics follow the frozen function line by line (same model calls, same
float32 inputs via the frozen ``normalize_inputs``, same float64 averaging);
the GPU float64 index_add aggregation of the Oct-5 port (gpu_inference.py) is
used, which is exact here because every averaged value is a sum of a few
float32 numbers.  Batch size is a free execution parameter (cuDNN may pick a
different algorithm per batch size, ~1e-8 effect on probabilities, as for
the frozen planner's own model_batch option).
"""
from contextlib import contextmanager
from typing import List, Sequence

import numpy as np

from . import _frozen

_frozen.setup()


@contextmanager
def wide_knn(model, knn_batch):
    """Oct-5 'wide_knn': same per-sample cdist/topk, wider launch batch (validated there)."""
    if not knn_batch:
        yield
        return
    import torch
    namespace = model.encode.__func__.__globals__
    old_graph, old_query = namespace['knn_graph'], namespace['query_knn']

    def graph(pos, k):
        out = []
        for i in range(0, len(pos), knn_batch):
            P = pos[i:i + knn_batch]
            d = torch.cdist(P, P)
            out.append(d.topk(k + 1, dim=-1, largest=False).indices[..., 1:])
        return torch.cat(out)

    def query(queries, pos, k):
        out = []
        for i in range(0, len(pos), knn_batch):
            d = torch.cdist(queries[i:i + knn_batch].float(), pos[i:i + knn_batch].float())
            out.append(d.topk(min(k, pos.shape[1]), dim=-1, largest=False).indices)
        return torch.cat(out)

    namespace['knn_graph'], namespace['query_knn'] = graph, query
    try:
        yield
    finally:
        namespace['knn_graph'], namespace['query_knn'] = old_graph, old_query


class RichInference:
    def __init__(self, model, cfg, device, max_batch=64, n_queries=2048, keep_thresh=0.7,
                 surf_thresh=0.8, knn_batch=16, gpu_visibility=True, seed=0, threads=8):
        self.model, self.cfg, self.device = model, cfg, device
        self.max_batch, self.n_queries = int(max_batch), int(n_queries)
        self.keep_thresh, self.surf_thresh = float(keep_thresh), float(surf_thresh)
        self.knn_batch, self.gpu_visibility, self.seed = knn_batch, gpu_visibility, seed
        self.threads = int(threads)
        self._executor = None
        self.stats = {}

    def _pool(self):
        if self._executor is None:
            from concurrent.futures import ThreadPoolExecutor
            self._executor = ThreadPoolExecutor(max_workers=self.threads)
        return self._executor

    # ------------------------------------------------------------------ phase A
    def observe(self, items: Sequence[dict]) -> List[dict]:
        import torch
        from taskgeo import scale_params, _chunk_indices, normalize_inputs
        model, cfg, device = self.model, self.cfg, self.device
        model.eval()
        rules = cfg.get('scale_rules', {})
        ns = float(cfg['norm_scale'])
        n_input = int(cfg.get('n_input', 2048))
        def prepare(it_i):
            it = items[it_i]
            P = np.asarray(it['points_grasp'], dtype=np.float64).reshape(-1, 3)
            q = np.asarray(it['query12'], dtype=np.float64).reshape(12)
            vd = np.asarray(it['view_dir_grasp'], dtype=np.float64).reshape(3)
            rng = np.random.default_rng(it.get('seed', self.seed + it_i))
            prm = scale_params(P, q, rules, obs_spacing=it.get('obs_spacing'))
            chunks = _chunk_indices(len(P), n_input, rng) if len(P) > model.k else []
            return dict(P=P, q=q, vd=vd, rng=rng, prm=prm, chunks=chunks, enc=None,
                        x=normalize_inputs(P, q, vd, ns) if len(P) else None, vq=[])
        if self.threads > 1 and len(items) > 1:
            prepared = list(self._pool().map(prepare, range(len(items))))
        else:
            prepared = [prepare(i) for i in range(len(items))]
        jobs = [(i, c) for i, pr in enumerate(prepared) for c in range(len(pr['chunks']))]
        offsets = np.r_[0, np.cumsum([len(pr['P']) for pr in prepared])].astype(np.int64)
        with torch.no_grad(), wide_knn(model, self.knn_batch):
            aggregate = torch.zeros((int(offsets[-1]), 9), dtype=torch.float64, device=device)
            count = torch.zeros(int(offsets[-1]), dtype=torch.float64, device=device)
            margin_sum = torch.zeros((len(prepared), 5), dtype=torch.float64, device=device)
            margin_count = torch.zeros(len(prepared), dtype=torch.float64, device=device)
            is_rich = hasattr(model, 'observed_rich')
            for s in range(0, len(jobs), self.max_batch):
                part = jobs[s:s + self.max_batch]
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
                                                      for i, c in part]).astype(np.int64),
                                      device=device)
                aggregate.index_add_(0, ids, values.reshape(-1, 9))
                count.index_add_(0, ids, torch.ones(len(ids), dtype=torch.float64, device=device))
                if is_rich:
                    item_ids = torch.as_tensor(np.asarray([i for i, _ in part], np.int64), device=device)
                    margin_sum.index_add_(0, item_ids, ml.double())
                    margin_count.index_add_(0, item_ids,
                                            torch.ones(len(part), dtype=torch.float64, device=device))
                for b, (i, c) in enumerate(part):
                    if c == 0:   # query context = the first chunk, as in the frozen code
                        prepared[i]['enc'] = (x[b, :, :3].clone(), cat[b].clone(), g[b].clone(),
                                              dm[b].clone())
            aggregate = (aggregate / count.clamp_min(1.)[:, None]).cpu().numpy()
            margins = (margin_sum / margin_count.clamp_min(1.)[:, None]).cpu().numpy()
        for i, pr in enumerate(prepared):
            value = aggregate[offsets[i]:offsets[i + 1]]
            pr['keep_prob'] = value[:, 0]
            pr['obs_off'] = value[:, 1:4]
            if is_rich:
                nr = value[:, 4:7]
                pr['normal'] = nr / np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-8)
                pr['contact_weight'] = value[:, 7:9]
                pr['candidate_margin'] = (np.sinh(np.clip(margins[i], -10, 10))
                                          * np.asarray(model.margin_scales))
            pr['observed_points'] = (pr['P'] + pr['obs_off']).astype(np.float32)
        self.stats['observe_windows'] = len(prepared)
        self.stats['observe_jobs'] = len(jobs)
        return prepared

    # ------------------------------------------------------------------ phase B
    def complete(self, prepared: List[dict], which) -> None:
        """Two-stage query branch + assembly for windows ``which`` (in place)."""
        import torch
        from taskgeo import (build_visibility_context, visibility_state_from_context,
                             sample_inference_queries, VIS_UNKNOWN, VIS_FREE)
        model, cfg, device = self.model, self.cfg, self.device
        rules = cfg.get('scale_rules', {})
        ns = float(cfg['norm_scale'])
        n_queries, surf_thresh = self.n_queries, self.surf_thresh
        which = [i for i in sorted(set(int(i) for i in which))]
        vstats = {}
        if self.gpu_visibility:
            from .visibility import WindowVisibility, batched_states
            for i in which:
                pr = prepared[i]
                pr['vis'] = WindowVisibility(pr['P'], pr['vd'], pr['prm']['r'], pr['prm']['m'])

            def states(pairs):
                return batched_states([prepared[i]['vis'] for i, _ in pairs], [Q for _, Q in pairs],
                                      device=device, stats=vstats)
        else:
            for i in which:
                pr = prepared[i]
                ctx = build_visibility_context(pr['P'], pr['vd'], pr['prm']['r'], pr['prm']['m'])
                pr['vis'] = (lambda X, _ctx=ctx: visibility_state_from_context(X, _ctx))

            def states(pairs):
                return [prepared[i]['vis'](Q) for i, Q in pairs]

        def run_queries(batch_items):
            outs = []
            for s in range(0, len(batch_items), self.max_batch):
                part = batch_items[s:s + self.max_batch]
                pos = torch.stack([prepared[i]['enc'][0] for i, _ in part])
                cat = torch.stack([prepared[i]['enc'][1] for i, _ in part])
                g = torch.stack([prepared[i]['enc'][2] for i, _ in part])
                dm = torch.stack([prepared[i]['enc'][3] for i, _ in part])
                qq = torch.from_numpy(np.stack([Q / ns for _, Q in part]).astype(np.float32)).to(device)
                sl, qo = model.query(pos, cat, g, qq, dm)
                packed = torch.cat([torch.sigmoid(sl)[..., None], qo * ns], dim=-1).cpu().numpy()
                outs.extend([(packed[b, :, 0], packed[b, :, 1:]) for b in range(len(part))])
            return outs

        with torch.no_grad(), wide_knn(model, self.knn_batch):
            stage1 = []
            for i in which:
                pr = prepared[i]
                if pr['enc'] is None:
                    continue
                Q = sample_inference_queries(pr['P'], pr['q'], pr['vd'], n_queries, pr['prm'],
                                             pr['rng'], rules)
                if len(Q):
                    stage1.append((i, Q))
            s1_out = run_queries(stage1) if stage1 else []
            stage2 = []
            vis1 = states(stage1)
            for (i, Q), (prob, off), vs in zip(stage1, s1_out, vis1):
                prob = np.where(np.asarray(vs) == VIS_UNKNOWN, prob, 0.0)
                prepared[i]['vq'].append((Q, prob, off))
                hit = np.flatnonzero(prob >= 0.5 * surf_thresh)
                n2 = n_queries // 2
                if len(hit) and n2 > 0:
                    rng = prepared[i]['rng']
                    seeds = Q[hit[rng.integers(0, len(hit), n2)]]
                    Q2 = seeds + rng.normal(0.0, 0.5 * prepared[i]['prm']['r'], size=seeds.shape)
                    stage2.append((i, Q2))
            s2_out = run_queries(stage2) if stage2 else []
            vis2 = states(stage2)
            for (i, Q), (prob, off), vs in zip(stage2, s2_out, vis2):
                prepared[i]['vq'].append((Q, np.where(np.asarray(vs) == VIS_UNKNOWN, prob, 0.0), off))
            # end points of selected virtual points must not fall into known-free space
            ends = []
            for i in which:
                for k, (Q, prob, off) in enumerate(prepared[i]['vq']):
                    sel = prob >= surf_thresh
                    if sel.any():
                        ends.append(((i, k), Q[sel] + off[sel], sel))
            end_states = states([(i, V) for (i, _), V, _ in ends]) if ends else []
            end_ok = {key: np.asarray(vs) != VIS_FREE for (key, _, _), vs in zip(ends, end_states)}
        for i in which:
            pr = prepared[i]
            P, kp = pr['P'], pr['keep_prob']
            keep = kp >= self.keep_thresh
            obs_pts = P[keep] + pr['obs_off'][keep]
            v_pts, v_conf = [np.zeros((0, 3))], [np.zeros(0)]
            for k, (Q, prob, off) in enumerate(pr['vq']):
                sel = prob >= surf_thresh
                if sel.any():
                    V = Q[sel] + off[sel]
                    ok = end_ok[(i, k)]
                    v_pts.append(V[ok])
                    v_conf.append(prob[sel][ok])
            V = np.concatenate(v_pts, axis=0)
            Vc = np.concatenate(v_conf, axis=0)
            pr['points'] = np.concatenate([obs_pts, V], axis=0).astype(np.float32)
            pr['source'] = np.concatenate([np.zeros(len(obs_pts), np.int8), np.ones(len(V), np.int8)])
            pr['conf'] = np.concatenate([kp[keep], Vc]).astype(np.float32)
            pr['n_virtual'] = int(len(V))
            pr['completed'] = True
        self.stats['completed_windows'] = len(which)
        self.stats['visibility_cpu_fallback_queries'] = int(vstats.get('visibility_cpu_queries', 0))
        self.stats['visibility_cpu_windows'] = int(vstats.get('visibility_cpu_windows', 0))


def prediction_dict(pr):
    """The dict rich_planner/_final code reads, from a prepared window."""
    out = {'keep_prob': pr['keep_prob'].astype(np.float32),
           'obs_off': pr['obs_off'].astype(np.float32),
           'observed_points': pr['observed_points'],
           'normal': pr.get('normal'), 'contact_weight': pr.get('contact_weight'),
           'candidate_margin': pr.get('candidate_margin'),
           'params': {k: float(v) for k, v in pr['prm'].items()}}
    if pr.get('completed'):
        out.update(points=pr['points'], source=pr['source'], conf=pr['conf'],
                   n_virtual=pr['n_virtual'])
    return out

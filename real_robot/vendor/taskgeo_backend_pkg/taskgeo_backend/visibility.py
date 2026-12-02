# -*- coding: utf-8 -*-
"""Batched form of inference_acceleration_20261005/gpu_visibility.GPUVisibility.

One GPU evaluation for the query sets of many windows instead of one call per
window.  Same FP64 subtraction distances, same radius / depth-gap tests and the
same ambiguity guards (|d^2 - r^2| and ||gap| - m| within 128 eps); ambiguous
queries are decided by the frozen CPU ``visibility_state_from_context``.  The
observation coordinates P@B and depths P@z are the frozen numpy expressions of
``build_visibility_context``.
"""
import numpy as np

from . import _frozen

_frozen.setup()

EPS = 128 * np.finfo(float).eps


class WindowVisibility:
    """Per-window constants of build_visibility_context, KD-tree built only on demand."""

    def __init__(self, P, vd, r, m):
        from taskgeo import _unit, _view_basis
        self.P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
        self.vd, self.r, self.m = vd, r, m
        z, n = _unit(vd)
        if len(self.P) == 0:
            self.mode = 'empty'
        elif n <= 1e-9:
            self.mode = 'degenerate'
        else:
            self.mode = 'directional'
            self.B = _view_basis(z)
            self.z = z
            self.PB = self.P @ self.B            # == cKDTree(P @ B).data
            self.depth = self.P @ z
        self._ctx = None

    def context(self):
        if self._ctx is None:
            from taskgeo import build_visibility_context
            self._ctx = build_visibility_context(self.P, self.vd, self.r, self.m)
        return self._ctx

    def cpu(self, Q):
        from taskgeo import visibility_state_from_context
        return visibility_state_from_context(Q, self.context())


def batched_states(windows, queries, device='cuda', max_elems=1 << 25, stats=None):
    """Visibility state (int8 per query) for [(window, Q)] pairs; list of arrays."""
    import torch
    from taskgeo import VIS_FREE, VIS_OBSERVED, VIS_UNKNOWN
    out = [None] * len(windows)
    todo = []
    for k, (w, Q) in enumerate(zip(windows, queries)):
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        if not len(Q) or w.mode == 'empty':
            out[k] = np.full(len(Q), VIS_FREE, dtype=np.int8)
        elif w.mode != 'directional':
            out[k] = w.cpu(Q)
            if stats is not None:
                stats['visibility_cpu_windows'] = stats.get('visibility_cpu_windows', 0) + 1
        else:
            todo.append((k, Q))
    if not todo:
        return out
    n_max = max(len(windows[k].PB) for k, _ in todo)
    q_max = max(len(Q) for _, Q in todo)
    step = max(1, int(max_elems // max(1, n_max * q_max)))
    with torch.no_grad():
        for s in range(0, len(todo), step):
            part = todo[s:s + step]
            I = len(part)
            Pb = np.full((I, n_max, 2), np.inf)
            dep = np.full((I, n_max), -np.inf)
            Xq = np.zeros((I, q_max, 3))
            Bm = np.zeros((I, 3, 2))
            zv = np.zeros((I, 3))
            rr = np.zeros(I)
            mm = np.zeros(I)
            for j, (k, Q) in enumerate(part):
                w = windows[k]
                Pb[j, :len(w.PB)] = w.PB
                dep[j, :len(w.depth)] = w.depth
                Xq[j, :len(Q)] = Q
                Bm[j], zv[j], rr[j], mm[j] = w.B, w.z, w.r, w.m
            P_t = torch.as_tensor(Pb, device=device)
            dep_t = torch.as_tensor(dep, device=device)
            X = torch.as_tensor(Xq, device=device)
            coords = torch.bmm(X, torch.as_tensor(Bm, device=device))           # (I, Q, 2)
            depth_q = (X * torch.as_tensor(zv, device=device)[:, None, :]).sum(-1)
            r2 = torch.as_tensor(rr * rr, device=device)[:, None, None]
            m = torch.as_tensor(mm, device=device)[:, None]
            D = coords[:, :, None, :] - P_t[:, None, :, :]
            d2 = D.square().sum(-1)                                                # (I, Q, N)
            del D
            near = ((d2 - r2).abs() <= EPS * r2.clamp_min(1e-30)).any(-1)
            use = d2 <= r2
            has = use.any(-1)
            front = torch.where(use, dep_t[:, None, :], torch.full_like(d2, -float('inf'))).amax(-1)
            del d2, use
            gap = front - depth_q
            state = torch.where(has, torch.where(gap > m, VIS_UNKNOWN,
                                                 torch.where(gap < -m, VIS_FREE, VIS_OBSERVED)),
                                VIS_FREE).to(torch.int8)
            amb = near | ((gap.abs() - m).abs() <= EPS * m.clamp_min(1e-30))
            state, amb = state.cpu().numpy(), amb.cpu().numpy()
            for j, (k, Q) in enumerate(part):
                st, a = state[j, :len(Q)].copy(), amb[j, :len(Q)]
                if a.any():
                    st[a] = windows[k].cpu(Q[a])
                    if stats is not None:
                        stats['visibility_cpu_queries'] = stats.get('visibility_cpu_queries', 0) + int(a.sum())
                out[k] = st
    return out

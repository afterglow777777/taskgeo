# -*- coding: utf-8 -*-
"""Exact-radius GPU visibility with bounded temporary memory; no learned gates."""
import numpy as np
import torch
from taskgeo import (build_visibility_context, visibility_state_from_context,
                     VIS_FREE, VIS_OBSERVED, VIS_UNKNOWN)


class GPUVisibility:
    def __init__(self, P, vd, r, m, device='cuda', max_pairs=1000000):
        self.reference = build_visibility_context(P, vd, r, m)
        mode, tree, B, z, depth, self.r, self.m = self.reference
        self.mode, self.device, self.max_pairs = mode, device, max_pairs
        self.fallback_queries = 0
        if mode == 'empty':
            return
        self.P = torch.as_tensor(tree.data, dtype=torch.float64, device=device)
        self.B = None if B is None else torch.as_tensor(B, device=device)
        self.z = None if z is None else torch.as_tensor(z, device=device)
        self.depth = None if depth is None else torch.as_tensor(depth, device=device)

    @torch.no_grad()
    def __call__(self, Q):
        Q = np.asarray(Q, dtype=np.float64).reshape(-1, 3)
        if not len(Q) or self.mode == 'empty':
            return np.full(len(Q), VIS_FREE, dtype=np.int8)
        X = torch.as_tensor(Q, dtype=torch.float64, device=self.device)
        coords = X if self.mode == 'degenerate' else X @ self.B
        radius = max(self.r, self.m) if self.mode == 'degenerate' else self.r
        chunk = max(1, self.max_pairs // max(len(self.P), 1))
        results, ambiguous = [], []
        eps = 128 * np.finfo(float).eps
        for start in range(0, len(X), chunk):
            # Subtraction distances avoid catastrophic cancellation at short range.
            D = coords[start:start+chunk, None] - self.P[None]
            d2 = D.square().sum(-1)
            near = (d2 - radius ** 2).abs() <= eps * max(radius ** 2, 1e-30)
            if self.mode == 'degenerate':
                # KDTree distance_upper_bound is strict, not query_ball_point's <=.
                has = (d2 < radius ** 2).any(-1)
                out = torch.where(has, VIS_OBSERVED, VIS_FREE)
                amb = near.any(-1)
            else:
                use = d2 <= radius ** 2
                has = use.any(-1)
                front = torch.where(use, self.depth[None], -float('inf')).amax(-1)
                gap = front - X[start:start+chunk] @ self.z
                out = torch.where(has, torch.where(gap > self.m, VIS_UNKNOWN,
                      torch.where(gap < -self.m, VIS_FREE, VIS_OBSERVED)), VIS_FREE)
                amb = near.any(-1) | ((gap.abs() - self.m).abs() <= eps * max(self.m, 1e-30))
            results.append(out.to(torch.int8))
            ambiguous.append(amb)
        out = torch.cat(results).cpu().numpy()
        amb = torch.cat(ambiguous).cpu().numpy()
        if amb.any():
            self.fallback_queries += int(amb.sum())
            out[amb] = visibility_state_from_context(Q[amb], self.reference)
        return out

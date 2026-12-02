"""Grasp-conditioned local geometry with shared EdgeConv features."""
from __future__ import annotations

import itertools
import math
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

_torch_dll_dirs = []
if os.name == 'nt':
    for _p in (Path(sys.prefix) / 'bin', Path(sys.prefix) / 'Library' / 'bin'):
        if _p.is_dir():
            _torch_dll_dirs.append(os.add_dll_directory(str(_p)))
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from train_select import EdgeConv, knn_graph

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

VIS_FREE = 0
VIS_OBSERVED = 1
VIS_UNKNOWN = 2




DEFAULT_SCALE_RULES: Dict[str, float] = {



    'sigma_max_per_max_gap': 0.04,


    'sigma_low_per_max_gap': 0.02,
    'sigma_low_mass': 0.5,

    'd_max_per_sigma_max': 2.5,
    # Remove duplicate samples.
    'r_per_obs_spacing': 1.5,

    'm_per_r': 2.0,
    'm_per_sigma_max': 3.0,

    'eps_surf_per_F_spacing': 0.75,

    'cover_per_F_spacing': 2.5,

    'keep_eps_per_gt_spacing': 2.5,

    'core_margin_per_max_gap': 0.09,
    # Normalization uses the configured scale.
    'norm_scale_per_max_gap': 3.0,
}


def _unit(v) -> Tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-9 else np.zeros(3)), n


def _view_basis(z: np.ndarray) -> np.ndarray:
    """View basis."""
    a = np.array([0., 0., 1.]) if abs(z[2]) < 0.9 else np.array([0., 1., 0.])
    u = np.cross(z, a)
    u /= np.linalg.norm(u)
    v = np.cross(z, u)
    return np.column_stack([u, v])


def build_visibility_context(obs_points, view_dir, r: float, m: float):
    """Cache the observation projection and nearest-neighbor index for repeated visibility queries."""
    P = np.asarray(obs_points, dtype=np.float64).reshape(-1, 3)
    z, n = _unit(view_dir)
    if len(P) == 0:
        return ('empty', None, None, None, None, r, m)
    if n <= 1e-9:
        return ('degenerate', cKDTree(P), None, None, None, r, m)
    B = _view_basis(z)
    depth_p = P @ z
    tree = cKDTree(P @ B)
    return ('directional', tree, B, z, depth_p, r, m)


def visibility_state_from_context(queries, ctx) -> np.ndarray:
    """Evaluate visibility queries using the cached observation context."""
    mode, tree, B, z, depth_p, r, m = ctx
    Q = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    out = np.full(len(Q), VIS_FREE, dtype=np.int8)
    if len(Q) == 0 or mode == 'empty':
        return out
    if mode == 'degenerate':
        d, _ = tree.query(Q, k=1, distance_upper_bound=max(r, m))
        out[np.isfinite(d)] = VIS_OBSERVED
        return out
    depth_q = Q @ z
    lists = tree.query_ball_point(Q @ B, r)
    lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(Q))
    has = lens > 0
    if has.any():
        flat = np.fromiter(itertools.chain.from_iterable(lists[has]), dtype=np.int64,
                           count=int(lens[has].sum()))
        starts = np.r_[0, np.cumsum(lens[has])[:-1]]
        front = np.maximum.reduceat(depth_p[flat], starts)
        gap = front - depth_q[has]
        out[has] = np.where(gap > m, VIS_UNKNOWN,
                            np.where(gap < -m, VIS_FREE, VIS_OBSERVED)).astype(np.int8)
    return out


def visibility_state(queries, obs_points, view_dir, r: float, m: float) -> np.ndarray:
    """Classify each query as observed, empty or unknown using the orthographic ray test shared with the generator."""
    Q = np.asarray(queries, dtype=np.float64).reshape(-1, 3)
    P = np.asarray(obs_points, dtype=np.float64).reshape(-1, 3)
    out = np.full(len(Q), VIS_FREE, dtype=np.int8)
    if len(Q) == 0 or len(P) == 0:
        return out
    z, n = _unit(view_dir)
    if n <= 1e-9:
        d, _ = cKDTree(P).query(Q, k=1, distance_upper_bound=max(r, m))
        out[np.isfinite(d)] = VIS_OBSERVED
        return out
    B = _view_basis(z)
    depth_p, depth_q = P @ z, Q @ z
    lists = cKDTree(P @ B).query_ball_point(Q @ B, r)
    lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(Q))
    has = lens > 0
    if has.any():
        flat = np.fromiter(itertools.chain.from_iterable(lists[has]), dtype=np.int64,
                           count=int(lens[has].sum()))
        starts = np.r_[0, np.cumsum(lens[has])[:-1]]
        front = np.maximum.reduceat(depth_p[flat], starts)
        gap = front - depth_q[has]
        out[has] = np.where(gap > m, VIS_UNKNOWN,
                            np.where(gap < -m, VIS_FREE, VIS_OBSERVED)).astype(np.int8)
    return out


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def median_nn_spacing(P) -> float:
    """Measure nearest-neighbor spacing after removing duplicated resampling points."""
    U = np.unique(np.asarray(P, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(U) < 2:
        return float('nan')
    d, _ = cKDTree(U).query(U, k=2)
    return float(np.median(d[:, 1]))


def scale_params(obs_points, query12, rules: Optional[dict] = None,
                 obs_spacing: Optional[float] = None) -> Dict[str, float]:
    """Scale params."""
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    q = np.asarray(query12, dtype=np.float64).reshape(12)
    max_gap = float(q[2])
    if not max_gap > 0:
        raise ValueError(f'query[2] (max gap, metres) must be positive, got {max_gap}')
    sigma_max = rules['sigma_max_per_max_gap'] * max_gap
    d_max = rules['d_max_per_sigma_max'] * sigma_max
    s_obs = float(obs_spacing) if obs_spacing is not None else median_nn_spacing(obs_points)
    if not np.isfinite(s_obs) or s_obs <= 0:
        s_obs = sigma_max
    r = rules['r_per_obs_spacing'] * s_obs
    m = max(rules['m_per_r'] * r, rules['m_per_sigma_max'] * sigma_max)
    return {'max_gap': max_gap, 'sigma_max': sigma_max, 'd_max': d_max,
            's_obs': s_obs, 'r': r, 'm': m}


def sample_noise_sigma(rng: np.random.Generator, max_gap: float,
                       rules: Optional[dict] = None) -> float:
    """Sample a low- or high-noise uniform interval with the configured mixture probability."""
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    s_max = rules['sigma_max_per_max_gap'] * max_gap
    s_low = rules.get('sigma_low_per_max_gap', rules['sigma_max_per_max_gap']) * max_gap
    if s_low >= s_max:
        return float(rng.uniform(0.0, s_max))
    if rng.uniform() < rules.get('sigma_low_mass', 0.5):
        return float(rng.uniform(0.0, s_low))
    return float(rng.uniform(s_low, s_max))


def core_box(query12, rules: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Core box."""
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    q = np.asarray(query12, dtype=np.float64).reshape(12)
    margin = rules['core_margin_per_max_gap'] * q[2]
    half = np.array([q[0] / 2 + margin, q[3] / 2 + margin, q[4] / 2 + margin])
    return -half, half


def estimate_normals(P, k: int = 8) -> np.ndarray:
    """Estimate normals."""
    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    if len(P) < 3:
        return np.tile([0., 0., 1.], (len(P), 1))
    k = int(min(k, len(P)))
    _, idx = cKDTree(P).query(P, k=k)
    nb = P[idx] - P[idx].mean(axis=1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', nb, nb)
    _, V = np.linalg.eigh(cov)
    return V[:, :, 0]


def surface_residual(X, ref, ref_normals, rho: float, k: int = 3,
                     tree: Optional[cKDTree] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Project queries onto the locally estimated surface and return distance and displacement."""
    X = np.asarray(X, dtype=np.float64).reshape(-1, 3)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, 3)
    if len(X) == 0:
        return np.zeros(0), np.zeros((0, 3))
    tree = tree if tree is not None else cKDTree(ref)
    k = int(min(k, len(ref)))
    dd, ii = tree.query(X, k=k)
    if k == 1:
        dd, ii = dd[:, None], ii[:, None]
    diff = X[:, None, :] - ref[ii]                       # (M,k,3)
    nrm = np.asarray(ref_normals, dtype=np.float64)[ii]  # (M,k,3)
    h = np.einsum('mki,mki->mk', diff, nrm)
    lat2 = np.maximum((diff ** 2).sum(-1) - h ** 2, 0.0)
    ah = np.where(lat2 <= rho * rho, np.abs(h), np.inf)
    j = ah.argmin(axis=1)
    ar = np.arange(len(X))
    ok = np.isfinite(ah[ar, j])
    dist = np.where(ok, ah[ar, j], dd[:, 0])
    to_surf = np.where(ok[:, None], -h[ar, j][:, None] * nrm[ar, j], -diff[:, 0])
    return dist, to_surf


def clip_norm(V, max_norm) -> np.ndarray:
    """Clip each vector by its Euclidean norm."""
    V = np.asarray(V, dtype=np.float64)
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    lim = np.asarray(max_norm, dtype=np.float64).reshape(-1, 1) if np.ndim(max_norm) else max_norm
    return V * np.minimum(1.0, lim / np.maximum(n, 1e-15))


def normalize_inputs(points, query12, view_dir, norm_scale: float) -> np.ndarray:
    """Normalize inputs."""
    P = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    q = np.asarray(query12, dtype=np.float32).reshape(12).copy()
    q[:9] /= norm_scale
    q[10] /= 35.0
    vd, _ = _unit(view_dir)
    return np.concatenate([P / norm_scale, np.tile(q, (len(P), 1)),
                           np.tile(vd.astype(np.float32), (len(P), 1))], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def bounded_offset(z: torch.Tensor, d_max: torch.Tensor) -> torch.Tensor:
    """Scale offsets with tanh so their Euclidean norms stay strictly below d_max."""
    n = torch.sqrt((z * z).sum(-1, keepdim=True) + 1e-12)
    return z * (d_max * torch.tanh(n) / n)


def _gather(feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather."""
    B, N, C = feat.shape
    _, Q, k = idx.shape
    off = torch.arange(B, device=feat.device).view(B, 1, 1) * N
    return feat.reshape(B * N, C)[(idx + off).reshape(-1)].view(B, Q, k, C)


def query_knn(queries: torch.Tensor, pos: torch.Tensor, k: int) -> torch.Tensor:
    """Find k observation neighbors per query, batching distances to control memory use."""
    B, Q, _ = queries.shape
    N = pos.shape[1]
    k = min(k, N)
    chunk = max(1, int(3e7 // max(Q * N, 1)))
    outs = []
    for i in range(0, B, chunk):
        d = torch.cdist(queries[i:i + chunk].float(), pos[i:i + chunk].float())
        outs.append(d.topk(k, dim=-1, largest=False).indices)
        del d
    return torch.cat(outs, dim=0)


def local_frame_features(pos: torch.Tensor, idx: torch.Tensor, d_max: torch.Tensor):
    """Local frame features."""
    with torch.cuda.amp.autocast(enabled=False):
        pos = pos.float()
        s = d_max.float().view(-1, 1, 1)
        nb = _gather(pos, idx)                                   # (B,N,k,3)
        c = nb.mean(dim=2)
        d = nb - c.unsqueeze(2)
        cov = d.transpose(-1, -2) @ d / d.shape[2]
        evals, evecs = torch.linalg.eigh(cov)
        n = evecs[..., 0]
        to_c = (c - pos) / s
        proj = (to_c * n).sum(-1, keepdim=True) * n
        shape = evals[..., :2] / evals.sum(-1, keepdim=True).clamp_min(1e-30)
        rel = (nb - pos.unsqueeze(2)) / s.unsqueeze(-1)
    return torch.cat([to_c, proj, shape], dim=-1), rel


class TaskGeoNet(nn.Module):
    """Shared EdgeConv backbone with observation and query heads. The legacy architecture remains loadable."""

    IN_CHANNELS = 18
    LOCAL_DIM = 64
    LOCAL_EXPLICIT = 8

    def __init__(self, k: int = 16, edge_dims: Tuple[int, int, int] = (64, 64, 128),
                 q_k: int = 16, q_feat: int = 128, local_geo: bool = True):
        """Init."""
        super().__init__()
        self.k, self.q_k = int(k), int(q_k)
        self.local_geo_enabled = bool(local_geo)
        self.arch = 2 if local_geo else 1
        self.stem = nn.Sequential(
            nn.Conv1d(self.IN_CHANNELS, 64, 1, bias=False), nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True))
        self.edge1 = EdgeConv(64, edge_dims[0])
        self.edge2 = EdgeConv(edge_dims[0], edge_dims[1])
        self.edge3 = EdgeConv(edge_dims[1], edge_dims[2])
        cat_dim = 64 + sum(edge_dims)
        self.cat_dim = cat_dim
        self.global_mlp = nn.Sequential(
            nn.Conv1d(cat_dim, 256, 1, bias=False), nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True))
        extra = 0
        if self.local_geo_enabled:
            self.local_geo = nn.Sequential(
                nn.Conv2d(4, 32, 1, bias=False), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(32, self.LOCAL_DIM, 1, bias=False), nn.BatchNorm2d(self.LOCAL_DIM),
                nn.LeakyReLU(0.2, inplace=True))
            extra = self.LOCAL_DIM + self.LOCAL_EXPLICIT

        self.obs_head = nn.Sequential(
            nn.Conv1d(cat_dim + 256 + extra, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.3),
            nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True), nn.Conv1d(128, 4, 1))

        self.point_proj = nn.Sequential(
            nn.Conv1d(cat_dim, q_feat, 1, bias=False), nn.BatchNorm1d(q_feat),
            nn.LeakyReLU(0.2, inplace=True))
        self.q_local = nn.Sequential(
            nn.Conv2d(q_feat + 4, 128, 1, bias=False), nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 128, 1, bias=False), nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True))
        self.q_head = nn.Sequential(
            nn.Conv1d(128 + 256 + 3, 256, 1, bias=False), nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True), nn.Conv1d(128, 4, 1))

        for head in (self.obs_head[-1], self.q_head[-1]):
            with torch.no_grad():
                head.weight[1:].zero_()
                head.bias[1:].zero_()


    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode."""
        if x.dim() != 3 or x.shape[-1] != self.IN_CHANNELS:
            raise ValueError(f'expected (B,N,{self.IN_CHANNELS}), got {tuple(x.shape)}')
        idx = knn_graph(x[..., :3].float(), self.k)
        f0 = self.stem(x.transpose(1, 2)).transpose(1, 2)
        f1 = self.edge1(f0, idx)
        f2 = self.edge2(f1, idx)
        f3 = self.edge3(f2, idx)
        cat = torch.cat([f0, f1, f2, f3], dim=-1).transpose(1, 2)
        g = self.global_mlp(cat).max(dim=-1)[0]
        return cat, g, idx

    def observed(self, pos: torch.Tensor, idx: torch.Tensor, cat: torch.Tensor, g: torch.Tensor,
                 d_max: torch.Tensor):
        """Observed."""
        parts = [cat, g.unsqueeze(-1).expand(-1, -1, cat.shape[-1])]
        if self.local_geo_enabled:
            explicit, rel = local_frame_features(pos, idx, d_max)
            e = torch.cat([rel, rel.norm(dim=-1, keepdim=True)], dim=-1).permute(0, 3, 1, 2)
            loc = self.local_geo(e.to(cat.dtype).contiguous()).max(dim=-1)[0]      # (B,64,N)
            parts += [loc, explicit.transpose(1, 2).to(cat.dtype)]
        h = self.obs_head(torch.cat(parts, 1)).transpose(1, 2).float()
        return h[..., 0], bounded_offset(h[..., 1:], d_max.float().view(-1, 1, 1))

    def query(self, pos: torch.Tensor, cat: torch.Tensor, g: torch.Tensor,
              queries: torch.Tensor, d_max: torch.Tensor):
        """Query."""
        idx = query_knn(queries, pos, self.q_k)                       # (B,Q,k)
        fp = self.point_proj(cat).transpose(1, 2)                     # (B,N,Cf)
        nb = _gather(fp, idx)                                         # (B,Q,k,Cf)
        rel = _gather(pos.float(), idx) - queries.float().unsqueeze(2)
        if self.local_geo_enabled:
            # Normalization uses the configured scale.
            rel = rel / d_max.float().view(-1, 1, 1, 1)
        dist = rel.norm(dim=-1, keepdim=True)
        e = torch.cat([nb, rel.to(nb.dtype), dist.to(nb.dtype)], dim=-1).permute(0, 3, 1, 2)
        loc = self.q_local(e.contiguous()).max(dim=-1)[0]             # (B,128,Q)
        Q = queries.shape[1]
        h = torch.cat([loc, g.unsqueeze(-1).expand(-1, -1, Q).to(loc.dtype),
                       queries.transpose(1, 2).to(loc.dtype)], dim=1)
        h = self.q_head(h).transpose(1, 2).float()
        return h[..., 0], bounded_offset(h[..., 1:], d_max.float().view(-1, 1, 1))

    def forward(self, x: torch.Tensor, queries: torch.Tensor, d_max: torch.Tensor) -> Dict:
        cat, g, idx = self.encode(x)
        keep_logit, obs_off = self.observed(x[..., :3], idx, cat, g, d_max)
        surf_logit, q_off = self.query(x[..., :3], cat, g, queries, d_max)
        return {'keep_logit': keep_logit, 'obs_offset': obs_off,
                'surf_logit': surf_logit, 'query_offset': q_off}


def init_from_selectionnet(model: TaskGeoNet, ckpt_path) -> List[str]:
    """Init from selectionnet."""
    sd = torch.load(str(ckpt_path), map_location='cpu')
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    own = model.state_dict()
    copied = []
    for name, val in sd.items():
        tgt = name.replace('head.', 'obs_head.', 1) if name.startswith('head.') else name
        if tgt in ('stem.0.weight', 'obs_head.0.weight') and tgt in own and val.dim() == 3 \
                and own[tgt].shape[0] == val.shape[0] and val.shape[1] < own[tgt].shape[1]:

            w = torch.zeros_like(own[tgt])
            w[:, :val.shape[1]] = val
            own[tgt] = w
            copied.append(tgt)
        elif tgt == 'obs_head.7.weight' and val.shape[0] == 2:
            own[tgt][0] = val[0] - val[1]
            copied.append(tgt + '[keep]')
        elif tgt == 'obs_head.7.bias' and val.shape[0] == 2:
            own[tgt][0] = val[0] - val[1]
            copied.append(tgt + '[keep]')
        elif tgt in own and own[tgt].shape == val.shape:
            own[tgt] = val.clone()
            copied.append(tgt)
    model.load_state_dict(own)
    return copied


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

def behind_queries(obs, view_dir, n: int, params: Dict[str, float],
                   rng: np.random.Generator) -> np.ndarray:
    """Sample depth and lateral offsets behind the observed surface."""
    obs = np.asarray(obs, dtype=np.float64).reshape(-1, 3)
    z, nz = _unit(view_dir)
    if nz <= 1e-9 or len(obs) == 0 or n <= 0:
        return np.zeros((0, 3))
    r, m = params['r'], params['m']
    p = obs[rng.integers(0, len(obs), n)]
    t_hi = max(params['max_gap'], 2 * m)
    t = m * np.exp(rng.uniform(0.0, math.log(t_hi / m), n))
    lat = rng.normal(0.0, r, size=(n, 2)) @ _view_basis(z).T
    return p - t[:, None] * z + lat


def sample_inference_queries(obs, query12, view_dir, n: int, params: Dict[str, float],
                             rng: np.random.Generator, rules: Optional[dict] = None) -> np.ndarray:
    """Sample inference queries."""
    obs = np.asarray(obs, dtype=np.float64).reshape(-1, 3)
    _, nz = _unit(view_dir)
    if nz <= 1e-9 or len(obs) == 0 or n <= 0:
        return np.zeros((0, 3))
    r = params['r']
    lo_c, hi_c = core_box(query12, rules)
    lo_w = np.minimum(obs.min(0), lo_c) - r
    hi_w = np.maximum(obs.max(0), hi_c) + r
    n_core = n // 2
    core = rng.uniform(lo_c, hi_c, size=(n_core, 3))
    behind = behind_queries(obs, view_dir, n - n_core, params, rng)
    return np.clip(np.concatenate([core, behind], axis=0), lo_w, hi_w)


def _chunk_indices(n_points: int, n_input: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Chunk indices."""
    perm = rng.permutation(n_points)
    n_chunks = max(1, int(math.ceil(n_points / n_input)))
    need = n_chunks * n_input - n_points
    if need:
        perm = np.concatenate([perm, rng.choice(n_points, need, replace=True)])
    return [perm[i * n_input:(i + 1) * n_input] for i in range(n_chunks)]


@torch.no_grad()
def infer_items(model: TaskGeoNet, cfg: dict, items: Sequence[dict], device,
                n_queries: int = 2048, keep_thresh: float = 0.5, surf_thresh: float = 0.8,
                max_batch: int = 16, seed: int = 0) -> List[dict]:
    """Run batched grasp-frame inference with optional visibility, spacing and seed inputs."""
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


    jobs = [(i, c) for i, pr in enumerate(prepared) for c in range(len(pr['chunks']))]
    enc = {}
    keep_sum = [np.zeros(len(pr['P'])) for pr in prepared]
    off_sum = [np.zeros((len(pr['P']), 3)) for pr in prepared]
    cnt = [np.zeros(len(pr['P'])) for pr in prepared]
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
        for b, (i, c) in enumerate(part):
            ix = prepared[i]['chunks'][c]
            np.add.at(keep_sum[i], ix, kp[b])
            np.add.at(off_sum[i], ix, oo[b])
            np.add.at(cnt[i], ix, 1.0)
            if c == 0:
                enc[i] = (x[b, :, :3].clone(), cat[b].clone(), g[b].clone(), dm[b].clone())

    results = []
    for i, pr in enumerate(prepared):
        c = np.maximum(cnt[i], 1.0)
        pr['keep_prob'] = keep_sum[i] / c
        pr['obs_off'] = off_sum[i] / c[:, None]
        pr['vq'] = []


    def run_queries(batch_items: List[Tuple[int, np.ndarray]]):
        """Run queries."""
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
        return np.where(allow, prob, 0.0)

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
                ok = np.asarray(pr['vis'](V)) != VIS_FREE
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
            'n_virtual': int(len(V)),
            'params': {k: float(v) for k, v in pr['prm'].items()},
        })
    return results


class TaskGeoPredictor:
    """Inference interface for grasp-conditioned observation and surface predictions."""

    def __init__(self, model: TaskGeoNet, cfg: dict, device):
        self.model = model.eval()
        self.cfg = cfg
        self.device = device

    @classmethod
    def load(cls, ckpt_path, device="cuda") -> "TaskGeoPredictor":
        dev = str(device)
        if dev.startswith('cuda') and not torch.cuda.is_available():
            print('[TaskGeoPredictor] CUDA unavailable; using CPU', flush=True)
            dev = 'cpu'
        ck = torch.load(str(ckpt_path), map_location='cpu')
        cfg = dict(ck['config'])
        mh = cfg.get('model', {})

        local_geo = any(k.startswith('local_geo.') for k in ck['state_dict'])
        model = TaskGeoNet(k=mh.get('k', 16), edge_dims=tuple(mh.get('edge_dims', (64, 64, 128))),
                           q_k=mh.get('q_k', 16), q_feat=mh.get('q_feat', 128), local_geo=local_geo)
        model.load_state_dict(ck['state_dict'])


        return cls(model.to(dev), cfg, torch.device(dev))

    def predict(self, points_grasp, query12, view_dir_grasp, n_queries=2048, keep_thresh=0.5,
                surf_thresh=0.5, vis_state=None) -> dict:
        """Predict retained and completed points in the grasp frame using optional visibility states."""
        return infer_items(self.model, self.cfg,
                           [{'points_grasp': points_grasp, 'query12': query12,
                             'view_dir_grasp': view_dir_grasp, 'vis_state': vis_state}],
                           self.device, n_queries=n_queries, keep_thresh=keep_thresh,
                           surf_thresh=surf_thresh)[0]

    def predict_batch(self, items: list) -> list:
        """Predict retained and completed points for a batch, using settings from the first item."""
        if not items:
            return []
        first = items[0]
        return infer_items(self.model, self.cfg, items, self.device,
                           n_queries=int(first.get('n_queries', 2048)),
                           keep_thresh=float(first.get('keep_thresh', 0.5)),
                           surf_thresh=float(first.get('surf_thresh', 0.5)))

"""TaskGeo：抓取条件的局部几何模型（观测分支 + 查询分支，共用一个 EdgeConv 主干）。

为什么不是 reducer_v2 那种"全局隐向量 -> folding 重画 512 点"
---------------------------------------------------------------
在真实 GraspNet CAD 上它把剪刀的指环填成了实心块（拓扑"修复" -> 假 valid），
核心区覆盖率从 0.996 掉到 0.849，而且几乎从不弃权。SelectionNet 保拓扑，
但既不能去噪也不能补全。TaskGeo 把两件事拆开，并且都加了硬约束：

1. 观测分支（逐输入点）：keep 概率（这个点在不在任务相关表面上）
   + 有界偏移 ``d_max * tanh``。偏移上界 d_max 只够抹掉传感器噪声，
   一个点不可能被挪过一个洞。
2. 查询分支（窗口内任意空间点 x）：x 处存在任务相关表面的概率 + 有界偏移。
   **只在 x 相对观测和相机方向是"未知"（被遮挡）时才允许补全。**
   相机视线穿过的地方（已知空）输出被强制为 0 —— 这是门控，不是学出来的。
   这就是 VGN/GIGA 里 TSDF 的 known-free / unknown 逻辑，也是剪刀指环
   不会被填上的原因：指环被看穿了，属于已知空。

输出 = 保留并去噪的观测点 (source=0, conf=keep 概率)
     ∪ 虚拟点 (source=1, conf=表面概率)。
下游规定虚拟点只能作接触证据、不能参与碰撞检查（不在本文件里执行，但
source/conf 必须保留）。

坐标系与尺度
------------
抓取系：原点 TCP，x = 闭合方向，y = 指垫宽度方向，z = 接近方向，单位米。
``view_dir`` 从物体指向相机（与 ``inverse_pipeline.visible_indices`` 一致：
它在每个像素保留在 ``view`` 上投影最大的点），全视角（view0）传零向量。
所有与尺度有关的量（噪声、偏移上界、射线半径、深度容差、核心区余量、
归一化尺度）都由数据的点间距或 query 里的夹爪尺寸推出，不写死毫米，
见 ``DEFAULT_SCALE_RULES``。同一份代码在 RGI-14（3–17 mm）和 GraspNet
尺度（10–100 mm）上都能跑。
"""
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
from train_select import EdgeConv, knn_graph  # noqa: E402  主干与 SelectionNet 同构

# ---------------------------------------------------------------------------
# 可见性状态
# ---------------------------------------------------------------------------

VIS_FREE = 0        #: 相机视线穿过了 x（或 x 在第一个被看到的表面之前）：已知空
VIS_OBSERVED = 1    #: x 在第一个被看到的表面 ±m 以内：观测区
VIS_UNKNOWN = 2     #: x 在第一个被看到的表面之后超过 m：被遮挡，允许补全

#: 尺度规则。左边是比例常数，右边写明它乘的是什么；全部无量纲。
#: ``cover_per_F_spacing`` / ``keep_eps_per_gt_spacing`` 训练开始时会被数据
#: 实测值覆盖（见 taskgeo_data.resolve_scale_rules），这里只是兜底默认值。
DEFAULT_SCALE_RULES: Dict[str, float] = {
    # 噪声上界 σ_max = 4% × 夹爪最大开口 query[2]（RGI-14 0.68 mm，GraspNet 尺度 ≈4 mm）。
    # 旧版是 2%：真实 GraspNet CAD 上 2 mm 噪声（RGI 尺度下 0.34 mm = 2% 正好是训练上沿）
    # 时退化到纯去噪基线的水平，所以上沿翻倍。训练脚本 --sigma-max-frac 可改。
    'sigma_max_per_max_gap': 0.04,
    # 两段式采样，不让低噪声段被稀释：以概率 sigma_low_mass 取 U[0, 2%·gap]，
    # 否则取 U[2%·gap, σ_max]（见 sample_noise_sigma）
    'sigma_low_per_max_gap': 0.02,
    'sigma_low_mass': 0.5,
    # 偏移上界 d_max = 2.5 σ_max：够抹掉 2.5σ 的噪声，不够跨过一个洞
    'd_max_per_sigma_max': 2.5,
    # 射线半径 r = 1.5 × 观测点（去重后）最近邻间距中位数
    'r_per_obs_spacing': 1.5,
    # 深度容差 m = max(2r, 3σ_max)
    'm_per_r': 2.0,
    'm_per_sigma_max': 3.0,
    # 查询标签的法向容差 ε_surf = 0.75 × F 的最近邻间距中位数
    'eps_surf_per_F_spacing': 0.75,
    # 覆盖半径 ρ = κ × F 间距：真实表面上的点有 ~98% 能在 ρ 内找到一个 F 样本
    'cover_per_F_spacing': 2.5,
    # keep 标签阈值 ε_keep = κ × 本视角 gt 的最近邻间距中位数（同一覆盖逻辑）
    'keep_eps_per_gt_spacing': 2.5,
    # 推理时核心区 = 指垫盒各向外扩 0.09 × 最大开口（RGI-14 ≈1.5 mm，与 train_select 一致）
    'core_margin_per_max_gap': 0.09,
    # 输入归一化尺度 = 3 × 最大开口中位数（RGI-14 -> 0.051 m ≈ SelectionNet 的 0.05）
    'norm_scale_per_max_gap': 3.0,
}


def _unit(v) -> Tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    return (v / n if n > 1e-9 else np.zeros(3)), n


def _view_basis(z: np.ndarray) -> np.ndarray:
    """与视线正交的两个单位向量 (3,2)。"""
    a = np.array([0., 0., 1.]) if abs(z[2]) < 0.9 else np.array([0., 1., 0.])
    u = np.cross(z, a)
    u /= np.linalg.norm(u)
    v = np.cross(z, u)
    return np.column_stack([u, v])


def build_visibility_context(obs_points, view_dir, r: float, m: float):
    """预计算 ``visibility_state`` 中不依赖 query 的部分：KD-tree(P) / P@B 的
    构建与 depth_p。速度专用（v2_speed2）重构：抽出这部分是因为
    ``models/taskgeo.py:infer_items`` 里同一个 item 会对同一份 obs_points /
    view_dir 连续调用两次可见性判定（two-stage query：stage1 + stage2 加密），
    P、view_dir、r、m 三次都不变 —— 只有 queries 变。原实现在
    ``visibility_state`` 内部每次都重新 ``cKDTree(...)``，等价于把同一棵树建
    两遍。这里把"建树"和"按 query 求可见性"拆开，纯粹是缓存，不改变任何
    浮点计算路径或结果（下面 ``visibility_state`` 保留原签名，内部就是
    "建 context 再求值"，逐比特与旧实现一致）。

    返回一个不透明的 context 元组，传给 ``visibility_state_from_context``。
    """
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
    """用 ``build_visibility_context`` 预计算好的 context 对一批 queries 求
    可见性状态；除了跳过重复建树外，其余计算与旧的单函数实现逐行一致。
    """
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
        gap = front - depth_q[has]          # >0：有表面挡在 x 前面
        out[has] = np.where(gap > m, VIS_UNKNOWN,
                            np.where(gap < -m, VIS_FREE, VIS_OBSERVED)).astype(np.int8)
    return out


def visibility_state(queries, obs_points, view_dir, r: float, m: float) -> np.ndarray:
    """逐查询点的可见性状态（正交投影，与数据生成的 z-buffer 同一假设）。

    沿 ``view_dir`` 投影；取射线（过 x、方向 view_dir）半径 r 以内的观测点：
      * 一个都没有 -> 相机穿过 x 看到了背景：VIS_FREE；
      * x 比其中离相机最近的点还靠前 m 以上 -> VIS_FREE；
      * 在 ±m 以内 -> VIS_OBSERVED；
      * 在其后超过 m -> VIS_UNKNOWN（被遮挡，唯一允许补全的状态）。
    ``view_dir`` 从物体指向相机（深度 = x·view_dir，越大越靠近相机）。
    零向量表示完整表面采样（view0）：不存在未知区，距观测 max(r,m) 以内为
    VIS_OBSERVED，其余 VIS_FREE。

    返回 int8 (Q,)。这是一个独立函数，GraspNet 流水线可以换成基于深度图的
    版本（TaskGeoPredictor.predict 的 ``vis_state`` 参数）。

    v2_speed2 附注：本函数体保持逐字节不变（未改动一行代码），仍然每次调用
    都重新建树；``build_visibility_context`` / ``visibility_state_from_context``
    是从这里析出的等价实现，供需要跨多次 query 复用同一棵 KD-tree 的调用方
    （见 ``infer_items``）使用，二者对相同输入产生逐比特相同的输出。
    """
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
        gap = front - depth_q[has]          # >0：有表面挡在 x 前面
        out[has] = np.where(gap > m, VIS_UNKNOWN,
                            np.where(gap < -m, VIS_FREE, VIS_OBSERVED)).astype(np.int8)
    return out


# ---------------------------------------------------------------------------
# 尺度与几何工具（numpy，数据管线和推理共用）
# ---------------------------------------------------------------------------

def median_nn_spacing(P) -> float:
    """去重后的最近邻间距中位数。生成器会有放回重采样到固定点数，重复点
    必须先去掉，否则中位数被拉成 0。"""
    U = np.unique(np.asarray(P, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(U) < 2:
        return float('nan')
    d, _ = cKDTree(U).query(U, k=2)
    return float(np.median(d[:, 1]))


def scale_params(obs_points, query12, rules: Optional[dict] = None,
                 obs_spacing: Optional[float] = None) -> Dict[str, float]:
    """由 query 夹爪尺寸 + 观测点间距解出一个样本的尺度参数（米）。

    ``obs_spacing`` 训练时传干净观测的间距（噪声会把有放回重采样出的重复点
    拉开，低估真实传感器间距）；推理时默认用输入点自己的去重间距。
    """
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    q = np.asarray(query12, dtype=np.float64).reshape(12)
    max_gap = float(q[2])
    if not max_gap > 0:
        raise ValueError(f'query[2] (max gap, metres) must be positive, got {max_gap}')
    sigma_max = rules['sigma_max_per_max_gap'] * max_gap
    d_max = rules['d_max_per_sigma_max'] * sigma_max
    s_obs = float(obs_spacing) if obs_spacing is not None else median_nn_spacing(obs_points)
    if not np.isfinite(s_obs) or s_obs <= 0:
        s_obs = sigma_max            # 退化观测（<2 个不同点）：用噪声尺度兜底
    r = rules['r_per_obs_spacing'] * s_obs
    m = max(rules['m_per_r'] * r, rules['m_per_sigma_max'] * sigma_max)
    return {'max_gap': max_gap, 'sigma_max': sigma_max, 'd_max': d_max,
            's_obs': s_obs, 'r': r, 'm': m}


def sample_noise_sigma(rng: np.random.Generator, max_gap: float,
                       rules: Optional[dict] = None) -> float:
    """训练噪声 σ 的两段式采样（米）：概率 sigma_low_mass 落在 U[0, σ_low]，
    否则 U[σ_low, σ_max]；σ_low ≥ σ_max 时退化为 U[0, σ_max]。
    单段 U[0, σ_max] 在 σ_max 翻倍后会把低噪声样本砍半，低噪声精度会掉。"""
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    s_max = rules['sigma_max_per_max_gap'] * max_gap
    s_low = rules.get('sigma_low_per_max_gap', rules['sigma_max_per_max_gap']) * max_gap
    if s_low >= s_max:
        return float(rng.uniform(0.0, s_max))
    if rng.uniform() < rules.get('sigma_low_mass', 0.5):
        return float(rng.uniform(0.0, s_low))
    return float(rng.uniform(s_low, s_max))


def core_box(query12, rules: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray]:
    """抓取系下的核心区（两指垫之间的盒子，外扩一个与夹爪尺寸成比例的余量）。"""
    rules = {**DEFAULT_SCALE_RULES, **(rules or {})}
    q = np.asarray(query12, dtype=np.float64).reshape(12)
    margin = rules['core_margin_per_max_gap'] * q[2]
    half = np.array([q[0] / 2 + margin, q[3] / 2 + margin, q[4] / 2 + margin])
    return -half, half


def estimate_normals(P, k: int = 8) -> np.ndarray:
    """PCA 法向（不定向）。"""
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
    """X 到采样表面 ``ref`` 的距离，以及把 X 投到表面上的位移向量。

    为什么不是"到最近 ref 点"：ref 是 512 个随机表面样本，真实表面上的点到
    最近样本的距离中位数 ≈ 1.0× 样本间距（实测），ε=0.75× 间距时只有 33%
    的真表面点会被标成正例；位移目标里还混着 ~1 个间距的切向随机量，比噪声
    上界还大。这里改用切平面距离：在 k 个最近样本里找切向偏离 ≤ rho 的，
    取法向距离最小者，位移 = 沿其法向投影；都不满足时退回欧氏最近点。
    """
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
    """逐行把向量长度截到 max_norm（标量或 (M,)）。"""
    V = np.asarray(V, dtype=np.float64)
    n = np.linalg.norm(V, axis=-1, keepdims=True)
    lim = np.asarray(max_norm, dtype=np.float64).reshape(-1, 1) if np.ndim(max_norm) else max_norm
    return V * np.minimum(1.0, lim / np.maximum(n, 1e-15))


def normalize_inputs(points, query12, view_dir, norm_scale: float) -> np.ndarray:
    """逐点输入 = xyz + 12 维 query + 3 维视线方向，全部抓取系。

    xyz 与 query[:9] 除以 norm_scale、query[10]/35 —— 与 SelectionNet
    （models/data.py）完全一致，所以 A_gt 的权重可以直接接上。
    """
    P = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    q = np.asarray(query12, dtype=np.float32).reshape(12).copy()
    q[:9] /= norm_scale
    q[10] /= 35.0
    vd, _ = _unit(view_dir)
    return np.concatenate([P / norm_scale, np.tile(q, (len(P), 1)),
                           np.tile(vd.astype(np.float32), (len(P), 1))], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# 网络
# ---------------------------------------------------------------------------

def bounded_offset(z: torch.Tensor, d_max: torch.Tensor) -> torch.Tensor:
    """o = z · d_max·tanh(|z|)/|z|，于是 |o| < d_max 严格成立（按范数截，不按分量）。

    z (...,3)；d_max 可广播到 (...,1)。
    """
    n = torch.sqrt((z * z).sum(-1, keepdim=True) + 1e-12)
    return z * (d_max * torch.tanh(n) / n)


def _gather(feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """feat (B,N,C), idx (B,Q,k) -> (B,Q,k,C)，批内偏移展平。"""
    B, N, C = feat.shape
    _, Q, k = idx.shape
    off = torch.arange(B, device=feat.device).view(B, 1, 1) * N
    return feat.reshape(B * N, C)[(idx + off).reshape(-1)].view(B, Q, k, C)


def query_knn(queries: torch.Tensor, pos: torch.Tensor, k: int) -> torch.Tensor:
    """每个查询点在观测点里的 k 近邻 (B,Q,k)，分块控制 cdist 显存。"""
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
    """逐点的局部几何（以 d_max 为单位，与尺度无关），供观测头去噪用。

    主干的坐标按 norm_scale（~5 cm）归一化，0.2 mm 的噪声在那里只有 0.004 个
    单位，主干很难分辨；这里把 kNN 邻域的相对位置除以本样本的 d_max，量级变成 O(1)。
    返回 explicit (B,N,8) = [到邻域质心的位移 (3), 其在 PCA 法向上的投影 (3),
    两个最小特征值占比 (2)] 和 rel (B,N,k,3) = (p_j - p_i)/d_max。
    这些都是带噪输入点云的确定性函数（与法向/曲率同类），不含标签信息。
    """
    with torch.cuda.amp.autocast(enabled=False):
        pos = pos.float()
        s = d_max.float().view(-1, 1, 1)
        nb = _gather(pos, idx)                                   # (B,N,k,3)
        c = nb.mean(dim=2)
        d = nb - c.unsqueeze(2)
        cov = d.transpose(-1, -2) @ d / d.shape[2]
        evals, evecs = torch.linalg.eigh(cov)                    # 升序
        n = evecs[..., 0]
        to_c = (c - pos) / s
        proj = (to_c * n).sum(-1, keepdim=True) * n              # 法向符号无关
        shape = evals[..., :2] / evals.sum(-1, keepdim=True).clamp_min(1e-30)
        rel = (nb - pos.unsqueeze(2)) / s.unsqueeze(-1)
    return torch.cat([to_c, proj, shape], dim=-1), rel


class TaskGeoNet(nn.Module):
    """SelectionNet 同构的 EdgeConv 主干 + 观测头 + 查询头。

    层名 stem / edge1..3 / global_mlp 与 SelectionNet 一致，obs_head 的 8 层布局
    与 SelectionNet.head 一致（第 0 层多出的局部几何输入列零初始化），所以能按形状
    从 A_gt 检查点初始化，且初始化后 keep logit 与 A_gt 完全相同
    （``init_from_selectionnet``）。
    """

    IN_CHANNELS = 18
    LOCAL_DIM = 64      #: 局部几何 MLP（max-pool）输出维数
    LOCAL_EXPLICIT = 8  #: local_frame_features 的显式特征维数

    def __init__(self, k: int = 16, edge_dims: Tuple[int, int, int] = (64, 64, 128),
                 q_k: int = 16, q_feat: int = 128, local_geo: bool = True):
        """local_geo=False 是第一版（arch 1）：观测头只看主干特征，查询头的相对
        位置用归一化坐标。只为加载旧检查点保留；新训练一律 arch 2。"""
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
        # 观测头：[keep logit, 偏移 3]。布局与 SelectionNet.head 相同（0..7）。
        self.obs_head = nn.Sequential(
            nn.Conv1d(cat_dim + 256 + extra, 256, 1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True), nn.Dropout(0.3),
            nn.Conv1d(256, 128, 1, bias=False), nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True), nn.Conv1d(128, 4, 1))
        # 查询头：kNN 观测点的 [点特征, (p-x)/d_max, |p-x|/d_max] -> 共享 MLP -> max-pool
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
        # 偏移通道零初始化：训练起点就是"不动任何点"
        for head in (self.obs_head[-1], self.q_head[-1]):
            with torch.no_grad():
                head.weight[1:].zero_()
                head.bias[1:].zero_()

    # -- 主干 -----------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x (B,N,18) -> 逐点特征 cat (B,C,N)，全局特征 g (B,256)，kNN 图 idx (B,N,k)。"""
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
        """pos (B,N,3) 归一化观测点 -> keep_logit (B,N), offset (B,N,3)（|offset| < d_max）。"""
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
        """pos (B,N,3) 观测点（归一化），queries (B,Q,3)
        -> surf_logit (B,Q), offset (B,Q,3)。门控不在这里做，见 ``infer_items``。"""
        idx = query_knn(queries, pos, self.q_k)                       # (B,Q,k)
        fp = self.point_proj(cat).transpose(1, 2)                     # (B,N,Cf)
        nb = _gather(fp, idx)                                         # (B,Q,k,Cf)
        rel = _gather(pos.float(), idx) - queries.float().unsqueeze(2)
        if self.local_geo_enabled:
            # arch 2：以 d_max 为单位（表面定位要 0.x mm 精度，归一化坐标里太小）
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
    """按形状从 SelectionNet 检查点（如 A_gt/best_model.pt）拷贝主干与观测头。

    * stem.0 的前 15 个输入通道照抄，视线方向 3 通道置零；
    * edge1..3 / global_mlp / head.{0,1,4,5} 形状相同直接拷；
    * 二分类头（0=keep, 1=discard）换算成 keep logit：w0-w1, b0-b1。
    返回实际拷贝的参数名。
    """
    sd = torch.load(str(ckpt_path), map_location='cpu')
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    own = model.state_dict()
    copied = []
    for name, val in sd.items():
        tgt = name.replace('head.', 'obs_head.', 1) if name.startswith('head.') else name
        if tgt in ('stem.0.weight', 'obs_head.0.weight') and tgt in own and val.dim() == 3 \
                and own[tgt].shape[0] == val.shape[0] and val.shape[1] < own[tgt].shape[1]:
            # 多出来的输入列（视线方向 / 局部几何）置零：初始化后输出与 SelectionNet 相同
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
# 推理（TaskGeoPredictor 与训练时的验证共用这一条路径）
# ---------------------------------------------------------------------------

def behind_queries(obs, view_dir, n: int, params: Dict[str, float],
                   rng: np.random.Generator) -> np.ndarray:
    """观测表面"背后"的查询点：取观测点 p，沿 -view_dir 退 t，再加 r 量级横向抖动。

    t 在 [m, max(max_gap, 2m)] 上对数均匀 —— 薄件的背面离正面近，所以偏向浅处。
    零视线（全视角）没有"背后"，返回空。
    """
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
    """不看任何标签的查询采样：一半均匀撒在核心区，一半撒在观测表面背后
    （``behind_queries``）。全视角没有未知区，返回空。

    查询区域 = 观测包围盒 ∪ 核心区，外扩 r。不能只用观测包围盒：正面朝向相机
    的一块平面，其包围盒在视线方向上几乎没有厚度，背面整个落在盒外。
    """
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
    """把 N 个点切成若干个 n_input 点的随机块（与训练数据同分布：每块都是窗口的
    均匀随机子样本；不足时有放回补齐，和生成器的 uniform_aligned_sample 一样）。"""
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
    """批量推理。items[i] 需要 points_grasp / query12 / view_dir_grasp，
    可选 vis_state（callable(queries)->int8）、obs_spacing、seed。

    流程：主干 + 观测头（按 n_input 分块）-> 第一轮查询（核心区 + 观测背后）
    -> 第二轮在第一轮命中点附近加密 -> 门控 -> 组装。
    门控是硬的：只有查询点状态 == VIS_UNKNOWN 才可能产出虚拟点，且位移后的
    终点不能落进已知空（VIS_FREE），否则丢弃。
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

    # --- 主干 + 观测头 --------------------------------------------------------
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
            if c == 0:   # 查询头的上下文 = 第一块（与训练时 2048 点上下文一致）
                enc[i] = (x[b, :, :3].clone(), cat[b].clone(), g[b].clone(), dm[b].clone())

    results = []
    for i, pr in enumerate(prepared):
        c = np.maximum(cnt[i], 1.0)
        pr['keep_prob'] = keep_sum[i] / c
        pr['obs_off'] = off_sum[i] / c[:, None]
        pr['vq'] = []   # 虚拟点：(位置, 置信度)

    # --- 查询分支：两轮 ------------------------------------------------------
    def run_queries(batch_items: List[Tuple[int, np.ndarray]]):
        """batch_items: [(item 索引, 查询点 (Q,3) 米)]，Q 相同。返回 [(prob, offset_m)]。"""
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
        return np.where(allow, prob, 0.0)     # 已知空 / 观测区：强制为 0，不经过网络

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

    # --- 组装 ------------------------------------------------------------------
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
                ok = np.asarray(pr['vis'](V)) != VIS_FREE   # 终点也不许进已知空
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
    """推理接口（realcad/ 与 graspnet_bench/ 调用）。

    >>> pred = TaskGeoPredictor.load('runs/taskgeo/best.pt', device='cuda')
    >>> out = pred.predict(points_grasp, query12, view_dir_grasp)
    >>> out['points'][out['source'] == 1]   # 虚拟点：只能当接触证据，不能进碰撞检查
    """

    def __init__(self, model: TaskGeoNet, cfg: dict, device):
        self.model = model.eval()
        self.cfg = cfg
        self.device = device

    @classmethod
    def load(cls, ckpt_path, device="cuda") -> "TaskGeoPredictor":
        dev = str(device)
        if dev.startswith('cuda') and not torch.cuda.is_available():
            print('[TaskGeoPredictor] CUDA 不可用，改用 CPU', flush=True)
            dev = 'cpu'
        ck = torch.load(str(ckpt_path), map_location='cpu')
        cfg = dict(ck['config'])
        mh = cfg.get('model', {})
        # 架构版本以权重为准（第一版检查点的 config 里没有 arch 字段）
        local_geo = any(k.startswith('local_geo.') for k in ck['state_dict'])
        model = TaskGeoNet(k=mh.get('k', 16), edge_dims=tuple(mh.get('edge_dims', (64, 64, 128))),
                           q_k=mh.get('q_k', 16), q_feat=mh.get('q_feat', 128), local_geo=local_geo)
        model.load_state_dict(ck['state_dict'])
        # 推理用检查点自己存的尺度规则（scale_params 里覆盖默认值），所以旧检查点
        # 仍按训练时的 σ_max=2%·gap 算 d_max / m，不会被新默认值 4% 悄悄改掉
        return cls(model.to(dev), cfg, torch.device(dev))

    def predict(self, points_grasp, query12, view_dir_grasp, n_queries=2048, keep_thresh=0.5,
                surf_thresh=0.5, vis_state=None) -> dict:
        """points_grasp (N,3) 米、抓取系；view_dir_grasp (3,) 物体->相机单位向量，全视角传零。
        vis_state: 可选 callable(queries (Q,3)) -> int8 (Q,)：0 空 / 1 观测 / 2 未知。
        返回 {points (M,3), source (M,) int8 0=观测 1=虚拟, conf (M,), keep_prob (N,),
        n_virtual, params}。"""
        return infer_items(self.model, self.cfg,
                           [{'points_grasp': points_grasp, 'query12': query12,
                             'view_dir_grasp': view_dir_grasp, 'vis_state': vis_state}],
                           self.device, n_queries=n_queries, keep_thresh=keep_thresh,
                           surf_thresh=surf_thresh)[0]

    def predict_batch(self, items: list) -> list:
        """items: [{points_grasp, query12, view_dir_grasp, 可选 vis_state / n_queries /
        keep_thresh / surf_thresh}]。阈值与查询数取第一个 item 的（缺省用 predict 的默认值）。"""
        if not items:
            return []
        first = items[0]
        return infer_items(self.model, self.cfg, items, self.device,
                           n_queries=int(first.get('n_queries', 2048)),
                           keep_thresh=float(first.get('keep_thresh', 0.5)),
                           surf_thresh=float(first.get('surf_thresh', 0.5)))

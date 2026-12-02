#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
grasp_metrics.py — 稳定抓取判据库（Ferrari–Canny / GraspIt! 口径）
===================================================================

用途
----
给定一个物体的点云 + 法线，判定**双指平行夹持**的稳定抓取可行区域：
- 哪些点可以参与构成一个力封闭的抓取（"可行区域"）
- 每个可行抓取好到什么程度（ε 品质）
- 哪些形状参数会导致不可抓（反过来约束 template 的生成）

判据来源
--------
1. **GWS / 力封闭 / ε-metric**：Ferrari & Canny (1992)；GraspIt!（Miller et al.,
   IEEE RAM 2004, Vol.11 No.4）第 2–4 节。
   - 摩擦锥离散为 m 棱锥；每条锥边对应一个 unit-height 力向量
   - ω_i = [f_i ; r_i × f_i] ∈ R^6
   - 力封闭 ⟺ 0 ∈ Int(GWS)
   - ε = 原点到 GWS 凸包最近 facet 的距离
2. **度量选择**：GraspIt! 用 L1（各接触锥并集的凸包）；文献同时指出 L1 对
   **独立驱动**的手指会严重低估能力，独立驱动应用 L∞（Minkowski 和）。
   Quasi-static 双指平行夹爪（如 Robotiq 2F-140，单电机同步驱动）取
   **Minkowski 和 + 单指法向力上限 1**，即 L∞ 一侧，锥尖 0 一并入集。
3. **量纲解耦**：Ferrari–Canny 的 6D ε 把力 (N) 与力矩 (N·m) 混在一起不可比。
   Mirtich & Canny (1994) 的修法是拆成 ε_f 与 ε_τ 分别计算 —— 本模块采用，
   并把 ε_τ 除以物体包围球半径得到无量纲值。
4. **接触几何**（平板指）：对径性 + 摩擦锥 + 开口 + 接触面积 + 接触面倾角。
   - 对径性 (antipodal)：两接触外法线反平行偏差
   - 摩擦锥：夹持轴必须同时落在两个接触点的摩擦锥内（θ ≤ atan μ）
   - 接触面积：平板指不能是尖点接触，需要局部足够平坦
   - 倾角：由局部曲面平坦度给出（与接触面积同源，同一组邻域统计）

重要语义（不要绕过）
--------------------
**单张零厚度曲面片在本判据下天然不可二指夹持**：夹爪要从两侧夹，需要两个
法线近似反向的接触点；而开放曲面片的点云只有一个面，找不到反向法线对
（球面/圆柱面这类闭合曲面例外，它们的对径点外法线本来就反向）。
因此"可抓"这个概念对 template 本身是有条件的，模板库必须按判据重造形状参数，
或者经由**生长（加厚度 / 缝合）**之后才能谈。

依赖：numpy, scipy（ConvexHull, cKDTree）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree

try:                     # scipy 版本间位置有变动
    from scipy.spatial import QhullError
except ImportError:      # pragma: no cover
    from scipy.spatial.qhull import QhullError


# ---------------------------------------------------------------------------
# 材料常数：PLA 指垫（文献值，多来源一致）
# ---------------------------------------------------------------------------
PLA_PROPS = {
    "E_Pa": 3.5e9,        # Young's modulus 3.5 GPa（多个来源一致）
    "nu": 0.36,           # Poisson's ratio 0.35–0.36
    "shore_D": 80,        # Shore D 78–88 / Rockwell 85–88R
    # 摩擦系数实测（PLA vs 钢）：0.448±0.011 (Polymers 2020, MDPI)、
    # 0.30±0.04 (ball-on-disc)、0.24 (SAE 1020)。
    # 层纹垂直滑移方向可到 0.64–0.67（各向异性）。
    "mu_range": (0.24, 0.67),
    "mu_default": 0.4,    # 保守中值
}


# ---------------------------------------------------------------------------
# 参数
# ---------------------------------------------------------------------------
@dataclass
class Criteria:
    """
    抓取判据参数。

    **设计原则：每一个数都要有出处。**
    - 夹爪几何 → Robotiq 2F-140 规格
    - 摩擦系数 / 指垫材料常数 → PLA 文献（见 PLA_PROPS）
    - 接触面积**不设阈值**：它由 Hertz 从局部曲率算出，经扭转摩擦矩进入 ε_τ
    - 对径性阈值**不独立设**：由摩擦锥导出（两接触法线各可偏 θμ → 2θμ）

    已被删掉的魔法参数（原值 → 为何删）：
        tilt_max_deg 25°     拍的；审计显示它单独支配 18 个百分点的可抓率
        area_min_m2 4mm²     拍的；现由 Hertz 接触面积 + τ_max 连续表达
        patch_radius_m 3mm   拍的；现用曲率估计，与采样密度解耦
        eps_f_min/eps_tau_min 筛选力为 0（实测），纯装饰
    """

    # --- 夹爪侧（规格）---
    jaw_max_m: float = 0.140        # 2F-140 最大开口 140 mm
    jaw_min_m: float = 0.001        # 指面接近闭合

    # --- 摩擦（文献）---
    mu: float = PLA_PROPS["mu_default"]   # PLA vs 钢 0.24–0.67，取 0.4 保守中值
    cone_edges: int = 8

    # --- 指垫材料（PLA，文献）---
    pad_E_Pa: float = PLA_PROPS["E_Pa"]
    pad_nu: float = PLA_PROPS["nu"]
    pad_radius_m: float = 0.010     # 指垫等效接触半径（自己造，2F-140 指宽约 20 mm）
    pad_kappa: float = 0.0          # 指垫曲率 1/m：0 = 平面；1/R_obj = 与物体共形的凹面
    pad_conformal: bool = False     # True = 假设指垫与该点曲率完美匹配（理想共形上界）
    grip_force_N: float = 20.0      # 标称夹持法向力（用于 Hertz）
    object_rigid: bool = True       # 物体视为刚性：PLA 是较软的一方，主导变形

    # --- 曲率估计 ---
    curv_k: int = 40

    # --- 接触面完整性（生长/侵入的限度）---
    # 判据必须用**相对基线**而不是绝对值：template 的接触面本身就在曲面上
    # （球/柱面固有倾角可达 20°+），用绝对阈值会让所有样本贴着阈值擦边，
    # 生长到别处加几个点就漂过阈值 —— 实测 25% 的失效是这么误判出来的。
    tilt_delta_max_deg: float = 15.0   # 接触面倾角相对基线的最大增量
    area_min_ratio: float = 0.50       # 接触面积相对基线的下限比例
    area_min_m2: float = 4.0e-6        # 绝对面积保底
    contact_probe_r_m: float = 0.006   # 接触面检查的邻域半径（指垫尺度）

    # --- 指垫支撑接触模型（pad-support；标签与点云判定共用，见 pad_support_evaluate）---
    #: δ：指垫从首次接触平面再"吃进"多深之内的材料算作支撑。0.3 mm =
    #: 指垫柔顺量（configs/rgi14.json pad_compliance_mm = 0.15 mm，15 N 下 PLA
    #: 指垫 + 物体表面的法向压入）+ 同量级的表面/打印平整度容差 0.15 mm。
    #: 比它更浅的凹陷（槽、坑）被指垫桥接，不算失去支撑。
    contact_tolerance_m: float = 3.0e-4
    #: 精确实体高度图的格子边长 c（点云用自适应值，见 pad_cell_for_points）。
    pad_cell_m: float = 5.0e-4
    #: 点云自适应格子：c = max(pad_cell_m, pad_cell_spacing_factor × 中位最近邻间距)。
    pad_cell_spacing_factor: float = 1.5

    # --- 硬判据 ---
    require_force_closure: bool = True

    def theta_mu_deg(self) -> float:
        return math.degrees(math.atan(self.mu))

    @property
    def antipodal_max_deg(self) -> float:
        """对径偏差上限，由摩擦锥导出：两接触法线各自可偏 θμ。"""
        return 2.0 * self.theta_mu_deg()

    def E_star(self) -> float:
        """等效弹性模量。物体刚性时由 PLA 侧主导。"""
        e = self.pad_E_Pa / (1.0 - self.pad_nu ** 2)
        if not self.object_rigid:
            e *= 0.5
        return e


DEFAULT = Criteria()


# ---------------------------------------------------------------------------
# 几何基元：法线、摩擦锥、wrench
# ---------------------------------------------------------------------------
def orient_consistently(P, N, k=12, reference=None, return_components=False):
    """
    邻域一致性传播：沿 kNN 邻接图把法线统一到同一侧。

    必要性：开放曲面片（尤其是平面）的"远离质心"规则会失效 —— 质心就落在曲面上，
    点积 ≈ 0，符号由噪声决定，结果一半朝上一半朝下，会凭空造出假的"反向法线对"。
    传播之后整张片朝向一致，假对自然消失。
    """
    P = np.asarray(P, dtype=np.float64)
    N = np.array(N, dtype=np.float64, copy=True)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    visited = np.zeros(len(P), dtype=bool)
    # 必须对**每个连通分量**各起一次传播。只从 0 号点单次 DFS 的话，
    # kNN 图上断开的孤岛（遮挡缺口、薄双层壁、分离的生长块）永远访问不到，
    # 它们的法线会保留 PCA 的随机符号；`estimate_normals` 末尾那次整体翻转
    # 是一次性全局翻转，修不了孤岛内部的不一致。
    comp = np.full(len(P), -1, dtype=np.int64)
    n_comp = 0
    for seed in range(len(P)):
        if visited[seed]:
            continue
        visited[seed] = True
        comp[seed] = n_comp
        stack = [seed]
        while stack:
            i = stack.pop()
            for j in idx[i]:
                j = int(j)
                if visited[j]:
                    continue
                if N[j] @ N[i] < 0:
                    N[j] *= -1.0
                visited[j] = True
                comp[j] = n_comp
                stack.append(j)
        n_comp += 1

    # 传播只保证**每个分量内部**一致；分量之间的相对朝向仍然任意，
    # 所以整体朝向必须**逐分量**定，不能全局一次翻转。
    #
    # 参考点要用**该分量自己的质心**，不能用全局参考点：远处的孤岛到全局参考点
    # 的偏移量远大于它自身半径，`N·(p − ref)` 的符号会被偏移方向支配而不是被
    # "朝外"支配，等于拿一个跟朝向无关的量在投票。单分量时分量质心就是全局
    # 质心，行为与原来完全一致；调用方传入的 `reference` 在单分量时仍然生效。
    if n_comp > 1:
        for c in range(n_comp):
            m = comp == c
            if np.einsum("ij,ij->i", N[m], P[m] - P[m].mean(axis=0)).mean() < 0:
                N[m] = -N[m]
    elif reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if np.einsum("ij,ij->i", N, P - ref).mean() < 0:
            N = -N
    # 已知限制：对**近似平面**的孤岛，质心落在片上，这个投票同样退化
    # （正是当初要做邻域传播的原因）。那种情况下分量内部仍然一致，
    # 只是整片的朝内/朝外不确定，需要调用方用别的先验（如视线方向）定。
    return (N, comp) if return_components else N


def estimate_normals(P, k=24, inward_reference=None, consistent=True):
    """
    PCA 法线估计（kNN 邻域最小奇异向量），朝向统一。

    inward_reference : (3,) 或 None
        物体的"内部参考点"（默认取点云质心）。法线统一朝**远离**该点的方向，
        即经典凸物体的外法线。对孔壁（内壁）这类特殊情况由调用方传入
        更合适的参考点，或事后整体翻转。
    """
    P = np.asarray(P, dtype=np.float64)
    tree = cKDTree(P)
    _, idx = tree.query(P, k=min(k, len(P)))
    Q = P[idx]                                   # (N, k, 3)
    Qc = Q - Q.mean(axis=1, keepdims=True)
    # (N,3,3) 协方差，取最小特征向量
    C = np.einsum("nki,nkj->nij", Qc, Qc)
    w, v = np.linalg.eigh(C)
    N = v[:, :, 0]                               # 最小特征值对应的方向
    ref = P.mean(axis=0) if inward_reference is None else np.asarray(inward_reference)
    if consistent:
        # 传给 orient_consistently 的 reference 让它**逐连通分量**定朝向；
        # 断开的孤岛因此也能被摆正，而不是保留 PCA 的随机符号。
        N = orient_consistently(P, N, k=max(6, k // 2), reference=ref)
    d = P - ref
    apart = np.einsum("ij,ij->i", N, d) > 0      # 多数投票决定整体朝内还是朝外
    if apart.mean() < 0.5:
        N = -N
    return N


def tangent_basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


def cone_wrench_vertices(n, r, mu, m, tau_n_max=0.0):
    """
    单个接触点的 wrench 顶点集 —— **soft-finger** 接触模型。

    接触力（硬指部分）：
        f = a·(-n) + a·μ·t,  a ∈ [0,1], |t| ≤ 1
    扭转（软指补充）：
        |τ_n| ≤ τ_n_max = (2/3)·μ·F_n·a_hertz

    为什么必须有扭转这一维：点接触（hard finger）下 r₁≈-r₂ 共线，两接触的力矩
    都落在垂直于夹持轴的同一平面里，GWS 在 6D 中不满维，0 永远只能落在边界上 ——
    即"点接触无法抵抗绕夹持轴转动"。加上扭转摩擦矩后，力矩子空间才成为 3D，
    力封闭才可判定。

    τ_n_max 的物理来源是 PLA 刚性指垫的 Hertz 接触半径（见 contact_model），
    不是拍出来的"接触面积阈值"。

    离散：m 条锥边 × 扭转取 ±最大，再加锥尖 0 → 2m+1 个顶点。返回 (2m+1, 6)。
    """
    u, v = tangent_basis(n)
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    tang = np.cos(phi)[:, None] * u[None, :] + np.sin(phi)[:, None] * v[None, :]
    f = -n[None, :] + mu * tang                      # (m,3)，法向分量 1
    f = np.vstack([f, f])                            # 每方向两条扭转分支
    sgn = np.concatenate([np.ones(m), -np.ones(m)])[:, None]
    tau = np.cross(np.tile(r, (len(f), 1)), f) + sgn * max(tau_n_max, 0.0) * n[None, :]
    out = np.hstack([f, tau])
    return np.vstack([out, np.zeros(6)])             # 锥尖


# ---------------------------------------------------------------------------
# 接触力学：PLA 刚性指垫（Hertz 接触）
# ---------------------------------------------------------------------------
def estimate_curvature(P, N, tree, i, k=40):
    """
    局部主曲率估计：在接触点的切平面坐标系里最小二乘拟合二次曲面
        w = a·x² + b·xy + c·y²
    主曲率 = 矩阵 [[2a, b], [b, 2c]] 的特征值。返回 (k1, k2)，|k1| ≥ |k2|。

    这是让判据摆脱"魔法角度"的关键一步：接触面积由**曲率**决定，而不是由
    某个拍出来的倾角阈值派生。平面 → (0,0)，球半径 R → (1/R, 1/R)，
    柱半径 R → (1/R, 0)。
    """
    p, n = P[i], N[i]
    kk = min(k + 1, len(P))
    _, idx = tree.query(p, k=kk)
    idx = np.atleast_1d(idx)[np.atleast_1d(idx) != i]
    if len(idx):
        idx = idx[(N[idx] @ n) > 0.0]      # 只用同侧邻域
    if len(idx) < 8:
        return 0.0, 0.0, 0.0
    Q = P[idx] - p
    u, v = tangent_basis(n)
    x, y, z = Q @ u, Q @ v, Q @ n
    A = np.stack([x * x, x * y, y * y], axis=1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b, c = (float(t) for t in coef)
    ev = np.linalg.eigvalsh(np.array([[2 * a, b], [b, 2 * c]]))
    # **必须保留符号**。Hertz 要的是有符号的曲率和 κ_rel = k1 + k2 − 2κ_pad，
    # 凸/凹方向本该相消。先取 abs 会把鞍面（倒角、过渡面、环面管部）算错：
    # 平衡鞍面 (+25, −25)/m 真实 κ_rel ≈ 0（近似共形，面积 ≈ 3.14e-4 m²），
    # 取 abs 后 κ_rel = 50，面积算成 8.8e-7 m² —— **低估 355 倍**，
    # 进而污染 τ_max、GWS 扭转项和力封闭判定。按**模**排序，但保留符号。
    k1, k2 = sorted((float(ev[0]), float(ev[1])), key=abs, reverse=True)
    rms = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
    return k1, k2, rms


def hertz_contact(k1, k2, F_N, E_star, pad_radius_m, rms_m=None, pad_kappa=0.0):
    """
    指垫压在曲面上的 Hertz 接触（球近似），**支持自定义指垫**。

        κ_rel = (k1 + k2) − 2·pad_kappa      # 相对曲率
        R_eff = 2/|κ_rel|                     # 共形时趋近 ∞
        a     = (3·F·R_eff/(4·E*))^(1/3)      # 截断到指垫半径
        A     = π·a²

    pad_kappa = 0        平面指垫（默认）
    pad_kappa = 1/R_obj  凹指垫，与物体曲率匹配 → κ_rel = 0 → 完全共形
                         接触面积直接吃满指垫面积（比平面指垫大 2~3 个数量级）

    指垫是**可制造的设计变量**（PLA 打印，想做多大/多弯都行），所以"接触面积不足"
    不是物体的属性，而是"指垫没配对"—— 这是 co-design 的入口。
    """
    ksum = k1 + k2 - 2.0 * pad_kappa
    if abs(ksum) <= 1e-6:                  # 完全共形：指垫整面贴合
        return pad_radius_m, math.pi * pad_radius_m ** 2, float("inf")
    R_eff = 2.0 / abs(ksum)
    a = (3.0 * F_N * R_eff / (4.0 * E_star)) ** (1.0 / 3.0)
    a = min(a, pad_radius_m)               # 接触区不会超过指垫
    return a, math.pi * a * a, R_eff


def torsion_limit_mu(a_m, mu):
    """
    圆形接触区在摩擦下能传递的极限扭矩：
        T_max = (2/3)·μ·F_n·a       （**均布压力**假设）
    在 GWS 里法向力归一为 1，故返回 (2/3)·μ·a —— 这是 soft-finger 扭转摩擦矩的
    物理来源，替代原先拍出来的"接触面积下限"。

    口径说明（已知偏差，刻意不改数值）：这里的 2/3 对应**均布压力**；真正的
    Hertz（抛物面）压力分布系数是 3π/16 ≈ 0.589，两者差约 13%，即当前实现
    **高估**扭转能力 13%。改数值会让全部历史 ε_τ 再断一次代，而它不改变任何
    布尔判据，故保留数值、在此标明口径。
    """
    return (2.0 / 3.0) * mu * a_m


# ---------------------------------------------------------------------------
# GWS / 力封闭 / ε
# ---------------------------------------------------------------------------
_DIR_CACHE = {}


def unit_directions(dim, n, seed=0):
    """均匀方向集。3D 用 Fibonacci 球面；高维用归一化高斯。"""
    key = (dim, n, seed)
    if key in _DIR_CACHE:
        return _DIR_CACHE[key]
    if dim == 3:
        i = np.arange(n) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / n)
        theta = math.pi * (1.0 + 5.0 ** 0.5) * i
        d = np.stack([np.sin(phi) * np.cos(theta),
                      np.sin(phi) * np.sin(theta),
                      np.cos(phi)], axis=1)
    else:
        rng = np.random.default_rng(seed)
        d = rng.normal(size=(n, dim))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    _DIR_CACHE[key] = d
    return d


def support_eps(pts, dim, n_dir=None):
    """
    原点相对点集凸包的 ε（内切球半径），用支撑函数算：
        ε = min_u  max_{x∈K} x·u
    优点：对**退化点集**（凸包不满维）也稳健。
    离散方向数不足会高估 ε，故 6D 取较密的采样。

    口径说明（已知限制，刻意不改）：在本模块的实际用法里 **ε 不会变成负数**。
    `cone_wrench_vertices` 末尾显式加了一个零顶点（锥尖，表示"可以不施力"），
    于是 0 恒为 W 的成员，支撑函数 h(u) = max_x x·u ≥ 0 对所有方向成立，
    ε = min_u h(u) 被地板在 0。
    后果：`force_closure = eps_f > 0` 这个**布尔判据仍然正确**（力封闭要求
    0 落在 GWS **内部**，而零顶点只让 0 落在边界上，此时 ε = 0），
    但 ε 的数值无法用来衡量一个坏抓取"有多不可行"——所有不可行的都是 0。
    要恢复带符号的 ε，需要在算 ε 时去掉锥尖顶点；那会改变全部历史数值，
    且不影响任何判据结论，故保留现状并在此标明。
    """
    pts = np.asarray(pts, dtype=np.float64)
    n_dir = n_dir or (512 if dim == 3 else 4096)
    d = unit_directions(dim, n_dir)
    h = (pts @ d.T).max(axis=0)
    return float(h.min())


def hull_eps(pts):
    """
    凸包口径的 ε（保留作交叉校验）。返回 (eps, origin_inside)。
    退化（维数不足）时 eps = 0.0。
    """
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 4:
        return 0.0, False
    try:
        h = ConvexHull(pts)
    except QhullError:
        return 0.0, False
    eq = h.equations                                # [A | b]，满足 A·x + b ≤ 0
    A, b = eq[:, :-1], eq[:, -1]
    na = np.linalg.norm(A, axis=1)
    dist = -b / np.maximum(na, 1e-15)               # 0 在内部时 b<0 → dist>0
    inside = bool(np.all(b <= 1e-9))
    eps = float(dist.min()) if inside else 0.0
    return eps, inside


def wrench_interior(W):
    """Strict 6-D hull interior: full rank and a positive convex combination.

    Column scaling conditions the LP; it does not change membership.
    A positive coefficient for every vertex represents an interior point.
    """
    W = np.unique(np.asarray(W, dtype=float), axis=0)
    scale = np.maximum(np.max(np.abs(W), axis=0), 1e-12)
    V = W / scale
    if np.linalg.matrix_rank(V - V[0], tol=1e-9) < 6:
        return False
    n = len(V)
    c = np.r_[np.zeros(n), -1.0]
    eq = np.zeros((7, n + 1)); eq[:6, :n] = V.T; eq[6, :n] = 1
    ub = np.c_[-np.eye(n), np.ones(n)]
    sol = linprog(c, A_ub=ub, b_ub=np.zeros(n), A_eq=eq,
                  b_eq=np.r_[np.zeros(6), 1.0], bounds=(0, None), method="highs")
    return bool(sol.success and sol.x[-1] > 1e-8)


def pair_wrench_metrics(p1, p2, n1, n2, com, mu, m, char_len,
                        tau_n_max1=0.0, tau_n_max2=0.0, compute_6d=False, n_dir=256):
    """Coupled 6-D closure; projected support values are diagnostics only."""
    w1 = cone_wrench_vertices(n1, p1 - com, mu, m, tau_n_max1)
    w2 = cone_wrench_vertices(n2, p2 - com, mu, m, tau_n_max2)
    W = (w1[:, None, :] + w2[None, :, :]).reshape(-1, 6)
    Wn = W.copy(); Wn[:, 3:] /= max(char_len, 1e-12)
    out = {"eps_f": support_eps(W[:, :3], 3, n_dir),
           "eps_tau": support_eps(Wn[:, 3:], 3, n_dir),
           "force_closure": wrench_interior(Wn)}
    if compute_6d:
        out["eps6"], _ = hull_eps(Wn)
        try:
            out["volume6"] = float(ConvexHull(Wn).volume)
        except QhullError:
            out["volume6"] = 0.0
    return out


def contact_model(P, N, tree, i, crit):
    """
    接触点 i 的接触力学模型（PLA 刚性指垫）：

        局部主曲率 (k1,k2)  →  Hertz 接触半径 a / 面积 A  →  扭转摩擦矩上限 τ_max

    接触面积与接触半径**全部由曲率和材料常数推出**，不依赖点云采样密度，
    也不需要任何"最小接触面积/最大倾角"的经验阈值。
    """
    k1, k2, rms = estimate_curvature(P, N, tree, i, crit.curv_k)
    pk = (k1 + k2) / 2.0 if crit.pad_conformal else crit.pad_kappa
    a, area, R_eff = hertz_contact(k1, k2, crit.grip_force_N,
                                   crit.E_star(), crit.pad_radius_m,
                                   pad_kappa=pk)
    return {
        "k1": k1, "k2": k2, "k_sum": k1 + k2,
        "a": a, "area": area, "R_eff": R_eff,
        "tau_n_max": torsion_limit_mu(a, crit.mu),
        "rms": rms,
    }


# ---------------------------------------------------------------------------
# 单个抓取对的评估
# ---------------------------------------------------------------------------
def eval_pair(P, N, i, j, com, crit, char_len, tree, with_gws=True, patch_cache=None):
    """检验一对接触点是否构成稳定抓取。返回 dict 或 None（几何预筛失败）。"""
    p1, p2 = P[i], P[j]
    n1, n2 = N[i], N[j]
    d = p2 - p1
    L = float(np.linalg.norm(d))
    if L < 1e-9 or L < crit.jaw_min_m or L > crit.jaw_max_m:
        return None
    ax = d / L                                       # 夹持轴：p1 → p2

    # 摩擦锥：夹爪在 p1 处推力方向 +ax 必须落在 -n1 的锥内；p2 处 -ax 落在 -n2 的锥内
    cos1 = float(-ax @ n1)
    cos2 = float(ax @ n2)
    th_mu = math.atan(crit.mu)
    th1 = math.acos(np.clip(cos1, -1.0, 1.0))
    th2 = math.acos(np.clip(cos2, -1.0, 1.0))
    if th1 > th_mu + 1e-9 or th2 > th_mu + 1e-9:
        return None

    # 对径性
    anti = math.degrees(math.acos(np.clip(-float(n1 @ n2), -1.0, 1.0)))
    if anti > crit.antipodal_max_deg:
        return None

    # 接触力学先算：Hertz 接触半径决定扭转摩擦矩，GWS 依赖它
    if patch_cache is not None:
        c1 = patch_cache[i]
        c2 = patch_cache[j]
    else:
        c1 = contact_model(P, N, tree, i, crit)
        c2 = contact_model(P, N, tree, j, crit)

    out = {
        "i": int(i), "j": int(j),
        "span_m": L,
        "theta1_deg": math.degrees(th1),
        "theta2_deg": math.degrees(th2),
        "antipodal_deg": anti,
        "axis": ax,
        # GWS 的力矩参考点 = TCP（两接触点中点）。
        # 不能用质心作参考点：重力恰好作用于质心，关于质心的重力矩恒为零，
        # 于是"质心偏移产生的弯矩"这一项会被整个消掉 —— 生长出外围几何后
        # 这个缺陷就会让判据失效。以 TCP 为参考点，力平衡与力矩平衡才完整。
        "ref_point": 0.5 * (p1 + p2),
        "area1": c1["area"], "area2": c2["area"],
        "a1": c1["a"], "a2": c2["a"],
        "kappa1": c1["k1"], "kappa2": c2["k1"],
        "tau_n_max1": c1["tau_n_max"], "tau_n_max2": c2["tau_n_max"],
    }
    if with_gws:
        out.update(pair_wrench_metrics(p1, p2, n1, n2, out["ref_point"], crit.mu,
                                       crit.cone_edges, char_len,
                                       c1["tau_n_max"], c2["tau_n_max"]))
    return out


def passes_full_criteria(g, crit):
    """
    硬判据，只保留物理来源明确的部分：
        - 对径性 / 摩擦锥 / 开口窗口 → 已在 eval_pair 的几何预筛里
        - 力封闭（0 严格位于耦合六维 GWS 内部，由 LP 验证）
    接触质量**不设阈值**：ε_f、ε_τ 是连续量，阈值交给下游（Part2 的 ranker 或控制器）定。
    这样判据里不再有拍脑袋的数。
    """
    fail = []
    if crit.require_force_closure and not g.get("force_closure", False):
        fail.append("no_force_closure")
    return (len(fail) == 0), fail


# ---------------------------------------------------------------------------
# 可行区域搜索
# ---------------------------------------------------------------------------
def _prescreen(P, N, crit, n_search):
    """
    向量化预筛：返回通过 (开口 / 摩擦锥 / 对径性) 的候选点对 (I, J) 及其几何量。
    """
    Ntot = len(P)
    if n_search and n_search < Ntot:
        sel = np.linspace(0, Ntot - 1, n_search).astype(int)
    else:
        sel = np.arange(Ntot)
    Q, M = P[sel], N[sel]

    diff = Q[None, :, :] - Q[:, None, :]             # (n, n, 3) d = p_j - p_i
    L = np.linalg.norm(diff, axis=2)
    ok = (L >= max(crit.jaw_min_m, 1e-9)) & (L <= crit.jaw_max_m)
    with np.errstate(invalid="ignore", divide="ignore"):
        ax = diff / np.maximum(L, 1e-12)[:, :, None]
    cos1 = -np.einsum("ijk,ik->ij", ax, M)           # -ax · n_i
    cos2 = np.einsum("ijk,jk->ij", ax, M)            #  ax · n_j
    ct = math.cos(math.atan(crit.mu))
    ok &= (cos1 >= ct) & (cos2 >= ct)
    nidot = -np.einsum("ik,jk->ij", M, M)            # -n_i · n_j
    anti = np.degrees(np.arccos(np.clip(nidot, -1.0, 1.0)))
    ok &= (anti <= crit.antipodal_max_deg)
    ok &= np.triu(np.ones_like(ok, dtype=bool), 1)   # 无序对，去重
    I, J = np.nonzero(ok)
    return sel, I, J, anti[I, J], L[I, J]


def feasible_grasps(P, N, crit=DEFAULT, com=None, n_search=1024,
                    max_pairs=600, with_gws=True, char_len=None):
    """
    搜索所有可行抓取，返回可行区域信息。

    n_search : 参与搜索的降采样点数（全枚举 O(n²)，1024 → 52 万对）
    max_pairs: 进入 GWS 计算的候选对上限（按对径偏差+锥余量排序后截断）

    返回 dict：
        feasible    : 通过完整判据的抓取列表（按 eps_f 降序）
        region_mask : 长度 N 的 bool，该点是否属于可行区域
        pair_pool   : 几何预筛通过的候选对数量
        raw_pairs   : 预筛候选（未过完整判据）
    """
    P = np.asarray(P, dtype=np.float64)
    N = np.asarray(N, dtype=np.float64)
    com = P.mean(axis=0) if com is None else np.asarray(com)
    char_len = float(np.linalg.norm(P - com, axis=1).max()) if char_len is None else char_len
    tree = cKDTree(P)

    sel, I, J, anti, span = _prescreen(P, N, crit, n_search)
    n_pool = len(I)
    if n_pool > max_pairs:
        # 排序：对径偏差越小、锥余量越大越优先
        order = np.argsort(anti)[:max_pairs]
        I, J, anti, span = I[order], J[order], anti[order], span[order]

    # 接触力学统计对每个候选点只需算一次（Hertz 半径决定扭转摩擦矩）
    patch_cache = {int(g): contact_model(P, N, tree, int(g), crit) for g in sel}

    feas, raw = [], []
    for a, b, ad, sp in zip(I, J, anti, span):
        gi, gj = int(sel[a]), int(sel[b])
        g = eval_pair(P, N, gi, gj, com, crit, char_len, tree,
                      with_gws=with_gws, patch_cache=patch_cache)
        if g is None:
            continue
        g["antipodal_deg"] = float(ad)
        raw.append(g)
        ok, fail = passes_full_criteria(g, crit)
        if ok:
            feas.append(g)
    feas.sort(key=lambda x: (-x.get("eps_f", 0.0), -x.get("eps_tau", 0.0)))
    # ε_f 与 ε_τ 是两个不同的目标，最优对不一定是同一个 —— 分别给出，避免报告混淆
    best_tau = max(feas, key=lambda x: x.get("eps_tau", 0.0)) if feas else None

    mask = np.zeros(len(P), dtype=bool)
    for g in feas:
        mask[g["i"]] = True
        mask[g["j"]] = True
    return {
        "feasible": feas,
        "best_tau": best_tau,
        "eps_f_max": float(feas[0]["eps_f"]) if feas else 0.0,
        "eps_tau_max": float(best_tau["eps_tau"]) if best_tau else 0.0,
        "region_mask": mask,
        "pair_pool": n_pool,
        "raw_pairs": raw,
        "n_search_used": len(sel),
        "char_len": char_len,
    }


# ---------------------------------------------------------------------------
# 抓取位姿解算：从接触点对 → 可执行的夹爪参数（TCP / 姿态 / 张角 / 接近方向）
# ---------------------------------------------------------------------------
@dataclass
class GripperSpec:
    """平行夹爪几何（Robotiq 2F-140 量级），用于接近可行性与碰撞检查。"""
    min_open_m: float = 0.001
    pad_depth_m: float = 0.022
    approach_distance_m: float = 0.060
    max_open_m: float = 0.140
    finger_length_m: float = 0.045      # 指长（沿接近方向）
    finger_width_m: float = 0.022       # 指宽（垂直于开合与接近）
    finger_thickness_m: float = 0.008   # 指厚（开合方向的尺寸）
    clearance_m: float = 0.002          # 安全间隙
    #: 是否检查**闭合扫掠**（指块从张开宽度合拢到抓取张角时扫过的整段）。
    #: 旧实现只检查张开态那一层，漏掉了整个闭合过程；实测 42 个被判 feasible
    #: 的抓取里 29 个（69.0%）在该段内有材料，夹爪会先撞上它们。
    #: 置 False 可复现旧行为做对比。
    check_closure_sweep: bool = True
    #: 接触点本身就落在 |x| = jaw/2 上，采样噪声会让邻近点略微越界；
    #: 这个容差把它们排除在"阻挡"之外。
    closure_sweep_tol_m: float = 0.0005
    collision_geometry: str = "swept_fingers"
    backbar_depth_m: float = 0.0


def approach_candidates(closing_axis, n=16):
    """
    接近方向的候选集：**垂直于闭合方向**的单位圆上均匀采样。

    为什么要枚举：平行夹爪的两指沿闭合方向合拢，夹爪本体沿"接近方向"从外部移入，
    而接近方向必然 ⊥ 闭合方向；在这个平面内它还是 1 个自由度（绕闭合轴的 roll），
    由可达性与避障决定，不能猜。
    """
    u, v = tangent_basis(closing_axis)
    phi = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.cos(phi)[:, None] * u[None, :] + np.sin(phi)[:, None] * v[None, :]


def protection_for_grasp(gp, spec=None, contact_radius_m=None):
    """Single swept-volume definition shared by growth, labels and collision."""
    from rgi14_spec import protect_region
    spec = spec or GripperSpec()
    cfg = {"gripper": {"max_gap_mm": spec.max_open_m * 1000,
        "pad_width_mm": spec.finger_width_m * 1000,
        "pad_depth_mm": spec.pad_depth_m * 1000,
        "finger_thickness_mm": spec.finger_thickness_m * 1000,
        "finger_length_mm": spec.finger_length_m * 1000,
        "approach_distance_mm": spec.approach_distance_m * 1000,
        "opening_clearance_mm": spec.clearance_m * 1000,
        "collision_geometry": spec.collision_geometry,
        "backbar_depth_mm": spec.backbar_depth_m * 1000}}
    tcp, R = np.asarray(gp["tcp"]), np.asarray(gp["R"])
    contacts = [(np.asarray(gp[k]) - tcp) @ R for k in ("p1", "p2")] if "p1" in gp else None
    return protect_region(cfg, gp["jaw_width_m"], contacts,
        spec.finger_width_m / 4 if contact_radius_m is None else contact_radius_m)


def _finger_collision(P, tcp, closing, approach, jaw, spec):
    """Check approach and closure sweeps; allow only the final contact plane."""
    if not spec.min_open_m <= jaw <= spec.max_open_m:
        return True, 0.0
    R = np.column_stack([closing, np.cross(approach, closing), approach])
    L = (np.asarray(P) - tcp) @ R
    gp = {"tcp": tcp, "R": R, "jaw_width_m": jaw}
    envelope = protection_for_grasp(gp, spec)
    tol = spec.closure_sweep_tol_m
    for box in envelope.boxes:
        if box.name.startswith("closure") and not spec.check_closure_sweep:
            continue
        hit = box.mask(L)
        # Intended contact is at |x|=jaw/2. Never exempt approach obstacles.
        if box.name.startswith("closure") or box.name.startswith("finger"):
            hit &= np.abs(L[:, 0]) > jaw / 2 + tol
        if hit.any():
            return True, 0.0
    return False, spec.clearance_m


# ---------------------------------------------------------------------------
# 指垫支撑接触模型（pad-support）—— 标签（精确实体）与点云判定共用同一判据
# ---------------------------------------------------------------------------
# 夹爪坐标系：x = 闭合轴，y = 指垫宽度方向，z = 接近方向；TCP 在原点。
# 指垫足迹 |y| <= finger_width/2，|z| <= pad_depth/2，与
# rgi14_spec.CoreEnvelope（pinch 任务）的 half_y / half_z 一致。
# 手指 s ∈ {-1 (p1), +1 (p2)} 位于 x = s·w/2，从外向内（沿 -s·x）合拢。
PAD_SIDES = (-1, 1)


def _pad_frame(gp):
    return (np.asarray(gp["R"], dtype=np.float64),
            np.asarray(gp["tcp"], dtype=np.float64))


def pad_grid(spec, cell_m):
    """Cell centres tiling the pad footprint exactly.

    The footprint is |y| <= finger_width/2, |z| <= pad_depth/2. The cell count
    per axis is round(extent / cell_m) (>= 1) and the cell size is re-derived
    from it, so cells tile the footprint without spilling past the pad edge.
    Returns (y_centres, z_centres, cell_y, cell_z).
    """
    hy, hz = spec.finger_width_m / 2.0, spec.pad_depth_m / 2.0
    ny = max(1, int(round(2 * hy / cell_m)))
    nz = max(1, int(round(2 * hz / cell_m)))
    cy, cz = 2 * hy / ny, 2 * hz / nz
    return (-hy + (np.arange(ny) + 0.5) * cy, -hz + (np.arange(nz) + 0.5) * cz, cy, cz)


def pad_heightmap_from_field(value_fn, gp, spec, side, cell_m=5e-4, step_m=1e-4,
                             sub=3, x_start_m=None, bisect_iters=16, chunk=12,
                             material_boxes=None):
    """Exact-solid height map for finger `side` (value_fn(X) <= 0 inside, X world).

    h(cell) = max over the cell of side·x of the outermost material, the same
    quantity the point-cloud map takes (max over the cell's points). The max
    over the cell's area is sampled by `sub`×`sub` rays per cell (at the
    centres of a sub-grid). Every ray starts at x = side·x_start (default: the
    fully opened finger's outer face, max_open/2 + finger_thickness) and
    marches inward (toward -side·x) through the whole column in `step_m`
    steps; the first sample with value <= 0 is bracketed and bisected to
    ~1e-9 m. No material on any ray of a cell -> NaN (empty cell). Material
    already at the start -> h = x_start and ``saturated`` is set (the implied
    width then exceeds max_open). Deterministic; consumes no RNG.

    material_boxes: optional (n, 2, 3) grasp-frame boxes (lo, hi) whose union
    is guaranteed to contain all material (e.g. dilated primitive AABBs). It
    only shortens each ray's march to the boxes it crosses; the result is the
    same (if a ray starts inside material the bound was wrong and the map is
    recomputed without it).
    """
    R, tcp = _pad_frame(gp)
    yc, zc, cy, cz = pad_grid(spec, cell_m)
    ny, nz = len(yc), len(zc)
    oy = ((np.arange(sub) + 0.5) / sub - 0.5) * cy
    oz = ((np.arange(sub) + 0.5) / sub - 0.5) * cz
    # rays in row-major cell order, sub*sub consecutive rays per cell
    cell_y = np.repeat(yc, nz)
    cell_z = np.tile(zc, ny)
    Y = (cell_y[:, None] + np.repeat(oy, sub)[None, :]).ravel()
    Z = (cell_z[:, None] + np.tile(oz, sub)[None, :]).ravel()
    n_r = len(Y)
    x_face = float(x_start_m if x_start_m is not None
                   else spec.max_open_m / 2.0 + spec.finger_thickness_m)
    x0 = np.full(n_r, x_face)            # side·x at march start, per ray
    x_end = np.full(n_r, -x_face)        # side·x at march end, per ray
    if material_boxes is not None:
        B = np.asarray(material_boxes, dtype=np.float64).reshape(-1, 2, 3)
        cover = ((Y[:, None] >= B[None, :, 0, 1]) & (Y[:, None] <= B[None, :, 1, 1])
                 & (Z[:, None] >= B[None, :, 0, 2]) & (Z[:, None] <= B[None, :, 1, 2]))
        s_lo = np.minimum(side * B[:, 0, 0], side * B[:, 1, 0])
        s_hi = np.maximum(side * B[:, 0, 0], side * B[:, 1, 0])
        top = np.where(cover, s_hi[None, :], -np.inf).max(axis=1)
        bot = np.where(cover, s_lo[None, :], np.inf).min(axis=1)
        x0 = np.minimum(x_face, top + step_m)
        x_end = np.maximum(-x_face, bot - step_m)
    n_steps = np.floor(np.maximum(x0 - x_end, -step_m) / step_m).astype(int) + 1  # <=0: no material

    def world(xs, y, z):
        L = np.stack([side * xs, y, z], axis=-1)
        return tcp + L @ R.T

    k_hit = np.full(n_r, -1, dtype=int)
    active = np.flatnonzero(n_steps > 0)
    s0 = 0
    while len(active):
        m = chunk
        jj = s0 + np.arange(m)
        X = world((x0[active, None] - jj[None, :] * step_m).ravel(),
                  np.repeat(Y[active], m), np.repeat(Z[active], m))
        inside = (np.asarray(value_fn(X)) <= 0).reshape(len(active), m)
        inside &= jj[None, :] < n_steps[active, None]
        got = inside.any(axis=1)
        k_hit[active[got]] = s0 + np.argmax(inside[got], axis=1)
        s0 += m
        active = active[~got & (n_steps[active] > s0)]
    h_ray = np.full(n_r, np.nan)
    sat = k_hit == 0
    if material_boxes is not None and np.any(sat & (x0 < x_face)):
        return pad_heightmap_from_field(value_fn, gp, spec, side, cell_m, step_m, sub,
                                        x_start_m, bisect_iters, chunk, None)
    h_ray[sat] = x0[sat]
    todo = np.flatnonzero(k_hit > 0)
    if len(todo):
        hi = x0[todo] - (k_hit[todo] - 1) * step_m     # outside (side·x)
        lo = x0[todo] - k_hit[todo] * step_m           # inside
        for _ in range(bisect_iters):
            mid = 0.5 * (lo + hi)
            ins = np.asarray(value_fn(world(mid, Y[todo], Z[todo]))) <= 0
            lo = np.where(ins, mid, lo)
            hi = np.where(ins, hi, mid)
        h_ray[todo] = 0.5 * (lo + hi)
    per = h_ray.reshape(ny * nz, sub * sub)
    has = np.isfinite(per).any(axis=1)
    best = np.argmax(np.where(np.isfinite(per), per, -np.inf), axis=1)
    rows = np.arange(ny * nz)
    h = np.where(has, per[rows, best], np.nan)
    Ys = Y.reshape(ny * nz, sub * sub)[rows, best]
    Zs = Z.reshape(ny * nz, sub * sub)[rows, best]
    shape = (ny, nz)
    return {"side": int(side), "h": h.reshape(shape), "y": Ys.reshape(shape),
            "z": Zs.reshape(shape), "cell_m": float(cell_m), "cell_yz_m": (cy, cz),
            "source": "exact_field", "rays_per_cell": int(sub * sub),
            "saturated": bool(np.any(sat & (x0 >= x_face))), "x_start_m": x_face}


def median_nn_spacing(points):
    """Median nearest-neighbour distance of a point cloud (metres)."""
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 2:
        return float("nan")
    d, _ = cKDTree(P).query(P, k=2)
    return float(np.median(d[:, 1]))


def pad_cell_for_points(points, crit=None):
    """Adaptive point-cloud cell: c = max(crit.pad_cell_m, factor × s_nn).

    s_nn is the cloud's median nearest-neighbour spacing and factor is
    ``crit.pad_cell_spacing_factor``. Cells must be coarse enough that a
    sampling gap is not read as missing support; the floor keeps the dense
    case on the same 0.5 mm grid as the exact-solid label.
    """
    crit = crit or DEFAULT
    s = median_nn_spacing(points)
    if not np.isfinite(s):
        return float(crit.pad_cell_m)
    return float(max(crit.pad_cell_m, crit.pad_cell_spacing_factor * s))


def pad_heightmap_from_points(points, gp, spec, side, cell_m):
    """Point-cloud height map: h(cell) = max over points in the cell of side·x.

    Only points inside the pad footprint are binned. The representative sample
    of a cell is the point that attains the max (its own y, z are kept for the
    support-plane fit). Cells without points -> NaN.
    """
    R, tcp = _pad_frame(gp)
    yc, zc, cy, cz = pad_grid(spec, cell_m)
    hy, hz = spec.finger_width_m / 2.0, spec.pad_depth_m / 2.0
    ny, nz = len(yc), len(zc)
    h = np.full((ny, nz), np.nan)
    Ys = np.broadcast_to(yc[:, None], (ny, nz)).copy()
    Zs = np.broadcast_to(zc[None, :], (ny, nz)).copy()
    P = np.asarray(points, dtype=np.float64)
    if len(P):
        L = (P - tcp) @ R
        m = (np.abs(L[:, 1]) <= hy) & (np.abs(L[:, 2]) <= hz)
        L = L[m]
        if len(L):
            iy = np.clip(np.floor((L[:, 1] + hy) / cy).astype(int), 0, ny - 1)
            iz = np.clip(np.floor((L[:, 2] + hz) / cz).astype(int), 0, nz - 1)
            key = iy * nz + iz
            sx = side * L[:, 0]
            order = np.lexsort((-sx, key))
            _, first = np.unique(key[order], return_index=True)
            best = order[first]
            kk = key[best]
            h.flat[kk] = sx[best]
            Ys.flat[kk] = L[best, 1]
            Zs.flat[kk] = L[best, 2]
    return {"side": int(side), "h": h, "y": Ys, "z": Zs, "cell_m": float(cell_m),
            "cell_yz_m": (cy, cz), "source": "points", "saturated": False}


def _support_plane_angle(y, z, h, side, cell):
    """Angle (deg) between the fitted support-plane normal and the closing axis.

    Least-squares plane h = a + g·(y, z) through the supported samples,
    decomposed along the principal in-plane directions of the samples. A
    direction in which the samples have (almost) no spread (std < 0.35·cell:
    a single row of cells) cannot fix the slope; the support is then a line /
    edge contact and its normal is the pad normal, so that slope is 0.
    Returns (angle_deg, normal_in_grasp_frame, line_contact).
    """
    U = np.column_stack([y, z])
    n = len(U)
    if n < 2:
        return 0.0, [float(side), 0.0, 0.0], True
    Uc = U - U.mean(0)
    hc = h - h.mean()
    w, V = np.linalg.eigh(Uc.T @ Uc / n)
    g = np.zeros(2)
    line = False
    for k in range(2):
        u = Uc @ V[:, k]
        if np.sqrt(max(w[k], 0.0)) < 0.35 * cell:
            line = True
            continue
        g += (float(u @ hc) / float(u @ u)) * V[:, k]
    # Outward surface normal (object side) of the plane side·x = a + g·(y,z).
    nrm = np.array([side, -side * g[0], -side * g[1]], dtype=np.float64)
    nrm /= np.linalg.norm(nrm)
    return math.degrees(math.atan(float(np.linalg.norm(g)))), nrm.tolist(), line


def pad_support_from_heightmap(hm, crit=None, delta_m=None):
    """Per-side pad support from one height map (shared by label and verdict).

    x_contact = max h (the pad closes until first contact); supported cells are
    h >= x_contact - δ with δ = crit.contact_tolerance_m; support area =
    n_supported · cell area; normal = support-plane fit (see
    `_support_plane_angle`). Returns a JSON-safe dict.

    Because h is the max over a cell, a cell counts as soon as it contains
    supported material: the area is an outer, cell-resolution measure (it can
    exceed the true contact area by up to a half-cell band around the
    perimeter). Label and verdict share this bias, so they stay comparable.
    """
    crit = crit or DEFAULT
    delta = crit.contact_tolerance_m if delta_m is None else float(delta_m)
    h = hm["h"]
    cy, cz = hm["cell_yz_m"]
    ok = np.isfinite(h)
    out = {"cell_m": float(hm["cell_m"]), "cell_area_m2": float(cy * cz),
           "n_observed_cells": int(ok.sum()), "source": hm.get("source"),
           "saturated": bool(hm.get("saturated", False))}
    if not ok.any():
        out.update(area_m2=0.0, n_cells=0, x_contact=None, normal_angle_deg=None,
                   normal=None, line_contact=False, empty=True)
        return out
    xc = float(np.nanmax(h))
    sup = ok & (h >= xc - delta)
    ang, nrm, line = _support_plane_angle(hm["y"][sup], hm["z"][sup], h[sup],
                                          hm["side"], min(cy, cz))
    out.update(area_m2=float(sup.sum() * cy * cz), n_cells=int(sup.sum()),
               x_contact=xc, normal_angle_deg=float(ang), normal=nrm,
               line_contact=bool(line), empty=False)
    return out


def pad_sweep_check(points, gp, spec, x_contact=None):
    """Finger sweep for the pad model.

    1. The existing check, unchanged: `_finger_collision` at the nominated jaw
       (approach boxes + closure boxes from jaw/2 outward).
    2. Extra travel: if the pad of side s first touches *inside* the nominated
       plane (x_contact[s] < jaw/2, e.g. material was removed there), the finger
       also sweeps side·x ∈ (x_contact + tol, jaw/2 + tol] over its whole inner
       face (|y| <= finger_width/2, z ∈ [-pad_depth/2, finger_length]); any
       point there is hit before the pad arrives. Pass None for a side whose
       contact plane is not trusted (unobserved face) to skip its extension.
    """
    R, tcp = _pad_frame(gp)
    jaw = float(gp["jaw_width_m"])
    P = np.asarray(points, dtype=np.float64)
    nominated = bool(_finger_collision(P, tcp, R[:, 0], R[:, 2], jaw, spec)[0])
    extra = {}
    if len(P) and x_contact:
        L = (P - tcp) @ R
        tol = spec.closure_sweep_tol_m
        col = ((np.abs(L[:, 1]) <= spec.finger_width_m / 2.0)
               & (L[:, 2] >= -spec.pad_depth_m / 2.0) & (L[:, 2] <= spec.finger_length_m))
        for s in PAD_SIDES:
            xc = x_contact.get(s)
            if xc is None or not np.isfinite(xc) or xc >= jaw / 2.0:
                continue
            sx = s * L[:, 0]
            extra[s] = bool(np.any(col & (sx > xc + tol) & (sx <= jaw / 2.0 + tol)))
    blocked = nominated or any(extra.values())
    return blocked, {"nominated_blocked": nominated,
                     "extra_travel_blocked": {str(k): v for k, v in extra.items()}}


def pad_support_evaluate(heightmaps, gp, spec, crit=None, sweep_points=None,
                         observed=None):
    """Pad-support grasp state from two height maps — THE shared criterion.

    Valid iff, for both sides, support area >= crit.area_min_m2 and the support
    normal lies inside the friction cone (angle <= atan(mu)); the nominated jaw
    and the implied closing width x_c(-1) + x_c(+1) lie in
    [spec.min_open_m, spec.max_open_m]; and `pad_sweep_check` is clear.

    ``observed[s] = False`` marks a side whose pad face was not observed (a
    partial view seen from behind). Failures that rest on that side's height
    map then give 'unknown' / 'pad_face_unobserved' instead of 'invalid'.
    Failures backed by observed evidence (an observed side, or points inside
    the sweep) still give 'invalid'.

    Returns {'state', 'reasons', 'sides': {'-1': {...}, '1': {...}},
             'closing_width_m', 'area_min_m2', 'cone_half_angle_deg', ...}.
    """
    crit = crit or DEFAULT
    observed = observed or {s: True for s in PAD_SIDES}
    cone = math.degrees(math.atan(crit.mu))
    sides = {s: pad_support_from_heightmap(heightmaps[s], crit) for s in PAD_SIDES}
    invalid, unknown = [], []

    def flag(reason, s=None):
        if s is not None and not observed.get(s, True):
            if "pad_face_unobserved" not in unknown:
                unknown.append("pad_face_unobserved")
        elif reason not in invalid:
            invalid.append(reason)

    jaw = float(gp["jaw_width_m"])
    if not spec.min_open_m <= jaw <= spec.max_open_m:
        flag("jaw_out_of_range")
    xc = {s: sides[s]["x_contact"] for s in PAD_SIDES}
    width = (xc[-1] + xc[1]) if all(v is not None for v in xc.values()) else None
    if width is not None and not spec.min_open_m <= width <= spec.max_open_m:
        bad = [s for s in PAD_SIDES if not observed.get(s, True)]
        flag("jaw_out_of_range", bad[0] if bad else None)
    for s in PAD_SIDES:
        d = sides[s]
        d["support_ok"] = bool(d["area_m2"] >= crit.area_min_m2)
        d["normal_ok"] = bool(d["normal_angle_deg"] is not None
                              and d["normal_angle_deg"] <= cone)
        d["observed"] = bool(observed.get(s, True))
        if not d["support_ok"]:
            flag("pad_support_insufficient", s)
        elif not d["normal_ok"]:
            flag("pad_normal_outside_cone", s)
    sweep = None
    if sweep_points is not None:
        trusted = {s: xc[s] for s in PAD_SIDES if observed.get(s, True)}
        blocked, sweep = pad_sweep_check(sweep_points, gp, spec, trusted)
        if blocked:
            flag("sweep_blocked")
    state = "invalid" if invalid else ("unknown" if unknown else "valid")
    return {"state": state, "reasons": invalid + unknown,
            "sides": {str(s): sides[s] for s in PAD_SIDES},
            "closing_width_m": width, "nominated_jaw_m": jaw,
            "area_min_m2": float(crit.area_min_m2),
            "cone_half_angle_deg": float(cone),
            "contact_tolerance_m": float(crit.contact_tolerance_m),
            "sweep": sweep, "model": "pad_support_v1"}


def pad_certificate_from_field(value_fn, gp, spec, crit=None, sweep_points=None,
                               cell_m=None, step_m=1e-4, sub=3, material_boxes=None):
    """Pad-support certificate on an exact implicit solid (label side).

    `sweep_points` are surface samples of the same solid for the finger-sweep
    check (the mesh samples the generator already uses); None skips it.
    `material_boxes`: optional grasp-frame boxes bounding the material (speed only).
    """
    crit = crit or DEFAULT
    c = crit.pad_cell_m if cell_m is None else cell_m
    hms = {s: pad_heightmap_from_field(value_fn, gp, spec, s, c, step_m, sub=sub,
                                       material_boxes=material_boxes)
           for s in PAD_SIDES}
    out = pad_support_evaluate(hms, gp, spec, crit, sweep_points)
    out["cell_m"] = float(c)
    return out


def pad_certificate_from_points(points, gp, spec, crit=None, view_dir=None, cell_m=None):
    """Pad-support verdict on a point cloud (observation side).

    Cell size: c = max(crit.pad_cell_m, crit.pad_cell_spacing_factor · s_nn),
    s_nn = median nearest-neighbour spacing of `points` (see
    `pad_cell_for_points`), unless `cell_m` is given.

    Visibility (partial views). `view_dir` uses the convention of
    `inverse_pipeline.visible_indices`: the z-buffer keeps, per pixel, the
    point with the LARGEST p·v, i.e. the camera sits at +inf·v looking along
    -v, and a surface is seen iff its outward normal n has n·v > 0. The object
    face that pad s presses on has outward normal +s·x̂ (the pad's own face
    normal is -s·x̂), so that face is observed iff s·(x̂·v) > 0 and
    back-facing iff s·(x̂·v) <= 0. None or a zero vector = full view.
    """
    crit = crit or DEFAULT
    P = np.asarray(points, dtype=np.float64)
    c = pad_cell_for_points(P, crit) if cell_m is None else float(cell_m)
    hms = {s: pad_heightmap_from_points(P, gp, spec, s, c) for s in PAD_SIDES}
    observed = {s: True for s in PAD_SIDES}
    v = None if view_dir is None else np.asarray(view_dir, dtype=np.float64).reshape(3)
    if v is not None and np.linalg.norm(v) > 1e-12:
        v = v / np.linalg.norm(v)
        xdir = np.asarray(gp["R"], dtype=np.float64)[:, 0]
        for s in PAD_SIDES:
            observed[s] = bool(s * float(xdir @ v) > 0.0)
    out = pad_support_evaluate(hms, gp, spec, crit, sweep_points=P, observed=observed)
    out["cell_m"] = c
    out["view"] = "full" if v is None or np.linalg.norm(v) <= 1e-12 else "partial"
    return out


def grasp_params_from_pair(P, N, i, j, com=None, spec=None, obj_axis=None,
                           n_approach=16, tree=None):
    """
    从接触点对解算**完整可执行抓取参数**。

    夹爪坐标系（列 = 基向量）：
        x = 闭合方向（两指合拢方向，p1 → p2）
        z = 接近方向（⊥ 闭合方向，在垂直平面内枚举后优选）
        y = z × x
    TCP = 两接触点中点。接近方向取"指块无碰撞且间隙最大"的那个候选。

    返回 dict：tcp / R / closing_axis / approach_axis / approach_ok /
               approach_options / jaw_width_m / pregrasp_tcp / pregrasp_dist_m /
               roll（指宽方向相对参考轴的转角）
    """
    P = np.asarray(P, dtype=np.float64)
    spec = spec or GripperSpec()
    tree = cKDTree(P) if tree is None else tree

    p1, p2 = P[i], P[j]
    d = p2 - p1
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return None
    closing = d / L
    tcp = 0.5 * (p1 + p2)

    cands = approach_candidates(closing, n_approach)
    opts = []
    for ap in cands:
        hit, gap = _finger_collision(P, tcp, closing, ap, L, spec)
        opts.append({"approach": ap, "collision": bool(hit), "gap_m": gap,
                     "ok": (not hit) and (gap >= spec.clearance_m or gap == float("inf"))})
    ok_opts = [o for o in opts if o["ok"]]
    if not ok_opts:
        return None
    pool = ok_opts
    # gap = inf 表示该方向周围**完全没有物体几何**，是最安全的情形。
    # 旧实现把它映射成 -1e9（最差），于是只要存在任何有限间隙的候选，
    # 真正空旷的方向就永远选不中 —— 与本函数自己的"取间隙最大者"相矛盾。
    best = max(pool, key=lambda o: (o["ok"], 1e9 if o["gap_m"] == float("inf") else o["gap_m"]))
    approach = best["approach"]

    y_hat = np.cross(approach, closing)
    R = np.column_stack([closing, y_hat, approach])

    # roll 参考：物体主轴在垂直面上的投影方向（可作为指面长边对齐的参考）
    if obj_axis is None:
        com = P.mean(axis=0) if com is None else np.asarray(com)
        obj_axis = P[np.argmax(np.linalg.norm(P - com, axis=1))] - com
    a = np.asarray(obj_axis, dtype=np.float64)
    a = a - (a @ closing) * closing
    roll = 0.0
    if np.linalg.norm(a) > 1e-9:
        bu, bv = tangent_basis(closing)          # 垂直于闭合方向的一组基底
        roll = math.degrees(math.atan2(a @ bv, a @ bu))

    D = spec.approach_distance_m
    return {
        "i": int(i), "j": int(j),
        "tcp": tcp, "R": R,
        "closing_axis": closing,
        "approach_axis": approach,
        "approach_ok": bool(best["ok"]),
        "approach_gap_m": float(best["gap_m"]),
        "approach_options": opts,
        "n_approach_ok": len(ok_opts),
        "jaw_width_m": L,
        "pregrasp_tcp": tcp + approach * D,
        "pregrasp_dist_m": float(D),
        "roll_deg": roll,
        "spec": spec,
    }


def external_wrench_margin(W6n, w_ext):
    """Largest load factor lambda with -lambda*w_ext in the coupled hull."""
    W = np.asarray(W6n, dtype=float)
    w = np.asarray(w_ext, dtype=float)
    if np.linalg.norm(w) < 1e-15:
        return float("inf"), True
    scale = np.maximum(np.maximum(np.max(abs(W), axis=0), abs(w)), 1e-12)
    n = len(W)
    eq = np.zeros((7, n + 1))
    eq[:6, :n] = (W / scale).T; eq[:6, -1] = w / scale
    eq[6, :n] = 1
    sol = linprog(np.r_[np.zeros(n), -1.0], A_eq=eq,
                  b_eq=np.r_[np.zeros(6), 1.0], bounds=(0, None), method="highs")
    margin = float(sol.x[-1]) if sol.success else 0.0
    return margin, bool(sol.success and margin >= 1 - 1e-8)


def gravity_wrench_margin(gp, mass_kg, com, crit, N=None, P=None, char_len=None,
                          g=9.81):
    """
    **重力（含外围质量带来的弯矩）的完整判据** —— 生长之后才真正起作用的判据。

    外 wrench（关于 TCP，与 GWS 同参考点）：
        f_ext   = m·g·(−ẑ)
        τ_ext   = (com − tcp) × f_ext        ← 这一项就是"质心偏移产生的弯矩"
        w_ext   = [ f_ext/F_grip ; τ_ext/(F_grip·L) ]

    为什么要单列弯矩项：生长会在外围增加质量，质心随之外移，r_com 增大，
    弯矩项按 |r_com|·m·g 增长；即使净力仍被摩擦撑住，力矩也可能先超限
    （绕 TCP 翻转 / 滑转）。只看 ε_f 或只看力平衡会漏掉这个失效模式。
    """
    tcp = np.asarray(gp["tcp"], dtype=np.float64)
    r_com = np.asarray(com, dtype=np.float64) - tcp
    f_ext = np.array([0.0, 0.0, -float(mass_kg) * g])
    tau_ext = np.cross(r_com, f_ext)

    F = float(crit.grip_force_N)
    L = float(char_len) if char_len else float(np.linalg.norm(r_com)) + 1e-9
    if P is not None and N is not None:
        i, j = gp["i"], gp["j"]
        w1 = cone_wrench_vertices(N[i], P[i] - tcp, crit.mu, crit.cone_edges,
                                  gp.get("tau_n_max1", 0.0))
        w2 = cone_wrench_vertices(N[j], P[j] - tcp, crit.mu, crit.cone_edges,
                                  gp.get("tau_n_max2", 0.0))
        W6 = (w1[:, None, :] + w2[None, :, :]).reshape(-1, 6)
    else:
        W6 = np.zeros((1, 6))
    W6n = np.hstack([W6[:, :3], W6[:, 3:] / L])   # 力矩除以 L 统一量纲；力已是单位法向力口径
    w_ext = np.concatenate([f_ext / F, tau_ext / (F * L)])
    margin, ok = external_wrench_margin(W6n, w_ext)
    return {
        "margin": margin, "ok": bool(ok),
        "force_N": float(np.linalg.norm(f_ext)),
        "moment_Nm": float(np.linalg.norm(tau_ext)),
        "com_offset_m": float(np.linalg.norm(r_com)),
    }


def gravity_margin(f_vertices, mass_kg, grip_force_N, g=9.81, up=(0.0, 0.0, 1.0)):
    """
    （简化版，保留作对照）只考虑力的重力裕度，忽略弯矩。
    生产判据请用 gravity_wrench_margin。
    """
    f = np.asarray(f_vertices, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    u = u / max(np.linalg.norm(u), 1e-15)
    capacity = float((f @ u).max()) * grip_force_N
    weight = float(mass_kg) * g
    return capacity / max(weight, 1e-15), capacity, weight


def gws_forces(n1, n2, r1, r2, mu, m, tau_n_max1, tau_n_max2):
    """取 GWS 的力部分顶点（给重力判据用）。"""
    w1 = cone_wrench_vertices(n1, r1, mu, m, tau_n_max1)
    w2 = cone_wrench_vertices(n2, r2, mu, m, tau_n_max2)
    return (w1[:, None, :3] + w2[None, :, :3]).reshape(-1, 3)


def solve_grasp(P, N, pair, com=None, spec=None, tree=None, obj_axis=None,
                n_approach=16, mass_kg=None, crit=None):
    """
    把 eval_pair 的几何判定补全为完整可执行抓取。

    mass_kg 给定时额外计算**重力裕度**（需要 crit 提供 μ / 锥离散 / 夹持力）。
    """
    gp = grasp_params_from_pair(P, N, pair["i"], pair["j"], com=com, spec=spec,
                                obj_axis=obj_axis, tree=tree, n_approach=n_approach)
    if gp is None:
        return None
    gp.update({k: pair[k] for k in ("eps_f", "eps_tau", "force_closure",
                                    "antipodal_deg", "span_m", "area1", "area2",
                                    "tau_n_max1", "tau_n_max2")
               if k in pair})
    # 保护域需要接触点与尺度（生长/侵入的"不可增加区域"由这些量定义）
    gp["p1"] = np.asarray(P[pair["i"]], dtype=np.float64)
    gp["p2"] = np.asarray(P[pair["j"]], dtype=np.float64)
    gp["char_len"] = float(np.linalg.norm(P - np.asarray(com if com is not None
                                                         else P.mean(0)),
                                          axis=1).max())
    if mass_kg and crit is not None and com is not None:
        com = np.asarray(com, dtype=np.float64)
        char_len = float(np.linalg.norm(P - com, axis=1).max())
        gw = gravity_wrench_margin(gp, mass_kg, com, crit, N=N, P=P,
                                   char_len=char_len)
        gp["gravity_margin"] = gw["margin"]
        gp["gravity_ok"] = gw["ok"]
        gp["gravity_force_N"] = gw["force_N"]
        gp["gravity_moment_Nm"] = gw["moment_Nm"]
        gp["com_offset_m"] = gw["com_offset_m"]
    return gp



# ---------------------------------------------------------------------------
# 形状参数反推：什么样的曲面才可能可抓
# ---------------------------------------------------------------------------
def protected_region_mask(X, gp, spec=None, margin_m=0.001, contact_radius_m=None):
    envelope = protection_for_grasp(gp, spec, contact_radius_m)
    local = (np.asarray(X) - np.asarray(gp["tcp"])) @ np.asarray(gp["R"])
    return envelope.mask(local, margin_m)


def growth_anchors(P, gp, spec=None, n_bins=48, outside=True, margin_m=0.001,
                   max_radius_frac=0.5, rng=None):
    """
    在保护域**之外**（outside=True，供生长用）或**之内**（outside=False，供侵入用）
    挑选可放置子基元的锚点。

    锚点取自物体表面点，且要求以 max_radius_frac·R_obj 为半径的子基元
    完全不触及保护域（生长）／至少中心落在保护域内（侵入）。

    返回 anchors (k,3), 以及可用的最大子基元半径 (k,)
    """
    spec = spec or GripperSpec()
    rng = rng or np.random.default_rng(0)
    P = np.asarray(P, dtype=np.float64)
    obj_R = float(np.linalg.norm(P - P.mean(0), axis=1).max())
    r_sub = max_radius_frac * obj_R

    inside = protected_region_mask(P, gp, spec, margin_m=margin_m + r_sub)
    if outside:
        cand = P[~inside]
    else:
        core = protected_region_mask(P, gp, spec, margin_m=margin_m)
        cand = P[core]
    if len(cand) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    take = min(n_bins, len(cand))
    idx = rng.choice(len(cand), size=take, replace=False)
    return cand[idx], np.full(take, r_sub)


def contact_intact(P_new, gp, crit, spec=None, tol_m=0.004, baseline=None):
    """
    **接触面完整性检查（相对基线）**：生长/侵入之后，原抓取的两个接触面是否还成立。

    判据（全部是相对量，避免固有曲率造成的擦边误判）：
        失效 ⟺ 接触点位移 > tol_m
              ∨ 倾角增量 > tilt_delta_max_deg
              ∨ 面积 < max(area_min_ratio × 基线面积, area_min_m2)

    baseline: {"tilt": [t1,t2], "area": [a1,a2]}，在 base 上调一次建立。
              baseline=None 时只测量并返回指标。

    定位说明：这是**当前阶段的合理过渡** —— 用局部几何量判断失效，保证生长过程
    物理上站得住。最终形态应由纯几何保护域（`protected_region_mask`）直接判定，
    不依赖任何力学/判据量，因为下游模型要学的是几何的抽象概念。
    """
    spec = spec or GripperSpec()
    P_new = np.asarray(P_new, dtype=np.float64)
    tree = cKDTree(P_new)
    out = {"ok": True, "reason": "ok", "tilt": [], "area": []}
    r_probe = crit.contact_probe_r_m

    for tag, p0 in (("1", gp["p1"]), ("2", gp["p2"])):
        dist, idx = tree.query(p0)
        out[f"d{tag}"] = float(dist)
        if dist > tol_m:
            out.update(ok=False, reason=f"接触点{tag}位移 {dist*1000:.2f}mm")
            return out
        idx = int(idx)
        nb = [j for j in tree.query_ball_point(P_new[idx], r_probe) if j != idx]
        if len(nb) < 6:
            out.update(ok=False, reason=f"接触面{tag}采样不足")
            out["area"].append(0.0); out["tilt"].append(180.0)
            return out
        Q = P_new[nb]
        n0 = P_new[idx]
        Qc = Q - Q.mean(0)
        _, _, vt = np.linalg.svd(Qc, full_matrices=False)
        nl = vt[2]
        # 高度要相对**拟合平面**量，而 SVD 拟合的平面过邻域**质心**、不过查询点
        # n0。用 n0 当原点等于给每个样本加一个常数偏置（正好是矢高）：
        # R=30mm、探针 6mm 时倾角 2.85° vs 正确的 1.91°，50% 相对误差；
        # 而曲率在生长前后本来就会变，这个偏置不会在 delta 里抵消。
        h = Qc @ nl
        rms = float(np.sqrt(np.mean(h ** 2)))
        # 面内半径则应从**接触点**量起 —— 那是指垫接触斑的半径，不是邻域质心的。
        h0 = (Q - n0) @ nl
        dperp = (Q - n0) - np.outer(h0, nl)
        rr = np.linalg.norm(dperp, axis=1)
        r_eff = float(np.percentile(rr, 90)) if len(rr) else 0.0
        tilt = math.degrees(math.atan2(rms, max(r_eff, 1e-9)))
        flat = np.abs(h) <= max(rms, 1e-9) * 2.0
        a_eff = (math.pi * r_eff ** 2) if flat.any() else 0.0
        out["tilt"].append(tilt)
        out["area"].append(a_eff)

    if baseline is None:                      # 只测量
        out["baseline"] = {"tilt": out["tilt"], "area": out["area"]}
        return out

    for i, tag in enumerate("12"):
        bt, ba = baseline["tilt"][i], baseline["area"][i]
        dt = out["tilt"][i] - bt
        lo = max(crit.area_min_ratio * ba, crit.area_min_m2)
        if dt > crit.tilt_delta_max_deg:
            out.update(ok=False,
                       reason=f"接触面{tag}倾角增量 {dt:.1f}° > {crit.tilt_delta_max_deg:.0f}°"
                              f"（{bt:.1f}°→{out['tilt'][i]:.1f}°）")
            return out
        if out["area"][i] < lo:
            out.update(ok=False,
                       reason=f"接触面{tag}面积 {out['area'][i]*1e6:.2f}mm² < "
                              f"{lo*1e6:.2f}mm²（基线 {ba*1e6:.2f}）")
            return out
    return out


def min_curvature_radius(crit=DEFAULT, a_min_m=None):
    """
    由 Hertz 反推局部曲率半径下限。

        a = (3·F·R/(4·E*))^(1/3)  ⇒  R_min = 4·E*·a_min³ / (3·F)

    a_min 是"可接受的接触半径下限"。默认取指垫半径的 10%（= 1 mm）—— 这是个
    工程约定，不是物理常数，所以显式暴露成参数，由使用方按需要覆盖。
    """
    a_min = a_min_m if a_min_m is not None else crit.pad_radius_m * 0.1
    return 4.0 * crit.E_star() * a_min ** 3 / (3.0 * crit.grip_force_N)


def antipodal_arc_min_deg(crit=DEFAULT):
    """
    对径点存在性对周向弧角的要求：曲面周向至少覆盖 180°，
    否则找不到法线反向的一对接触点。这个下界是几何的，与材料无关。
    """
    return 180.0


if __name__ == "__main__":
    c = Criteria()
    print("CRITERIA  (每个数都要有出处)")
    print("-" * 72)
    for k, v in asdict(c).items():
        print(f"  {k:22s} {v}")
    print("-" * 72)
    print("导出量（都不是拍的，由上面推出来）")
    print(f"  摩擦锥半角 θμ            {c.theta_mu_deg():.2f}°   (= atan(μ))")
    print(f"  对径偏差上限              {c.antipodal_max_deg:.2f}°   (= 2θμ)")
    print(f"  等效模量 E*               {c.E_star()/1e9:.3f} GPa (= E/(1-ν²))")
    print(f"  曲率半径下限 R_min        {min_curvature_radius(c)*1000:.2f} mm "
          f"(Hertz, a_min = 10% 指垫半径)")
    print(f"  对径点所需最小周向弧角     {antipodal_arc_min_deg(c):.0f}°  (几何)")
    print("-" * 72)
    print("PLA 材料常数（文献）")
    for k, v in PLA_PROPS.items():
        print(f"  {k:22s} {v}")

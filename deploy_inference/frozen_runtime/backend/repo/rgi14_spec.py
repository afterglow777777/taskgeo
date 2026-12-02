#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rgi14_spec.py — 夹爪规格 → 包络区域（逆向生成的第 0 步）
========================================================

这一版把夹爪从 Robotiq 2F-140 换成 **RGI-14**，并把「包络区域」从用户手填的
包围球改成**由夹爪几何解析推出**。

两个包络必须分开，此前的版本把它们混在一起了：

  E_core    可操作核心包络 —— 可抓几何**必须**落在这里面。
            由开口行程 + 指垫足迹决定：
                x (闭合方向)  w ∈ [min_gap + 余量, max_gap − 2·clearance]
                y (指垫横向)  |y| ≤ pad_width / 2
                z (接近方向)  |z| ≤ pad_depth / 2
            这是「模板」活动的空间。

  E_protect 保护包络 —— 新增几何**绝不可**进入这里。
            手指在「接近 + 闭合」全过程扫过的体积：
                |x| ≤ max_gap/2 + finger_thickness
                |y| ≤ pad_width/2
                z  ∈ [0, approach_distance + finger_length]
            生长发生在 E_protect **之外**，侵入发生在它**之内**。

E_core ⊂ E_protect（核心必然被手指扫过），所以「保护」天然覆盖「接触面」。

尺度警告
--------
RGI-14 的 `min_gap = 3 mm` 是一条**在 2F-140 尺度下不存在的硬约束**
（2F-140 的 jaw_min 只有 1 mm）。沿闭合方向厚度 < 3.5 mm 的局部几何
**这个夹爪根本夹不住**，薄板类模板整体失效，不能照搬旧的
`thickness_ratio ∈ logU(0.05, 1.0)` 采样区间。

用法
----
    python rgi14_spec.py                      # 打印推导表 + 自检
    python rgi14_spec.py --config configs/rgi14.json --task clamp
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Windows 控制台默认用 ANSI 代码页，中文输出会变乱码。其余脚本也有同样问题，
# 这里就地修掉，不要求调用方记得设 PYTHONIOENCODING。
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "rgi14.json"


# ---------------------------------------------------------------------------
# 配置装载与校验
# ---------------------------------------------------------------------------
def load_config(path=None) -> dict:
    """读取并**校验**夹爪配置。校验失败即抛错，不静默接受坏参数。"""
    path = Path(path) if path else DEFAULT_CONFIG
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    g, p = cfg["gripper"], cfg["physics"]

    if not 0 <= g["min_gap_mm"] < g["max_gap_mm"]:
        raise ValueError("min_gap 必须非负且小于 max_gap")
    if abs(g["max_gap_mm"] - g["min_gap_mm"] - g["stroke_mm"]) > 1e-6:
        raise ValueError(
            f"开口区间与行程不符: {g['max_gap_mm']} - {g['min_gap_mm']} "
            f"!= {g['stroke_mm']} mm")
    if p["friction_coefficient"] <= 0:
        raise ValueError("摩擦系数必须为正")
    if not 0 < p["normal_force_per_finger_N"] <= g["max_normal_force_per_finger_N"]:
        raise ValueError("法向力超出夹爪能力")
    for k in ("pad_width_mm", "pad_depth_mm", "finger_thickness_mm",
              "finger_length_mm"):
        if g[k] <= 0:
            raise ValueError(f"{k} 必须为正")
    if g["approach_distance_mm"] < 0:
        raise ValueError("approach_distance_mm 不得为负")
    model = g.get("collision_geometry", "swept_fingers")
    if model not in ("swept_fingers",) + GRASPNET_PROFILES:
        raise ValueError(f"未知夹爪碰撞几何: {model}")
    if model in GRASPNET_PROFILES:
        from graspnet_bench.gripper import GripperParams
        official = GripperParams()
        expected = {"max_gap_mm": official.max_width * 1000,
                    "pad_width_mm": official.finger_height * 1000,
                    "finger_thickness_mm": official.finger_thickness * 1000,
                    "pad_depth_mm": 2 * official.depth_base * 1000,
                    "backbar_depth_mm": official.finger_thickness * 1000}
        for key, value in expected.items():
            if key not in g or abs(g[key] - value) > 1e-6:
                raise ValueError(f"GraspNet evaluator geometry requires {key}={value} mm")
        if g["approach_distance_mm"] != 0:
            raise ValueError("GraspNet evaluator geometry is static; approach_distance_mm must be 0")
    return cfg


# ---------------------------------------------------------------------------
# 包络
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoreEnvelope:
    """可操作核心包络（夹爪坐标系，米制）。x = 闭合，y = 指垫横向，z = 接近。"""

    w_min_m: float          # 最小可夹开口（含安全余量）
    w_max_m: float          # 最大可夹开口（含张开余量）
    half_y_m: float         # 指垫半宽
    half_z_m: float         # 指垫半深

    @property
    def box_m(self):
        """(3,) 全尺寸包围盒，x 取最大开口。"""
        return np.array([self.w_max_m, 2 * self.half_y_m, 2 * self.half_z_m])

    def contains(self, X, width_m=None):
        """X (n,3) 在夹爪坐标系下是否落在核心包络内。"""
        X = np.asarray(X, dtype=np.float64)
        hx = (width_m if width_m else self.w_max_m) / 2.0
        return ((np.abs(X[:, 0]) <= hx)
                & (np.abs(X[:, 1]) <= self.half_y_m)
                & (np.abs(X[:, 2]) <= self.half_z_m))

    def sample_width(self, rng, mode="stratified", index=0, strata=12, step_m=0.001):
        """
        采样目标开口。三种口径：
          grid        固定步长取值（检查离散尺寸记忆）
          continuous  连续均匀
          stratified  分层后层内连续（默认：有限预算下覆盖全开口区间）
        """
        lo, hi = self.w_min_m, self.w_max_m
        if mode == "grid":
            v = np.arange(lo, hi + 1e-12, step_m)
            return float(rng.choice(v))
        if mode == "continuous":
            return float(rng.uniform(lo, hi))
        if mode != "stratified":
            raise ValueError(f"未知开口采样模式: {mode}")
        j = index % strata
        return float(lo + (hi - lo) * (j + rng.random()) / strata)


@dataclass(frozen=True)
class Box:
    """夹爪坐标系下的轴对齐盒。lo/hi 各 (3,)。"""

    lo: tuple
    hi: tuple
    name: str = ""

    def clearance_m(self, X):
        """X 到盒的欧氏距离；盒内为 0。"""
        X = np.asarray(X, dtype=np.float64)
        lo, hi = np.asarray(self.lo), np.asarray(self.hi)
        d = np.maximum(np.maximum(lo - X, X - hi), 0.0)
        return np.linalg.norm(d, axis=1)

    def mask(self, X, margin_m=0.0):
        X = np.asarray(X, dtype=np.float64)
        lo, hi = np.asarray(self.lo) - margin_m, np.asarray(self.hi) + margin_m
        return np.all((X >= lo) & (X <= hi), axis=1)


@dataclass(frozen=True)
class ProtectEnvelope:
    """
    保护包络 = **两根手指扫过的体积之并**（不是一个大盒子）。

    这一点旧版本搞错了：把 |x| <= max_gap/2 + 指厚 当成一个整块禁区，
    于是**两指之间的空腔也被锁死**了 —— 而那里正是物体本体该待的地方。
    结果是把物体自身算成「阻挡物」，保护域比真实禁区大了好几倍。

    正确的禁区是手指实际扫过的地方：
        闭合段  x ∈ ±[jaw/2, open_w/2 + 指厚]   |y| ≤ 指宽/2   |z| ≤ 指垫深/2
        接近段  x ∈ ±[open_w/2, open_w/2 + 指厚] |y| ≤ 指宽/2   z ∈ [0, D + 指长]
    其中 open_w 是**接近时的张开宽度**（略大于抓取张角），不是抓取张角本身——
    用张角建模会让手指正好贴着物体表面，把「接触」误判成「碰撞」。

    中间 |x| < jaw/2 的区域**不属于禁区**：在那里增加材料都埋在物体内部，
    碰不到手指；真要凸出去就会越过 jaw/2 落进闭合段盒子里，照样被抓住。

    另加两个接触保护球：接触面邻域不可新增几何。**margin 对它们同样生效**
    （旧实现里 margin 只作用于盒子、不作用于接触球，这就是 25.6% 的
    「安全生长」实际侵入保护域的根因）。
    """

    boxes: tuple
    contact_pts_local: tuple = ()
    contact_radius_m: float = 0.0

    def mask(self, X, margin_m=0.0):
        """
        X (n,3) 夹爪坐标系。返回 True = 落在保护域内（不可新增几何）。

        `margin_m` 各向同性地撑大**每个盒子和每个接触球**。因为 L-inf 膨胀的
        补集上任意点到原盒的欧氏距离 >= L-inf 距离 > margin，所以「锚点在撑大的
        禁区外」⇒「以锚点为心、半径 <= margin 的球不触及禁区」。

        注意：这条推理对**球形**子基元成立。方块角到心距离是 sqrt(3)·r，
        圆柱是 sqrt(2)·r，调用方必须按子基元形状放大 margin，见
        `safe_growth_margin()`。
        """
        X = np.asarray(X, dtype=np.float64)
        hit = np.zeros(len(X), dtype=bool)
        for b in self.boxes:
            hit |= b.mask(X, margin_m)
        for p in self.contact_pts_local:
            hit |= np.linalg.norm(X - np.asarray(p), axis=1) <= self.contact_radius_m + margin_m
        return hit

    def corner_clearance_m(self, X):
        """X 到保护域的欧氏距离（域外为正，域内为 0）。生长的硬证书。"""
        X = np.asarray(X, dtype=np.float64)
        d = np.full(len(X), np.inf)
        for b in self.boxes:
            d = np.minimum(d, b.clearance_m(X))
        for p in self.contact_pts_local:
            d = np.minimum(d, np.maximum(
                np.linalg.norm(X - np.asarray(p), axis=1) - self.contact_radius_m, 0.0))
        return d

    @property
    def volume_m3(self):
        """禁区体积（盒子部分，重叠只算一次的上界近似）。"""
        return float(sum(np.prod(np.asarray(b.hi) - np.asarray(b.lo)) for b in self.boxes))

    def bounds_m(self):
        """整个禁区的外包 AABB，(lo, hi)。"""
        lo = np.min([np.asarray(b.lo) for b in self.boxes], axis=0)
        hi = np.max([np.asarray(b.hi) for b in self.boxes], axis=0)
        return lo, hi

    def scaled(self, s):
        """
        以禁区中心为基准整体放大 s 倍。用于构造**传感器窗口**：
        窗口要比禁区大，模型才有无关几何可丢；等于禁区就是把答案喂进输入。
        """
        lo, hi = self.bounds_m()
        c = (lo + hi) / 2.0
        return ProtectEnvelope(
            tuple(Box(tuple(c + (np.asarray(b.lo) - c) * s),
                      tuple(c + (np.asarray(b.hi) - c) * s), b.name) for b in self.boxes),
            self.contact_pts_local, self.contact_radius_m * s)

    def window_box(self, s):
        """传感器窗口：整个禁区外包 AABB 放大 s 倍后的单个盒子。"""
        lo, hi = self.bounds_m()
        c, h = (lo + hi) / 2.0, (hi - lo) / 2.0 * s
        return Box(tuple(c - h), tuple(c + h), "sensor_window")


#: 子基元外接球半径 / 标称半径。旧版 `grow_safe` 对所有形状都用 1.0，
#: 于是方块和圆柱的角会伸进保护域（实测 320 次安全生长有 82 次违规）。
SUB_PRIMITIVE_CIRCUMRADIUS = {
    "sphere": 1.0,
    "cylinder": math.sqrt(2.0),     # 端面圆周: sqrt(r^2 + h^2), h = r
    "box": math.sqrt(3.0),          # 角点: sqrt(3)·r
}


def safe_growth_margin(r_m, kind):
    """把子基元标称半径换算成**必须的保护域膨胀量**。"""
    try:
        return r_m * SUB_PRIMITIVE_CIRCUMRADIUS[kind]
    except KeyError:
        raise ValueError(f"未知子基元类型: {kind}") from None


def envelopes_from_config(cfg, task="pinch"):
    """
    **从夹爪几何解析推出两个包络**。这就是原方案的第 0 步：
    「给定夹爪几何参数以及操作任务类型，可以算出他的包络区域」。

    task 影响核心包络的指垫可用比例：
        pinch  指尖捏取，指垫全幅可用
        clamp  整面夹持，要求更大的贴合比例 → 核心更浅、开口余量更保守
    """
    g = cfg["gripper"]
    mm = 1e-3
    clr = g["opening_clearance_mm"] * mm
    if task == "pinch":
        pad_y_frac, pad_z_frac, w_lo_margin = 1.0, 1.0, 0.5 * mm
    elif task == "clamp":
        pad_y_frac, pad_z_frac, w_lo_margin = 0.85, 0.70, 1.0 * mm
    else:
        raise ValueError(f"未支持的任务类型: {task}（当前只有 pinch / clamp）")

    core = CoreEnvelope(
        w_min_m=g["min_gap_mm"] * mm + w_lo_margin,
        w_max_m=g["max_gap_mm"] * mm - 2 * clr,
        half_y_m=g["pad_width_mm"] * mm / 2.0 * pad_y_frac,
        half_z_m=g["pad_depth_mm"] * mm / 2.0 * pad_z_frac,
    )
    if core.w_min_m >= core.w_max_m:
        raise ValueError("余量吃光了整个开口区间，无可用宽度")

    # 未指定抓取张角时取最保守情形：张角 = 最小开口，闭合段扫得最宽。
    protect = protect_region(cfg, jaw_width_m=core.w_min_m, contact_pts_local=None)
    return core, protect


#: Gripper profiles with the GraspNet evaluator's static fingers + back bar.
GRASPNET_PROFILES = ("graspnet_eval", "graspnet_eval_tip")


def protect_region(cfg, jaw_width_m, contact_pts_local=None,
                   contact_radius_m=None, pad_depth_frac=1.0):
    """
    给定**这次抓取的张角**，构造两根手指扫过体积之并。

    `open_w` 用接近时的张开宽度而不是抓取张角：手指从外面移进来时是张开的，
    用张角建模会让指内侧正好贴着物体表面，把「接触」误判成「碰撞」。
    """
    g = cfg["gripper"]
    mm = 1e-3
    th = g["finger_thickness_mm"] * mm
    fw = g["pad_width_mm"] * mm
    fl = g["finger_length_mm"] * mm
    D = g["approach_distance_mm"] * mm
    pd = g["pad_depth_mm"] * mm * pad_depth_frac
    clr = g["opening_clearance_mm"] * mm
    if g.get("collision_geometry") == "graspnet_eval_tip":
        # The official evaluator's geometry with the contact on the right line:
        # dex-net closes the jaws on the FINGERTIP line (centre = translation
        # + depth * approach, graspnet_criterion.py step 3). With the contacts
        # at z = 0 and the gripper on the -z side (as in the graspnet_eval
        # seeds), the fingers run from the tip line back to the bar:
        # z in (-(depth_base + depth), 0), depth_base = pad_depth / 2 and
        # depth = finger_length; the back bar is behind them.
        half = jaw_width_m / 2.0
        span = pd / 2 + fl
        bb = g["backbar_depth_mm"] * mm
        boxes = [Box((-half-th, -fw/2, -span), (-half, fw/2, 0.0), "finger_L"),
                 Box((half, -fw/2, -span), (half+th, fw/2, 0.0), "finger_R"),
                 Box((-half-th, -fw/2, -span-bb), (half+th, fw/2, -span), "backbar")]
        if contact_pts_local is None:
            contact_pts_local = ((-half, 0.0, 0.0), (half, 0.0, 0.0))
        r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
        return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))
    if g.get("collision_geometry") == "graspnet_eval":
        # LEGACY (all data up to 2026-09-26): the evaluator's boxes with the
        # origin at its translation, i.e. the dex-net contact line 40 mm away
        # from the seed contacts (official force closure 0% on seeds). Kept
        # byte-identical so existing data / checkpoints stay reproducible.
        # Axes here are (closing, height, approach), a permutation of its
        # (approach, closing, height) frame. Fixed depth is configured below.
        half = jaw_width_m / 2.0
        boxes = [Box((-half-th, -fw/2, -pd/2), (-half, fw/2, fl), "finger_L"),
                 Box((half, -fw/2, -pd/2), (half+th, fw/2, fl), "finger_R"),
                 Box((-half-th, -fw/2, -pd/2-g["backbar_depth_mm"]*mm),
                     (half+th, fw/2, -pd/2), "backbar")]
        if contact_pts_local is None:
            contact_pts_local = ((-half, 0.0, 0.0), (half, 0.0, 0.0))
        r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
        return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))
    open_w = min(g["max_gap_mm"] * mm, jaw_width_m + 2.0 * (th + clr))

    boxes = []
    for side, tag in ((-1.0, "L"), (+1.0, "R")):
        x_in, x_out = jaw_width_m / 2.0, open_w / 2.0 + th
        lo_x, hi_x = (x_in, x_out) if side > 0 else (-x_out, -x_in)
        # 整根指块参与闭合；TCP 在指垫中心，指尖位于 -pd/2。
        boxes.append(Box((lo_x, -fw / 2.0, -pd / 2.0),
                         (hi_x, fw / 2.0, fl), f"closure_{tag}"))
        # 接近段：保持张开沿 -z 移入
        ax_in, ax_out = open_w / 2.0, open_w / 2.0 + th
        alo, ahi = (ax_in, ax_out) if side > 0 else (-ax_out, -ax_in)
        boxes.append(Box((alo, -fw / 2.0, -pd / 2.0),
                         (ahi, fw / 2.0, D + fl), f"approach_{tag}"))

    if contact_pts_local is None:
        contact_pts_local = ((-jaw_width_m / 2.0, 0.0, 0.0),
                             (jaw_width_m / 2.0, 0.0, 0.0))
    r_c = contact_radius_m if contact_radius_m is not None else fw / 4.0
    return ProtectEnvelope(tuple(boxes), tuple(contact_pts_local), float(r_c))


# ---------------------------------------------------------------------------
# 判据 / 夹爪几何对象
# ---------------------------------------------------------------------------
def criteria_from_config(cfg, **overrides):
    """构造 RGI-14 口径的 `grasp_metrics.Criteria`。"""
    import grasp_metrics as gm
    g, p = cfg["gripper"], cfg["physics"]
    pad = cfg.get("pad_material", {})
    mm = 1e-3
    kw = dict(
        jaw_max_m=g["max_gap_mm"] * mm,
        jaw_min_m=g["min_gap_mm"] * mm,
        mu=p["friction_coefficient"],
        pad_E_Pa=pad.get("E_Pa", gm.PLA_PROPS["E_Pa"]),
        pad_nu=pad.get("nu", gm.PLA_PROPS["nu"]),
        pad_radius_m=g["pad_width_mm"] * mm / 2.0,
        grip_force_N=p["normal_force_per_finger_N"],
        # 接触面探针必须随指垫缩小，否则探针比物体本身还大，邻域里会混进
        # 物体另一侧的点（旧值 6 mm 对 16 mm 的物体就已经过大）。
        contact_probe_r_m=min(1.5 * mm, g["pad_width_mm"] * mm / 4.0),
        # 指垫支撑模型的 δ（见 grasp_metrics.Criteria.contact_tolerance_m 的出处说明）。
        # 配置里没有该键时用 Criteria 默认 0.3 mm = 指垫柔顺 0.15 + 表面容差 0.15。
        contact_tolerance_m=g.get("contact_tolerance_mm",
                                  gm.Criteria.contact_tolerance_m * 1e3) * mm,
    )
    kw.update(overrides)
    return gm.Criteria(**kw)


def spec_from_config(cfg, **overrides):
    """构造 RGI-14 口径的 `grasp_metrics.GripperSpec`。"""
    import grasp_metrics as gm
    g = cfg["gripper"]
    mm = 1e-3
    kw = dict(
        max_open_m=g["max_gap_mm"] * mm,
        finger_length_m=g["finger_length_mm"] * mm,
        finger_width_m=g["pad_width_mm"] * mm,
        finger_thickness_m=g["finger_thickness_mm"] * mm,
        clearance_m=g["opening_clearance_mm"] * mm,
        min_open_m=g["min_gap_mm"] * mm,
        pad_depth_m=g["pad_depth_mm"] * mm,
        approach_distance_m=g["approach_distance_mm"] * mm,
        collision_geometry=g.get("collision_geometry", "swept_fingers"),
        backbar_depth_m=g.get("backbar_depth_mm", 0.0) * mm,
    )
    kw.update(overrides)
    return gm.GripperSpec(**kw)


# ---------------------------------------------------------------------------
# 推导报告 + 自检
# ---------------------------------------------------------------------------
def report(cfg, task="pinch"):
    core, prot = envelopes_from_config(cfg, task)
    g, p = cfg["gripper"], cfg["physics"]
    mm = 1e3
    L = 78
    print("=" * L)
    print(f"RGI-14 包络推导   任务 = {task}")
    print("=" * L)
    print(f"\n[夹爪规格]  行程 {g['stroke_mm']} mm   开口 {g['min_gap_mm']}-{g['max_gap_mm']} mm"
          f"   单侧力 <= {g['max_normal_force_per_finger_N']} N")
    print(f"            指垫 {g['pad_width_mm']}x{g['pad_depth_mm']} mm（**自制，设计变量**）"
          f"   指厚 {g['finger_thickness_mm']} / 指长 {g['finger_length_mm']} mm")

    print(f"\n[E_core 可操作核心包络]  可抓几何必须落在此")
    print(f"    x 闭合 : {core.w_min_m*mm:6.2f} - {core.w_max_m*mm:6.2f} mm"
          f"   (= min_gap + 余量 .. max_gap - 2*clearance)")
    print(f"    y 横向 : +-{core.half_y_m*mm:5.2f} mm")
    print(f"    z 接近 : +-{core.half_z_m*mm:5.2f} mm")
    print(f"    体积   : {np.prod(core.box_m)*1e9:8.1f} mm3")

    lo, hi = prot.bounds_m()
    naive = float(np.prod(hi - lo))
    print(f"\n[E_protect 保护包络]  新增几何不可进入 —— 两指扫掠体之并，不是一个整块")
    for b in prot.boxes:
        blo, bhi = np.asarray(b.lo) * mm, np.asarray(b.hi) * mm
        print(f"    {b.name:<12} x [{blo[0]:6.2f},{bhi[0]:6.2f}]  "
              f"y [{blo[1]:6.2f},{bhi[1]:6.2f}]  z [{blo[2]:6.2f},{bhi[2]:6.2f}] mm")
    print(f"    接触保护球  r = {prot.contact_radius_m*mm:.2f} mm  @ "
          + " , ".join(f"({p[0]*mm:.2f},{p[1]*mm:.2f},{p[2]*mm:.2f})"
                       for p in prot.contact_pts_local))
    print(f"    禁区体积 {prot.volume_m3*1e9:8.1f} mm3"
          f"   外包 AABB {naive*1e9:8.1f} mm3"
          f"   -> 旧的整块建模多锁了 {naive/max(prot.volume_m3,1e-15):.1f} 倍空间")

    print(f"\n[硬约束: {g['min_gap_mm']} mm 最小开口]")
    print(f"    沿闭合方向厚度 < {core.w_min_m*mm:.1f} mm 的局部几何 -> 这个夹爪夹不住。")
    print(f"    2F-140 的 jaw_min = 1.0 mm，这条**此前从未生效**；")
    print(f"    旧的薄板采样 thickness_ratio in logU(0.05,1.0) 在 {core.w_max_m*mm:.0f} mm 物体上")
    print(f"    会产出 {core.w_max_m*mm*0.05:.2f} mm 的板 —— 全部不可抓，必须换区间。")

    print(f"\n[子基元外接球修正]  旧 grow_safe 对所有形状都按 1.0 倍算 margin")
    for k, f in SUB_PRIMITIVE_CIRCUMRADIUS.items():
        print(f"    {k:<10} 外接球 / 标称半径 = {f:.3f}"
              + ("   <- 旧版在此漏出 " + f"{(f-1)*100:.0f}%" if f > 1 else "   <- 旧版恰好正确"))

    mu = p["friction_coefficient"]
    print(f"\n[派生判据量]")
    print(f"    摩擦角 theta_mu = atan({mu}) = {math.degrees(math.atan(mu)):.2f} deg"
          f"   对径偏差上限 = 2*theta_mu = {2*math.degrees(math.atan(mu)):.2f} deg")
    pad = cfg.get("pad_material", {})
    E, nu = pad.get("E_Pa", 3.5e9), pad.get("nu", 0.36)
    Es = E / (1 - nu ** 2)
    F = p["normal_force_per_finger_N"]
    print(f"    E* = {Es/1e9:.2f} GPa (PLA 指垫主导变形)   标称夹持力 {F} N")
    print(f"    {'物体局部曲率半径':>18}{'Hertz 接触半径':>16}{'接触面积':>12}")
    for R_mm in (1.75, 4.0, 8.0):
        a = (3 * F * (R_mm * 1e-3) / (4 * Es)) ** (1 / 3)
        print(f"    {R_mm:>16.2f}mm{a*1e3:>14.3f}mm{math.pi*(a*1e3)**2:>10.3f}mm2")
    print(f"    指垫面积上限 pi*({g['pad_width_mm']/2})^2 = "
          f"{math.pi*(g['pad_width_mm']/2)**2:.1f} mm2 —— 曲面接触远达不到，平面接触吃满")
    print("=" * L)
    return core, prot


def self_check(cfg, task="pinch"):
    """包络之间必须满足的关系；不满足说明配置或推导有错。"""
    core, prot = envelopes_from_config(cfg, task)
    rng = np.random.default_rng(0)
    checks = []

    # 关键性质：两指之间的空腔**不是**禁区（物体本体该待的地方）。
    mid = np.zeros((200, 3))
    mid[:, 0] = rng.uniform(-core.w_min_m / 2 * 0.9, core.w_min_m / 2 * 0.9, 200)
    mid[:, 1] = rng.uniform(-core.half_y_m * 0.9, core.half_y_m * 0.9, 200)
    mid[:, 2] = rng.uniform(-core.half_z_m * 0.9, core.half_z_m * 0.9, 200)
    far_from_contact = prot.corner_clearance_m(mid) > 0
    checks.append(("两指之间的空腔不被锁死（物体本体可占据）",
                   bool(far_from_contact.any())))
    # 接触点本身必须在禁区内
    cp = np.asarray(prot.contact_pts_local)
    checks.append(("接触点落在保护域内", bool(prot.mask(cp).all())))
    # 指外侧必须在禁区内
    outer = np.array([[core.w_min_m / 2 + 1e-4, 0.0, 0.0],
                      [-(core.w_min_m / 2 + 1e-4), 0.0, 0.0]])
    checks.append(("紧贴接触面外侧属于保护域（凸起会被挡住）",
                   bool(prot.mask(outer).all())))
    checks.append(("开口区间非空", core.w_min_m < core.w_max_m))
    checks.append(("开口下界 >= 夹爪最小开口",
                   core.w_min_m >= cfg["gripper"]["min_gap_mm"] * 1e-3))
    checks.append(("开口上界 <= 夹爪最大开口",
                   core.w_max_m <= cfg["gripper"]["max_gap_mm"] * 1e-3))

    for mode in ("grid", "continuous", "stratified"):
        ws = [core.sample_width(rng, mode, index=i) for i in range(400)]
        checks.append((f"开口采样 {mode} 全部在区间内",
                       all(core.w_min_m - 1e-12 <= w <= core.w_max_m + 1e-12 for w in ws)))

    # margin 膨胀的关键性质：锚点在撑大盒外 => 到原盒欧氏距离 > margin
    X = rng.uniform(-0.05, 0.08, size=(40000, 3))
    for m in (0.001, 0.003, 0.006):
        outside = ~prot.mask(X, margin_m=m)
        clr = prot.corner_clearance_m(X[outside])
        checks.append((f"margin={m*1e3:.0f}mm 外的点到保护盒距离 > margin",
                       bool(len(clr) and clr.min() > m - 1e-9)))

    # 按外接球放大后，各形状子基元都不得触及保护域
    for kind, f in SUB_PRIMITIVE_CIRCUMRADIUS.items():
        r = 0.002
        m = safe_growth_margin(r, kind)
        outside = ~prot.mask(X, margin_m=m)
        clr = prot.corner_clearance_m(X[outside])
        checks.append((f"{kind} 子基元 r=2mm 按外接球放大后不触保护域",
                       bool(len(clr) and clr.min() >= r * f - 1e-9)))

    print(f"\n{'自检项':<46}{'结果':>8}")
    print("-" * 78)
    n_fail = 0
    for name, ok in checks:
        n_fail += (not ok)
        print(f"{name:<46}{'PASS' if ok else 'FAIL':>8}")
    print("-" * 78)
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS"
          + ("" if n_fail == 0 else f"   << {n_fail} FAILED"))
    return n_fail == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="RGI-14 夹爪规格 -> 包络区域")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["pinch", "clamp"], default="pinch")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    report(cfg, args.task)
    return 0 if self_check(cfg, args.task) else 1


if __name__ == "__main__":
    raise SystemExit(main())

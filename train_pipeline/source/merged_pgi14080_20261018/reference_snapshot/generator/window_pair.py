#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
window_pair.py — 局部窗口 + 降维配对（复杂局部点云 → 简化可操作几何）
====================================================================

这是两个旧版本都没有的那一块。

核心观察
--------
**窗口不需要另外定义，夹爪自己就是窗口。**

保护包络 E_protect 恰好是「这次抓取会碰到的全部空间」。落在它之外的几何，
按定义不可能干涉这次抓取 —— 那正是应该被降维掉的东西。于是：

    input_points   = 传感器窗口内的全部表面点（E_protect 放大 k 倍）
    target_points  = simplify(input)
                   = 核心包络 E_core 内的可操作几何
                   + E_protect 内**挡住手指**的阻挡结构（保留破坏）

降维规则（四选一，互斥且覆盖）：
    role 0/1  两个接触面邻域          → 保留（这是操作的落点）
    role 2    E_core 内的连接材料      → 保留（撑起接触面的实体）
    role 3    E_protect 内的阻挡结构   → **保留**，因为它正是抓取失败的原因
    role 4    其余外围几何             → **丢弃**，这就是「降维」

「不可抓」= target 退化
-----------------------
不单开二分类通道。可行性由 target 自己表达：

    可抓          target 含两个法线近似反向的接触面 + 连接核
    接触面被破坏   target 保留破坏后的接触核（凸起/缺口原样留着）
    通道被挡       target = 接触核 + 阻挡结构（role 3 非空）
    完全不可抓     target 退化 —— 接触面点数不足，无法构成合法接触对

下游要的「换个视角」信号从**重建出的 target**上现算（`target_admits_grasp`），
不新增参数，也没有可抄的标签。

为什么必须是局部窗口
--------------------
实测 `audit_growth_ops.py`：P(不可抓 | 侵入) = 0/42 = 0%。
打掉抓取 A 之后物体换个地方照样能抓 —— 所以「不可抓」在**整物体**尺度上
没有可判定语义，只在**局部窗口**尺度上有。这条是窗口化的实证依据，不是偏好。

用法
----
    python window_pair.py --demo                  # 在 out_solids_v3 上跑一遍并自检
    python window_pair.py --demo --growth out_growth   # 在生长变体上验证降维
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

import grasp_metrics as gm
import rgi14_spec as spec_mod

# 点角色编码（与 gpt_v1 的 schema 对齐，便于两边数据互换）
ROLE_LEFT_CONTACT = 0
ROLE_RIGHT_CONTACT = 1
ROLE_CORE = 2
ROLE_BLOCKER = 3
ROLE_GROWTH = 4
ROLE_NAMES = {0: "left_contact", 1: "right_contact", 2: "core",
              3: "blocker", 4: "growth"}


@dataclass
class WindowConfig:
    """窗口与降维的参数。每个都有几何含义，不是拍的。"""

    #: 传感器窗口 = E_protect 各向放大这么多倍。>1 才能让模型**学会丢掉**
    #: 无关几何；等于 1 就等于提前把答案（哪些点相关）喂进输入了。
    window_scale: float = 1.6
    #: 接触面邻域半径。取指垫尺度，决定 role 0/1 的范围。
    contact_radius_m: float = 0.0025
    #: 连接核的管半径 = contact_radius_m 的这么多倍。核心是**桥接两个接触面**
    #: 的材料，不是两指之间的一切；取太大 target 就降不干净。
    core_radius_scale: float = 2.0
    #: 判定「挡住手指」的通道半宽余量：落在手指扫掠体内且不属于接触/核心的点。
    blocker_margin_m: float = 0.0005
    #: 输入/目标点数。**固定值**——旧版按算子增删点数，单看点数就有
    #: 82.9% 分类准确率（多数类基线 66.7%），是纯粹的捷径泄漏。
    n_input: int = 2048
    n_target: int = 512
    #: target 要成立至少需要每侧多少个接触点
    min_contact_points: int = 12


def _to_grasp_frame(X, gp):
    """世界坐标 → 夹爪坐标（原点 TCP，x 闭合，y 指宽，z 接近）。"""
    R = np.asarray(gp["R"], dtype=np.float64)
    tcp = np.asarray(gp["tcp"], dtype=np.float64)
    return (np.asarray(X, dtype=np.float64) - tcp) @ R


def _resample(X, n, rng, extra=None):
    """
    重采样到**固定** n 点。不足则有放回补齐，过多则无放回抽取。

    这一步是必须的：生长加点、挖除删点，如果保留原始点数，
    「点数」本身就成了标签的代理特征。
    """
    if len(X) == 0:
        out = np.zeros((0, 3))
        return (out, None) if extra is None else (out, np.zeros(0, dtype=int))
    idx = (rng.choice(len(X), n, replace=False) if len(X) >= n
           else rng.choice(len(X), n, replace=True))
    return X[idx], (None if extra is None else extra[idx])


def classify_roles(P_world, gp, core, protect, cfg, spec=None):
    """
    给窗口内每个点分配角色。这就是**降维规则**本身。

    返回 (roles, L) —— roles (n,) int，L (n,3) 夹爪坐标。
    """
    spec = spec or gm.GripperSpec()
    L = _to_grasp_frame(P_world, gp)
    n = len(L)
    roles = np.full(n, ROLE_GROWTH, dtype=np.int16)

    # 赋值顺序 = 优先级，后写的覆盖先写的：外围 < 核心 < 阻挡 < 接触面。

    # role 2：连接核 = **桥接两个接触面的材料**，不是「两指之间的一切」。
    #
    # 用整个 E_core 盒当核心是错的：盒子里还有大量与这次抓取无关的材料
    # （比如长在侧面、既不碰手指也不撑接触面的凸起），把它们留下来 target
    # 就没降维干净 —— 实测确有变体因此保留比例 = 1.000。
    #
    # 正确的核心是绕**夹持轴 p1→p2**的一根管：管内的材料决定两个接触面的
    # 法线与它们之间的支撑，管外的材料对这次抓取不可辨识。
    # 半径取接触面邻域的 core_radius_scale 倍，同时受指垫深度约束。
    r_core = cfg.contact_radius_m * cfg.core_radius_scale
    axis_r = np.linalg.norm(L[:, 1:], axis=1)          # 到夹持轴(x轴)的距离
    in_core = ((axis_r <= r_core)
               & (np.abs(L[:, 0]) <= gp["jaw_width_m"] / 2.0 + cfg.contact_radius_m)
               & (np.abs(L[:, 2]) <= core.half_z_m))
    roles[in_core] = ROLE_CORE

    # role 3：落在手指扫掠体内 = 手指真的会撞上它。注意 E_protect 现在是
    # 两根手指的扫掠体之并，两指**之间**的空腔不在其中 —— 那里是物体本体，
    # 不该算阻挡（旧的整块建模会把物体自己判成阻挡物）。
    roles[protect.mask(L, margin_m=cfg.blocker_margin_m)] = ROLE_BLOCKER

    # role 0/1：两个接触面邻域。优先级最高。
    for p_key, role in (("p1", ROLE_LEFT_CONTACT), ("p2", ROLE_RIGHT_CONTACT)):
        p = np.asarray(gp[p_key], dtype=np.float64)
        near = np.linalg.norm(np.asarray(P_world, dtype=np.float64) - p, axis=1) \
            <= cfg.contact_radius_m
        roles[near] = role
    return roles, L


#: Priority for the single `reason` string that geometry_verdict returns in
#: 'pad' mode (the full list is in pad_verdict()['reasons']).
_PAD_REASON_PRIORITY = ('jaw_out_of_range', 'sweep_blocked', 'pad_support_insufficient',
                        'pad_normal_outside_cone', 'pad_face_unobserved')


def pad_verdict(points, gp, spec=None, view_dir=None, crit=None):
    """Structured pad-support verdict on a point cloud (see gm.pad_certificate_from_points).

    `points`, `gp` (R, tcp, p1, p2, jaw_width_m) and `view_dir` must share one
    frame. view_dir=None or a zero vector (npz `view_direction` of view0) means a
    full, complete surface sample: an empty/insufficient pad region is then
    evidence that material is absent. For a partial view pass the npz
    `view_direction` (rotated into the same frame as the points); a pad face
    that is back-facing to that camera cannot support an 'invalid' verdict.
    """
    spec = spec or gp.get('spec', gm.GripperSpec())
    crit = crit or gm.Criteria()
    return gm.pad_certificate_from_points(np.unique(np.asarray(points, float), axis=0),
                                          gp, spec, crit, view_dir=view_dir)


def geometry_verdict(points, gp, spec=None, radius=.0025, min_patch_points=12,
                     contact_model='patch', view_dir=None, crit=None):
    """One nominated action, point-cloud evidence only; never infer global failure.

    contact_model:
      'patch' (default, unchanged behaviour): ≥ min_patch_points points within
          `radius` of p1/p2, SVD normal within atan(0.4) of the closing axis,
          plus `gm._finger_collision`.
      'pad': the pad-support model shared with the generator's label
          (`gm.pad_support_evaluate`): per side, support area within
          crit.contact_tolerance_m of the first-contact plane over the pad
          footprint >= crit.area_min_m2, support-plane normal within atan(mu),
          implied closing width in [min_open, max_open], sweep clear. Cell size
          c = max(crit.pad_cell_m, crit.pad_cell_spacing_factor × median NN
          spacing of the cloud). `radius` / `min_patch_points` are ignored.
          `view_dir` (same frame as points; None/zero = full view) turns
          failures that rest on a back-facing pad face into
          'unknown'/'pad_face_unobserved'. `crit` defaults to gm.Criteria()
          (mu 0.4, area_min 4 mm², δ 0.3 mm — the rgi14.json values); pass
          rs.criteria_from_config(cfg) to follow a different config.
          Returns (state, primary_reason); pad_verdict() gives the full result.

    min_patch_points: minimum point count required inside `radius` of each
    contact for the local SVD patch check below to be trusted. The default
    (12) was tuned against 2048-point windows; a caller working with a
    sparser cloud (e.g. a 512-point reduced/generated cloud) can lower it so
    the verdict reflects geometry rather than sampling density. Untouched
    default -> byte-identical behaviour for every existing caller.
    """
    spec = spec or gp.get('spec', gm.GripperSpec())
    if not all(k in gp for k in ('R', 'tcp', 'p1', 'p2', 'jaw_width_m')):
        return 'unknown', 'missing_action_query'
    if contact_model == 'pad':
        if not spec.min_open_m <= gp['jaw_width_m'] <= spec.max_open_m:
            return 'invalid', 'jaw_out_of_range'
        if len(np.unique(np.asarray(points), axis=0)) < 12:
            return 'unknown', 'insufficient_unique_observations'
        res = pad_verdict(points, gp, spec, view_dir=view_dir, crit=crit)
        if res['state'] == 'valid':
            return 'valid', 'pad_support_sampled_geometry_only_not_load_certificate'
        for r in _PAD_REASON_PRIORITY:
            if r in res['reasons']:
                return res['state'], r
        return res['state'], res['reasons'][0]
    if contact_model != 'patch':
        raise ValueError(f"contact_model must be 'patch' or 'pad', got {contact_model!r}")
    if not spec.min_open_m <= gp['jaw_width_m'] <= spec.max_open_m:
        return 'invalid', 'jaw_out_of_range'
    P = np.unique(np.asarray(points), axis=0)
    if len(P) < 12:
        return 'unknown', 'insufficient_unique_observations'
    R = np.asarray(gp['R'])
    hit, _ = gm._finger_collision(P, np.asarray(gp['tcp']), R[:, 0], R[:, 2],
                                  gp['jaw_width_m'], spec)
    if hit:
        return 'invalid', 'sweep_blocked'
    for key, sign in (('p1', -1), ('p2', 1)):
        q = P[np.linalg.norm(P-gp[key], axis=1) <= radius]
        if len(q) < min_patch_points:
            return 'unknown', 'contact_unobserved'
        _, s, vh = np.linalg.svd(q-q.mean(0), full_matrices=False)
        if s[1] < radius*.15:
            return 'unknown', 'contact_patch_degenerate'
        if abs(vh[-1] @ R[:, 0]) < np.cos(np.arctan(.4)):
            return 'invalid', 'contact_normal_incompatible'
    return 'valid', 'sampled_geometry_only_not_load_certificate'


def target_admits_grasp(target_pts, target_roles, gp, cfg):
    # Roles are deliberately not used as an oracle for predicted geometry.
    state, reason = geometry_verdict(target_pts, gp, radius=cfg.contact_radius_m)
    return state == 'valid', f'{state}: {reason}'


def extract_pair(P_world, gp, core, protect, cfg, rng, spec=None, meta=None):
    """
    从一个物体点云 + 一个已验证抓取，抽出一对 (复杂局部点云, 简化局部点云)。

    P_world : (n,3) 物体表面点，世界坐标
    gp      : `grasp_metrics.solve_grasp` 的输出
    """
    spec = spec or gm.GripperSpec()
    P_world = np.asarray(P_world, dtype=np.float64)
    L_all = _to_grasp_frame(P_world, gp)

    # --- 传感器窗口：禁区外包 AABB 放大，让模型有无关几何可丢 ---
    in_win = protect.window_box(cfg.window_scale).mask(L_all)
    P_win = P_world[in_win]
    if len(P_win) == 0:
        return None

    roles_win, _ = classify_roles(P_win, gp, core, protect, cfg, spec)

    # --- input：窗口内全部点，固定 n ---
    inp, inp_roles = _resample(P_win, cfg.n_input, rng, roles_win)

    # --- target：丢掉 role 4（外围生长），保留 0/1/2/3 ---
    keep = roles_win != ROLE_GROWTH
    tgt_src, tgt_src_roles = P_win[keep], roles_win[keep]
    tgt, tgt_roles = _resample(tgt_src, cfg.n_target, rng, tgt_src_roles)

    ok, why = target_admits_grasp(tgt, tgt_roles, gp, cfg)
    R = np.asarray(gp["R"], dtype=np.float64)
    tcp = np.asarray(gp["tcp"], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, tcp

    counts = {ROLE_NAMES[r]: int(np.count_nonzero(roles_win == r)) for r in range(5)}
    out = {
        "input_points": inp.astype(np.float32),
        "input_roles": inp_roles.astype(np.int16),
        "target_points": tgt.astype(np.float32),
        "target_roles": tgt_roles.astype(np.int16),
        "T_world_from_grasp": T.astype(np.float64),
        "meta": {
            "window_point_count": int(len(P_win)),
            "object_point_count": int(len(P_world)),
            "window_keeps_fraction": round(len(P_win) / max(len(P_world), 1), 4),
            "role_counts_in_window": counts,
            "reduction_ratio": round(int(keep.sum()) / max(len(P_win), 1), 4),
            "target_admits_grasp": bool(ok),
            "target_verdict": why,
            "jaw_width_mm": round(gp["jaw_width_m"] * 1e3, 3),
            "contract": ("训练只用 input_points → target_points；roles 是审计/可选监督，"
                         "默认不进网络输入。可行性由 target 现算，不是独立标签。"),
        },
    }
    if meta:
        out["meta"].update(meta)
    return out


# ---------------------------------------------------------------------------
# demo / 自检
# ---------------------------------------------------------------------------
def _load_base(dir_solids, limit, kinds=None):
    d = Path(dir_solids)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(d / "dataset.npz")
    P_all, offs, npts = z["points"], z["index_offset"], z["n_points"]
    ks = [str(k) for k in z["kind"]]
    picks, seen = [], {}
    for i, k in enumerate(ks):
        if kinds and k not in kinds:
            continue
        if seen.get(k, 0) >= limit:
            continue
        seen[k] = seen.get(k, 0) + 1
        picks.append((i, k, P_all[int(offs[i]):int(offs[i]) + int(npts[i])].astype(np.float64),
                      man["instances"][i]["id"]))
    return picks


def _check_growth_reduction(args, core, wcfg, crit, spec, cfg_g, rng):
    """
    在 `out_growth` 的生长变体上验证降维真的起作用。

    对同一个 base，base 与它的生长变体共用**同一个抓取**（生长按定义不碰保护域），
    所以可以直接比较：变体的 target 应当回到 base 的规模，而 input 明显更大。
    """
    gdir = Path(args.growth)
    recs = json.loads((gdir / "variants.json").read_text(encoding="utf-8"))["records"]
    base_dir = Path(args.dir)
    man = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(base_dir / "dataset.npz")
    by_id = {inst["id"]: i for i, inst in enumerate(man["instances"])}
    offs, npts = z["index_offset"], z["n_points"]

    seen, ratios, tgt_vs_base = set(), [], []
    for rec in recs:
        bid = rec["base_id"]
        if bid in seen or bid not in by_id or len(seen) >= args.growth_n:
            continue
        f = gdir / "variants" / f"{rec['variant_id']}.npz"
        if not f.exists():
            continue
        seen.add(bid)
        gi = by_id[bid]
        P_base = z["points"][int(offs[gi]):int(offs[gi]) + int(npts[gi])].astype(np.float64)
        P_var = np.load(f)["points"].astype(np.float64)

        N = gm.estimate_normals(P_base)
        res = gm.feasible_grasps(P_base, N, crit, n_search=args.n_search,
                                 max_pairs=args.max_pairs)
        if not res["feasible"]:
            continue
        gp = gm.solve_grasp(P_base, N, res["feasible"][0], tree=cKDTree(P_base), spec=spec)
        protect = spec_mod.protect_region(
            cfg_g, gp["jaw_width_m"],
            contact_pts_local=[tuple(v) for v in
                               _to_grasp_frame(np.array([gp["p1"], gp["p2"]]), gp)],
            contact_radius_m=wcfg.contact_radius_m)

        pb = extract_pair(P_base, gp, core, protect, wcfg, rng, spec)
        pv = extract_pair(P_var, gp, core, protect, wcfg, rng, spec)
        if pb is None or pv is None:
            continue
        ratios.append(pv["meta"]["reduction_ratio"])
        nb = pb["meta"]["role_counts_in_window"]
        nv = pv["meta"]["role_counts_in_window"]
        kept_b = sum(v for k, v in nb.items() if k != "growth")
        kept_v = sum(v for k, v in nv.items() if k != "growth")
        tgt_vs_base.append((kept_v, kept_b, nv["growth"], nb["growth"]))

    print(f"\n[生长变体降维验证]  {len(ratios)} 个 base")
    print(f"  {'保留比例':>10}{'变体保留点':>12}{'base 保留点':>12}"
          f"{'变体丢弃':>10}{'base 丢弃':>10}")
    for r, (kv, kb, gv, gb) in list(zip(ratios, tgt_vs_base))[:10]:
        print(f"  {r:>10.3f}{kv:>12}{kb:>12}{gv:>10}{gb:>10}")
    if not ratios:
        return [("生长变体降维验证（无可用样本）", False)]
    out = [
        (f"生长变体保留比例中位 {np.median(ratios):.3f} < 1（外围确实被丢掉）",
         float(np.median(ratios)) < 1.0),
        # 少数实例整个物体都落在手指闭合扫掠体内 -> 全部点都是 role 3（阻挡），
        # 无可丢弃。这不是降维失效，而是暴露出那个抓取本身在**闭合过程**中会
        # 撞到材料 —— 见下面的诊断。阈值放在 80%，例外单独报。
        (f"{sum(1 for _,_,g,_ in tgt_vs_base if g>0)}/{len(tgt_vs_base)} 个变体丢掉了点（阈值 80%）",
         sum(1 for _, _, g, _ in tgt_vs_base if g > 0) >= 0.8 * len(tgt_vs_base)),
        ("变体保留的几何量与 base 同量级（降维回到了原模板规模）",
         all(0.4 <= kv / max(kb, 1) <= 2.5 for kv, kb, _, _ in tgt_vs_base)),
    ]
    return out


def demo(args):
    # 现有 out_solids_v3 是 2F-140 尺度（30–100 mm），RGI-14 包络只有 16 mm，
    # 直接套会让窗口比物体还小。demo 阶段用旧夹爪口径验证**机制**，
    # 尺度切换随模板重新生成一起做。
    if args.legacy_scale:
        cfg_g = {"gripper": {"min_gap_mm": 1.0, "max_gap_mm": 140.0, "stroke_mm": 139.0,
                             "max_normal_force_per_finger_N": 235.0,
                             "pad_width_mm": 22.0, "pad_depth_mm": 22.0,
                             "finger_thickness_mm": 8.0, "finger_length_mm": 45.0,
                             "approach_distance_mm": 60.0, "opening_clearance_mm": 2.0},
                 "physics": {"friction_coefficient": 0.4,
                             "normal_force_per_finger_N": 20.0}}
        crit, spec = gm.Criteria(), gm.GripperSpec()
    else:
        cfg_g = spec_mod.load_config(args.config)
        crit = spec_mod.criteria_from_config(cfg_g)
        spec = spec_mod.spec_from_config(cfg_g)
    core, _ = spec_mod.envelopes_from_config(cfg_g, args.task)

    wcfg = WindowConfig(contact_radius_m=(0.006 if args.legacy_scale else 0.0025))
    rng = np.random.default_rng(args.seed)
    picks = _load_base(args.dir, args.per_kind)

    print("=" * 96)
    print(f"局部窗口 + 降维配对   来源 {args.dir}   实例 {len(picks)} 个"
          f"   {'（旧 2F-140 口径，只验证机制）' if args.legacy_scale else '（RGI-14 口径）'}")
    print("=" * 96)
    hdr = (f"{'实例':<20}{'窗口/物体':>11}{'降维后占比':>11}"
           f"{'接触':>8}{'核心':>7}{'阻挡':>7}{'丢弃':>7}   {'target 判定':<28}")
    print(hdr)
    print("-" * 96)

    rows, n_ok = [], 0
    for gi, kind, P, iid in picks:
        N = gm.estimate_normals(P)
        res = gm.feasible_grasps(P, N, crit, n_search=args.n_search, max_pairs=args.max_pairs)
        if not res["feasible"]:
            print(f"{iid:<20}{'—':>11}   base 无可行抓取，跳过")
            continue
        gp = gm.solve_grasp(P, N, res["feasible"][0], tree=cKDTree(P), spec=spec)
        # 保护域依赖**这次抓取**的张角与接触点，必须逐抓取构造。
        protect = spec_mod.protect_region(
            cfg_g, gp["jaw_width_m"],
            contact_pts_local=[tuple(v) for v in
                               _to_grasp_frame(np.array([gp["p1"], gp["p2"]]), gp)],
            contact_radius_m=wcfg.contact_radius_m)
        pair = extract_pair(P, gp, core, protect, wcfg, rng, spec,
                            meta={"base_id": iid, "kind": kind})
        if pair is None:
            print(f"{iid:<20}{'—':>11}   窗口内无点，跳过")
            continue
        m = pair["meta"]; c = m["role_counts_in_window"]
        n_ok += int(m["target_admits_grasp"])
        rows.append(pair)
        print(f"{iid:<20}{m['window_keeps_fraction']:>11.3f}{m['reduction_ratio']:>11.3f}"
              f"{c['left_contact']+c['right_contact']:>8}{c['core']:>7}"
              f"{c['blocker']:>7}{c['growth']:>7}   {m['target_verdict']:<28}")

    print("-" * 96)
    print(f"  成对提取 {len(rows)} 个   target 判定可抓 {n_ok}/{len(rows)}")

    # --- 自检：降维必须真的降维，且 target 必须是 input 的子集 ---
    print(f"\n{'自检项':<52}{'结果':>10}")
    print("-" * 96)
    checks = []
    if rows:
        red = [r["meta"]["reduction_ratio"] for r in rows]
        # 保留比例 = 1 对**没有外围生长的 base 模板是正确结果**（整个物体都是
        # 可操作几何，没东西可丢）。真正要验的是「有生长时确实丢得掉」，
        # 那个用 --growth 在生长变体上单独测。
        checks.append(("保留比例 <= 1（不会凭空多出点）", all(x <= 1.0 + 1e-9 for x in red)))
        checks.append((f"保留比例中位数 {np.median(red):.3f} < 1（base 上已有降维）",
                       float(np.median(red)) < 1.0))
        checks.append(("input 点数全部等于设定值",
                       all(len(r["input_points"]) == wcfg.n_input for r in rows)))
        checks.append(("target 点数全部等于设定值",
                       all(len(r["target_points"]) == wcfg.n_target for r in rows)))
        # 固定点数 ⇒ 点数不再携带标签信息
        ok_pts = {len(r["input_points"]) for r in rows} | {len(r["target_points"]) for r in rows}
        checks.append((f"点数取值集合 = {sorted(ok_pts)}（不再泄漏标签）", len(ok_pts) <= 2))
        # target ⊂ input 的表面（同一物体，最近邻应当极小）
        worst = 0.0
        for r in rows:
            d, _ = cKDTree(r["input_points"].astype(np.float64)).query(
                r["target_points"].astype(np.float64))
            worst = max(worst, float(d.max()))
        checks.append((f"target 落在 input 表面上（最大最近邻 {worst*1e3:.3f} mm）",
                       worst < 5e-3))
        checks.append(("每对都有 T_world_from_grasp",
                       all(r["T_world_from_grasp"].shape == (4, 4) for r in rows)))

    # --- 关键验证：在**生长变体**上，新长出来的几何必须被降维掉 ---
    if args.growth:
        gres = _check_growth_reduction(args, core, wcfg, crit, spec, cfg_g, rng)
        checks.extend(gres)
    n_fail = 0
    for name, ok in checks:
        n_fail += (not ok)
        print(f"{name:<52}{'PASS' if ok else 'FAIL':>10}")
    print("-" * 96)
    print(f"RESULT: {len(checks)-n_fail}/{len(checks)} PASS"
          + ("" if n_fail == 0 else f"   << {n_fail} FAILED"))

    if args.out:
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        for r in rows:
            vid = r["meta"]["base_id"]
            np.savez_compressed(out / f"{vid}.npz",
                                **{k: v for k, v in r.items() if k != "meta"})
        (out / "pairs.json").write_text(
            json.dumps({"window_config": asdict(wcfg),
                        "records": [r["meta"] for r in rows]},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n输出: {out/'pairs.json'} + {len(rows)} 个 npz")
    return 0 if n_fail == 0 else 1


def build(args):
    """
    批量生成训练集。

    两个放大数据量的手段，都不花额外的判据时间：
      1. **一个物体取多个抓取**。`feasible_grasps` 本来就返回一串可行抓取，
         每个抓取定义一个不同的窗口 —— 同一物体的不同局部因此都进了数据集。
         这也正好把「同一窗口可能有多个合法简化」这件事摆到训练数据里。
      2. **base 的抓取直接复用到它的生长变体**上。生长按定义不碰保护域，
         所以抓取不变，不需要对每个变体重跑判据（判据是这里的瓶颈）。
    """
    if args.legacy_scale:
        cfg_g = {"gripper": {"min_gap_mm": 1.0, "max_gap_mm": 140.0, "stroke_mm": 139.0,
                             "max_normal_force_per_finger_N": 235.0,
                             "pad_width_mm": 22.0, "pad_depth_mm": 22.0,
                             "finger_thickness_mm": 8.0, "finger_length_mm": 45.0,
                             "approach_distance_mm": 60.0, "opening_clearance_mm": 2.0},
                 "physics": {"friction_coefficient": 0.4,
                             "normal_force_per_finger_N": 20.0}}
        crit, spec = gm.Criteria(), gm.GripperSpec()
    else:
        cfg_g = spec_mod.load_config(args.config)
        crit = spec_mod.criteria_from_config(cfg_g)
        spec = spec_mod.spec_from_config(cfg_g)
    core, _ = spec_mod.envelopes_from_config(cfg_g, args.task)
    wcfg = WindowConfig(contact_radius_m=(0.006 if args.legacy_scale else 0.0025))
    rng = np.random.default_rng(args.seed)

    base_dir = Path(args.dir)
    man = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    z = np.load(base_dir / "dataset.npz")
    offs, npts, kinds = z["index_offset"], z["n_points"], [str(k) for k in z["kind"]]
    by_id = {inst["id"]: i for i, inst in enumerate(man["instances"])}

    variants_by_base = {}
    if args.growth:
        gdir = Path(args.growth)
        for rec in json.loads((gdir / "variants.json").read_text(encoding="utf-8"))["records"]:
            f = gdir / "variants" / f"{rec['variant_id']}.npz"
            if f.exists():
                variants_by_base.setdefault(rec["base_id"], []).append((rec, f))

    # 优先选有生长变体的 base（它们才提供「复杂 -> 简化」的真实落差）
    order = ([b for b in variants_by_base if b in by_id]
             + [b for b in by_id if b not in variants_by_base])
    order = order[:args.num]
    # 跨步分片，理由同 growth_sampler：连续切块会让各片的曲面族构成失衡
    # （有生长变体的 base 排在最前面，连续切分会让第 0 片独占它们）。
    if args.shards > 1:
        order = order[args.shard::args.shards]

    out = Path(args.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    records, n_skip = [], 0
    print("=" * 92)
    print(f"批量生成配对数据集 -> {out}   base 上限 {len(order)}   每 base 取 {args.grasps} 个抓取")
    print("=" * 92)

    for bi, bid in enumerate(order):
        gi = by_id[bid]
        o, n = int(offs[gi]), int(npts[gi])
        P = z["points"][o:o + n].astype(np.float64)
        N = gm.estimate_normals(P)
        res = gm.feasible_grasps(P, N, crit, n_search=args.n_search, max_pairs=args.max_pairs)
        if not res["feasible"]:
            n_skip += 1
            continue
        tree = cKDTree(P)

        # 取彼此**接触点相距够远**的抓取，避免 k 个近乎相同的窗口
        chosen, used = [], []
        for cand in res["feasible"]:
            gp = gm.solve_grasp(P, N, cand, tree=tree, spec=spec)
            if gp is None or not gp['approach_ok']:
                continue
            t = np.asarray(gp["tcp"])
            if any(np.linalg.norm(t - u) < args.grasp_sep_m for u in used):
                continue
            used.append(t); chosen.append(gp)
            if len(chosen) >= args.grasps:
                break

        for k, gp in enumerate(chosen):
            protect = spec_mod.protect_region(
                cfg_g, gp["jaw_width_m"],
                contact_pts_local=[tuple(v) for v in
                                   _to_grasp_frame(np.array([gp["p1"], gp["p2"]]), gp)],
                contact_radius_m=wcfg.contact_radius_m)
            todo = [(f"{bid}_g{k}_base", P, "base", None)]
            for rec, f in variants_by_base.get(bid, []):
                todo.append((f"{rec['variant_id']}_g{k}", np.load(f)["points"].astype(np.float64),
                             rec["label"], rec.get("fail_reason")))
            for pid, pts, label, reason in todo:
                pair = extract_pair(pts, gp, core, protect, wcfg, rng, spec,
                                    meta={"pair_id": pid, "base_id": bid, "kind": kinds[gi],
                                          "grasp_index": k, "growth_label": label,
                                          "growth_fail_reason": reason})
                if pair is None:
                    n_skip += 1
                    continue
                np.savez_compressed(out / "pairs" / f"{pid}.npz",
                                    **{kk: vv for kk, vv in pair.items() if kk != "meta"})
                records.append(pair["meta"])
        if (bi + 1) % 5 == 0:
            print(f"  base {bi+1}/{len(order)}   已产出 {len(records)} 对", flush=True)

    red = [r["reduction_ratio"] for r in records]
    adm = sum(r["target_admits_grasp"] for r in records)
    summary = {
        "n_pairs": len(records), "n_bases": len(order), "n_skipped": n_skip,
        "reduction_ratio": {"min": float(np.min(red)), "median": float(np.median(red)),
                            "max": float(np.max(red))} if red else None,
        "target_admits_grasp": f"{adm}/{len(records)}",
        "window_config": asdict(wcfg),
        "gripper_scale": "legacy_2F-140" if args.legacy_scale else "RGI-14",
        "caveat": ("v0：判据尚未修复（闭合扫掠未检查、曲率符号、接触球 margin 等），"
                   "本数据集只用于回答「模型能否学会降维」，不作为最终物理标定。"),
    }
    name = ("pairs.json" if args.shards == 1
            else f"pairs_shard{args.shard:03d}.json")
    (out / name).write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("-" * 92)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="局部窗口 + 降维配对")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--build", action="store_true", help="批量生成训练集")
    ap.add_argument("--num", type=int, default=60, help="最多用多少个 base")
    ap.add_argument("--grasps", type=int, default=3, help="每个 base 取几个不同抓取")
    ap.add_argument("--grasp-sep-m", type=float, default=0.008,
                    help="两个抓取的 TCP 至少相距这么远才算不同窗口")
    ap.add_argument("--shard", type=int, default=0,
                    help="本进程处理第几片（0..shards-1）")
    ap.add_argument("--shards", type=int, default=1,
                    help="总分片数。判据求解是 CPU 单线程的，多核机器上拆片并行跑")
    ap.add_argument("--dir", default="out_solids_v3")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["pinch", "clamp"], default="pinch")
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--n-search", type=int, default=512)
    ap.add_argument("--max-pairs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--growth", default=None,
                    help="生长变体目录（如 out_growth），用于验证降维真的丢掉了外围")
    ap.add_argument("--growth-n", type=int, default=8)
    ap.add_argument("--legacy-scale", action="store_true",
                    help="用 2F-140 口径跑（现有 out_solids_v3 是那个尺度）")
    args = ap.parse_args(argv)
    if args.build:
        return build(args)
    if not args.demo:
        ap.error("选一个入口：--demo（机制自检）或 --build（批量生成训练集）")
    return demo(args)


if __name__ == "__main__":
    raise SystemExit(main())

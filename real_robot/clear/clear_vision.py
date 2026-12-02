# -*- coding: utf-8 -*-
"""清桌用的常驻视觉进程：与 grasp_single 调用的 `camtest.py --scene single --emit` 同一套计算（直接调用 camtest 的函数），
区别只在"常驻"：
  * 网络 + 解析器只加载、预热一次（camtest 每次约 2.4 s）；Python/torch 只导入一次；
  * 相机一直开着，每次只取最新的 capture.frames 帧（camtest 每次开相机 + 丢 warmup_frames 帧约 1.4 s）；
  * TSDF 融合用常驻的 isaac 进程（tsdf_server.py，同一个 fuse_depth；省掉每次起进程 + 导入 open3d 约 2-3 s）；
  * 存图、summary、raw.npz、耗时日志放到后台线程，结果先回给机械臂进程。
每次的中间结果目录和文件与 camtest 相同（runs/<时间>_<tag>/）。

协议（标准输入 / 标准输出，每行一个 JSON；camtest 的打印都转到标准错误 = 日志文件）：
  启动完成：{"event": "ready", "K": 彩色内参, "crop_polygon_px": 工作区}
  请求：    {"id": n, "cmd": "perceive", "tag": "...", "frame": 可选（保存的照片目录，离线回放）}
  回复：    {"id": n, "event": "captured"}               拍完（机械臂此后可以进入画面）
            {"id": n, "event": "result", "ok": true, "emit": {...grasp_single 的 emit...}, "n_objects": k, "timing": {...}}
            {"id": n, "event": "result", "ok": false, "error": "..."}
  {"cmd": "quit"} 退出。
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

# 协议走原来的标准输出；之后所有 print（camtest 的报告等）都进标准错误
PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

import camtest as C  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402


_SINGLE_LARGEST = C.single_object


def single_object_clear(Q, g):
    """清桌：桌上有多个物体时，不取"点数最多的一块"（单物体模式，isaac follow.find_target 的 largest），
    而按 camtest 杂乱模式的"最好抓"规则（rank_objects，isaac simpipe 两条规则）在各块里挑：
      0. 碎块（点数 < min_points 或顶高 < ordering.min_top_mm）和最窄方向 > ordering.max_gap_mm（夹爪容不下）的放最后；
      1. 到最近别的块的水平间隙分三档：>= free_mm 空旷、>= partly_mm 半空、其余挤着；
      2. 同档里顶高高的先。
    分块、膨胀、tall_limit（机械臂）、返回格式都与 single_object 相同，只有挑哪一块不同；只有一块时结果与 single_object 相同。"""
    if g.get("pick") != "best":
        return _SINGLE_LARGEST(Q, g)
    from scipy import ndimage
    from scipy.spatial import cKDTree
    r = g["_ordering"]
    cell = g.get("cell_mm", 4) / 1000.0
    zmin, zmax = g.get("min_height_mm", 8) / 1000.0, g.get("max_height_mm", 250) / 1000.0
    dil = int(g.get("dilate", 3))
    sel = (Q[:, 2] > zmin) & (Q[:, 2] < zmax)
    if sel.sum() < g.get("min_points", 80):
        return None
    xy, zs = Q[sel][:, :2], Q[sel][:, 2]
    lo = xy.min(0) - (dil + 1) * cell
    ij = np.floor((xy - lo) / cell).astype(int)
    shape = ij.max(0) + dil + 2
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    S = np.ones((3, 3))
    # 2026-11-17 清桌：单物体的膨胀 3 格（12 mm）会把相距 2-3 cm 的几个物体并成一块，并块后别的物体的点还会被当成
    # "深度拖尾"从规划点云里删掉。这里先用 fine_dilate 格（默认 1 格 = 4 mm，只补同一物体内部的小空洞）分块；
    # 不够 min_points 的碎块（深色物体的深度空洞造成）归到 dilate 格以内最近的大块，再远的当噪点不要。
    fd = int(g.get("fine_dilate", 1))
    fine = ndimage.binary_dilation(occ, structure=S, iterations=fd) if fd > 0 else occ
    cl, n = ndimage.label(fine, structure=S)
    pl = cl[ij[:, 0], ij[:, 1]]
    big = []
    for c in range(1, n + 1):
        m = pl == c
        if m.sum() >= g.get("min_points", 80) and zs[m].max() <= g.get("tall_limit_mm", 150) / 1000.0:
            big.append(c)
    if not big:
        return None
    bigmask = np.isin(cl, big)
    dist, (ii, jj) = ndimage.distance_transform_edt(~bigmask, return_indices=True)
    near = cl[ii, jj]                                       # 每格最近的大块编号
    owner = np.where(np.isin(pl, big), pl, np.where(dist[ij[:, 0], ij[:, 1]] <= dil, near[ij[:, 0], ij[:, 1]], 0))
    pl = owner                                               # 点 -> 所属物体（0 = 噪点）
    rng = np.random.default_rng(0)

    def rank(lab, ids):
        """camtest rank_objects 的规则（够窄、够实 -> 间隙三档 -> 顶高）。lab：每个点的块号。"""
        pieces, cand = [], []
        for c in ids:
            m = lab == c
            k, top = int(m.sum()), float(zs[m].max())
            pieces.append(dict(id=int(c), points=k, top_mm=round(top * 1000, 1)))
            q = xy[m]
            cq = q - q.mean(0)
            ev = np.linalg.eigh(cq.T @ cq / max(1, len(cq) - 1))[1][:, 0]
            proj = cq @ ev
            sub = q[rng.choice(len(q), min(len(q), r["max_pts"]), replace=False)]
            cand.append(dict(c=c, n=k, top=top, minor_mm=float((np.percentile(proj, 98) - np.percentile(proj, 2)) * 1000), sub=sub))
        for i, o in enumerate(cand):
            others = [x["sub"] for j, x in enumerate(cand) if j != i]
            o["clear_mm"] = float(cKDTree(np.vstack(others)).query(o["sub"])[0].min() * 1000) if others else 1000.0
            fits, solid = o["minor_mm"] <= r["max_gap_mm"], o["top"] * 1000 >= r["min_top_mm"]
            space = 2 if o["clear_mm"] >= r["free_mm"] else 1 if o["clear_mm"] >= r["partly_mm"] else 0
            o["key"] = (not (fits and solid), -space, -o["top"])
        cand.sort(key=lambda o: o["key"])
        for p in pieces:
            x = next(o for o in cand if o["c"] == p["id"])
            p.update(minor_mm=round(x["minor_mm"], 1), clearance_mm=round(x["clear_mm"], 1), order=cand.index(x) + 1)
        return cand, pieces

    # 先按单物体原样分块（膨胀 dilate 格）。没有"一块里并了两个以上物体"时，完全按单物体处理：
    # 只有一块 -> 直接调用原 single_object（结果与 grasp_single 逐项相同）；多块 -> 只是改为按"最好抓"挑哪一块，
    # 挑中的块（占地格子）与单物体的格式完全相同。只有并块时才用上面的细分块（物体分开、别的物体留作障碍）。
    coarse = ndimage.binary_dilation(occ, structure=S, iterations=dil) if dil > 0 else occ
    ccl, cn = ndimage.label(coarse, structure=S)
    cpl = ccl[ij[:, 0], ij[:, 1]]
    cvalid = [c for c in range(1, cn + 1) if (cpl == c).sum() >= g.get("min_points", 80)
              and zs[cpl == c].max() <= g.get("tall_limit_mm", 150) / 1000.0]
    merged = any(len(set(pl[(cpl == c) & np.isin(pl, big)].tolist())) >= 2 for c in cvalid)
    if not merged:
        if len(cvalid) <= 1:
            res = _SINGLE_LARGEST(Q, g)
            if res is not None:
                res["pieces"] = [dict(p, note="单块：与单物体相同") for p in res["pieces"]]
            return res
        cand, pieces = rank(cpl, cvalid)
        best = cand[0]["c"]
        cells = ij[cpl == best]
        centre = lo + (cells.min(0) + cells.max(0) + 1) / 2.0 * cell
        return dict(lo=lo, cell=cell, grid=ccl == best, centre=centre, n_points=int((cpl == best).sum()),
                    label_min=g.get("label_min_mm", 3) / 1000.0, pieces=pieces)
    cand, pieces = rank(pl, big)
    if not cand:
        return None
    best = cand[0]["c"]
    for p in pieces:
        p["note"] = "并块后细分"
    cells = ij[pl == best]
    centre = lo + (cells.min(0) + cells.max(0) + 1) / 2.0 * cell
    # 目标占地 = 目标的格子膨胀 dilate 格（与单物体相同，贴近桌面的边也算目标），但扣掉别的物体的格子（再膨胀 1 格）：
    # 别的物体的点不进目标标签，也不会被当成目标的深度拖尾删掉，留在点云里当障碍。
    tg = np.zeros(shape, bool)
    tg[cells[:, 0], cells[:, 1]] = True
    tg = ndimage.binary_dilation(tg, structure=S, iterations=dil) if dil > 0 else tg
    oc = ij[(pl != best) & (pl > 0)]
    if len(oc):
        og = np.zeros(shape, bool)
        og[oc[:, 0], oc[:, 1]] = True
        tg &= ~ndimage.binary_dilation(og, structure=S, iterations=1)
    return dict(lo=lo, cell=cell, grid=tg, centre=centre, n_points=int((pl == best).sum()),
                label_min=g.get("label_min_mm", 3) / 1000.0, pieces=pieces)


# 2026-11-17 用户：清桌的图像处理与单物体完全相同（算法不依赖分割，单物体程序一次次跑就能清桌）。
# 不再替换 camtest.single_object；single_object_clear 保留在文件里但不使用。


def send(**kw):
    PROTO.write(json.dumps(kw, default=float) + "\n")
    PROTO.flush()


def load_cfg(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg["scene"] = "single"
    C._deep_update(cfg, (cfg.get("scene_overrides") or {}).get("single") or {})
    cfg["vendor_used"] = str(C.VENDOR)
    sg = cfg["segmentation"].setdefault("single", {})
    sg["method"] = "clear_xy"
    sg["dilate"] = int(cfg.get("clear_dilate", 1))
    sg["min_cell_points"] = int(cfg.get("clear_min_cell_points", 4))
    sg["empty_table"] = "empty_table_xy.npz"
    sg.setdefault("colour_edge", {})["enabled"] = False
    sg["drop_smear"] = False
    sg["_ordering"] = cfg["ordering"]
    sg["min_area_cm2"] = float(cfg.get("clear_min_area_cm2", 6.0))                       # 挑块：先空旷、再小的（single_object_xy）
    # 23:0x 用户：去掉"指垫在目标上"，改为把找抓取的方格变小，就看不到别处的物体。用 camtest 自带的 roi_mode
    # target_bbox：提案只在"目标物体外接框 + roi_pad_mm（40 mm）"里找（不是固定的小方格，长物体不会被截掉一截）；
    # 夹爪扫掠碰撞检查仍在 ±105 mm 窗口里做。
    cfg["planner"]["roi_mode"] = str(cfg.get("clear_roi_mode", "target_bbox"))
    return cfg


@lru_cache(maxsize=1)
def empty_table(path):
    """固定工作区的空桌高度上界（米），4 mm 格，取两次空桌实测及相邻格的最大值。"""
    with np.load(path) as z:
        return float(z["cell"]), z["lo"], z["height_m"], z["crop"]


def table_relief(Q, reference, g):
    """按本次拟合的桌面坐标查空桌起伏。没有参考值的格子只接受原来的高点。"""
    q = Q.reshape(-1, 3).copy()
    fallback = max(0, g.get("min_height_mm", 8) - g.get("label_min_mm", 3)) / 1000.0
    if reference is None:
        q[:, 2] -= fallback
        return q.reshape(Q.shape)
    cell, lo, heights, _ = reference
    ij = np.floor(q[:, :2] / cell).astype(int) - lo
    inside = (ij >= 0).all(1) & (ij < heights.shape).all(1)
    floor = np.full(len(q), -np.inf)
    floor[inside] = heights[ij[inside, 0], ij[inside, 1]]
    missing = ~np.isfinite(floor)
    floor[missing] = fallback
    q[:, 2] -= floor
    return q.reshape(Q.shape)


def single_object_xy(Q, g):
    """从扣除局部空桌高度的点云按 XY 分块，只有含足够可靠高点的块可作为目标。"""
    k_min = int(g.get("min_cell_points", 4))
    from scipy import ndimage
    cell = g.get("cell_mm", 4) / 1000.0
    zmin, zmax = g.get("min_height_mm", 8) / 1000.0, g.get("max_height_mm", 250) / 1000.0
    dil = int(g.get("dilate", 3))
    edge_min = g.get("label_min_mm", 3) / 1000.0
    sel = (Q[:, 2] > edge_min) & (Q[:, 2] < zmax)
    xy, zs = Q[sel, :2], Q[sel, 2]
    high = zs > zmin
    if high.sum() < g.get("min_points", 80):
        return None
    lo = np.floor(xy.min(0) / cell) * cell - (dil + 1) * cell
    ij = np.floor((xy - lo) / cell).astype(int)
    shape = ij.max(0) + dil + 2
    cnt = np.zeros(shape, int)
    np.add.at(cnt, (ij[:, 0], ij[:, 1]), 1)
    grid = cnt >= k_min
    structure = np.ones((3, 3), bool)
    if dil > 0:
        # 深度缺测的小缝可以接上。已有足够空桌回波的格子保持断开。
        ground = Q[Q[:, 2] <= edge_min, :2]
        ground_ij = np.floor((ground - lo) / cell).astype(int)
        inside = (ground_ij >= 0).all(1) & (ground_ij < shape).all(1)
        ground_count = np.zeros(shape, int)
        np.add.at(ground_count, tuple(ground_ij[inside].T), 1)
        closed = ndimage.binary_closing(grid, structure=structure, iterations=dil)
        grid |= closed & (ground_count < k_min)
    cl, n = ndimage.label(grid, structure=structure)
    pl = cl[ij[:, 0], ij[:, 1]]
    from scipy.spatial import cKDTree
    pieces, cand = [], []
    for c in range(1, n + 1):
        m = pl == c
        k, top = int(m.sum()), float(zs[m].max()) if m.any() else 0.0
        pieces.append(dict(id=c, points=k, top_mm=round(top * 1000, 1)))
        if np.count_nonzero(m & high) < g.get("min_points", 80) or top > g.get("tall_limit_mm", 150) / 1000.0:
            continue
        cc = np.unique(ij[m], axis=0)                          # 这块占用的格子
        cand.append(dict(c=c, n=k, top=top, cells=cc, area_mm2=float(len(cc)) * (cell * 1000) ** 2))
    if not cand:
        return None
    # 23:1x 用户：先抓周边有缝隙的、比较小的。到最近别的块的俯视间隙（格子中心距离 - 1 格）分三档：
    # >= ordering.free_mm 空旷、>= partly_mm 半空、其余挤着（camtest rank_objects 同样的分档）；同档里俯视面积小的先。
    od = g.get("_ordering") or {"free_mm": 30, "partly_mm": 15}
    for o in cand:
        others = [x["cells"] for x in cand if x is not o]
        if others:
            dmin = cKDTree(np.vstack(others)).query(o["cells"])[0].min()
            o["gap_mm"] = max(0.0, (float(dmin) - 1.0) * cell * 1000)
        else:
            o["gap_mm"] = 999.0
        o["space"] = 2 if o["gap_mm"] >= od["free_mm"] else 1 if o["gap_mm"] >= od["partly_mm"] else 0
    # 顶高 < ordering.min_top_mm（10 mm）的块（桌面起伏、碎块）放最后，免得"又小又空旷"的碎片排第一
    # 23:1x：太小的块（俯视面积 < clear_min_area_cm2，默认 6 cm²）也当碎块放最后——23:13 s09/s10 排第一的是一块 3.7 cm²、
    # 离别的块 168 mm 的碎片，分不出物体，程序把它当成"桌面空了"停下。
    amin = float(g.get("min_area_cm2", 6.0)) * 100
    cand.sort(key=lambda o: (o["top"] * 1000 < float(od.get("min_top_mm", 10)) or o["area_mm2"] < amin,
                             -o["space"], o["area_mm2"]))
    for i, o in enumerate(cand):
        p = next(p for p in pieces if p["id"] == o["c"])
        p.update(gap_mm=round(o["gap_mm"], 1), area_cm2=round(o["area_mm2"] / 100, 1), order=i + 1)
    # O1、O2……就是这次拍照里原有的挑块顺序；整张格网只标一次。
    by_order = np.zeros(n + 1, np.int32)
    for order, obj in enumerate(cand, 1):
        by_order[obj["c"]] = order
    return dict(lo=lo, cell=cell, grid=by_order[cl], label_min=edge_min, pieces=pieces)


def clear_xy_labels(Qk, Qall, keep, cfg, *, uvk=None, camera_z=None, depth=None):
    g = cfg["segmentation"]["single"]
    ref = empty_table(Path(__file__).with_name(g["empty_table"]))
    if not np.array_equal(ref[3], cfg["crop_polygon_used"]):
        ref = None  # 工作区改变时只用高出本帧桌面 min_height 的点
    q = table_relief(Qk, ref, g)
    s = single_object_xy(q, g)
    labels = np.zeros(keep.shape, np.int32)
    points = np.zeros(len(q), np.int32)
    boundary = "空桌深度参考 + XY 连通块" if ref is not None else "工作区已变更，仅用高点 XY 连通块"
    info = dict(pieces=None if s is None else s["pieces"], boundary=boundary, smear_dropped=0)
    if s is not None:
        upper = g.get("max_height_mm", 250) / 1000.0
        points[:] = C.in_footprint(q, s)
        points[q[:, 2] >= upper] = 0
        pixels = table_relief(Qall[keep], ref, g)
        mask = C.in_footprint(pixels, s)
        mask[pixels[:, 2] >= upper] = 0
        labels[keep] = mask
        # 对齐深度漏掉的表面可由融合点补回，只画当前像素最前面且未被实测深度遮挡的目标点。
        if uvk is not None:
            u, v = uvk.T
            front_z = np.full(depth.shape, np.inf)
            np.minimum.at(front_z, (v, u), camera_z)
            tolerance = cfg["table"]["inlier_mm"] / 1000.0
            visible = (points > 0) & keep[v, u] & (camera_z == front_z[v, u]) & (camera_z <= depth[v, u] + tolerance)
            labels[v[visible], u[visible]] = points[visible]
        info.update(seed_pixels=int(((mask > 0) & (pixels[:, 2] > g.get("min_height_mm", 8) / 1000.0)).sum()),
                    mask_pixels=int(np.count_nonzero(labels)))
    return labels, points, info


# ---------------------------------------------------------------------------- 常驻相机
class Camera:
    """camtest.capture 的同一套逐帧处理，只是管线常开：每次先丢掉缓冲里的旧帧，再取 frames 帧。"""

    def __init__(self, c):
        import pyrealsense2 as rs
        self.rs, self.c = rs, c
        self.pipe, cf = rs.pipeline(), rs.config()
        cf.enable_stream(rs.stream.depth, c.get("depth_width", c["width"]), c.get("depth_height", c["height"]), rs.format.z16, c["fps"])
        cf.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.bgr8, c["fps"])
        self.prof = self.pipe.start(cf)
        self.dev = self.prof.get_device()
        self.scale = self.dev.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        for _ in range(c["warmup_frames"]):                 # 只在启动时等自动曝光稳定一次
            self.pipe.wait_for_frames()

    def grab(self):
        rs, c, scale = self.rs, self.c, self.scale
        while self.pipe.poll_for_frames():                   # 丢掉请求之前缓冲的帧（机械臂可能还在画面里时拍的）
            pass
        for _ in range(int(c.get("fresh_skip_frames", 2))):  # 再丢 2 帧：保证全部是请求之后曝光的
            self.pipe.wait_for_frames()
        depths, color, intr, native, raws = [], None, None, None, []
        for _ in range(c["frames"]):
            fs = self.pipe.wait_for_frames()
            dn = fs.get_depth_frame()
            fr = self.align.process(fs)
            df, cf = fr.get_depth_frame(), fr.get_color_frame()
            if not df or not cf or not dn:
                continue
            depths.append(np.asanyarray(df.get_data()).copy())
            color = np.asanyarray(cf.get_data()).copy()
            intr = cf.profile.as_video_stream_profile().intrinsics
            if c.get("native_depth"):
                raws.append(np.asanyarray(dn.get_data()).copy())
                di = dn.profile.as_video_stream_profile().intrinsics
                ex = dn.profile.get_extrinsics_to(cf.profile)
                native = dict(depth=np.asanyarray(dn.get_data()).astype(np.float32) * scale,
                              K=dict(fx=di.fx, fy=di.fy, cx=di.ppx, cy=di.ppy, width=di.width, height=di.height),
                              R_d2c=np.asarray(ex.rotation, float).reshape(3, 3).T.tolist(),
                              t_d2c=np.asarray(ex.translation, float).tolist())
        info = dict(name=self.dev.get_info(rs.camera_info.name), serial=self.dev.get_info(rs.camera_info.serial_number))
        D = np.stack(depths).astype(np.float32)
        D[D == 0] = np.nan
        good = np.isfinite(D).mean(0) >= 0.5
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.where(good, np.nanmedian(D, 0), 0.0) * scale
        K = dict(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy, width=intr.width, height=intr.height,
                 depth_scale=scale, n_frames=len(depths), **info)
        if native is not None and raws:
            native["raws"] = np.stack(raws)
            native["depth_scale"] = float(scale)
        return color, depth.astype(np.float32), K, native

    def close(self):
        try:
            self.pipe.stop()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------- 常驻 TSDF
class TSDF:
    def __init__(self, fu):
        self.p = subprocess.Popen([fu.get("python", os.environ.get("TASKGEO_TSDF_PYTHON", sys.executable)), str(Path(__file__).with_name("tsdf_server.py")),
                                   fu.get("isaac_src", os.environ.get("TASKGEO_TSDF_SOURCE", ""))],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "ready":
            raise RuntimeError("TSDF 常驻进程启动失败：%s" % line)
        self.tmp = Path(tempfile.mkdtemp(prefix="clear_tsdf_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))

    def fuse(self, native, R_ct, O, R_d2c, t_d2c, fu):
        """与 camtest.tsdf_fuse 相同的输入（T、内参、参数逐项相同），只是交给常驻进程。"""
        T = np.eye(4)
        T[:3, :3] = R_ct.T @ R_d2c
        T[:3, 3] = R_ct.T @ (t_d2c - O)
        K = native["K"]
        intr = dict(width=int(K["width"]), height=int(K["height"]), fx=K["fx"], fy=K["fy"], ppx=K["cx"], ppy=K["cy"], coeffs=[0.0] * 5)
        cfgf = dict(voxel_m=fu.get("voxel_m", 0.001), sdf_trunc_m=fu.get("sdf_trunc_m", 0.004), depth_min_m=fu.get("depth_min_m", 0.15),
                    depth_max_m=fu.get("depth_max_m", 1.2), fuse_roi_workspace_m=fu.get("roi_table_m"))
        inp, outp = self.tmp / "in.npz", self.tmp / "out.npy"
        np.savez(inp, depth=native["raws"], scale=native["depth_scale"], T=T, intr=json.dumps(intr), cfg=json.dumps(cfgf))
        self.p.stdin.write("%s %s\n" % (inp, outp))
        self.p.stdin.flush()
        r = self.p.stdout.readline().strip()
        if not r.startswith("ok"):
            raise RuntimeError("TSDF 融合失败：%s" % r[-800:])
        return np.load(outp)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.p.kill()


# ---------------------------------------------------------------------------- 一次感知 + 规划
SAVE_Q = queue.Queue()


def saver():
    while True:
        job = SAVE_Q.get()
        if job is None:
            return
        try:
            job()
        except Exception:  # noqa: BLE001
            print("后台存图出错：\n" + traceback.format_exc(), flush=True)


def process(req, cfg_path, cam):
    """camtest.main() 第 1–7 步原样（同样的函数、同样的顺序），去掉 argparse；存图等放后台。"""
    cfg = load_cfg(cfg_path)
    tag = req.get("tag") or "clear"
    run_id = time.strftime("%Y%m%d_%H%M%S") + "_" + tag
    out = C.RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    T = C.Timer()
    t_all = time.perf_counter()
    with T("capture"):
        if req.get("frame"):
            color, depth, K = C.load_frame(req["frame"])
            native = C.load_native(req["frame"]) if cfg["capture"].get("native_depth") else None
            source = str(Path(req["frame"]).resolve())
        else:
            color, depth, K, native = cam.grab()
            source = "camera"
    send(id=req["id"], event="captured", t=time.time())
    input_sha = hashlib.sha256(np.round(depth * 1000).astype(np.uint16).tobytes() + color.tobytes()).hexdigest()[:10]

    f = C.perceive_single(color, depth, K, cfg, T, native, xy_segment=clear_xy_labels)
    with T("ordering"):
        ranked = f["objs"]  # perceive_single 按 XY 块编号返回，编号就是挑块顺序。
    with T("model_load"):
        planner, ES, G = C.get_planner(cfg)
    frame_dir, frame_name = out, run_id
    capture_timer, capture_start = T, t_all

    def plan_piece(request_id, index, o):
        T = capture_timer if index == 0 else C.Timer()
        t_all = capture_start if index == 0 else time.perf_counter()
        run_id, out = frame_name, frame_dir
        if index:
            run_id = "%s_O%d" % (frame_name, o["id"])
            out = frame_dir / ("O%d" % o["id"])
            out.mkdir()
        planned, results = [], []
        if o is not None:
            t_obj = time.perf_counter()
            # 保留整帧点云作障碍；归属筛选与原来每次只标当前目标时一致。
            target_labels = np.where(f["Lk"] == o["id"], o["id"], 0).astype(np.int32)
            r = C.plan_object(o, f["Qk"], target_labels, f["R_ct"], f["O"], K, cfg, planner, ES, G, T,
                              cam=f.get("cam"), target_grasp_only=True)
            r["object_total_s"] = round(time.perf_counter() - t_obj, 3)
            planned.append(o)
            results.append(r)
        t_pipe = time.perf_counter() - t_all
        emit_path = out / "emit.json"
        C.emit_rows(emit_path, out, run_id, f["n"], f["d"], planned, results, cfg)
        emit = json.loads(emit_path.read_text(encoding="utf-8"))
        emit["target_prefilter"] = [
            dict(object=o["id"], proposed=r["n_proposed"] or 0, kept=r["n_proposals_on_target"])
            for o, r in zip(planned, results)
        ]
        if req.get("width_max"):
            # 2026-11-17 22:5x 用户：不加整套包检查（它的宽度下限 7 mm 会把薄物体的候选去掉），只去掉宽度超过夹爪可执行
            # 上限的候选（selection.width_range_mm 的上限，75 mm）。22:53 s05 执行了宽 75.2 mm 的候选，张不开、夹在两物体之间。
            wmax = float((cfg["selection"].get("width_range_mm") or [0, 75])[1])
            n0 = len(emit["rows"])
            emit["rows"] = [r for r in emit["rows"] if float(r["jaw_width_mm"]) <= wmax]
            emit["width_check"] = dict(max_mm=wmax, kept=len(emit["rows"]), dropped=n0 - len(emit["rows"]))
        if req.get("pads_on_target") and emit.get("object") is not None:
            # 2026-11-17 用户：清桌只留两个指垫都在目标物体上的候选（attribution = "O<目标>"；"-"、"O1/-"、跨物体的都不要）
            want = "O%s" % emit["object"]
            n0 = len(emit["rows"])
            emit["rows"] = [r for r in emit["rows"] if r.get("attribution") == want]
            emit["pads_check"] = dict(kept=len(emit["rows"]), dropped=n0 - len(emit["rows"]))
        tab = req.get("table_check")
        if tab:
            # 清桌：所有手指（和夹爪本体）在桌面上方。camtest.table_clearance 原样：手指盒按 宽度 + open_margin 张开，
            # 抓取位和预抓取点（沿接近方向后退 pre_mm）两处的全部角点离桌面的最小高度 >= min_mm 才留下。
            R_ct, O = f["R_ct"], f["O"]
            s = dict(table_open_margin_mm=float(tab["open_margin_mm"]), table_pre_mm=float(tab["pre_mm"]))
            kept, dropped = [], []
            for row in emit["rows"]:
                Tc = np.asarray(row["camera_frame"]["T_cam_from_grasp"], float)
                Tt = np.eye(4)
                Tt[:3, :3] = R_ct.T @ Tc[:3, :3]
                Tt[:3, 3] = R_ct.T @ (Tc[:3, 3] - O)
                clr = C.table_clearance(Tt, float(row["jaw_width_mm"]) / 1000, G, s) * 1000
                row["table_clearance_mm"] = round(clr, 1)
                (kept if clr >= float(tab["min_mm"]) else dropped).append(row)
            emit["rows"] = kept
            emit["table_check"] = dict(tab, kept=len(kept), dropped=len(dropped),
                                       worst_dropped_mm=min((r["table_clearance_mm"] for r in dropped), default=None))
        # 复核排序结果的夹持区标签和扫掠，保留网络顺序。
        if emit.get("object") is not None:
            for o_, r_ in zip(planned, results):
                if o_["id"] != emit["object"]:
                    continue
                by_rank = {x["rank"]: x for x in r_["rows"]}
                rows = emit["rows"]
                target_rows = [x for x in rows if by_rank[x["rank"]]["grasped_object"] == o_["id"]]
                emit["rows"] = [x for x in target_rows if by_rank[x["rank"]]["hand_ok"]]
                emit["geometry_check"] = dict(target_dropped=len(rows) - len(target_rows),
                                              sweep_dropped=len(target_rows) - len(emit["rows"]),
                                              kept=len(emit["rows"]))
                # 此时只能标出筛选后排第一的候选，机械臂端随后检查逆解。
                first = emit["rows"][0]["rank"] if emit["rows"] else None
                for x in r_["rows"]:
                    x["chosen"] = x["rank"] == first
                r_["chosen"] = by_rank.get(first)
                break
        emit_path.write_text(json.dumps(emit, indent=1, default=float), encoding="utf-8")
        timing = {k: round(v, 3) for k, v in T.t.items()}
        send(id=request_id, event="result", ok=True, emit=emit, n_objects=len(ranked), run_dir=str(out), timing=timing,
             frame_id=req["id"], object_id=o["id"] if o is not None else None, has_next=index + 1 < len(ranked),
             pipeline_s=round(t_pipe, 3), single=cfg.get("single_info"))

        def save():                                              # camtest.main() 的存盘部分，原样
            Tsv = C.Timer()
            cv2.imwrite(str(out / "00_rgb.png"), color)
            cv2.imwrite(str(out / "depth_mm.png"), np.round(depth * 1000).astype(np.uint16))
            (out / "intrinsics.json").write_text(json.dumps(K, indent=1))
            if native is not None:
                C.save_native(out, native)
            with Tsv("save_images"):
                C.save_images(out, color, depth, K, cfg, f["crop"], f["valid"], f["flyer"], f["edge"], f["keep"], f["h"], f["Qall"],
                              f["labels_img"], planned, results, f["R_ct"], f["O"], G, f["tinfo"], all_objs=ranked)
            (out / "config_used.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
            n, d = f["n"], f["d"]
            summary = dict(run_id=run_id, source=source, input_sha=input_sha, camera=K, table=dict(n=n.tolist(), d=d, **f["tinfo"]),
                           crop=dict(source=f["crop_src"], polygon=cfg["crop_polygon_used"]), scene=cfg["scene"], single=cfg.get("single_info"),
                           n_objects=len(ranked), n_planned=len(planned), flying_filter=cfg["flying_filter"],
                           proposer_fp32=bool(cfg["planner"].get("proposer_fp32")),
                           objects=[dict(id=o["id"], n_pixels=o["n_pixels"], top_mm=round(o["top"] * 1000, 1),
                                         footprint_mm=[round(v * 1000, 1) for v in o["footprint"]],
                                         centre_table_mm=[round(v * 1000, 1) for v in o["centre"]],
                                         **{k: v for k, v in r.items() if k not in ("rows", "planner_raw")})
                                    for o, r in zip(planned, results)],
                           timing_s=dict(timing, **{k: round(v, 3) for k, v in Tsv.t.items()}), pipeline_s=round(t_pipe, 3),
                           resident=dict(process="clear_vision.py", note="常驻：模型、相机、TSDF 进程只启动一次"))
            (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
            np.savez_compressed(out / "raw.npz", R_ct=f["R_ct"], O=f["O"], n=np.asarray(n), d=float(d), crop=f["crop"], valid=f["valid"],
                                flyer=f["flyer"], edge=f["edge"], keep=f["keep"], labels=f["labels_img"].astype(np.int32),
                                Qk=f["Qk"].astype(np.float32), Lk=np.asarray(f["Lk"], np.int32))
            if len(f["Qk"]):
                rgb = np.where((np.asarray(f["Lk"]) > 0)[:, None], [[230, 60, 60]], [[150, 150, 150]]).astype(np.uint8)
                C.write_ply(out / "03b_planner_cloud_table_frame.ply", f["Qk"], rgb)
            C.write_log(run_id, source, input_sha, planned, results, dict(T.t, **Tsv.t), t_pipe)
        SAVE_Q.put(save)

    request_id = req["id"]
    for index, obj in enumerate(ranked or [None]):
        plan_piece(request_id, index, obj)
        request_id = yield  # 只有执行端在本块找不到可行候选时才请求下一块。



def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "camtest_config.json")
    offline = "--offline" in sys.argv
    cfg = load_cfg(cfg_path)
    t0 = time.perf_counter()
    tsdf = TSDF(cfg.get("fusion") or {})
    C.tsdf_fuse = tsdf.fuse                                  # native_cloud 调用的就是模块里的 tsdf_fuse
    C.get_planner(cfg)                                       # 网络加载 + GPU 预热（一次）
    cam = None if offline else Camera(cfg["capture"])
    K = None
    if cam is not None:
        intr = cam.prof.get_stream(cam.rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = dict(fx=intr.fx, fy=intr.fy, cx=intr.ppx, cy=intr.ppy, width=intr.width, height=intr.height)
    threading.Thread(target=saver, daemon=True).start()
    send(event="ready", K=K, crop_polygon_px=cfg["crop_polygon_px"], startup_s=round(time.perf_counter() - t0, 2))
    frame_id, pending = None, None
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            try:
                if req["cmd"] == "perceive":
                    frame_id = req["id"]
                    pending = process(req, cfg_path, cam)
                    next(pending)
                elif req["cmd"] == "next_object" and pending is not None and req["frame_id"] == frame_id:
                    pending.send(req["id"])
                else:
                    raise ValueError("视觉请求与当前帧不匹配")
            except Exception as exc:  # noqa: BLE001
                print(traceback.format_exc(), flush=True)
                send(id=req.get("id"), event="result", ok=False, error="%s: %s" % (type(exc).__name__, exc))
    finally:
        SAVE_Q.put(None)
        if cam is not None:
            cam.close()
        tsdf.close()


if __name__ == "__main__":
    main()

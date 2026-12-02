# -*- coding: utf-8 -*-
"""Camera-only grasp planning and diagnostics. Read a saved frame or acquire RGB-D, crop the workspace, fit the table, segment objects, and rank collision-checked grasps. Outputs include intermediate artifacts and timings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"
FROZEN = VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1"
GRIPPER_JSON = VENDOR / "models" / "gripper_cheap" / "gripper.json"
CKPT = VENDOR / "models" / "gripper_cheap" / "final.pt"
RUNS = HERE / "runs"
LOG = RUNS / "timing_log.tsv"


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _C:
            def __enter__(self):
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _C()


def capture(c):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, c.get("depth_width", c["width"]), c.get("depth_height", c["height"]), rs.format.z16, c["fps"])
    cfg.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.bgr8, c["fps"])
    prof = pipe.start(cfg)
    try:
        dev = prof.get_device()
        scale = dev.first_depth_sensor().get_depth_scale()
        align = rs.align(rs.stream.color)
        for _ in range(c["warmup_frames"]):
            pipe.wait_for_frames()
        depths, color, intr, native, raws = [], None, None, None, []
        for _ in range(c["frames"]):
            fs = pipe.wait_for_frames()
            dn = fs.get_depth_frame()
            fr = align.process(fs)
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
        info = dict(name=dev.get_info(rs.camera_info.name), serial=dev.get_info(rs.camera_info.serial_number))
    finally:
        pipe.stop()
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


def save_native(out, native):
    """Save raw depth and the depth-to-color camera calibration."""
    cv2.imwrite(str(Path(out) / "depth_native_mm.png"), np.round(native["depth"] * 1000).astype(np.uint16))
    (Path(out) / "native_depth.json").write_text(json.dumps({k: v for k, v in native.items() if k not in ("depth", "raws")}, indent=1))
    if native.get("raws") is not None:
        np.savez_compressed(Path(out) / "native_depth_frames.npz", depth=native["raws"], depth_scale_m=native["depth_scale"])


def load_native(d):
    d = Path(d)
    if not (d / "depth_native_mm.png").exists() or not (d / "native_depth.json").exists():
        return None
    native = json.loads((d / "native_depth.json").read_text())
    native["depth"] = cv2.imread(str(d / "depth_native_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    if (d / "native_depth_frames.npz").exists():
        z = np.load(d / "native_depth_frames.npz")
        native["raws"], native["depth_scale"] = z["depth"], float(z["depth_scale_m"])
    return native


def load_frame(d):
    d = Path(d)
    color = cv2.imread(str(d / ("color.png" if (d / "color.png").exists() else "00_rgb.png")))
    depth = cv2.imread(str(d / "depth_mm.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    K = json.loads((d / "intrinsics.json").read_text())
    return color, depth, K


def backproject(depth, K):
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    return np.stack([(u - K["cx"]) * depth / K["fx"], (v - K["cy"]) * depth / K["fy"], depth], -1)


def project(P, K):
    P = np.asarray(P, float)
    return np.stack([K["fx"] * P[..., 0] / P[..., 2] + K["cx"], K["fy"] * P[..., 1] / P[..., 2] + K["cy"]], -1)


def detect_frame(color, f):
    """Find the inner tape boundary by flood-filling from the tape hull center. Return the pixel polygon or None."""
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV).astype(int)
    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (f["blackhat_px"], f["blackhat_px"]))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    line = ((bh > f["blackhat_min"]) & (hsv[..., 1] < f["s_max"])).astype(np.uint8)
    line = cv2.morphologyEx(line, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, 8)
    H, W = line.shape
    cand = sorted([i for i in range(1, n) if st[i, 2] > f["min_frac"] * W and st[i, 3] > f["min_frac"] * H],
                  key=lambda i: -st[i, 2] * st[i, 3])[:6]
    for i in cand:
        tape = (lab == i).astype(np.uint8)
        hull = cv2.convexHull(np.column_stack(np.nonzero(tape)[::-1]).astype(np.int32))
        M = cv2.moments(hull)
        if M["m00"] <= 0:
            continue
        seed = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
        for k in (0, 3, 6, 10):
            wall = cv2.dilate(tape, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) if k else tape
            if wall[seed[1], seed[0]]:
                break
            free = (1 - wall).astype(np.uint8)
            mask = np.zeros((H + 2, W + 2), np.uint8)
            cv2.floodFill(free, mask, seed, 2)
            filled = (free == 2).astype(np.uint8)
            frac = filled.sum() / (H * W)
            if frac > f["max_area_frac"]:
                continue
            if frac < f["min_area_frac"]:
                break
            inside = cv2.dilate(filled, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) & (1 - tape) if k else filled
            cs, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            poly = cv2.convexHull(max(cs, key=cv2.contourArea))
            pts = poly.reshape(-1, 2)
            edge = np.vstack([np.linspace(pts[j], pts[(j + 1) % len(pts)], 40) for j in range(len(pts))]).astype(int)
            near = cv2.dilate(tape, np.ones((2 * k + 9, 2 * k + 9), np.uint8))
            at_border = (edge[:, 0] <= 1) | (edge[:, 0] >= W - 2) | (edge[:, 1] <= 1) | (edge[:, 1] >= H - 2)
            hit = near[np.clip(edge[:, 1], 0, H - 1), np.clip(edge[:, 0], 0, W - 1)] > 0
            if (hit | at_border).mean() < f["min_edge_on_tape"]:
                break
            return cv2.approxPolyDP(poly, 3, True).reshape(-1, 2).tolist()
    return None


def crop_mask(shape, cfg, polygon):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.asarray(polygon, np.int32)], 1)
    e = int(cfg["crop_erode_px"])
    if e > 0:
        m = cv2.erode(m, np.ones((2 * e + 1, 2 * e + 1), np.uint8))
    return m.astype(bool)


def flying_pixels(depth, valid, f):
    """Detect isolated depth outliers with a 5x5 median and transitions with the 3x3 depth range."""
    mm = np.where(valid, np.round(depth * 1000), 0).astype(np.uint16)
    med = cv2.medianBlur(mm, 5).astype(np.float32)
    flyer = valid & (np.abs(mm.astype(np.float32) - med) > f["median_dev_mm"])
    big = np.where(valid, mm, 0).astype(np.float32)
    small = np.where(valid, mm, 65535).astype(np.float32)
    rng_ = cv2.dilate(big, np.ones((3, 3), np.uint8)) - cv2.erode(small, np.ones((3, 3), np.uint8))
    edge = valid & (rng_ > f["edge_range_mm"])
    return flyer, edge


def fit_table(P, t):
    """Fit a reproducible RANSAC plane and refine it over the inliers. The normal points toward the camera."""
    rng = np.random.default_rng(0)
    if len(P) > t["sample"]:
        P = P[rng.choice(len(P), t["sample"], replace=False)]
    thr = t["inlier_mm"] / 1000.0
    best, best_k = None, -1
    for _ in range(t["ransac_iters"]):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n = n / np.linalg.norm(n)
        d = -n @ s[0]
        k = int((np.abs(P @ n + d) < thr).sum())
        if k > best_k:
            best, best_k = (n, d), k
    n, d = best
    inl = P[np.abs(P @ n + d) < thr]
    c = inl.mean(0)
    n = np.linalg.svd(inl - c)[2][-1]
    d = -n @ c
    if d < 0:
        n, d = -n, -d
    return n, float(d), dict(inlier_frac=float(best_k / len(P)), rms_mm=float(np.sqrt(np.mean((inl @ n + d) ** 2)) * 1000))


def segment_objects(depth, h, keep, color, s):
    """Segment height-filtered foreground by depth and optional color discontinuities. Reassign nearby fragments, discard small regions, and return labels and pixel counts."""
    fg = keep & (h > s["h_min_mm"] / 1000) & (h < s["h_max_mm"] / 1000)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    D = depth * 1000.0
    Hh = h * 1000.0
    cut = np.zeros_like(fg)
    k = int(s.get("step_px", 2))

    def pairs():
        for ax in (0, 1):
            a = (slice(None, -k), slice(None)) if ax == 0 else (slice(None), slice(None, -k))
            b = (slice(k, None), slice(None)) if ax == 0 else (slice(None), slice(k, None))
            yield ax, a, b

    def mark(ax, a, m):
        for o in range(k + 1):
            sl = (slice(o, o + m.shape[0]), slice(None)) if ax == 0 else (slice(None), slice(o, o + m.shape[1]))
            cut[sl] |= m
    j = float(s["depth_jump_mm"])
    for ax, a, b in pairs():
        mark(ax, a, fg[a] & fg[b] & (np.abs(D[a] - D[b]) > j))
    c = s.get("color") or {}
    if c.get("enabled"):
        lab = cv2.cvtColor(cv2.GaussianBlur(color, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] *= 100 / 255.0
        lab[..., 1:] -= 128
        for ax, a, b in pairs():
            de = np.linalg.norm(lab[a] - lab[b], axis=-1)
            step = np.abs(Hh[a] - Hh[b]) >= c.get("min_height_step_mm", 0)
            mark(ax, a, fg[a] & fg[b] & (de > c["delta_e"]) & step)
    core = fg & ~cut
    ws = s.get("watershed") or {}
    if ws.get("enabled"):
        r = int(ws["erode_px"])
        seeds = cv2.erode(core.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, markers, st, _ = cv2.connectedComponentsWithStats(seeds, connectivity=8)
        small = np.zeros(n, bool)
        small[1:] = st[1:, cv2.CC_STAT_AREA] < ws["min_seed_px"]
        markers[small[markers]] = 0
        nc, comp, cst, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
        has_seed = np.zeros(nc, bool)
        has_seed[np.unique(comp[markers > 0])] = True
        for i in range(1, nc):
            if not has_seed[i] and cst[i, cv2.CC_STAT_AREA] >= s["min_core_pixels"]:
                n += 1
                markers[comp == i] = n
        Df = np.where(fg, D, 0).astype(np.float32)
        gd = np.hypot(cv2.Sobel(Df, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(Df, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        labc = cv2.cvtColor(color, cv2.COLOR_BGR2LAB).astype(np.float32)
        gc = sum(np.hypot(cv2.Sobel(labc[..., i], cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(labc[..., i], cv2.CV_32F, 0, 1, ksize=3))
                 for i in range(3)) / 8.0
        terrain = np.clip(gd / 15.0, 0, 1) * 0.6 + np.clip(gc / 40.0, 0, 1) * 0.4
        terrain[cut] = 1.0
        t8 = (terrain * 255).astype(np.uint8)
        mk = markers.astype(np.int32)
        mk[~fg] = n + 1
        cv2.watershed(cv2.merge([t8, t8, t8]), mk)
        lab_img = np.where(fg & (mk > 0) & (mk <= n), mk, 0)
    else:
        n, lab_img, st, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=4)
        big = np.zeros(n, bool)
        big[1:] = st[1:, cv2.CC_STAT_AREA] >= s["min_core_pixels"]
        lab_img = np.where(big[lab_img], lab_img, 0)
    hole = (fg & (lab_img == 0)).astype(np.uint8)
    if hole.any() and (lab_img > 0).any():
        dist, idx = cv2.distanceTransformWithLabels((lab_img == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                    labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.nonzero(lab_img > 0)
        lut = np.zeros(int(idx.max()) + 1, np.int32)
        lut[idx[ys, xs]] = lab_img[ys, xs]
        fill = hole.astype(bool) & (dist <= s["fill_radius_px"])
        lab_img = np.where(fill, lut[idx], lab_img)
    out = np.zeros_like(lab_img)
    k = 0
    for i in np.unique(lab_img):
        if i == 0:
            continue
        m = lab_img == i
        if m.sum() >= s["min_pixels"]:
            k += 1
            out[m] = k
    return out, int(cut.sum())


def table_frame(n, d, crop_px, K):
    """Return the camera-frame basis and origin of the table frame. The normal points toward the camera and the origin is the center crop ray's plane intersection."""
    z = np.asarray(n, float)
    x = np.array([1.0, 0, 0]) - z * z[0]
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z], 1)
    u, v = np.asarray(crop_px, float).mean(0)
    ray = np.array([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], 1.0])
    O = ray * (-d / (z @ ray))
    return R, O


def load_gripper():
    g = json.loads(GRIPPER_JSON.read_text(encoding="utf-8"))
    gr = g["gripper"]
    return dict(ft=gr["finger_thickness_mm"] / 1000, fw=gr["finger_width_mm"] / 1000, pad_w=gr["pad_width_mm"] / 1000,
                pad_d=gr["pad_depth_mm"] / 1000, z0=g["finger_z_bounds_m"][0], z1=g["finger_z_bounds_m"][1],
                max_gap=gr["max_gap_mm"] / 1000, body=[(np.asarray(lo), np.asarray(hi)) for lo, hi in g["body_boxes_m"]],
                raw=g)


def hand_boxes(G, gap):
    boxes = []
    for s in (-1, 1):
        a, b = sorted((s * gap / 2, s * (gap / 2 + G["ft"])))
        boxes.append((np.array([a, -G["fw"] / 2, G["z0"]]), np.array([b, G["fw"] / 2, G["z1"]])))
    return boxes + G["body"]


def hand_hits(Pq, T, width, G, s):
    """Count the worst scene intersection of the gripper boxes along the pregrasp approach, excluding table points."""
    gap = min(G["max_gap"], width + s["open_extra_mm"] / 1000)
    Pg = (Pq - T[:3, 3]) @ T[:3, :3]
    near = Pg[np.linalg.norm(Pg, axis=1) < 0.25]
    worst = 0
    for back in np.arange(0, s["approach_mm"] + 1e-6, s["approach_step_mm"]) / 1000:
        Q = near + np.array([0, 0, back])
        n = 0
        for lo, hi in hand_boxes(G, gap):
            n += int(np.all((Q >= lo) & (Q <= hi), axis=1).sum())
        worst = max(worst, n)
    return worst


def contact_objects(Pq, labels, T, width, G, band_out=0.003, band_in=0.006):
    """Assign the dominant segmented-object label to each pad from points near its inner face. Label zero means no object."""
    Pg = (Pq - T[:3, 3]) @ T[:3, :3]
    inpad = (np.abs(Pg[:, 1]) <= G["pad_w"] / 2) & (np.abs(Pg[:, 2]) <= G["pad_d"] / 2)
    side = []
    for sgn in (-1, 1):
        x = sgn * Pg[:, 0]
        m = inpad & (x >= width / 2 - band_in) & (x <= width / 2 + band_out)
        lab = labels[m]
        lab = lab[lab > 0]
        side.append(int(np.bincount(lab).argmax()) if len(lab) else 0)
    a, b = side
    if a and b:
        txt = "O%d" % a if a == b else "O%d+O%d" % (min(a, b), max(a, b))
    elif a or b:
        txt = "O%d/-" % (a or b)
    else:
        txt = "-"
    return a, b, txt


def table_clearance(T, width, G, s):
    """Compute minimum hand height at the grasp and pregrasp endpoints. The corners' heights vary linearly during the straight descent."""
    gap = min(G["max_gap"], width + s["table_open_margin_mm"] / 1000)
    pts = []
    for lo, hi in hand_boxes(G, gap):
        pts += [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    pts = np.asarray(pts)
    worst = np.inf
    for back in (0.0, s["table_pre_mm"] / 1000):
        z = (pts @ T[:3, :3].T + T[:3, 3] - back * T[:3, 2])[:, 2]
        worst = min(worst, float(z.min()))
    return worst


def hand_hits_batch(Pq, Ts, widths, G, s, device="cuda"):
    """Batch the gripper sweep collision counts on the GPU in double precision."""
    import torch
    dev = device if torch.cuda.is_available() else "cpu"
    if len(Ts) == 0:
        return np.zeros(0, int)
    P = torch.as_tensor(Pq, dtype=torch.float64, device=dev)                 # (N,3)
    T = torch.as_tensor(np.asarray(Ts), dtype=torch.float64, device=dev)     # (C,4,4)
    gap = torch.clamp(torch.as_tensor(widths, dtype=torch.float64, device=dev) + s["open_extra_mm"] / 1000, max=G["max_gap"])
    Pg = torch.einsum("cnk,ckj->cnj", P[None] - T[:, None, :3, 3], T[:, :3, :3])
    near = Pg.norm(dim=-1) < 0.25
    ft, fw, z0, z1 = G["ft"], G["fw"], G["z0"], G["z1"]
    worst = torch.zeros(len(Ts), dtype=torch.long, device=dev)
    for back in np.arange(0, s["approach_mm"] + 1e-6, s["approach_step_mm"]) / 1000:
        x, y, z = Pg[..., 0], Pg[..., 1], Pg[..., 2] + back
        n = torch.zeros(len(Ts), dtype=torch.long, device=dev)
        g2 = gap[:, None] / 2
        yz = (y >= -fw / 2) & (y <= fw / 2) & (z >= z0) & (z <= z1) & near
        n += ((x >= g2) & (x <= g2 + ft) & yz).sum(1)
        n += ((x >= -g2 - ft) & (x <= -g2) & yz).sum(1)
        for lo, hi in G["body"]:
            n += ((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2]) & near).sum(1)
        worst = torch.maximum(worst, n)
    return worst.cpu().numpy()


def grasped_label(Pq, labels, T, width, G):
    """Report the dominant label between the pads for diagnostics."""
    Pg = (Pq - T[:3, 3]) @ T[:3, :3]
    m = (np.abs(Pg[:, 0]) <= width / 2 + 0.002) & (np.abs(Pg[:, 1]) <= G["pad_w"] / 2) & (np.abs(Pg[:, 2]) <= G["pad_d"] / 2)
    if not m.any():
        return 0, 0.0, 0
    cnt = np.bincount(labels[m])
    k = int(cnt.argmax())
    return k, float(cnt[k] / m.sum()), int(m.sum())


PAL = [(0, 0, 255), (0, 200, 0), (255, 0, 0), (0, 200, 255), (255, 0, 255), (255, 255, 0), (128, 0, 255), (0, 128, 255),
       (128, 255, 0), (255, 128, 0)]


def put(img, txt, xy, col=(255, 255, 255), s=0.45):
    for c2, t in (((0, 0, 0), 3), (col, 1)):
        cv2.putText(img, txt, (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, s, c2, t)


def draw_gripper(img, T_cam, width, G, K, col, th):
    E = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]

    def px(p):
        c = T_cam[:3, :3] @ np.asarray(p, float) + T_cam[:3, 3]
        u, v = project(c, K)
        return int(round(u)), int(round(v))
    for k, (lo, hi) in enumerate(hand_boxes(G, width)):
        q = [px([x, y, z]) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        for a, b in E:
            cv2.line(img, q[a], q[b], col, th if k < 2 else 1)
    cv2.circle(img, px([0, 0, 0]), 3, (255, 255, 255), -1)


def zoom_panel(img, center, size=(300, 220), out=(600, 440)):
    H, W = img.shape[:2]
    u, v = center
    x0 = int(max(0, min(W - size[0], u - size[0] / 2)))
    y0 = int(max(0, min(H - size[1], v - size[1] / 2)))
    crop = cv2.resize(img[y0:y0 + size[1], x0:x0 + size[0]], out, interpolation=cv2.INTER_CUBIC)
    canvas = np.full((max(H, out[1]), W + out[0] + 10, 3), 255, np.uint8)
    canvas[:H, :W] = img
    canvas[:out[1], W + 10:] = crop
    return canvas


def cloud_views(Q, colors, title, centre=(0.0, 0.0), half=0.20):
    """Draw top and side views centered on the supplied location."""
    s, W, H = 1500, int(2 * half * 1500), int(2 * half * 1500)
    top = np.full((H, W, 3), 255, np.uint8)
    side = np.full((int(0.16 * s), W, 3), 255, np.uint8)
    u = np.rint(W / 2 + (Q[:, 0] - centre[0]) * s).astype(int)
    v = np.rint(H / 2 - (Q[:, 1] - centre[1]) * s).astype(int)
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    order = np.argsort(Q[:, 2])
    o = order[ok[order]]
    top[v[o], u[o]] = colors[o]
    vz = np.rint(side.shape[0] - 10 - Q[:, 2] * s).astype(int)
    ok2 = (u >= 0) & (u < W) & (vz >= 0) & (vz < side.shape[0])
    side[vz[ok2], u[ok2]] = colors[ok2]
    put(top, title + "  top view (table XY, 1 mm = 1.5 px)", (5, 18), (0, 0, 0))
    put(side, "side view (table XZ)", (5, 18), (0, 0, 0))
    return np.vstack([top, np.full((6, W, 3), 200, np.uint8), side])


def render_segmentation(color, poly, objs, scale=2.0, done=()):
    """Render cropped segmentation and list the objects in grasp order, marking those already processed."""
    H, W = color.shape[:2]
    p = np.asarray(poly)
    x0, y0 = max(0, p[:, 0].min() - 15), max(0, p[:, 1].min() - 15)
    x1, y1 = min(W, p[:, 0].max() + 15), min(H, p[:, 1].max() + 15)
    img = color.copy()
    over = img.copy()
    for o in objs:
        over[o["mask"]] = PAL[(o["id"] - 1) % len(PAL)]
    img = cv2.addWeighted(over, 0.5, img, 0.5, 0)
    cv2.polylines(img, [p.astype(np.int32)], True, (255, 200, 0), 1)
    img = cv2.resize(img[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for o in objs:
        m = cv2.resize(o["mask"][y0:y1, x0:x1].astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 2)
        cv2.drawContours(img, cs, -1, PAL[(o["id"] - 1) % len(PAL)], 1)
    for o in objs:
        m = o["mask"][y0:y1, x0:x1].astype(np.uint8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        v, u = np.unravel_index(int(dist.argmax()), dist.shape)
        put(img, "%d" % o["id"], (u * scale - 6, v * scale + 6), (255, 255, 255), 0.6)
    leg = np.full((max(img.shape[0], 60 + 24 * len(objs)), 400, 3), 255, np.uint8)
    ranked = "grasp_rank" in (objs[0] if objs else {})
    put(leg, "%d objects%s" % (len(objs), ", easiest first (* = planned)" if ranked else ""), (10, 24), (0, 0, 0), 0.5)
    if ranked:
        cv2.putText(leg, "rank  obj  narrow  gap   top", (36, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1)
    for k, o in enumerate(objs):
        yy = 66 + k * 24
        cv2.rectangle(leg, (10, yy - 14), (28, yy + 2), PAL[(o["id"] - 1) % len(PAL)], -1)
        if ranked:
            txt = "%s%2d   O%-2d  %3.0f   %3.0f   %2.0f mm%s" % (
                "*" if o["id"] in done else " ", o["grasp_rank"], o["id"], o["minor_mm"], min(o["clearance_mm"], 999),
                o["top"] * 1000, "" if (o["fits"] and o["solid"]) else "  too wide" if o["solid"] else "  fragment")
        else:
            txt = "O%-2d %3.0f x %3.0f mm  top %2.0f mm  %5d px" % (
                o["id"], o["footprint"][0] * 1000, o["footprint"][1] * 1000, o["top"] * 1000, o["n_pixels"])
        cv2.putText(leg, txt, (36, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    if img.shape[0] < leg.shape[0]:
        img = cv2.copyMakeBorder(img, 0, leg.shape[0] - img.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.hstack([img, leg])


def render_cloud(Q, colors, objs, Qall):
    """Render the table-frame point cloud from top, side, and oblique views."""
    if objs:
        allm = np.vstack([Qall[o["mask"]] for o in objs])
        ctr = allm[:, :2].mean(0)
        half = float(min(0.25, max(0.08, np.abs(allm[:, :2] - ctr).max() + 0.03)))
    else:
        ctr, half = Q[:, :2].mean(0), 0.2
    sel = np.all(np.abs(Q[:, :2] - ctr) <= half, axis=1)
    Q, colors = Q[sel], colors[sel]
    S = 520 / (2 * half)

    def raster(u, v, depth_key, w, h):
        img = np.full((h, w, 3), 255, np.uint8)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        o = np.argsort(depth_key)
        o = o[ok[o]]
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = np.clip(u[o] + du, 0, w - 1), np.clip(v[o] + dv, 0, h - 1)
                img[vv, uu] = colors[o]
        return img
    d = Q - np.array([ctr[0], ctr[1], 0])
    top = raster(np.rint(260 + d[:, 0] * S).astype(int), np.rint(260 - d[:, 1] * S).astype(int), d[:, 2], 520, 520)
    put(top, "top view (table frame, %.0f mm wide)" % (2 * half * 1000), (6, 18), (0, 0, 0), 0.45)
    hz = 170
    zs = S * 1.0
    sx = raster(np.rint(260 + d[:, 0] * S).astype(int), np.rint(hz - 12 - d[:, 2] * zs).astype(int), -d[:, 1], 520, hz)
    sy = raster(np.rint(260 + d[:, 1] * S).astype(int), np.rint(hz - 12 - d[:, 2] * zs).astype(int), d[:, 0], 520, hz)
    put(sx, "side view along table Y (X-Z)", (6, 18), (0, 0, 0), 0.45)
    put(sy, "side view along table X (Y-Z)", (6, 18), (0, 0, 0), 0.45)
    a, e = np.radians(35), np.radians(45)
    x_ = d[:, 0] * np.cos(a) - d[:, 1] * np.sin(a)
    y_ = d[:, 0] * np.sin(a) + d[:, 1] * np.cos(a)
    v_ = y_ * np.sin(e) - d[:, 2] * np.cos(e) * 1.0
    obl = raster(np.rint(260 + x_ * S * 0.85).astype(int), np.rint(260 + v_ * S * 0.85).astype(int),
                 y_ * np.cos(e) + d[:, 2] * np.sin(e), 520, 520)
    put(obl, "oblique view (35 deg azimuth, 45 deg elevation)", (6, 18), (0, 0, 0), 0.45)
    gap = np.full((520, 8, 3), 200, np.uint8)
    left = np.vstack([top, np.full((8, 520, 3), 200, np.uint8), sx])
    right = np.vstack([obl, np.full((8, 520, 3), 200, np.uint8), sy])
    return np.hstack([left, np.full((left.shape[0], 8, 3), 200, np.uint8), right])


def write_ply(path, Q, rgb):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n" % len(Q))
        for p, c in zip(Q, rgb):
            f.write("%.4f %.4f %.4f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))


def issac_clusters(Qall, keep, g):
    """2026-11-14 user: find objects the way issac does (realgrasp/follow.find_target), not by cutting the image.
    Points inside the crop in the table frame with min_height < z < max_height are dropped onto the table and binned
    on a cell_mm top-view grid; the grid is dilated dilate cells (bridges small depth holes) and its 8-connected
    components are the objects. No colour, no depth-jump cuts. Clusters with fewer than min_points points, or whose top
    is above tall_limit_mm (the parked arm), are dropped. Centre of each object = the middle of its occupied cells
    (issac centre "bbox"; the point mean leans toward the faces the camera sees densely).
    Returns (label image, {label: centre_xy (m)})."""
    from scipy import ndimage
    H, W = keep.shape
    cell = g.get("cell_mm", 5) / 1000.0
    zmin, zmax = g.get("min_height_mm", 12) / 1000.0, g.get("max_height_mm", 250) / 1000.0
    z = Qall[..., 2]
    sel = keep & (z > zmin) & (z < zmax)
    lab = np.zeros((H, W), np.int32)
    centres = {}
    if sel.sum() < g.get("min_points", 400):
        return lab, centres
    xy = Qall[sel][:, :2]
    lo = xy.min(0)
    ij = np.floor((xy - lo) / cell).astype(int) + 1
    grid = np.zeros(ij.max(0) + 2, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3)), iterations=int(g.get("dilate", 1)))
    cl, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = cl[ij[:, 0], ij[:, 1]]
    zs = Qall[sel][:, 2]
    ys, xs = np.nonzero(sel)
    k = 0
    for c in range(1, n + 1):
        m = pl == c
        if m.sum() < g.get("min_points", 400) or zs[m].max() > g.get("tall_limit_mm", 150) / 1000.0:
            continue
        k += 1
        lab[ys[m], xs[m]] = k
        cells = ij[m]
        centres[k] = lo + ((cells.min(0) + cells.max(0) + 1) / 2.0 - 1) * cell
    return lab, centres


def single_object(Q, g):
    """Choose the largest sufficiently high, non-floating connected component in the dilated top-view grid. Include all footprint points above the labeling threshold."""
    from scipy import ndimage
    cell = g.get("cell_mm", 4) / 1000.0
    zmin, zmax = g.get("min_height_mm", 8) / 1000.0, g.get("max_height_mm", 250) / 1000.0
    dil = int(g.get("dilate", 3))
    sel = (Q[:, 2] > zmin) & (Q[:, 2] < zmax)
    if sel.sum() < g.get("min_points", 80):
        return None
    xy, zs = Q[sel][:, :2], Q[sel][:, 2]
    lo = xy.min(0) - (dil + 1) * cell
    ij = np.floor((xy - lo) / cell).astype(int)
    grid = np.zeros(ij.max(0) + dil + 2, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3)), iterations=dil) if dil > 0 else grid
    cl, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = cl[ij[:, 0], ij[:, 1]]
    best, best_n, pieces = 0, 0, []
    for c in range(1, n + 1):
        m = pl == c
        k, top = int(m.sum()), float(zs[m].max()) if m.any() else 0.0
        pieces.append(dict(points=k, top_mm=round(top * 1000, 1)))
        if k < g.get("min_points", 80) or top > g.get("tall_limit_mm", 150) / 1000.0:
            continue
        if k > best_n:
            best, best_n = c, k
    if not best:
        return None
    cells = ij[pl == best]
    centre = lo + (cells.min(0) + cells.max(0) + 1) / 2.0 * cell
    return dict(lo=lo, cell=cell, grid=cl == best, centre=centre, n_points=best_n, label_min=g.get("label_min_mm", 3) / 1000.0,
                pieces=pieces)


def drop_floating(Q, g):
    """Reject elevated disconnected components by dilating and labeling the occupied 3D voxel grid. Return the remaining mask and rejection count."""
    from scipy import ndimage
    fm = g.get("floating_min_mm", 80)
    keep = np.ones(len(Q), bool)
    if fm is None:
        return keep, 0
    vox = g.get("voxel_mm", 4) / 1000.0
    up = np.flatnonzero(Q[:, 2] > g.get("label_min_mm", 3) / 1000.0)
    if len(up) == 0:
        return keep, 0
    q = Q[up]
    ijk = np.floor((q - q.min(0)) / vox).astype(int) + 1
    grid = np.zeros(ijk.max(0) + 2, bool)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid, structure=np.ones((3, 3, 3))), structure=np.ones((3, 3, 3)))
    pl = lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    zmin = ndimage.minimum(q[:, 2], pl, index=np.arange(1, n + 1))
    floating = np.zeros(n + 1, bool)
    floating[1:] = np.asarray(zmin) > fm / 1000.0
    keep[up[floating[pl]]] = False
    return keep, int((~keep).sum())


_ISAAC = {}


def isaac_follow():
    """Load the vendored realgrasp object-following implementation."""
    if "f" not in _ISAAC:
        import importlib.util
        spec = importlib.util.spec_from_file_location("isaac_follow", str(HERE / "vendor" / "isaac_realgrasp" / "follow.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _ISAAC["f"] = m
    return _ISAAC["f"]


def isaac_segment(Qk, Qall, keep, ic):
    """Use the vendored point-cloud segmentation to exclude tall clusters and select the target window center."""
    F = isaac_follow()
    mh, cell = ic.get("min_height_m", 0.012), ic.get("cell_m", 0.005)
    tall, mx = ic.get("tall_limit_m", 0.15), ic.get("max_height_m", 0.25)
    arm = F.tall_cluster_mask(Qk, min_height_m=mh, tall_limit_m=tall, cell_m=cell, grow_m=ic.get("grow_m", 0.02))
    keepk = ~arm
    Q = Qk[keepk]
    H, W = keep.shape
    Lk = np.zeros(len(Q), np.int32)
    labels_img = np.zeros((H, W), np.int32)
    lo, hi = Q[:, :2].min(0), Q[:, :2].max(0)
    t = F.find_target(Q, [lo, hi], min_height_m=mh, max_height_m=mx, min_points=ic.get("min_points", 400), cell_m=cell,
                      rule=ic.get("rule", "largest"), max_cluster_height_m=tall, centre="bbox")
    clusters = None
    if t is not None:
        clusters = [dict(points=c["points"], top_mm=round(c["top_m"] * 1000, 1),
                         extent_mm=[round(v * 1000) for v in c["extent_xy_m"]]) for c in t["all_clusters"]]
        sel = (Q[:, 2] > mh) & (Q[:, 2] < mx + 0.1)
        ij = np.floor((Q[:, :2] - lo) / cell).astype(int)
        shape = ij[sel].max(0) + 3
        grid = np.zeros(shape, bool)
        grid[ij[sel, 0] + 1, ij[sel, 1] + 1] = True
        from scipy import ndimage
        grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3)), iterations=1)
        labels, _ = ndimage.label(grid, structure=np.ones((3, 3)))
        mij = np.floor((np.asarray(t["_members_xy"]) - lo) / cell).astype(int) + 1
        k = int(np.bincount(labels[mij[:, 0], mij[:, 1]]).argmax())

        def member(P):
            P = P.reshape(-1, 3)
            c = np.floor((P[:, :2] - lo) / cell).astype(int) + 1
            ok = np.isfinite(P).all(1) & (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < shape[0]) & (c[:, 1] < shape[1])
            m = np.zeros(len(P), bool)
            m[ok] = labels[c[ok, 0], c[ok, 1]] == k
            return m & (P[:, 2] > mh) & (P[:, 2] < mx + 0.1)
        Lk[member(Q)] = 1
        labels_img[member(Qall).reshape(H, W) & keep] = 1
    return dict(keep=keepk, Lk=Lk, labels_img=labels_img, target=t, clusters=clusters, arm_dropped=int(arm.sum()))


def in_footprint(Q, s):
    """Check table-frame points against the chosen object's footprint and height threshold."""
    sh = Q.shape[:-1]
    Q = Q.reshape(-1, 3)
    ij = np.floor((Q[:, :2] - s["lo"]) / s["cell"]).astype(int)
    G = s["grid"]
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < G.shape[0]) & (ij[:, 1] < G.shape[1]) & np.isfinite(Q).all(1)
    m = np.zeros(len(Q), G.dtype)
    m[ok] = G[ij[ok, 0], ij[ok, 1]]
    m[~(Q[:, 2] > s["label_min"])] = 0
    return m.reshape(sh)


def tsdf_fuse(native, R_ct, O, R_d2c, t_d2c, fu):
    """Fuse raw depth in a separate TSDF runtime. Convert depth-camera coordinates to the table frame and return surface points in meters."""
    import subprocess
    import tempfile
    T = np.eye(4)
    T[:3, :3] = R_ct.T @ R_d2c
    T[:3, 3] = R_ct.T @ (t_d2c - O)
    K = native["K"]
    intr = dict(width=int(K["width"]), height=int(K["height"]), fx=K["fx"], fy=K["fy"], ppx=K["cx"], ppy=K["cy"], coeffs=[0.0] * 5)
    cfgf = dict(voxel_m=fu.get("voxel_m", 0.001), sdf_trunc_m=fu.get("sdf_trunc_m", 0.004), depth_min_m=fu.get("depth_min_m", 0.15),
                depth_max_m=fu.get("depth_max_m", 1.2), fuse_roi_workspace_m=fu.get("roi_table_m"))
    with tempfile.TemporaryDirectory() as td:
        inp, outp = Path(td) / "in.npz", Path(td) / "out.npy"
        np.savez(inp, depth=native["raws"], scale=native["depth_scale"], T=T, intr=json.dumps(intr), cfg=json.dumps(cfgf))
        r = subprocess.run([fu.get("python", os.environ.get("TASKGEO_TSDF_PYTHON", sys.executable)), str(HERE / "tsdf_fuse.py"), str(inp), str(outp),
                            fu.get("isaac_src", os.environ.get("TASKGEO_TSDF_SOURCE", ""))], capture_output=True, text=True)
        if r.returncode != 0 or not outp.exists():
            raise RuntimeError("TSDF fusion failed: %s" % (r.stderr or r.stdout)[-800:])
        return np.load(outp)


def native_cloud(native, cfg, crop, O, R_ct, K):
    """Transform unaligned depth to the table frame and retain points whose table projection falls in the crop."""
    lo, hi = cfg["depth_range_m"]
    R, t = np.asarray(native["R_d2c"], float), np.asarray(native["t_d2c"], float)
    fu = cfg.get("fusion") or {}
    if fu.get("method") == "tsdf" and native.get("raws") is not None:
        Q = tsdf_fuse(native, R_ct, O, R, t, fu)
        Pc = Q @ R_ct.T + O
        cfg["fusion_used"] = dict(method="tsdf", frames=int(len(native["raws"])), points=int(len(Q)))
    else:
        Dn = native["depth"]
        Pn = backproject(Dn, native["K"])[(Dn > lo) & (Dn < hi)]
        Pc = Pn @ R.T + t
        Q = (Pc - O) @ R_ct
        cfg["fusion_used"] = dict(method="single_frame", points=int(len(Q)))
    foot = O + np.c_[Q[:, :2], np.zeros(len(Q))] @ R_ct.T
    uv = np.rint(project(foot, K)).astype(int)
    H, W = crop.shape
    inside = (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H) & (foot[:, 2] > 0)
    keep = np.zeros(len(Q), bool)
    keep[inside] = crop[uv[inside, 1], uv[inside, 0]]
    uvp = np.rint(project(Pc[keep], K)).astype(int)
    uvp[:, 0] = np.clip(uvp[:, 0], 0, W - 1)
    uvp[:, 1] = np.clip(uvp[:, 1], 0, H - 1)
    return Q[keep], R, t, uvp


def colour_mask(color, seed, core, g):
    """Refine the depth seed with GrabCut. Fall back to the seed when the color boundary is unreliable or its area ratio is out of bounds."""
    H, W = seed.shape
    band = int(g.get("band_px", 20))
    ys, xs = np.nonzero(seed)
    x0, x1 = max(0, xs.min() - band - 5), min(W, xs.max() + band + 6)
    y0, y1 = max(0, ys.min() - band - 5), min(H, ys.max() + band + 6)
    sd = seed[y0:y1, x0:x1].astype(np.uint8)
    m = np.full(sd.shape, cv2.GC_BGD, np.uint8)
    m[cv2.dilate(sd, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))) > 0] = cv2.GC_PR_BGD
    m[sd > 0] = cv2.GC_PR_FGD
    cr = core[y0:y1, x0:x1].astype(np.uint8)
    if cr.sum() < 20:
        cr = sd
    m[cr > 0] = cv2.GC_FGD
    try:
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(np.ascontiguousarray(color[y0:y1, x0:x1]), m, None, bg, fg, int(g.get("iters", 5)), cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        return seed, "GrabCut failed; using depth: %s" % str(exc)[:60]
    fgm = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fgm, 8)
    if n < 2:
        return seed, "Color segmentation found no object; using depth"
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    fgm = (lab == best).astype(np.uint8)
    cs, _ = cv2.findContours(fgm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    fgm = cv2.drawContours(np.zeros_like(fgm), cs, -1, 1, -1)
    out = np.zeros_like(seed)
    out[y0:y1, x0:x1] = fgm > 0
    r = out.sum() / max(1, seed.sum())
    if not (g.get("min_ratio", 0.3) <= r <= g.get("max_ratio", 1.5)):
        return seed, "Color mask is %.2f times the depth area; using depth" % r
    return out, "Color boundary (area is %.2f times the depth area)" % r


def merge_touching(lab, Qall, mg):
    """2026-11-14: join pieces that touch in 3-D into one object. The colour (ΔE) / depth-jump / watershed split cut a
    black servo with a white label into three (body, side face, label) at 23:47; each piece then planned as its own
    "object" with the others as obstacles. Pieces whose table-frame points come within gap_mm of each other are merged,
    closest first, while the merged piece stays narrower than max_span_mm in top view (wider than that is no single
    object the gripper could take, e.g. two neighbours side by side)."""
    from scipy.spatial import cKDTree
    ids = [int(i) for i in np.unique(lab) if i]
    if len(ids) < 2:
        return lab
    gap, span = mg.get("gap_mm", 8) / 1000.0, mg.get("max_span_mm", 100) / 1000.0
    pts = {}
    for i in ids:
        p = Qall[lab == i]
        pts[i] = p[np.linspace(0, len(p) - 1, min(len(p), 3000)).astype(int)]
    trees = {i: cKDTree(pts[i]) for i in ids}
    pairs = []
    for x, a in enumerate(ids):
        for b in ids[x + 1:]:
            d = float(trees[a].query(pts[b], k=1, distance_upper_bound=gap + 1e-9)[0].min())
            if d <= gap:
                pairs.append((d, a, b))
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for _, a, b in sorted(pairs):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        group = np.vstack([pts[i] for i in ids if root(i) in (ra, rb)])
        if float(np.ptp(group[:, :2], axis=0).max()) < span:
            parent[max(ra, rb)] = min(ra, rb)
    out = lab.copy()
    for i in ids:
        r = root(i)
        if r != i:
            out[lab == i] = r
    return out


def perceive(color, depth, K, cfg, T=None, native=None):
    """Crop, filter depth, fit the table, and segment without model inference. In single-object mode prefer a connected target from native depth when available."""
    T = T or Timer()
    if cfg.get("scene") == "single":
        return perceive_single(color, depth, K, cfg, T, native)
    H, W = depth.shape
    with T("crop"):
        lo, hi = cfg["depth_range_m"]
        valid = (depth > lo) & (depth < hi)
        poly = detect_frame(color, cfg["frame_detect"]) if cfg["crop_mode"] == "auto" else None
        crop_src = "auto" if poly is not None else "manual"
        if poly is None:
            poly = cfg["crop_polygon_px"]
        cfg["crop_polygon_used"] = [list(map(int, p)) for p in poly]
        cfg["crop_source"] = crop_src
        crop = crop_mask(depth.shape, cfg, poly)
        P = backproject(depth, K)
    with T("flying_filter"):
        if cfg["flying_filter"]["enabled"]:
            flyer, edge = flying_pixels(depth, valid, cfg["flying_filter"])
        else:
            flyer = edge = np.zeros_like(valid)
        keep = crop & valid & ~flyer & ~edge
    with T("table_fit"):
        n, d, tinfo = fit_table(P[keep], cfg["table"])
        R_ct, O = table_frame(n, d, cfg["crop_polygon_used"], K)
        h = P @ n + d
        Qall = ((P.reshape(-1, 3) - O) @ R_ct).reshape(H, W, 3)
    with T("segmentation"):
        # 2026-11-14 user: objects are found only the issac way (realgrasp/follow.find_target, 3-D top-view grid
        # clusters); the previous image segmentation (segment_objects / merge_touching) is no longer used.
        lab, centres = issac_clusters(Qall, keep, cfg["segmentation"].get("issac_grid") or {})
        objs = []
        for i in range(1, int(lab.max()) + 1):
            m = lab == i
            if not m.any():
                continue
            q = Qall[m]
            centre = centres[i] if i in centres else q[:, :2].mean(0)
            objs.append(dict(mask=m, n_pixels=int(m.sum()), centre=centre, top=float(np.percentile(q[:, 2], 98)),
                             footprint=np.ptp(q[:, :2], 0), pixel=[float(np.nonzero(m)[1].mean()), float(np.nonzero(m)[0].mean())]))
        objs.sort(key=lambda o: -o["top"])
        labels_img = np.zeros((H, W), np.int32)
        for k, o in enumerate(objs, 1):
            o["id"] = k
            labels_img[o["mask"]] = k
    return dict(valid=valid, crop_src=crop_src, crop=crop, flyer=flyer, edge=edge, keep=keep, n=n, d=d, tinfo=tinfo,
                R_ct=R_ct, O=O, h=h, Qall=Qall, objs=objs, labels_img=labels_img,
                Qk=Qall[keep], Lk=labels_img[keep])


def perceive_single(color, depth, K, cfg, T, native, *, xy_segment=None):
    """Process one object using single-frame native depth when available and aligned depth otherwise. Label points by the target footprint and report poses in the color camera frame."""
    H, W = depth.shape
    g = cfg["segmentation"].get("single") or {}
    with T("crop"):
        lo, hi = cfg["depth_range_m"]
        valid = (depth > lo) & (depth < hi)
        poly = detect_frame(color, cfg["frame_detect"]) if cfg["crop_mode"] == "auto" else None
        crop_src = "auto" if poly is not None else "manual"
        if poly is None:
            poly = cfg["crop_polygon_px"]
        cfg["crop_polygon_used"] = [list(map(int, p)) for p in poly]
        cfg["crop_source"] = crop_src
        crop = crop_mask(depth.shape, cfg, poly)
        P = backproject(depth, K)
    with T("flying_filter"):
        if cfg["flying_filter"]["enabled"]:
            flyer, edge = flying_pixels(depth, valid, cfg["flying_filter"])
        else:
            flyer = edge = np.zeros_like(valid)
        keep = crop & valid & ~flyer & ~edge
    with T("table_fit"):
        n, d, tinfo = fit_table(P[keep], cfg["table"])
        R_ct, O = table_frame(n, d, cfg["crop_polygon_used"], K)
        h = P @ n + d
        Qall = ((P.reshape(-1, 3) - O) @ R_ct).reshape(H, W, 3)
    with T("segmentation"):
        if native is not None:
            Qk, R_sc, t_sc, uvk = native_cloud(native, cfg, crop, O, R_ct, K)
            src = "native_tsdf_%d" % cfg["fusion_used"]["frames"] if cfg["fusion_used"]["method"] == "tsdf" else "native_depth"
        else:
            Qk, R_sc, t_sc = Qall[keep], np.eye(3), np.zeros(3)
            uvk = np.column_stack(np.nonzero(keep)[::-1])
            src = "aligned_depth"
        fk, n_float = drop_floating(Qk, g)
        Qk, uvk = Qk[fk], uvk[fk]
        if xy_segment is None and g.get("method") == "isaac":
            r_ = isaac_segment(Qk, Qall, keep, g.get("isaac") or {})
            Qk, Lk, labels_img = Qk[r_["keep"]], r_["Lk"], r_["labels_img"]
            objs = []
            if r_["target"] is not None and (Lk == 1).any() and labels_img.any():
                t, q = r_["target"], Qk[Lk == 1]
                ys, xs = np.nonzero(labels_img)
                objs.append(dict(id=1, mask=labels_img > 0, n_pixels=int(labels_img.sum()), centre=np.asarray(t["centroid_xy"]),
                                 top=float(t["top_m"]), footprint=np.ptp(q[:, :2], 0),
                                 pixel=[float(xs.mean()), float(ys.mean())], n_points=int((Lk == 1).sum())))
            cfg["single_info"] = dict(cloud=src, method="isaac follow.find_target", floating_dropped=n_float,
                                      arm_dropped=r_["arm_dropped"], clusters=r_["clusters"], cloud_points=int(len(Qk)),
                                      object_points=int((Lk == 1).sum()), object_pixels=int(labels_img.sum()))
            return dict(valid=valid, crop_src=crop_src, crop=crop, flyer=flyer, edge=edge, keep=keep, n=n, d=d, tinfo=tinfo,
                        R_ct=R_ct, O=O, h=h, Qall=Qall, objs=objs, labels_img=labels_img, Qk=Qk, Lk=Lk, cam=(R_sc, t_sc))
        objs = []
        if xy_segment is not None:
            labels_img, Lk, details = xy_segment(Qk, Qall, keep, cfg, uvk=uvk, camera_z=Qk @ R_ct[2] + O[2], depth=depth)
            info = dict(details, cloud=src, floating_dropped=n_float)
        else:
            s = single_object(Qk, g)
            labels_img = np.zeros((H, W), np.int32)
            Lk = np.zeros(len(Qk), np.int32)
            info = dict(cloud=src, pieces=None if s is None else s["pieces"], floating_dropped=n_float)
            if s is not None:
                zimg = Qall[..., 2]
                seed = (in_footprint(Qall, s) & keep & (zimg > g.get("min_height_mm", 8) / 1000.0)).astype(np.uint8)
                nn, lab, st, _ = cv2.connectedComponentsWithStats(seed, 8)
                seed = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if nn > 1 else seed > 0
                ce = g.get("colour_edge") or {}
                mask, how = seed, "Depth boundary (color refinement disabled)"
                if ce.get("enabled", True) and seed.any():
                    top = float(np.percentile(zimg[seed], 98))
                    ero = int(ce.get("sure_fg_erode_px", 6))
                    core = cv2.erode((seed & (zimg > ce.get("core_frac", 0.5) * top)).astype(np.uint8),
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ero + 1, 2 * ero + 1))) > 0
                    mask, how = colour_mask(color, seed, core, ce)
                inm = mask[uvk[:, 1], uvk[:, 0]]
                above = Qk[:, 2] > s["label_min"]
                smear = above & ~inm & in_footprint(Qk, s) if g.get("drop_smear", True) else np.zeros(len(Qk), bool)
                Qk, uvk, inm, above = Qk[~smear], uvk[~smear], inm[~smear], above[~smear]
                Lk = (inm & above).astype(np.int32)
                m = mask & keep
                labels_img[m] = 1
                info.update(seed_pixels=int(seed.sum()), mask_pixels=int(mask.sum()), boundary=how, smear_dropped=int(smear.sum()))
        ids = np.unique(Lk[Lk > 0]) if xy_segment is not None else [1]
        for obj_id in ids:
            m = labels_img == obj_id
            q = Qk[Lk == obj_id]
            if not m.any() or not len(q):
                continue
            ys, xs = np.nonzero(m)
            objs.append(dict(id=int(obj_id), mask=m, n_pixels=len(xs), centre=(q[:, :2].min(0) + q[:, :2].max(0)) / 2,
                             top=float(np.percentile(q[:, 2], 98)), footprint=np.ptp(q[:, :2], 0),
                             pixel=[float(xs.mean()), float(ys.mean())], n_points=len(q)))
        cfg["single_info"] = dict(info, cloud_points=int(len(Qk)), object_points=int(np.count_nonzero(Lk)),
                                  object_pixels=int(np.count_nonzero(labels_img)))
    return dict(valid=valid, crop_src=crop_src, crop=crop, flyer=flyer, edge=edge, keep=keep, n=n, d=d, tinfo=tinfo,
                R_ct=R_ct, O=O, h=h, Qall=Qall, objs=objs, labels_img=labels_img, Qk=Qk, Lk=Lk, cam=(R_sc, t_sc))


def rank_objects(objs, Qall, cfg, device="cuda"):
    """Prioritize graspable, sufficiently large objects. Group by nearest horizontal clearance, then order each group by height."""
    r = cfg["ordering"]
    import torch
    dev = device if torch.cuda.is_available() else "cpu"
    pts = []
    rng = np.random.default_rng(0)
    for o in objs:
        q = Qall[o["mask"]][:, :2]
        if len(q) > r["max_pts"]:
            q = q[rng.choice(len(q), r["max_pts"], replace=False)]
        pts.append(torch.as_tensor(q, device=dev, dtype=torch.float32))
        c = q - q.mean(0)
        ev = np.linalg.eigh(c.T @ c / max(1, len(c) - 1))[1][:, 0]
        proj = c @ ev
        o["minor_mm"] = float((np.percentile(proj, 98) - np.percentile(proj, 2)) * 1000)
    for i, o in enumerate(objs):
        others = [p for j, p in enumerate(pts) if j != i]
        if others:
            dmin = torch.cdist(pts[i], torch.cat(others)).min().item()
        else:
            dmin = 1.0
        o["clearance_mm"] = float(dmin * 1000)
        o["fits"] = o["minor_mm"] <= r["max_gap_mm"]
        o["solid"] = o["n_pixels"] >= r["min_pixels"] and o["top"] * 1000 >= r["min_top_mm"]
        o["space"] = 2 if o["clearance_mm"] >= r["free_mm"] else 1 if o["clearance_mm"] >= r["partly_mm"] else 0
        o["rank_key"] = (not (o["fits"] and o["solid"]), -o["space"], -o["top"])
    order = sorted(objs, key=lambda o: o["rank_key"])
    for k, o in enumerate(order, 1):
        o["grasp_rank"] = k
    return order


def _deep_update(base, upd):
    """Recursively apply the selected scene configuration overrides."""
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def isolate_ros():
    """Remove incompatible ROS paths from the environment and restart the process."""
    real = Path(os.environ.get("TASKGEO_ROBOT_DEPLOYMENT_ROOT", HERE / "hardware_runtime")).expanduser() / "real_robot"
    if (real / "_taskgeo_env.py").exists():
        sys.path.insert(0, str(real))
        from _taskgeo_env import isolate_ros_paths
        sys.path.pop(0)
        isolate_ros_paths()


def main():
    isolate_ros()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", help="Saved frame directory containing color.png, depth_mm.png, and intrinsics.json")
    ap.add_argument("--tag", default="", help="Run label")
    ap.add_argument("--config", default=str(HERE / "camtest_config.json"))
    ap.add_argument("--no-filter", action="store_true", help="Disable depth-outlier filtering for comparison")
    ap.add_argument("--max-objects", type=int, default=0,
                    help="Plan the first N objects in grasp order even if no feasible grasp is found (0 uses the default)")
    ap.add_argument("--all-objects", action="store_true",
                    help="Plan all objects for inspection; the default stops at the first object with a feasible grasp")
    ap.add_argument("--vendor", help="Alternative network and planner directory (default: vendor/)")
    ap.add_argument("--proposer", choices=["fp32", "fp64"], help="GPU proposal-filter precision (default: planner.proposer_fp32)")
    ap.add_argument("--emit", help="Write feasible executor candidates and the table plane to this JSON file")
    ap.add_argument("--scene", choices=["single", "clutter"],
                    help="single: one object, native depth, largest component, and a 105 mm half-width window; "
                         "clutter: clutter segmentation; default: configured scene")
    a = ap.parse_args()
    if a.vendor:
        set_vendor(a.vendor)
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    cfg["scene"] = a.scene or cfg.get("scene", "clutter")
    _deep_update(cfg, (cfg.get("scene_overrides") or {}).get(cfg["scene"]) or {})
    if a.proposer:
        cfg["planner"]["proposer_fp32"] = a.proposer == "fp32"
    cfg["vendor_used"] = str(VENDOR)
    if a.no_filter:
        cfg["flying_filter"]["enabled"] = False
    run_id = time.strftime("%Y%m%d_%H%M%S") + ("_" + a.tag if a.tag else "")
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    T = Timer()
    t_all = time.perf_counter()

    with T("capture"):
        if a.frame:
            color, depth, K = load_frame(a.frame)
            native = load_native(a.frame) if cfg["capture"].get("native_depth") else None
            source = str(Path(a.frame).resolve())
        else:
            color, depth, K, native = capture(cfg["capture"])
            source = "camera"
    cv2.imwrite(str(out / "00_rgb.png"), color)
    cv2.imwrite(str(out / "depth_mm.png"), np.round(depth * 1000).astype(np.uint16))
    (out / "intrinsics.json").write_text(json.dumps(K, indent=1))
    if native is not None:
        save_native(out, native)
    input_sha = hashlib.sha256(np.round(depth * 1000).astype(np.uint16).tobytes() + color.tobytes()).hexdigest()[:10]
    H, W = depth.shape

    f = perceive(color, depth, K, cfg, T, native=native)
    valid, crop_src, crop, flyer, edge, keep = f["valid"], f["crop_src"], f["crop"], f["flyer"], f["edge"], f["keep"]
    n, d, tinfo, R_ct, O, h, Qall = f["n"], f["d"], f["tinfo"], f["R_ct"], f["O"], f["h"], f["Qall"]
    objs, labels_img, Qk, Lk = f["objs"], f["labels_img"], f["Qk"], f["Lk"]

    with T("ordering"):
        ranked = rank_objects(objs, Qall, cfg)

    with T("model_load"):
        planner, ES, G = get_planner(cfg)
    todo = ranked if a.all_objects else ranked[:a.max_objects] if a.max_objects > 0 else ranked
    planned = []
    results = []
    for o in todo:
        t_obj = time.perf_counter()
        r = plan_object(o, Qk, Lk, R_ct, O, K, cfg, planner, ES, G, T, cam=f.get("cam"))
        r["object_total_s"] = round(time.perf_counter() - t_obj, 3)
        planned.append(o)
        results.append(r)
        if not a.all_objects and a.max_objects <= 0 and r["chosen"] is not None:
            break
    objs = planned
    t_pipe = time.perf_counter() - t_all

    with T("save_images"):
        save_images(out, color, depth, K, cfg, crop, valid, flyer, edge, keep, h, Qall, labels_img, objs, results, R_ct, O, G, tinfo,
                    all_objs=ranked)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    summary = dict(run_id=run_id, source=source, input_sha=input_sha, camera=K, table=dict(n=n.tolist(), d=d, **tinfo),
                   crop=dict(source=crop_src, polygon=cfg["crop_polygon_used"]),
                   scene=cfg["scene"], single=cfg.get("single_info"),
                   n_objects=len(ranked), n_planned=len(objs), flying_filter=cfg["flying_filter"],
                   proposer_fp32=bool(cfg["planner"].get("proposer_fp32")),
                   ordering=[dict(rank=o["grasp_rank"], id=o["id"], narrow_mm=round(o["minor_mm"], 1),
                                  clearance_mm=round(o["clearance_mm"], 1), top_mm=round(o["top"] * 1000, 1), fits=o["fits"],
                                  solid=o["solid"], space=["tight", "partly", "free"][o["space"]],
                                  planned=any(p["id"] == o["id"] for p in objs)) for o in ranked],
                   pixels=dict(crop=int(crop.sum()), valid_in_crop=int((crop & valid).sum()), flyer=int((crop & flyer).sum()),
                               edge=int((crop & edge).sum()), kept=int(keep.sum())),
                   objects=[dict(id=o["id"], n_pixels=o["n_pixels"], top_mm=round(o["top"] * 1000, 1),
                                 footprint_mm=[round(v * 1000, 1) for v in o["footprint"]],
                                 centre_table_mm=[round(v * 1000, 1) for v in o["centre"]], **{k: v for k, v in r.items() if k not in ("rows", "planner_raw")})
                            for o, r in zip(objs, results)],
                   timing_s={k: round(v, 4) for k, v in T.t.items()}, pipeline_s=round(t_pipe, 3))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    np.savez_compressed(out / "raw.npz", R_ct=R_ct, O=O, n=np.asarray(n), d=float(d), crop=crop, valid=valid, flyer=flyer,
                        edge=edge, keep=keep, labels=labels_img.astype(np.int32),
                        Qk=Qk.astype(np.float32), Lk=np.asarray(Lk, np.int32))
    if cfg["scene"] == "single" and len(Qk):
        rgb = np.where((np.asarray(Lk) > 0)[:, None], [[230, 60, 60]], [[150, 150, 150]]).astype(np.uint8)
        write_ply(out / "03b_planner_cloud_table_frame.ply", Qk, rgb)
    if a.emit:
        emit_rows(a.emit, out, run_id, n, d, objs, results, cfg)
    write_log(run_id, source, input_sha, objs, results, T.t, t_pipe)
    print_report(out, summary, results)


_PLANNER = {}


FP32_STATS = {}


def use_fp32_proposer(near_m):
    """Use single precision for the GPU proposal filter and recheck ambiguous classifications in double precision before the exact CPU stage."""
    import inspect
    import taskgeo_backend.proposer as PR
    if getattr(PR._gpu_survivors, "_fp32", False):
        return
    orig = PR._gpu_survivors
    src = inspect.getsource(orig)
    for old, new in (("Qall = torch.as_tensor(buf, device=device)", "Qall = torch.as_tensor(buf, device=device, dtype=torch.float32)"),
                     ("axes_t = torch.as_tensor(pose_axes, device=device)", "axes_t = torch.as_tensor(pose_axes, device=device, dtype=torch.float32)"),
                     ("a_amb |= (n_hi - n_lo) > NEAR", "a_amb |= nearest.sum(1) > 1")):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    ns = dict(PR.__dict__)
    ns["NEAR"] = float(near_m)
    exec(compile(src, "<camtest fp32 _gpu_survivors>", "exec"), ns)
    fp32 = ns["_gpu_survivors"]

    def survivors(local, pose_seed, pose_axes, depths, gripper, margin, min_width, empty, gap, device, max_elems,
                  finger_length=None):
        t0 = time.perf_counter()
        ok, amb = fp32(local, pose_seed, pose_axes, depths, gripper, margin, min_width, empty, gap, device, max_elems,
                       finger_length)
        t1 = time.perf_counter()
        redo = np.flatnonzero(amb.any(1))
        if len(redo):
            ok64, amb64 = orig(local, np.asarray(pose_seed)[redo], np.asarray(pose_axes)[redo], depths, gripper, margin,
                               min_width, empty, gap, device, max_elems, finger_length)
            ok[redo], amb[redo] = ok64, amb64
        FP32_STATS.update(poses=int(len(ok)), redo_fp64=int(len(redo)), fp32_s=round(t1 - t0, 4),
                          fp64_s=round(time.perf_counter() - t1, 4))
        return ok, amb
    survivors._fp32 = True
    PR._gpu_survivors = survivors


def set_vendor(root):
    """Select a vendor root containing the frozen planner, backend and gripper model before the planner loads."""
    global VENDOR, FROZEN, GRIPPER_JSON, CKPT
    VENDOR = Path(root).expanduser().resolve()
    FROZEN = VENDOR / "pgi_parser" / "PGI14080_TaskGeo_B310_E60_v1"
    GRIPPER_JSON = VENDOR / "models" / "gripper_cheap" / "gripper.json"
    CKPT = VENDOR / "models" / "gripper_cheap" / "final.pt"
    for p in (FROZEN, GRIPPER_JSON, CKPT, VENDOR / "taskgeo_backend_pkg"):
        if not p.exists():
            raise SystemExit("Vendor directory is missing %s" % p)


def get_planner(cfg):
    if "p" not in _PLANNER:
        os.environ["TASKGEO_FROZEN_ROOT"] = str(FROZEN)
        os.environ["RGI14_GEOMETRY_CONFIG"] = str(GRIPPER_JSON)
        sys.path.insert(0, str(VENDOR / "taskgeo_backend_pkg"))
        from taskgeo_backend.rgi import FastRGIPlanner
        import execution_safety as ES
        p = cfg["planner"]
        if p.get("proposer_fp32"):
            use_fp32_proposer(p.get("proposer_fp32_near_m", 3e-7))
        planner = FastRGIPlanner(str(CKPT), device=p["device"], model_batch=p["model_batch"], sync_timers=True)
        g = np.mgrid[-0.08:0.08:0.003, -0.08:0.08:0.003].reshape(2, -1).T
        table = np.c_[g, np.zeros(len(g))]
        b = np.mgrid[-0.02:0.02:0.003, -0.02:0.02:0.003].reshape(2, -1).T
        box = np.vstack([np.c_[b, np.full(len(b), 0.04)]] + [np.c_[b[:, :1], np.full(len(b), s), 0.02 + b[:, 1:]] for s in (-0.02, 0.02)])
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[:3, 3] = [0, 0, 0.6]
        try:
            planner.plan(np.vstack([table, box]), T, table_z_m=0.0, roi=[[-0.1, -0.1, -0.02], [0.1, 0.1, 0.25]],
                         return_candidates=True)
        except Exception as exc:
            print("GPU warm-up failed: %s" % exc)
        _PLANNER["p"] = (planner, ES, load_gripper())
    return _PLANNER["p"]


def plan_object(o, Qk, Lk, R_ct, O, K, cfg, planner, ES, G, T, cam=None, *, target_grasp_only=False):
    p, sel = cfg["planner"], cfg["selection"]
    c = np.array([o["centre"][0], o["centre"][1], 0.0])
    R_sc, t_sc = cam if cam is not None else (np.eye(3), np.zeros(3))
    with T("window_build"):
        Pw = Qk - c
        T_wc = np.eye(4)
        T_wc[:3, :3] = R_ct.T @ R_sc
        T_wc[:3, 3] = R_ct.T @ (t_sc - O) - c
        hw = p["window_half_mm"] / 1000
        win = [[-hw, -hw, p["roi_z_mm"][0] / 1000], [hw, hw, p["roi_z_mm"][1] / 1000]]
        inwin = np.all((Pw >= win[0]) & (Pw <= win[1]), axis=1)
        roi = win
        if p.get("roi_mode") == "target_bbox":
            q = Pw[Lk == o["id"]]
            pad = p["roi_pad_mm"] / 1000
            lo_ = np.maximum(q[:, :2].min(0) - pad, -hw)
            hi_ = np.minimum(q[:, :2].max(0) + pad, hw)
            roi = [[lo_[0], lo_[1], win[0][2]], [hi_[0], hi_[1], win[1][2]]]
        Pchk = Pw[inwin & (Pw[:, 2] > 0.003)]
        Lchk = Lk[inwin & (Pw[:, 2] > 0.003)]
    kw = {}
    ik_only = bool(sel.get("ik_only"))   # 2026-11-14 user: no limits on candidates; only "no IK" rejects (arm side)
    both_pads_on_target = bool(sel.get("target_only")) and not ik_only
    if target_grasp_only:
        from scipy.spatial import cKDTree
        points = cKDTree(Pchk)
    if target_grasp_only or both_pads_on_target:
        def feasible(Tf, width):
            if target_grasp_only:
                radius = np.linalg.norm([width / 2 + 0.002, G["pad_w"] / 2, G["pad_d"] / 2])
                near = points.query_ball_point(Tf[:3, 3], radius + 1e-6)
                label, _, _ = grasped_label(Pchk[near], Lchk[near], Tf, width, G)
                if label != o["id"]:
                    return False, "grasp_region_off_target"
            if both_pads_on_target:
                a_, b_, _ = contact_objects(Pchk, Lchk, Tf, width, G)
                if not a_ == b_ == o["id"]:
                    return False, "not_both_pads_on_target"
            return True, None

        kw["feasible"] = feasible
    td = p.get("top_down") or {}
    if td.get("enabled") and (td.get("max_object_top_mm") is None or o["top"] * 1000 <= td["max_object_top_mm"]):
        kw["top_down"] = dict(clearance_m=td["finger_front_clearance_mm"] / 1000)
    t0 = time.perf_counter()
    res = planner.plan(Pw, T_wc, table_z_m=0.0, roi=roi, return_candidates=True, **kw)
    t_plan = time.perf_counter() - t0
    T.t["planner_total"] = T.t.get("planner_total", 0.0) + t_plan
    diag = res.get("diagnostics") or {}
    pt = dict((diag.get("acceleration") or {}).get("times") or {})
    for k, v in pt.items():
        T.t["planner." + k] = T.t.get("planner." + k, 0.0) + float(v)
    cands = res.get("ranked_candidates") or []
    rows = []
    with T("checks"):
        safety = ES.safety_geometry(G["raw"])
        hits_all = hand_hits_batch(Pchk, [r["T_world_grasp"] for r in cands], [float(r["width_m"]) for r in cands], G, sel)
        for ci, r in enumerate(cands):
            Tw = np.asarray(r["T_world_grasp"], float)
            width = float(r["width_m"])
            try:
                ok = ES.validate_grasp(r, safety, 0.0)
                pkg = "ok" if ok is not None else "no_grasp"
                tc = sel.get("table_check", "package")
                if ok is not None and tc == "clearance":
                    clr = table_clearance(np.asarray(ok[0], float), width, G, sel)
                    if clr < sel["table_min_clearance_mm"] / 1000:
                        pkg = "table:minimum hand height %.1f mm is below the table threshold %.1f mm" % (clr * 1000, sel["table_min_clearance_mm"])
                if ok is not None and tc == "package":
                    chk = ES.tabletop_check(ok[0], safety, 0.0)
                    pkg = "ok" if chk.get("eligible") else "table:" + str(chk.get("status"))
            except ValueError as exc:
                pkg = "invalid:" + str(exc)[:60]
            hits = int(hits_all[ci])
            lab, pur, npad = grasped_label(Pchk, Lchk, Tw, width, G)
            ca, cb, attr = contact_objects(Pchk, Lchk, Tw, width, G)
            kind = ("self" if ca == cb == o["id"] else "other" if ca == cb and ca else
                    "span" if ca and cb else "one_side" if (ca or cb) else "none")
            Tt = Tw.copy()
            Tt[:3, 3] += c
            Tc = np.eye(4)
            Tc[:3, :3] = R_ct @ Tt[:3, :3]
            Tc[:3, 3] = R_ct @ Tt[:3, 3] + O
            dd = r.get("score_details") or {}
            rows.append(dict(rank=r["model_rank"], score=float(r["score"]), tier=dd.get("tier"), width_mm=width * 1000,
                             tilt_deg=float(np.degrees(np.arccos(np.clip(-Tw[2, 2], -1, 1)))),
                             tcp_table_mm=(Tt[:3, 3] * 1000).tolist(), offset_mm=float(np.linalg.norm(Tw[:2, 3]) * 1000),
                             package=pkg, hand_hits=hits, hand_ok=hits < sel["hand_min_points"],
                             grasped_object=lab, grasped_purity=round(pur, 3), pad_points=npad,
                             contact_left=ca, contact_right=cb, attribution=attr, attribution_kind=kind,
                             T_cam=Tc.tolist(), source=r.get("proposal_source", "antipodal")))
    with T("selection"):
        wr = sel.get("width_range_mm")
        for x in rows:
            x["width_ok"] = wr is None or (wr[0] < x["width_mm"] <= wr[1])
            if x["package"] == "ok" and not x["width_ok"]:
                x["package"] = "width:%.1f mm is outside the gripper interval (%.0f, %.0f]" % (x["width_mm"], wr[0], wr[1])
        ok_rows = [x for x in rows if x["package"] == "ok"]
        chosen = None
        if ik_only:
            # No filter, no re-ordering: every candidate, in the network's order. The checks above are still
            # computed and saved (package / hand_hits / width) but decide nothing; the arm rejects only "no IK".
            ok_rows = []
            if rows:
                chosen = rows[0]
        if ok_rows:
            top = ok_rows[0]["score"]
            feas = []
            for x in ok_rows[:sel["max_rows"]]:
                if feas and x["score"] < top - sel["score_band"]:
                    break
                if x["hand_ok"]:
                    feas.append(x)
            for x in feas:
                if chosen is None or (x["score"] >= top - sel["score_band"] and x["offset_mm"] < chosen["offset_mm"]):
                    chosen = x
        if chosen is not None:
            chosen["chosen"] = True
    return dict(rows=rows, planner_raw=res, window_origin_table_m=c.tolist(),
                n_ranked=len(cands), n_package_ok=sum(x["package"] == "ok" for x in rows),
                n_hand_ok=sum(x["package"] == "ok" and x["hand_ok"] for x in rows),
                attribution={k: sum(x["attribution_kind"] == k for x in rows) for k in ("self", "other", "span", "one_side", "none")},
                chosen=None if chosen is None else {k: chosen[k] for k in ("rank", "score", "tier", "width_mm", "tilt_deg",
                                                                           "offset_mm", "hand_hits", "attribution",
                                                                           "attribution_kind")},
                planner_s=round(t_plan, 3), planner_times={k: round(float(v), 4) for k, v in pt.items()},
                window_points=int(inwin.sum()), planner_reason=res.get("reason"),
                n_proposed=diag.get("n_proposed"), n_selected=diag.get("n_selected"),
                proposer_stats={k: v for k, v in (((diag.get("acceleration") or {}).get("stats") or {}).get("proposer") or {}).items()
                                if k in ("path", "n_seeds", "gpu_poses", "gpu_ambiguous_poses", "cpu_poses")},
                fp32_split=dict(FP32_STATS) if cfg["planner"].get("proposer_fp32") else None,
                target_only=target_grasp_only or both_pads_on_target,
                n_proposals_on_target=(diag.get("feasibility", {}).get("n_kept", 0)
                                       if target_grasp_only or both_pads_on_target else None))


def _jsonable(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def save_images(out, color, depth, K, cfg, crop, valid, flyer, edge, keep, h, Qall, labels_img, objs, results, R_ct, O, G, tinfo,
                all_objs=None):
    all_objs = objs if all_objs is None else all_objs
    H, W = depth.shape
    dv = np.where(valid, depth, np.nan)
    lo, hi = np.nanpercentile(dv, 2), np.nanpercentile(dv, 98)
    dimg = cv2.applyColorMap(np.nan_to_num((dv - lo) / (hi - lo) * 255, nan=0).clip(0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    dimg[~valid] = 0
    cv2.imwrite(str(out / "01_depth.png"), dimg)
    img = color.copy()
    img[crop & flyer] = (0, 0, 255)
    img[crop & edge] = (0, 165, 255)
    cv2.polylines(img, [np.asarray(cfg["crop_polygon_used"], np.int32)], True, (255, 200, 0), 1)
    cs, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cs, -1, (0, 255, 0), 1)
    put(img, "cyan = black-frame inner edge (%s), green = crop used (eroded %d px); red = flyer %d px, orange = depth edge %d px"
        % (cfg.get("crop_source", "?"), cfg["crop_erode_px"], int((crop & flyer).sum()), int((crop & edge).sum())), (5, 18), s=0.4)
    put(img, "table fit: inliers %.0f %%, rms %.1f mm" % (tinfo["inlier_frac"] * 100, tinfo["rms_mm"]), (5, 36), s=0.4)
    cv2.imwrite(str(out / "02_crop_filter.png"), img)
    Qk = Qall[keep]
    rgb = color[keep][:, ::-1]
    write_ply(out / "03_cloud_table_frame.ply", Qk, rgb)
    hk = np.clip(Qk[:, 2] / 0.08, 0, 1)
    colors = cv2.applyColorMap((hk * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_VIRIDIS).reshape(-1, 3)
    L = labels_img[keep]
    for o in all_objs:
        colors[L == o["id"]] = PAL[(o["id"] - 1) % len(PAL)]
    rem = crop & valid & (flyer | edge)
    Qr = Qall[rem]
    allQ = np.vstack([Qk, Qr])
    allC = np.vstack([colors, np.tile([[160, 160, 255]], (len(Qr), 1))]).astype(np.uint8)
    cv2.imwrite(str(out / "03_cloud.png"), render_cloud(allQ, allC, all_objs, Qall))
    cv2.imwrite(str(out / "04_labels.png"), labels_img.astype(np.uint16))
    done = {o["id"] for o in objs}
    cv2.imwrite(str(out / "04_segmentation.png"), render_segmentation(color, cfg["crop_polygon_used"], all_objs, done=done))
    for o, r in zip(objs, results):
        img = color.copy()
        cs, _ = cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        for p2 in all_objs:
            cs2, _ = cv2.findContours(p2["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs2, -1, PAL[(p2["id"] - 1) % len(PAL)], 1)
        for x in sorted(r["rows"], key=lambda x: -x["rank"]):
            Tc = np.asarray(x["T_cam"])
            wdt = x["width_mm"] / 1000
            a_ = tuple(np.rint(project(Tc[:3, :3] @ np.array([-wdt / 2, 0, 0]) + Tc[:3, 3], K)).astype(int))
            b_ = tuple(np.rint(project(Tc[:3, :3] @ np.array([wdt / 2, 0, 0]) + Tc[:3, 3], K)).astype(int))
            if not (x["package"] == "ok" and x["hand_ok"]):
                cv2.line(img, a_, b_, (90, 90, 90), 1)
                continue
            k_ = x["attribution_kind"]
            col = (PAL[(x["contact_left"] - 1) % len(PAL)] if k_ in ("self", "other") else
                   (255, 255, 255) if k_ == "span" else (160, 160, 160))
            cv2.line(img, a_, b_, col, 2)
            for pt, lab_ in ((a_, x["contact_left"]), (b_, x["contact_right"])):
                cv2.circle(img, pt, 3, PAL[(lab_ - 1) % len(PAL)] if lab_ else (160, 160, 160), -1)
        for x in r["rows"][:cfg["draw"]["top_k"]]:
            Tc = np.asarray(x["T_cam"])
            u, v = project(Tc[:3, 3], K)
            put(img, "#%d %.2f %s" % (x["rank"], x["score"], x["attribution"]), (u + 3, v - 3), (255, 255, 255), 0.33)
        at = r["attribution"]
        put(img, "O%d window: %d ranked, %d pass checks | contacts of all ranked: own %d, other object %d, two objects %d, one side %d, none %d"
            % (o["id"], r["n_ranked"], r["n_hand_ok"], at["self"], at["other"], at["span"], at["one_side"], at["none"]), (5, 18), s=0.38)
        put(img, "line colour = object both fingers touch, white = fingers on two objects, grey = one side empty, dark = failed checks",
            (5, 34), s=0.38)
        cv2.imwrite(str(out / ("05_candidates_O%d.png" % o["id"])), zoom_panel(img, o["pixel"]))
        img = color.copy()
        cv2.drawContours(img, cs, -1, (255, 255, 255), 1)
        for x in r["rows"][:5]:
            draw_gripper(img, np.asarray(x["T_cam"]), x["width_mm"] / 1000, G, K, (170, 170, 170), 1)
        ch = next((x for x in r["rows"] if x.get("chosen")), None)
        if ch is not None:
            draw_gripper(img, np.asarray(ch["T_cam"]), min(G["max_gap"], ch["width_mm"] / 1000 + cfg["selection"]["open_extra_mm"] / 1000),
                         G, K, (0, 220, 0), 2)
            put(img, "O%d chosen #%d score %.3f tier %s width %.1f mm (+%d open) tilt %.0f deg, %.0f mm from centre, fingers on %s"
                % (o["id"], ch["rank"], ch["score"], ch["tier"], ch["width_mm"], cfg["selection"]["open_extra_mm"], ch["tilt_deg"],
                   ch["offset_mm"], ch["attribution"]), (5, 18), s=0.4)
        else:
            put(img, "O%d: no candidate passes the checks" % o["id"], (5, 18), s=0.45)
        cv2.imwrite(str(out / ("06_chosen_O%d.png" % o["id"])), zoom_panel(img, o["pixel"]))
        (out / ("candidates_O%d.json" % o["id"])).write_text(json.dumps(r["rows"], indent=1, default=float), encoding="utf-8")
        if r.get("planner_raw") is not None:
            (out / ("planner_raw_O%d.json" % o["id"])).write_text(json.dumps(
                dict(window_origin_table_m=r.get("window_origin_table_m"), result=r["planner_raw"]), indent=1, default=_jsonable),
                encoding="utf-8")
    img = color.copy()
    over = img.copy()
    for o in objs:
        over[o["mask"]] = PAL[(o["id"] - 1) % len(PAL)]
    img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
    n_ok = 0
    for o, r in zip(objs, results):
        ch = next((x for x in r["rows"] if x.get("chosen")), None)
        put(img, "O%d" % o["id"], (o["pixel"][0] - 8, o["pixel"][1] + 4), PAL[(o["id"] - 1) % len(PAL)], 0.45)
        if ch is None:
            continue
        n_ok += 1
        draw_gripper(img, np.asarray(ch["T_cam"]), min(G["max_gap"], ch["width_mm"] / 1000 + cfg["selection"]["open_extra_mm"] / 1000),
                     G, K, PAL[(o["id"] - 1) % len(PAL)], 2)
    put(img, "%d objects, %d with a chosen grasp (gripper drawn in the object colour, opening = width + %d mm)"
        % (len(objs), n_ok, cfg["selection"]["open_extra_mm"]), (5, 18), s=0.45)
    cv2.imwrite(str(out / "07_overview.png"), img)


def emit_rows(path, out, run_id, n, d, objs, results, cfg):
    """Emit feasible candidates for the first selected object. Put the selected candidate first, then prefer proximity within the score band. The executor checks IK and trajectories in order. Poses are in the color camera frame in meters."""
    pick = next(((o, r) for o, r in zip(objs, results) if r["chosen"] is not None), None)
    rows = []
    if pick is not None and cfg["selection"].get("ik_only"):
        # 2026-11-14: all candidates of the first object that has any, in the network's order (no filters).
        o, r = pick
        for x in sorted(r["rows"], key=lambda x: x["rank"]):     # the network's own ranking (model_rank)
            rows.append(dict(rank=x["rank"], object=o["id"], valid=True, score=x["score"], tier=x["tier"],
                             jaw_width_mm=x["width_mm"], tilt_deg=x["tilt_deg"], offset_mm=x["offset_mm"],
                             attribution=x["attribution"], camera_frame=dict(T_cam_from_grasp=x["T_cam"])))
    elif pick is not None:
        o, r = pick
        feas = [x for x in r["rows"] if x["package"] == "ok" and x["hand_ok"]]
        top = feas[0]["score"] if feas else 0.0
        band = cfg["selection"]["score_band"]
        chosen = [x for x in feas if x.get("chosen")]
        inband = sorted([x for x in feas if not x.get("chosen") and x["score"] >= top - band], key=lambda x: x["offset_mm"])
        rest = [x for x in feas if not x.get("chosen") and x["score"] < top - band]
        for x in chosen + inband + rest:
            rows.append(dict(rank=x["rank"], object=o["id"], valid=True, score=x["score"], tier=x["tier"],
                             jaw_width_mm=x["width_mm"], tilt_deg=x["tilt_deg"], offset_mm=x["offset_mm"],
                             attribution=x["attribution"], camera_frame=dict(T_cam_from_grasp=x["T_cam"])))
    Path(path).write_text(json.dumps(dict(run_id=run_id, run_dir=str(out), plane=dict(n=np.asarray(n).tolist(), d=float(d)),
                                          object=None if pick is None else pick[0]["id"], rows=rows),
                                     indent=1, default=float), encoding="utf-8")


LOG_COLS = ["run_id", "source", "input_sha", "n_objects", "capture", "crop", "flying_filter", "table_fit", "segmentation",
            "ordering", "model_load", "window_build", "planner_total", "planner.propose", "planner.feasibility", "planner.prefilter", "planner.window",
            "planner.taskgeo", "planner.completion", "planner.analytic", "planner.rank", "checks", "selection",
            "first_object_s", "pipeline_s", "save_images", "top1"]


def write_log(run_id, source, input_sha, objs, results, t, t_pipe):
    if LOG.exists():
        head = LOG.read_text(encoding="utf-8").split("\n", 1)[0].split("\t")
        if head != LOG_COLS:
            LOG.rename(LOG.with_name("timing_log_before_%s.tsv" % run_id))
    new = not LOG.exists()
    top1 = ";".join("O%d:%s" % (o["id"], "none" if r["chosen"] is None else "#%d/%.3f/%.1fmm" % (
        r["chosen"]["rank"], r["chosen"]["score"], r["chosen"]["width_mm"])) for o, r in zip(objs, results))
    row = dict(run_id=run_id, source="camera" if source == "camera" else "frame:" + Path(source).name, input_sha=input_sha,
               n_objects=len(objs), pipeline_s="%.3f" % t_pipe, top1=top1,
               first_object_s="%.3f" % (results[0]["object_total_s"] if results else 0.0))
    for k in LOG_COLS:
        if k not in row:
            row[k] = "%.3f" % t.get(k, 0.0)
    with open(LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(LOG_COLS) + "\n")
        f.write("\t".join(str(row[k]) for k in LOG_COLS) + "\n")


def _cloud_name(c):
    if c == "native_depth":
        return "single native depth frame"
    if c.startswith("native_tsdf_"):
        return "TSDF fusion of %s native depth frames" % c.rsplit("_", 1)[-1]
    return "aligned depth (no native depth available)"


def print_report(out, s, results):
    print("Run %s input %s (SHA %s) planner %s proposal precision %s" % (
        s["run_id"], s["source"], s["input_sha"], VENDOR, "single precision" if s.get("proposer_fp32") else "double precision"))
    p = s["pixels"]
    print("Crop %d pixels, valid %d, outliers %d, edge pixels %d, retained %d; table inliers %.0f%%, RMS %.1f mm"
          % (p["crop"], p["valid_in_crop"], p["flyer"], p["edge"], p["kept"], s["table"]["inlier_frac"] * 100, s["table"]["rms_mm"]))
    si = s.get("single")
    if s.get("scene") == "single" and si and si.get("method", "").startswith("isaac"):
        print("Single-object segmentation: planner cloud %s, %d points; removed %d floating and %d tall-cluster points; "
              "Above-table clusters (points/height mm/footprint mm) %s; selected object %d points (%d image pixels)"
              % (_cloud_name(si["cloud"]), si["cloud_points"], si["floating_dropped"],
                 si["arm_dropped"], " ".join("%d/%.0f/%dx%d" % (c["points"], c["top_mm"], *c["extent_mm"]) for c in (si["clusters"] or [])) or "none",
                 si["object_points"], si["object_pixels"]))
    elif s.get("scene") == "single" and si:
        print("Single object: cloud %s, %d crop points; above-table clusters (points/height mm) %s; largest cluster: %d points (%d image pixels)"
              % (_cloud_name(si["cloud"]), si["cloud_points"],
                 " ".join("%d/%.0f" % (q["points"], q["top_mm"]) for q in (si["pieces"] or [])) or "none",
                 si["object_points"], si["object_pixels"]))
        if si.get("floating_dropped"):
            print(" Removed floating points above %s mm: %d" % ("80", si["floating_dropped"]))
        if "boundary" in si:
            print(" Boundary %s; depth seed %d pixels to object %d pixels; removed %d edge outliers"
                  % (si["boundary"], si["seed_pixels"], si["mask_pixels"], si["smear_dropped"]))
    print("Grasp order (rank, object, width, clearance, height):" + "  ".join(
        "%s%d.O%d(%.0f/%.0f/%.0f%s)" % ("*" if r["planned"] else "", r["rank"], r["id"], r["narrow_mm"], min(r["clearance_mm"], 999),
                                       r["top_mm"], "" if (r["fits"] and r["solid"]) else ",too wide" if r["solid"] else ",fragment")
        for r in s["ordering"]))
    for o in s["objects"]:
        ch = o["chosen"]
        at = o["attribution"]
        print(" O%d: %d pixels, %.0fx%.0f mm footprint, %.0f mm top; proposals %s (target %s), candidates %d, passed %d; pad labels target %d / other %d / mixed %d / one %d / none %d; planning %.2f s, total %.2f s; selected %s"
              % (o["id"], o["n_pixels"], o["footprint_mm"][0], o["footprint_mm"][1], o["top_mm"], o["n_proposed"],
                 o["n_proposals_on_target"], o["n_ranked"], o["n_hand_ok"],
                 at["self"], at["other"], at["span"], at["one_side"], at["none"], o["planner_s"], o["object_total_s"],
                 "none" if ch is None else "#%d score %.3f width %.1f mm tilt %.0f degrees center offset %.0f mm contact %s" % (
                     ch["rank"], ch["score"], ch["width_mm"], ch["tilt_deg"], ch["offset_mm"], ch["attribution"])))
    t = s["timing_s"]
    print("Time (s): capture %.2f crop %.3f filter %.3f table %.3f segment %.3f load %.2f | plan %.2f (proposals %.2f network %.2f parser %.2f) checks %.2f | pipeline %.2f save %.2f"
          % (t.get("capture", 0), t.get("crop", 0), t.get("flying_filter", 0), t.get("table_fit", 0), t.get("segmentation", 0),
             t.get("model_load", 0), t.get("planner_total", 0),
             sum(t.get("planner." + k, 0) for k in ("propose", "feasibility", "prefilter", "window")),
             t.get("planner.taskgeo", 0) + t.get("planner.completion", 0), t.get("planner.analytic", 0) + t.get("planner.rank", 0),
             t.get("checks", 0), s["pipeline_s"], t.get("save_images", 0)))
    print("Intermediate outputs: %s\nTiming log: %s" % (out, LOG))


if __name__ == "__main__":
    main()

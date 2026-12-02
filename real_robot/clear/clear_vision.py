# -*- coding: utf-8 -*-
"""Persistent perception worker for table clearing. It reuses the camera, planner and TSDF process. The JSON Lines protocol accepts perceive and quit commands and reports ready, captured and result events."""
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

PROTO = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

import camtest as C  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402


_SINGLE_LARGEST = C.single_object


def single_object_clear(Q, g):
    """Rank connected tabletop objects by size and fit, then nearest horizontal clearance and height."""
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
    near = cl[ii, jj]
    owner = np.where(np.isin(pl, big), pl, np.where(dist[ij[:, 0], ij[:, 1]] <= dil, near[ij[:, 0], ij[:, 1]], 0))
    pl = owner
    rng = np.random.default_rng(0)

    def rank(lab, ids):
        """Apply the camera planner's ranking rules to the cluster labels."""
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
                res["pieces"] = [dict(p, note="One cluster: same as single-object mode") for p in res["pieces"]]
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
        p["note"] = "Refine segmentation after merging"
    cells = ij[pl == best]
    centre = lo + (cells.min(0) + cells.max(0) + 1) / 2.0 * cell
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
    sg["min_area_cm2"] = float(cfg.get("clear_min_area_cm2", 6.0))
    cfg["planner"]["roi_mode"] = str(cfg.get("clear_roi_mode", "target_bbox"))
    return cfg


@lru_cache(maxsize=1)
def empty_table(path):
    """Read the upper empty-table height bound from the 4 mm reference grid."""
    with np.load(path) as z:
        return float(z["cell"]), z["lo"], z["height_m"], z["crop"]


def table_relief(Q, reference, g):
    """Query the empty-table surface in the current table frame. Cells without reference data retain the original height threshold."""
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
    """Cluster in XY above the local empty-table surface; require sufficient above-surface support."""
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
        cc = np.unique(ij[m], axis=0)
        cand.append(dict(c=c, n=k, top=top, cells=cc, area_mm2=float(len(cc)) * (cell * 1000) ** 2))
    if not cand:
        return None
    od = g.get("_ordering") or {"free_mm": 30, "partly_mm": 15}
    for o in cand:
        others = [x["cells"] for x in cand if x is not o]
        if others:
            dmin = cKDTree(np.vstack(others)).query(o["cells"])[0].min()
            o["gap_mm"] = max(0.0, (float(dmin) - 1.0) * cell * 1000)
        else:
            o["gap_mm"] = 999.0
        o["space"] = 2 if o["gap_mm"] >= od["free_mm"] else 1 if o["gap_mm"] >= od["partly_mm"] else 0
    amin = float(g.get("min_area_cm2", 6.0)) * 100
    cand.sort(key=lambda o: (o["top"] * 1000 < float(od.get("min_top_mm", 10)) or o["area_mm2"] < amin,
                             -o["space"], o["area_mm2"]))
    for i, o in enumerate(cand):
        p = next(p for p in pieces if p["id"] == o["c"])
        p.update(gap_mm=round(o["gap_mm"], 1), area_cm2=round(o["area_mm2"] / 100, 1), order=i + 1)
    by_order = np.zeros(n + 1, np.int32)
    for order, obj in enumerate(cand, 1):
        by_order[obj["c"]] = order
    return dict(lo=lo, cell=cell, grid=by_order[cl], label_min=edge_min, pieces=pieces)


def clear_xy_labels(Qk, Qall, keep, cfg, *, uvk=None, camera_z=None, depth=None):
    g = cfg["segmentation"]["single"]
    ref = empty_table(Path(__file__).with_name(g["empty_table"]))
    if not np.array_equal(ref[3], cfg["crop_polygon_used"]):
        ref = None
    q = table_relief(Qk, ref, g)
    s = single_object_xy(q, g)
    labels = np.zeros(keep.shape, np.int32)
    points = np.zeros(len(q), np.int32)
    boundary = "Empty-table reference plus XY connectivity" if ref is not None else "Workspace changed: XY connectivity of elevated points only"
    info = dict(pieces=None if s is None else s["pieces"], boundary=boundary, smear_dropped=0)
    if s is not None:
        upper = g.get("max_height_mm", 250) / 1000.0
        points[:] = C.in_footprint(q, s)
        points[q[:, 2] >= upper] = 0
        pixels = table_relief(Qall[keep], ref, g)
        mask = C.in_footprint(pixels, s)
        mask[pixels[:, 2] >= upper] = 0
        labels[keep] = mask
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


class Camera:
    """Flush buffered frames and capture the requested number from the open camera."""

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
        for _ in range(c["warmup_frames"]):
            self.pipe.wait_for_frames()

    def grab(self):
        rs, c, scale = self.rs, self.c, self.scale
        while self.pipe.poll_for_frames():
            pass
        for _ in range(int(c.get("fresh_skip_frames", 2))):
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


class TSDF:
    def __init__(self, fu):
        self.p = subprocess.Popen([fu.get("python", os.environ.get("TASKGEO_TSDF_PYTHON", sys.executable)), str(Path(__file__).with_name("tsdf_server.py")),
                                   fu.get("isaac_src", os.environ.get("TASKGEO_TSDF_SOURCE", ""))],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "ready":
            raise RuntimeError("Persistent TSDF process failed to start: %s" % line)
        self.tmp = Path(tempfile.mkdtemp(prefix="clear_tsdf_", dir="/dev/shm" if Path("/dev/shm").is_dir() else None))

    def fuse(self, native, R_ct, O, R_d2c, t_d2c, fu):
        """Send the same transform, intrinsics and fusion settings as the single-run TSDF path."""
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
            raise RuntimeError("TSDF fusion failed: %s" % r[-800:])
        return np.load(outp)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.p.kill()


SAVE_Q = queue.Queue()


def saver():
    while True:
        job = SAVE_Q.get()
        if job is None:
            return
        try:
            job()
        except Exception:  # noqa: BLE001
            print("Background output failed:\n" + traceback.format_exc(), flush=True)


def process(req, cfg_path, cam):
    """Run the camtest perception and planning stages with background output."""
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
        ranked = f["objs"]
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
            wmax = float((cfg["selection"].get("width_range_mm") or [0, 75])[1])
            n0 = len(emit["rows"])
            emit["rows"] = [r for r in emit["rows"] if float(r["jaw_width_mm"]) <= wmax]
            emit["width_check"] = dict(max_mm=wmax, kept=len(emit["rows"]), dropped=n0 - len(emit["rows"]))
        if req.get("pads_on_target") and emit.get("object") is not None:
            want = "O%s" % emit["object"]
            n0 = len(emit["rows"])
            emit["rows"] = [r for r in emit["rows"] if r.get("attribution") == want]
            emit["pads_check"] = dict(kept=len(emit["rows"]), dropped=n0 - len(emit["rows"]))
        tab = req.get("table_check")
        if tab:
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

        def save():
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
                           resident=dict(process="clear_vision.py", note="Persistent worker: the model, camera and TSDF process start once"))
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
        request_id = yield



def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "camtest_config.json")
    offline = "--offline" in sys.argv
    cfg = load_cfg(cfg_path)
    t0 = time.perf_counter()
    tsdf = TSDF(cfg.get("fusion") or {})
    C.tsdf_fuse = tsdf.fuse
    C.get_planner(cfg)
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
                    raise ValueError("Perception request does not match the current frame")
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

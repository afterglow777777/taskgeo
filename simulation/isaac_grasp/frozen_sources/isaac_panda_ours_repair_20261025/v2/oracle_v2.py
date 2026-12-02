"""V1 physics calibration (oracle): single objects, GT-mesh top-down antipodal grasps, v2 executor.

For one dataset, the five objects of packed/scene_000 are tested one at a time: the
other four are parked on the ground plane far outside the workspace, the tested object
keeps its snapshot orientation, is placed at the workspace centre 5 mm above the
physical table and settles for 3 s.  A top-down pinch is computed from its ground-truth
collision-surface samples: for each of 12 closing yaws (the real generator's yaw set),
the samples inside the measured pad band at the TCP height define the jaw width; the
narrowest yaw whose width fits the Panda opening is used, centred on the band extent.
TCP height: half the object height above the table, raised if needed so that every hand
collision vertex keeps 3 mm table clearance at the open gap.  The plan goes through the
same common motion planner (GT samples as the cloud) and ExecutorV2.

Pass criterion (plan V1): success rate >= 90 %.  No parameter is tuned from this result.
"""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import B, TABLE_Z_M, install_paths, write_json
install_paths()
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset', required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--objects', type=int, default=5)
p.add_argument('--record-video', action='store_true')
AppLauncher.add_app_launcher_args(p); args = p.parse_args(); app = AppLauncher(args).app

import numpy as np
import torch
torch.set_num_threads(2)
from world_v2 import FreeHandWorldV2
from executor_v2 import ExecutorV2
from realchain_motion import plan_realchain_motion
import target_v2

CENTRE_XY = (0.51, 0.0)     # camera target / workspace centre used by v1 FreeHandWorld
DROP_M = 0.005
SETTLE_CONTROL_STEPS = 60   # 3 s at 20 Hz control
CLEARANCE_MARGIN_M = 0.003


def set_pose(world, name, T):
    from scipy.spatial.transform import Rotation
    obj = world.objects[name]
    origin = world.scene.env_origins[0].detach().cpu().numpy()
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    pose = np.r_[T[:3, 3] + origin, q[3], q[:3]]
    tmpl = obj.data.root_state_w
    obj.write_root_pose_to_sim(torch.as_tensor(pose[None], dtype=tmpl.dtype, device=tmpl.device))
    obj.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=tmpl.dtype, device=tmpl.device))


def gt_grasp(points, geometry):
    region = target_v2.pad_region_contact_frame(geometry)
    top = float(points[:, 2].max())
    centre = points[:, :2].mean(axis=0)
    zc = 0.5 * (top + TABLE_Z_M)
    rows = []
    for k in range(12):
        th = k * math.pi / 12
        x = np.array([math.cos(th), math.sin(th), 0.0]); z = np.array([0.0, 0.0, -1.0]); y = np.cross(z, x)
        R = np.stack([x, y, z], axis=1)
        for _ in range(20):
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = [centre[0], centre[1], zc]
            local = (points - T[:3, 3]) @ R
            band = local[(local[:, 1] >= region[0]) & (local[:, 1] <= region[1]) &
                         (local[:, 2] >= region[2]) & (local[:, 2] <= region[3])]
            if len(band) < 10:
                break
            w = float(np.ptp(band[:, 0])); xc = float(0.5 * (band[:, 0].max() + band[:, 0].min()))
            T[:3, 3] += xc * x
            opening = min(geometry.max_effective_opening_m, w + 0.015)
            if w >= geometry.max_effective_opening_m:
                break
            clear = min(geometry.lowest_collision_point_world(T, g) for g in (opening, 0.0)) - TABLE_Z_M
            if clear >= 0.002 + CLEARANCE_MARGIN_M:
                rows.append(dict(theta=th, width=w, T=T, tcp_height_above_table=float(T[2, 3] - TABLE_Z_M)))
                break
            zc += 0.002 + CLEARANCE_MARGIN_M - clear
        zc = 0.5 * (top + TABLE_Z_M)
    return sorted(rows, key=lambda r: r["width"])


def main():
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    snap = B / "scene_bank/snapshots" / args.dataset / "packed/scene_000.json"
    world = FreeHandWorldV2(snap, software_camera=True, device=args.device, interpolate_hand_targets=True)
    world.park_hand(); world.step(5)
    ex = ExecutorV2(world, out, record_video=args.record_video)
    names = list(world.names)[:args.objects]
    init = world.poses()
    rows = []
    try:
        for k, name in enumerate(names):
            row = dict(object=name, object_id=world.bank["objects"][k]["object_id"],
                       mass_kg=None, dataset=args.dataset)
            try:
                for j, other in enumerate(world.names):
                    if other == name:
                        continue
                    T = init[other].copy(); T[:3, 3] = (2.0 + 0.3 * j, 2.0 + 0.3 * k, -0.70)
                    set_pose(world, other, T)
                local = ex.samples[name]["points"]
                T = init[name].copy()
                low = float((local @ T[:3, :3].T)[:, 2].min())
                T[:3, 3] = (CENTRE_XY[0], CENTRE_XY[1], TABLE_Z_M + DROP_M - low)
                set_pose(world, name, T)
                world.step(SETTLE_CONTROL_STEPS)
                pose = world.poses()[name]
                pts = local @ pose[:3, :3].T + pose[:3, 3]
                row.update(settled_pose=pose, height_m=float(pts[:, 2].max() - TABLE_Z_M))
                choices = gt_grasp(pts, world.geometry)
                row["n_feasible_yaws"] = len(choices)
                chosen = None
                for c in choices:
                    plan = plan_realchain_motion(c["T"], c["width"], pts, np.ones(len(pts), bool), world.geometry, TABLE_Z_M)
                    if plan["allowed"]:
                        chosen = (c, plan); break
                if chosen is None:
                    row.update(status="no_oracle_grasp", success=False)
                else:
                    c, plan = chosen
                    row.update(width_m=c["width"], theta=c["theta"], tcp_height_above_table_m=c["tcp_height_above_table"])
                    res = ex.execute(c["T"], c["width"], plan, k)
                    row.update(status="executed", success=bool(res["success"]), failure_reason=res.get("failure_reason"),
                               failure_subtype=res.get("failure_subtype"), target=res.get("target"),
                               held=res.get("held_objects"), max_net_contact_force_n=res.get("max_net_contact_force_n"),
                               bilateral_close_steps=res.get("bilateral_close_steps", {}).get(name),
                               rise_m=res.get("object_rise_m", {}).get(name))
            except Exception as exc:
                row.update(status="error", success=False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
            rows.append(row)
            write_json(out / "oracle_results.json", dict(dataset=args.dataset, rows=rows, finger=world.finger_force_receipt,
                                                        colours=world.colour_receipt, time=time.time()))
        n = len(rows); s = sum(r["success"] for r in rows)
        write_json(out / "paired_episode.json", dict(schema="oracle_v2", valid=True, stop_reason="oracle_done", dataset=args.dataset,
                                                    objects=n, successes=s, success_rate=s / max(n, 1), rows=rows))
    finally:
        world.close_env()
    return 0


code = 1
try:
    code = main()
finally:
    app.close()
    sys.exit(code)

"""v2.3 proof: on saved frames, every physical/mesh quantity is identical between v2.2 and v2.3.

Physical quantities compared per candidate (both modes, same seed, same candidates):
official collision/empty sweep evidence, width, GraspNet depth, analytic view direction,
occlusion fraction (rows valid in both modes), the analysis grasp poses, the native
pregrasp veto decision and its record for every candidate, and the Panda pad triangles
inside the contact-origin scope.  Network inputs/outputs are expected to differ and are
summarised.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_v2 import V2, DIRS, install_paths, write_json
install_paths()
import numpy as np
from protocol import stream_seed
from ours_scorer_v2 import ClutterScorer

FRAMES = ["giga/packed/000", "egad/pile/000"]
OUT = V2 / "p23"; OUT.mkdir(exist_ok=True)
scorer = ClutterScorer(model_frame="v22")
pl = scorer.flow.planner
G = scorer.frontend.G
s = scorer.model_frame_shift_m


def maxdiff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def capture(mode, req, cands):
    scorer.model_frame = mode
    ans = scorer.plan(dict(req))
    rows = pl.last_rows
    valid_rows = [i for i, r in enumerate(rows) if 'invalid' not in r]
    args = {i: a for i, a in zip(valid_rows, pl.scene_args)}
    occ = {i: rows[i]['occ'] for i in valid_rows}
    grasps = [(np.asarray(g.R), np.asarray(g.tcp), g.width, g.depth) for g in pl.analysis_grasps]
    veto = {}
    for i, c in enumerate(cands):
        rej, detail = scorer._veto_one(c, req["scene_points_camera"])
        veto[i] = (rej, json.dumps(detail, sort_keys=True, default=lambda x: np.asarray(x).tolist()))
    from panda_contact_origin import panda_contact_origin
    import panda_contact as ct
    with panda_contact_origin(scorer.geometry):
        pads = [np.asarray(t).copy() for t in ct._pad_triangles()]
    return dict(ans=ans, args=args, occ=occ, grasps=grasps, veto=veto, pads=pads, rows=rows,
                debug=getattr(pl, "v23_debug", None) if mode == "v23" else None)


report = dict(shift_toward_palm_m=s, finger_z_contact_frame_m=list(G["finger_z"]),
              finger_z_in_v23_network_frame_m=[G["finger_z"][0] + s, G["finger_z"][1] + s],
              training_pad_half_depth_m=0.0537 / 2, frames=[])
ok_all = True
for scene in FRAMES:
    with np.load(DIRS["shared"] / scene / "observation.npz") as z:
        depth, rgb, K = z["depth_m"], z["rgb_uint8"], z["K"]
    seed = stream_seed(20261024, scene, 0, "method", "ours")
    f = scorer.frontend.generate(depth, dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]), rgb[:, :, ::-1], seed)
    cands = f["candidates"]
    req = dict(request_id=scene, seed=seed, candidates=cands, objects=f["objects"],
               object_points_camera=f["scene"]["pts"], scene_points_camera=f["scene_points_camera"], top_k=60)
    a, b = capture("v22", req, cands), capture("v23", req, cands)
    both = sorted(set(a["args"]) & set(b["args"]))
    sweep = max([maxdiff(a["args"][i][1], b["args"][i][1]) for i in both] or [0.0])
    width = max([abs(a["args"][i][2] - b["args"][i][2]) for i in both] or [0.0])
    vdir = max([maxdiff(a["args"][i][3], b["args"][i][3]) for i in both] or [0.0])
    dep = max([abs(a["args"][i][8] - b["args"][i][8]) for i in both] or [0.0])
    occ = max([abs(a["occ"][i] - b["occ"][i]) for i in both] or [0.0])
    gpose = max(max(maxdiff(x[0], y[0]), maxdiff(x[1], y[1]), abs(x[2] - y[2]), abs(x[3] - y[3]))
                for x, y in zip(a["grasps"], b["grasps"]))
    veto_same = all(a["veto"][i] == b["veto"][i] for i in a["veto"])
    pads = max(maxdiff(x, y) for x, y in zip(a["pads"], b["pads"]))
    sa, sb = np.asarray(a["ans"]["scores"]), np.asarray(b["ans"]["scores"])
    fin = np.isfinite(sa) & np.isfinite(sb)
    row = dict(scene=scene, n_candidates=len(cands), n_rows_valid_both=len(both),
               n_rows_valid_v22=len(a["args"]), n_rows_valid_v23=len(b["args"]),
               physical=dict(sweep_evidence_max_abs=sweep, width_max_abs=width, depth_max_abs=dep,
                             analytic_view_dir_max_abs=vdir, occlusion_max_abs=occ,
                             analysis_grasp_pose_max_abs=gpose, pregrasp_veto_identical_all=veto_same,
                             n_vetoed=sum(v[0] for v in a["veto"].values()), pad_triangles_max_abs=pads),
               network=dict(window_points_mean_v23_physical_frame=float(np.mean(b["debug"]["n_window"])),
                            window_points_mean_v23_network_frame=float(np.mean(b["debug"]["n_window_net"])),
                            n_valid_v22=int(a["ans"]["n_valid"]), n_valid_v23=int(b["ans"]["n_valid"]),
                            score_mean_abs_diff=float(np.mean(np.abs(sa[fin] - sb[fin]))) if fin.any() else None,
                            native_top5_v22=[r["candidate_index"] for r in a["ans"]["native"][:5]],
                            native_top5_v23=[r["candidate_index"] for r in b["ans"]["native"][:5]]))
    phys = row["physical"]
    row["PASS"] = bool(max(sweep, width, dep, vdir, occ, gpose, pads) <= 1e-9 and veto_same)
    ok_all &= row["PASS"]
    report["frames"].append(row)
    print(json.dumps(row, indent=1), flush=True)
report["PASS"] = ok_all
write_json(OUT / "EQUIVALENCE.json", report)
print("PASS" if ok_all else "FAIL")

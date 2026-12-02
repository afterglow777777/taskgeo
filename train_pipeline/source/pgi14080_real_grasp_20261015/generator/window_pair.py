#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract paired local observations and simplified contact-relevant geometry."""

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


ROLE_LEFT_CONTACT = 0
ROLE_RIGHT_CONTACT = 1
ROLE_CORE = 2
ROLE_BLOCKER = 3
ROLE_GROWTH = 4
ROLE_NAMES = {0: "left_contact", 1: "right_contact", 2: "core",
              3: "blocker", 4: "growth"}


@dataclass
class WindowConfig:
    """Geometric parameters for observation windows and target point selection."""



    window_scale: float = 1.6

    contact_radius_m: float = 0.0025


    core_radius_scale: float = 2.0

    blocker_margin_m: float = 0.0005


    n_input: int = 2048
    n_target: int = 512

    min_contact_points: int = 12


def _to_grasp_frame(X, gp):
    """Transform world points into the gripper frame centered at the TCP."""
    R = np.asarray(gp["R"], dtype=np.float64)
    tcp = np.asarray(gp["tcp"], dtype=np.float64)
    return (np.asarray(X, dtype=np.float64) - tcp) @ R


def _resample(X, n, rng, extra=None):
    """Resample to a fixed point count, using replacement only when needed."""
    if len(X) == 0:
        out = np.zeros((0, 3))
        return (out, None) if extra is None else (out, np.zeros(0, dtype=int))
    idx = (rng.choice(len(X), n, replace=False) if len(X) >= n
           else rng.choice(len(X), n, replace=True))
    return X[idx], (None if extra is None else extra[idx])


def classify_roles(P_world, gp, core, protect, cfg, spec=None):
    """Assign each point its contact, connecting, obstruction or nuisance role."""
    spec = spec or gm.GripperSpec()
    L = _to_grasp_frame(P_world, gp)
    n = len(L)
    roles = np.full(n, ROLE_GROWTH, dtype=np.int16)




    #



    #



    r_core = cfg.contact_radius_m * cfg.core_radius_scale
    axis_r = np.linalg.norm(L[:, 1:], axis=1)
    in_core = ((axis_r <= r_core)
               & (np.abs(L[:, 0]) <= gp["jaw_width_m"] / 2.0 + cfg.contact_radius_m)
               & (np.abs(L[:, 2]) <= core.half_z_m))
    roles[in_core] = ROLE_CORE




    roles[protect.mask(L, margin_m=cfg.blocker_margin_m)] = ROLE_BLOCKER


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
    """Extract an observation–target pair from an object cloud and a verified grasp."""
    spec = spec or gm.GripperSpec()
    P_world = np.asarray(P_world, dtype=np.float64)
    L_all = _to_grasp_frame(P_world, gp)


    in_win = protect.window_box(cfg.window_scale).mask(L_all)
    P_win = P_world[in_win]
    if len(P_win) == 0:
        return None

    roles_win, _ = classify_roles(P_win, gp, core, protect, cfg, spec)


    inp, inp_roles = _resample(P_win, cfg.n_input, rng, roles_win)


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
            "contract": ('Training uses input_points and target_points. Roles are retained for audit and optional supervision.'
                         'Roles are omitted from the default network inputs. Graspability is evaluated on the target.'),
        },
    }
    if meta:
        out["meta"].update(meta)
    return out


# ---------------------------------------------------------------------------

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
    """Check that grown variants retain contact geometry and discard peripheral geometry."""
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

    print(f"\n[Grown variant reduction] {len(ratios)} bases")
    print(f"  {'Retained fraction':>10} {'Variant kept':>12} {'Base kept':>12}"
          f"{'Variant removed':>10} {'Base removed':>10}")
    for r, (kv, kb, gv, gb) in list(zip(ratios, tgt_vs_base))[:10]:
        print(f"  {r:>10.3f}{kv:>12}{kb:>12}{gv:>10}{gb:>10}")
    if not ratios:
        return [('No grown variants were available for the reduction check', False)]
    out = [
        (f"Median retained fraction {np.median(ratios):.3f} < 1",
         float(np.median(ratios)) < 1.0),



        (f"{sum(1 for _,_,g,_ in tgt_vs_base if g>0)}/{len(tgt_vs_base)} variants discard points (80% threshold)",
         sum(1 for _, _, g, _ in tgt_vs_base if g > 0) >= 0.8 * len(tgt_vs_base)),
        ('The retained variant geometry remains comparable in size to the base',
         all(0.4 <= kv / max(kb, 1) <= 2.5 for kv, kb, _, _ in tgt_vs_base)),
    ]
    return out


def demo(args):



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
    print(f"Local observation–target pairs from {args.dir}: {len(picks)} cases"
          f"   {'Legacy 2F-140 scale for mechanism checks' if args.legacy_scale else 'RGI-14 scale'}")
    print("=" * 96)
    hdr = (f"{'Case':<20} {'Window/object':>11} {'Retained fraction':>11}"
           f"{'Contact':>8} {'Core':>7} {'Obstruction':>7} {'Dropped':>7}   {'Target certificate':<28}")
    print(hdr)
    print("-" * 96)

    rows, n_ok = [], 0
    for gi, kind, P, iid in picks:
        N = gm.estimate_normals(P)
        res = gm.feasible_grasps(P, N, crit, n_search=args.n_search, max_pairs=args.max_pairs)
        if not res["feasible"]:
            print(f"{iid:<20} {'—':>11}   No feasible base grasp; skipping")
            continue
        gp = gm.solve_grasp(P, N, res["feasible"][0], tree=cKDTree(P), spec=spec)

        protect = spec_mod.protect_region(
            cfg_g, gp["jaw_width_m"],
            contact_pts_local=[tuple(v) for v in
                               _to_grasp_frame(np.array([gp["p1"], gp["p2"]]), gp)],
            contact_radius_m=wcfg.contact_radius_m)
        pair = extract_pair(P, gp, core, protect, wcfg, rng, spec,
                            meta={"base_id": iid, "kind": kind})
        if pair is None:
            print(f"{iid:<20} {'—':>11}   No points in window; skipping")
            continue
        m = pair["meta"]; c = m["role_counts_in_window"]
        n_ok += int(m["target_admits_grasp"])
        rows.append(pair)
        print(f"{iid:<20}{m['window_keeps_fraction']:>11.3f}{m['reduction_ratio']:>11.3f}"
              f"{c['left_contact']+c['right_contact']:>8}{c['core']:>7}"
              f"{c['blocker']:>7}{c['growth']:>7}   {m['target_verdict']:<28}")

    print("-" * 96)
    print(f"  Extracted {len(rows)} pairs; {n_ok}/{len(rows)} targets are graspable")


    print(f"\n{'Check':<52} {'Result':>10}")
    print("-" * 96)
    checks = []
    if rows:
        red = [r["meta"]["reduction_ratio"] for r in rows]



        checks.append(('Retained fraction <= 1', all(x <= 1.0 + 1e-9 for x in red)))
        checks.append((f"Median retained fraction {np.median(red):.3f} < 1 for base cases",
                       float(np.median(red)) < 1.0))
        checks.append(('All observation point counts match the configured size',
                       all(len(r["input_points"]) == wcfg.n_input for r in rows)))
        checks.append(('All target point counts match the configured size',
                       all(len(r["target_points"]) == wcfg.n_target for r in rows)))

        ok_pts = {len(r["input_points"]) for r in rows} | {len(r["target_points"]) for r in rows}
        checks.append((f"Observed point counts = {sorted(ok_pts)}", len(ok_pts) <= 2))

        worst = 0.0
        for r in rows:
            d, _ = cKDTree(r["input_points"].astype(np.float64)).query(
                r["target_points"].astype(np.float64))
            worst = max(worst, float(d.max()))
        checks.append((f"Targets lie on the observation surface (maximum nearest-neighbor distance {worst*1e3:.3f} mm)",
                       worst < 5e-3))
        checks.append(('Every pair has T_world_from_grasp',
                       all(r["T_world_from_grasp"].shape == (4, 4) for r in rows)))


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
        print(f"\nWrote {out/'pairs.json'} and {len(rows)} NPZ files")
    return 0 if n_fail == 0 else 1


def build(args):
    """Build the paired training data from a batch of bases."""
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


    order = ([b for b in variants_by_base if b in by_id]
             + [b for b in by_id if b not in variants_by_base])
    order = order[:args.num]


    if args.shards > 1:
        order = order[args.shard::args.shards]

    out = Path(args.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    records, n_skip = [], 0
    print("=" * 92)
    print(f"Writing paired dataset to {out} from up to {len(order)} bases with {args.grasps} grasps per base")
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
            print(f"  Base {bi+1}/{len(order)}: generated {len(records)} pairs", flush=True)

    red = [r["reduction_ratio"] for r in records]
    adm = sum(r["target_admits_grasp"] for r in records)
    summary = {
        "n_pairs": len(records), "n_bases": len(order), "n_skipped": n_skip,
        "reduction_ratio": {"min": float(np.min(red)), "median": float(np.median(red)),
                            "max": float(np.max(red))} if red else None,
        "target_admits_grasp": f"{adm}/{len(records)}",
        "window_config": asdict(wcfg),
        "gripper_scale": "legacy_2F-140" if args.legacy_scale else "RGI-14",
        "caveat": ('Version 0 predates fixes to the sweep, curvature and contact margin checks.'
                   'This dataset supports geometry-reduction experiments only.'),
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
    ap = argparse.ArgumentParser(description='Extract local observation and simplified geometry pairs')
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--build", action="store_true", help='Build the paired training data')
    ap.add_argument("--num", type=int, default=60, help='Maximum number of bases')
    ap.add_argument("--grasps", type=int, default=3, help='Distinct grasp count per base')
    ap.add_argument("--grasp-sep-m", type=float, default=0.008,
                    help='Minimum TCP separation between distinct windows')
    ap.add_argument("--shard", type=int, default=0,
                    help='Shard index (0 to shards-1)')
    ap.add_argument("--shards", type=int, default=1,
                    help='Total shards. Use separate shards for CPU parallelism.')
    ap.add_argument("--dir", default="out_solids_v3")
    ap.add_argument("--config", default=None)
    ap.add_argument("--task", choices=["pinch", "clamp"], default="pinch")
    ap.add_argument("--per-kind", type=int, default=2)
    ap.add_argument("--n-search", type=int, default=512)
    ap.add_argument("--max-pairs", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--growth", default=None,
                    help='Grown variants used to check the rejection of peripheral geometry.')
    ap.add_argument("--growth-n", type=int, default=8)
    ap.add_argument("--legacy-scale", action="store_true",
                    help='Use the legacy 2F-140 geometry scale.')
    args = ap.parse_args(argv)
    if args.build:
        return build(args)
    if not args.demo:
        ap.error('Choose --demo for checks or --build to create the training dataset.')
    return demo(args)


if __name__ == "__main__":
    raise SystemExit(main())

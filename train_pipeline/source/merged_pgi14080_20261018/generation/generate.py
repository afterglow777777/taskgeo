"""Finite mode-2 generation. One invocation owns its declared output and shard."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import load_tip_geometry
from .reference import json_write, load_generator, sha256_file, source_identity, source_settings
from .tip import (OPERATORS, OPERATOR_STREAM, classify_roles, damage, perturbed_queries,
                  protect_region, query_vector, seed_template, tip_certificate)


def _json_safe(value):
    if isinstance(value, dict): return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray): return _json_safe(value.tolist())
    if isinstance(value, np.generic): return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _save_views(out, pid, base, split, points, gt, gp, cfg, cert, rng, views,
                n_input, n_target, gt_mode, geometry):
    inv = load_generator()
    rows = []
    protect = protect_region(geometry)
    for view in range(views + 1):
        direction = np.zeros(3) if view == 0 else rng.normal(size=3)
        if view: direction /= np.linalg.norm(direction)
        observed = points if view == 0 else points[inv.visible_indices(points, direction)]
        local = (observed - gp["tcp"]) @ gp["R"]
        observed = observed[protect.window_box(1.6).mask(local)]
        if len(observed) < 12:
            rows.append(dict(pair_id=f"{pid}_view{view}", base_id=base, split=split,
                             status="skipped_insufficient_observed_points")); continue
        roles, _ = classify_roles(observed, gp, geometry)
        if not np.any(roles != 4):
            rows.append(dict(pair_id=f"{pid}_view{view}", base_id=base, split=split,
                             status="skipped_empty_target")); continue
        sampled, role = inv.uniform_aligned_sample(observed, roles, n_input, rng)
        take = role != 4
        if not take.any():
            rows.append(dict(pair_id=f"{pid}_view{view}", base_id=base, split=split,
                             status="skipped_empty_target_after_sampling")); continue
        target, target_role = inv.stratified_sample(sampled[take], role[take], n_target, rng)
        visible_gt = gt if view == 0 else gt[inv.visible_indices(gt, direction)]
        local_gt = (visible_gt - gp["tcp"]) @ gp["R"]
        visible_gt = visible_gt[protect.window_box(1.6).mask(local_gt)]
        if len(visible_gt) < 12:
            rows.append(dict(pair_id=f"{pid}_view{view}", base_id=base, split=split,
                             status="skipped_insufficient_gt_points")); continue
        reference, _ = inv.wp._resample(visible_gt, n_target, rng)
        local_input = (sampled - gp["tcp"]) @ gp["R"]
        local_target = (target - gp["tcp"]) @ gp["R"]
        local_reference = (reference - gp["tcp"]) @ gp["R"]
        R = Rotation.random(random_state=rng).as_matrix()
        t = rng.uniform(-.05, .05, 3)
        transform = np.eye(4); transform[:3, :3] = R; transform[:3, 3] = t
        pair_id = f"{pid}_view{view}"
        file = out / "pairs" / (pair_id + ".npz")
        # The original load_sample requires input_roles. Zero is a format
        # placeholder, never the label; actual roles stay in the audit tree.
        np.savez_compressed(file, input_points=(local_input @ R.T + t).astype(np.float32),
                            input_roles=np.zeros(len(sampled), np.int16),
                            target_points=(local_target @ R.T + t).astype(np.float32),
                            target_roles=np.zeros(len(target), np.int16),
                            gt_points=(local_reference @ R.T + t).astype(np.float32),
                            gt_role=np.array(gt_mode), T_world_from_grasp=transform,
                            query=query_vector(gp, cfg),
                            view_direction=((direction @ gp["R"]) @ R.T).astype(np.float32),
                            schema_version=np.array(3))
        np.savez_compressed(out / "audit" / (pair_id + ".npz"),
                            input_roles=role, target_roles=target_role)
        rows.append(dict(pair_id=pair_id, pid=pid, base_id=base, split=split, view=view,
                         file="pairs/" + file.name, file_sha256=sha256_file(file),
                         label_file="labels/" + file.name, view0_file=f"pairs/{pid}_view0.npz",
                         reference_certificate=_json_safe(cert), query_state=cert["state"],
                         observation_state=cert["state"] if view == 0 else "unknown",
                         gt_mode=gt_mode, audit_file="audit/" + file.name,
                         keep_construction_fraction=float(take.mean())))
    return rows


def generate(base_splits, out, *, settings_path=None, shard=0, shards=1, artifact_bases=0):
    started_wall, started_cpu = time.perf_counter(), time.process_time()
    inv = load_generator()
    geometry = load_tip_geometry()
    settings, settings_identity = source_settings(settings_path)
    args = SimpleNamespace(**deepcopy(settings["args"]))
    # Corrected specification §1 copies the effective frozen run (12), not
    # the unused static configuration value (16). Preserve its RNG indexing.
    if args.steps != 12:
        raise RuntimeError("Frozen effective generation args.steps must be 12")
    args.shard, args.shards = shard, shards
    cfg = deepcopy(settings["config"])
    cfg["sampling"]["task"] = "pinch"  # The original query factory's geometric schema only.
    cfg["sampling"]["contact_core_v1"] = False
    growth = inv.GrowthConfig(**{k: getattr(args, k) for k in inv.GrowthConfig.__dataclass_fields__}).validate()
    cfg["growth"] = asdict(growth)
    out = Path(out)
    suffix = "" if shards == 1 else f"_shard{shard:03d}"
    marker = out / ("dataset_manifest" + suffix + ".json")
    if marker.exists() or (shards == 1 and out.exists() and any(out.iterdir())):
        raise ValueError("Output already consumed; use the predeclared new output")
    for name in ("pairs", "labels", "audit", "artifacts"):
        (out / name).mkdir(parents=True, exist_ok=True)
    requested = [(split, int(str(base).split("_")[-1])) for split in ("train", "val")
                 for base in base_splits[split]]
    if len({i for _, i in requested}) != len(requested):
        raise ValueError("Duplicate or overlapping base IDs")
    assigned = requested[shard::shards]
    objects, records, failures, controls, interventions = [], [], [], [], []
    block_approach_attempts = []

    def export(body, seed, gp, points, gt, cert, pid, base, split, rng, seed_info, mode="base",
               params=None, query_count=None):
        rows = _save_views(out, pid, base, split, points, gt, gp, cfg, cert, rng,
                           args.views, args.input_points, args.target_points,
                           "base_only" if mode == "base" else "base_plus_intervention", geometry)
        records.extend(rows)
        objects.append(dict(id=pid, base_id=base, split=split, mode=mode,
                            certificate=_json_safe(cert), seed=seed_info,
                            intervention_params=_json_safe(params),
                            pair_records=[r["pair_id"] for r in rows]))
        count = args.query_count if query_count is None else query_count
        qseed = int.from_bytes(hashlib.sha256(pid.encode()).digest()[:8], "little")
        for qi, (kind, amount, query) in enumerate(perturbed_queries(gp, count, qseed, geometry), 1):
            query_cert = tip_certificate(body, query, cfg, points, geometry)
            roles, _ = classify_roles(points, query, geometry)
            qgt = points[roles != 4]  # Original extra-query role path, not certificate keep.
            qrng = np.random.default_rng(np.random.SeedSequence([qseed, qi]))
            qrows = _save_views(out, f"{pid}_q{qi}", base, split, points, qgt, query, cfg,
                                query_cert, qrng, args.views, args.input_points,
                                args.target_points, "query_relevant_full_geometry", geometry)
            for r in qrows: r["perturbation"] = dict(kind=kind, amount=float(amount), source_id=pid)
            records.extend(qrows)

    for ordinal, (split, bi) in enumerate(assigned):
        base = f"base_{bi:05d}"
        try:
            seed_rng = np.random.default_rng(np.random.SeedSequence([args.seed, bi, 0]))
            seed, gp, root, info = seed_template(cfg, seed_rng, bi, geometry)
            sv, sf, _ = seed.mesh(args.pitch_mm / 1000)
            seed_gt = inv.sample_surface(sv, sf, args.surface_points, seed_rng)
        except (ValueError, RuntimeError) as exc:
            failures.append(dict(base_id=base, split=split, variant=-1, error=str(exc))); continue
        protect = protect_region(geometry)
        for vi in range(args.variants):
            try:
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, bi, vi + 1]))
                complexity = ("low", "medium", "high")[(bi * args.variants + vi) % 3]
                steps = inv.sample_step_count(rng, args.step_lambda, args.steps, args.step_dist, complexity)
                grower, _ = inv.build_grower(seed, protect, rng, root, args, cfg, growth, complexity)
                grower.grow(steps)
                rng = np.random.default_rng(np.random.SeedSequence([args.seed, bi, vi + 1, steps, 101]))
                body = grower.solid
                v, f, _ = body.mesh(args.pitch_mm / 1000)
                points = inv.sample_surface(v, f, args.surface_points, rng)
                cert = tip_certificate(body, gp, cfg, points, geometry)
                pid = f"{base}_v{vi}_K{len(grower.events)}"
                export(body, seed, gp, points, seed_gt, cert, pid, base, split, rng, info)
                if ordinal < artifact_bases:
                    np.savez_compressed(out / "artifacts" / (pid + ".npz"), vertices=v, faces=f, points=points)
                for mode in OPERATORS:
                    nk = OPERATOR_STREAM[mode]
                    drng = np.random.default_rng(np.random.SeedSequence([args.seed, bi, vi + 1, steps, 202, nk]))
                    nb = body
                    if args.neg_growth == "independent":
                        k = inv.sample_step_count(drng, args.step_lambda, args.steps, args.step_dist,
                                                  ("low", "medium", "high")[(bi + vi + nk) % 3])
                        try:
                            ng, _ = inv.build_grower(seed, protect, drng, root, args, cfg, growth,
                                                     ("low", "medium", "high")[(bi + vi + nk) % 3])
                            ng.grow(k); nb = ng.solid
                        except (ValueError, RuntimeError) as exc:
                            failures.append(dict(base_id=base, variant=vi, mode=mode,
                                                 status="paired_growth_fallback", error=str(exc)))
                    accepted = None
                    for draw in range(args.max_intervention_draws):
                        block_record = None
                        candidate, params = damage(nb, gp, mode, drng, geometry)
                        try:
                            nv, nf, _ = candidate.mesh(args.pitch_mm / 1000)
                            npnt = inv.sample_surface(nv, nf, args.surface_points, drng)
                            nc = tip_certificate(candidate, gp, cfg, npnt, geometry)
                            pole_changed = abs(float(candidate.value(gp["contact_point"][None])[0])) > 1e-7
                            pole_changed |= nc["pole_mu_margin"] is not None and nc["pole_mu_margin"] < 0
                            if mode == "block_approach":
                                block_record = dict(base_id=base, variant=vi, draw=draw,
                                    nominated_base_state=cert["state"], state=nc["state"], reasons=nc["reasons"],
                                    pole_changed=bool(pole_changed),
                                    accepted_for_export=bool(pole_changed or "sweep_blocked" in nc["reasons"]),
                                    intervention_params=_json_safe(params))
                                block_approach_attempts.append(block_record)
                            if not pole_changed and "sweep_blocked" not in nc["reasons"]:
                                continue
                            causal = inv.causal_solid(seed, params)
                            cv, cf, _ = causal.mesh(args.pitch_mm / 1000)
                            ngt = inv.sample_surface(cv, cf, args.surface_points, rng)
                            accepted = (candidate, params, npnt, nc, ngt); break
                        except (ValueError, RuntimeError) as exc:
                            if mode == "block_approach" and block_record is None:
                                block_approach_attempts.append(dict(base_id=base, variant=vi, draw=draw,
                                    nominated_base_state=cert["state"], state="unknown", reasons=["evaluation_error"],
                                    pole_changed=None, accepted_for_export=False, error=str(exc),
                                    intervention_params=_json_safe(params)))
                            elif block_record is not None:
                                block_record["accepted_for_export"] = False
                                block_record["causal_export_error"] = str(exc)
                            interventions.append(dict(base_id=base, variant=vi, mode=mode,
                                                      draw=draw, error=str(exc)))
                    if accepted is None:
                        interventions.append(dict(base_id=base, variant=vi, mode=mode,
                                                  status="not_accepted_within_frozen_draw_budget")); continue
                    candidate, params, npnt, nc, ngt = accepted
                    nid = pid + "_" + mode
                    export(candidate, seed, gp, npnt, ngt, nc, nid, base, split, rng, info, mode, params)
                    control_ok = False
                    for trial in range(args.max_control_tries):
                        try:
                            controlled, cparams = damage(nb, gp, mode, drng, geometry,
                                placement="valid_control", anchor_solid=seed,
                                radius_m=params["radius_m"], outward_fraction=0. if trial == 0 else .4)
                            cv, cf, _ = controlled.mesh(args.pitch_mm / 1000)
                            cp = inv.sample_surface(cv, cf, args.surface_points, drng)
                            cc = tip_certificate(controlled, gp, cfg, cp, geometry)
                            if cc["state"] != "valid": continue
                            cs = inv.causal_solid(seed, cparams)
                            gv, gf, _ = cs.mesh(args.pitch_mm / 1000)
                            cg = inv.sample_surface(gv, gf, args.surface_points, rng)
                            export(controlled, seed, gp, cp, cg, cc, nid + "_valid_control",
                                   base, split, rng, info, mode + "_valid_control", cparams)
                            control_ok = True; break
                        except (ValueError, RuntimeError) as exc:
                            controls.append(dict(base_id=base, variant=vi, mode=mode, trial=trial, error=str(exc)))
                    if not control_ok:
                        controls.append(dict(base_id=base, variant=vi, mode=mode, status="uncertified_control"))
                print(f"{base} {split} variant={vi} pairs={len(records)}", flush=True)
            except (ValueError, RuntimeError) as exc:
                failures.append(dict(base_id=base, split=split, variant=vi, error=str(exc)))
    valid = [r for r in records if "status" not in r]
    # Do not fabricate view0 or borrow another variant's task surface.
    for row in valid:
        full = out / row["view0_file"]
        if not full.exists():
            row["status"] = "missing_real_view0"
        else:
            row["view0_sha256"] = sha256_file(full)
    summary = dict(declared_base_count=len(requested), assigned_base_count=len(assigned),
                   exported_base_count=len({r["base_id"] for r in valid}), records=len(records),
                   failures=failures, control_failures=controls, intervention_failures=interventions,
                   block_approach_attempts=block_approach_attempts,
                   wall_seconds=time.perf_counter() - started_wall, cpu_seconds=time.process_time() - started_cpu)
    manifest = dict(schema="paradigm_aligned_tip_dataset_v1", train_bases=[f"base_{i:05d}" for s, i in requested if s == "train"],
                    val_bases=[f"base_{i:05d}" for s, i in requested if s == "val"], records=valid,
                    summary=summary, source_identity=source_identity(), source_settings=settings_identity,
                    label_status="PENDING_SIDECAR_AND_S2_S3_GATES", mode=2,
                    effective_args=vars(args), historical_grasp_args=settings["args"],
                    explicit_seed_boundary="unwarped SQ family; transformed task geometry; grasp remains original delegate")
    json_write(marker, _json_safe(manifest))
    json_write(out / ("pairs" + suffix + ".json"), _json_safe(dict(summary=summary, records=records)))
    json_write(out / ("manifest" + suffix + ".json"), _json_safe(dict(summary=summary, objects=objects)))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-list", required=True, help="Frozen train/val base IDs; no random split")
    parser.add_argument("--settings")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--artifact-bases", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.shards: parser.error("Invalid shard")
    base_splits = json.loads(Path(args.base_list).read_text(encoding="utf-8-sig"))
    generate(base_splits, args.out, settings_path=args.settings, shard=args.shard,
             shards=args.shards, artifact_bases=args.artifact_bases)


if __name__ == "__main__":
    main()

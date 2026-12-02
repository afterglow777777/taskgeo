"""Finite S2/S3 gates. Missing evidence cannot turn into PASS."""
import argparse
from contextlib import redirect_stdout
from collections import Counter
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

from .reference import ROOT, RICH, REFERENCE, json_write, load_generator, sha256_file, source_identity, source_settings


def verify_grasp_replay(contract_path):
    """Compare actual files named by a locked freeze-index against old run output.

    Contract: source_freeze_manifest, source_index, source_pairs_root,
    base_id, expected_pair_ids (>=2), replay_out. Original index SHA must
    match the source_freeze_manifest; pair IDs must belong to that index.
    """
    contract = json.loads(Path(contract_path).read_text(encoding="utf-8-sig"))
    freeze = Path(contract["source_freeze_manifest"])
    index = Path(contract["source_index"])
    original = Path(contract["source_pairs_root"])
    expected_ids = contract["expected_pair_ids"]
    if len(expected_ids) < 2 or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Actual replay requires at least two unique source pairs")
    lock = json.loads((ROOT / "SOURCE_LOCK.json").read_text(encoding="utf-8-sig"))
    matching = [sha for path, sha in lock["sources"].items() if path.endswith("/source_freeze_manifest.json")]
    if len(matching) != 1 or sha256_file(freeze) != matching[0]:
        raise RuntimeError("Replay freeze manifest is outside S1 identity")
    frozen = json.loads(freeze.read_text(encoding="utf-8-sig"))
    entries = [entry for entry in frozen["sources"]
               if entry["index_sha256"] == sha256_file(index)]
    if len(entries) != 1:
        raise RuntimeError("Replay index is not an actual frozen corpus index")
    declared = {r["pair_id"]: r for r in json.loads(index.read_text(encoding="utf-8-sig"))["records"]}
    base = str(contract["base_id"])
    base_number = int(base.split("_")[-1])
    base = f"base_{base_number:05d}"
    for pid in expected_ids:
        if pid not in declared or declared[pid].get("base_id") != base:
            raise ValueError("Pair was not in the frozen index/base: " + pid)
    replay = Path(contract["replay_out"]).resolve()
    if not replay.is_relative_to(ROOT.resolve()) or (replay.exists() and any(replay.iterdir())):
        raise ValueError("Replay output must be a new directory inside the new task")
    settings = source_settings(contract.get("settings"))[0]
    args = SimpleNamespace(**deepcopy(settings["args"]))
    args.config = str(REFERENCE / "configs" / "franka_panda.json")
    args.out, args.num, args.base_start, args.shard, args.shards = str(replay), 1, base_number, 0, 1
    # Direct original entry point. No tip adapter is entered here.
    load_generator().run(args)
    comparisons = []
    for pid in expected_ids:
        source, target = original / (pid + ".npz"), replay / "pairs" / (pid + ".npz")
        expected, observed = sha256_file(source), sha256_file(target)
        comparisons.append(dict(pair_id=pid, source_file=str(source), original_sha256=expected,
                                generated_sha256=observed, matched=expected == observed))
    result = dict(status="PASS" if all(r["matched"] for r in comparisons) else "FAILED",
                  matched_pairs=sum(r["matched"] for r in comparisons), comparisons=comparisons,
                  source_freeze_manifest_sha256=sha256_file(freeze), source_index_sha256=sha256_file(index),
                  original_effective_args=vars(args), source_identity=source_identity())
    json_write(replay / "BYTE_REPLAY_RESULT.json", result)
    return result


def run_s2(out, replay_contract, repair_index=0):
    if repair_index not in (0, 1, 2): raise ValueError("Gate exceeds two implementation repairs")
    out = Path(out)
    if out.exists() and any(out.iterdir()): raise ValueError("S2 output already consumed")
    out.mkdir(parents=True)
    os.environ["TASKGEO_GRASP_REPLAY_CONTRACT"] = str(Path(replay_contract).resolve())
    before = time.perf_counter()
    log = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_generation_intent.py")
    with redirect_stdout(log):
        result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    (out / "INTENT_LOG.txt").write_text(log.getvalue(), encoding="utf-8")
    passed = result.wasSuccessful() and result.testsRun == 6 and not result.skipped
    report = dict(schema="paradigm_aligned_S2_gate_v1", status="PASS" if passed else "FAILED",
                  tests_run=result.testsRun, failures=[dict(test=str(t), detail=d) for t, d in result.failures],
                  errors=[dict(test=str(t), detail=d) for t, d in result.errors],
                  skipped=[dict(test=str(t), reason=d) for t, d in result.skipped],
                  repair_index=repair_index, wall_seconds=time.perf_counter() - before,
                  source_identity=source_identity(), replay_contract_sha256=sha256_file(replay_contract),
                  pole_vs_patch_semantics="Only exact analytic pole margin is required to equal mu; actual patch m_mu is retained unchanged, as frozen grasp continuous_margins",
                  base_margin_evidence=getattr(__import__("test_generation_intent").GenerationIntent,
                                               "base_margin_evidence", []),
                  consumed_code={str(p.relative_to(ROOT)): sha256_file(p) for folder in ("generation", "labels")
                                 for p in sorted((ROOT / folder).glob("*.py"))})
    json_write(out / "RESULT.json", report)
    return report


def block_approach_distribution(objects, attempts):
    """Report all original bounded draws, including unbroken/unexported ones.

    This is descriptive evidence only; it neither changes a gate threshold
    nor moves the rod or starts an additional draw.
    """
    exported = [obj for obj in objects if obj["mode"] == "block_approach"]
    reasons = ("sweep_blocked", "support_insufficient", "normal_outside_cone", "face_unobserved", "evaluation_error")
    attempt_states = Counter(row["state"] for row in attempts)
    attempt_reasons = Counter(reason for row in attempts for reason in row["reasons"])
    export_states = Counter(obj["certificate"]["state"] for obj in exported)
    export_reasons = Counter(reason for obj in exported for reason in obj["certificate"]["reasons"])
    reasons = tuple(dict.fromkeys((*reasons, *sorted(set(attempt_reasons) | set(export_reasons)))))
    return dict(candidate_attempt_denominator=len(attempts), exported_object_denominator=len(exported),
                candidate_attempt_state_counts=dict(attempt_states), exported_state_counts=dict(export_states),
                candidate_attempt_reason_counts={reason: attempt_reasons[reason] for reason in reasons},
                exported_reason_counts={reason: export_reasons[reason] for reason in reasons},
                no_reason_attempts=sum(not row["reasons"] for row in attempts),
                accepted_attempts=sum(row["accepted_for_export"] for row in attempts),
                unaccepted_attempts=sum(not row["accepted_for_export"] for row in attempts),
                valid_base_to_valid_candidate=sum(row["nominated_base_state"] == "valid" and row["state"] == "valid"
                                                  for row in attempts),
                interpretation="All bounded frozen draws retained; no added redraw, no small-frequency threshold, rod placement unchanged")


def pilot_report(data_root, s2_report, out, repair_index=0):
    """Gate distributions, all failures and exact operator flips without resampling."""
    from .tip import OPERATORS
    if repair_index not in (0, 1, 2): raise ValueError("Gate exceeds two repairs")
    root = Path(data_root)
    s2 = json.loads(Path(s2_report).read_text(encoding="utf-8-sig"))
    if s2["status"] != "PASS": raise RuntimeError("S3 requires actual S2 PASS")
    identity = source_identity()
    if identity != s2["source_identity"]: raise RuntimeError("Frozen source changed since S2")
    for relative, expected in s2["consumed_code"].items():
        if sha256_file(ROOT / relative) != expected: raise RuntimeError("Intent-tested adapter changed: " + relative)
    data = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    expected = [f"base_{i:05d}" for i in (1000, 1001, 1002, 1003, 50000, 50001, 50002, 50003)]
    bases = sorted(data["train_bases"] + data["val_bases"])
    if bases != sorted(expected): raise ValueError("Pilot base IDs changed")
    objects = manifest["objects"]
    base_state = {o["id"]: o["certificate"]["state"] for o in objects if o["mode"] == "base"}
    flip, reasons, states = Counter(), Counter(), Counter()
    unexplained, valid_controls_changed = [], []
    partial = {}
    for obj in objects:
        cert = obj["certificate"]
        states[cert["state"]] += 1
        reasons.update(cert["reasons"])
        partial[obj["base_id"]] = obj["seed"]["partial_contact_seed"]
        if cert["state"] == "invalid" and not cert["reasons"]:
            unexplained.append(obj["id"])
        if obj["mode"] in OPERATORS:
            parent = obj["id"].rsplit("_" + obj["mode"], 1)[0]
            if base_state.get(parent) == "valid" and cert["state"] == "invalid": flip[obj["mode"]] += 1
        if obj["mode"].endswith("_valid_control") and cert["state"] != "valid":
            valid_controls_changed.append(obj["id"])
    partial_fraction = sum(partial.values()) / len(partial) if partial else None
    all_records = json.loads((root / "pairs.json").read_text(encoding="utf-8-sig"))["records"]
    keep = [r["keep_construction_fraction"] for r in all_records if "keep_construction_fraction" in r]
    per_base = {b: sum(r.get("base_id") == b and "status" not in r for r in all_records) for b in expected}
    # The pilot-specific tensors/arrays are checked again; the unchanged
    # actual grasp-byte proof is reused with its exact source/code identity.
    from labels.tip_labels import load_labels
    import numpy as np
    tensor_violations = []
    allowed_npz = {"input_points", "input_roles", "target_points", "target_roles", "gt_points", "gt_role",
                   "T_world_from_grasp", "query", "view_direction", "schema_version"}
    for row in data["records"]:
        with np.load(root / row["file"], allow_pickle=False) as pair:
            if set(pair.files) != allowed_npz or pair["query"].shape != (12,) or pair["query"][11] != 2:
                tensor_violations.append(row["pair_id"])
            if np.any(pair["input_roles"]) or np.any(pair["target_roles"]):
                tensor_violations.append(row["pair_id"] + ":non-placeholder-roles")
        load_labels(root / row["label_file"], row["file_sha256"])
    checks = dict(s2_unchanged_actual_evidence=True, pilot_input_labels_whitelist=not tensor_violations,
                  every_operator_flipped=all(flip[m] >= 1 for m in OPERATORS),
                  all_invalid_explained=not unexplained,
                  matched_controls_not_flipped=not valid_controls_changed,
                  partial_fraction_40_60=partial_fraction is not None and .4 <= partial_fraction <= .6,
                  eight_bases_have_output=all(per_base.values()))
    failures = data["summary"]["failures"]
    cpu_hours = data["summary"]["cpu_seconds"] / 3600
    report = dict(schema="paradigm_aligned_S3_gate_v1", status="PASS" if all(checks.values()) else "FAILED",
                  checks=checks, repair_index=repair_index, declared_bases=expected,
                  operator_flips={m: flip[m] for m in OPERATORS}, certificate_states=dict(states),
                  certificate_failure_reasons=dict(reasons), partial_seed_count=sum(partial.values()),
                  block_approach_certificate_distribution=block_approach_distribution(
                      objects, data["summary"]["block_approach_attempts"]),
                  partial_seed_denominator=len(partial), declared_base_denominator=8,
                  partial_fraction=partial_fraction, keep_mean=float(np.mean(keep)) if keep else None,
                  per_base_sample_counts=per_base, failures=failures,
                  control_failures=data["summary"]["control_failures"],
                  intervention_failures=data["summary"]["intervention_failures"],
                  skipped_records=[r for r in all_records if "status" in r], tensor_violations=tensor_violations,
                  cpu_hours=cpu_hours, estimated_full_cpu_hours=cpu_hours * 341 / 8,
                  s2_report_sha256=sha256_file(s2_report), dataset_manifest_sha256=sha256_file(root / "dataset_manifest.json"),
                  source_identity=identity,
                  interpretation="Partial means seed lateral span, not a contact-coverage veto; no certificate redraw to tune its fraction")
    json_write(Path(out) / "RESULT.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="gate", required=True)
    s2 = sub.add_parser("s2"); s2.add_argument("--out", required=True); s2.add_argument("--replay-contract", required=True)
    s3 = sub.add_parser("s3"); s3.add_argument("--data-root", required=True)
    s3.add_argument("--s2-report", required=True); s3.add_argument("--out", required=True)
    for item in (s2, s3): item.add_argument("--repair-index", type=int, default=0)
    args = parser.parse_args(argv)
    report = (run_s2(args.out, args.replay_contract, args.repair_index) if args.gate == "s2"
              else pilot_report(args.data_root, args.s2_report, args.out, args.repair_index))
    print(json.dumps({"status": report["status"], "result": str(Path(args.out) / "RESULT.json")}))
    raise SystemExit(0 if report["status"] == "PASS" else 2)


if __name__ == "__main__": main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge partitioned pair and data-manifest indexes."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass


def _load_shards(d: Path, stem: str):
    files = sorted(glob.glob(str(d / f"{stem}_shard*.json")))
    out = []
    for f in files:
        try:
            out.append((f, json.loads(Path(f).read_text(encoding="utf-8"))))
        except Exception as exc:
            raise SystemExit(f"[merge] Unable to read {f}: {type(exc).__name__}: {exc}")
    return out


def merge(d: Path, keep_shards: bool = True) -> int:
    pair_shards = _load_shards(d, "pairs")
    man_shards = _load_shards(d, "manifest")
    if not pair_shards:
        if (d / "pairs.json").is_file():
            print('[merge] No shard indexes. Existing pairs.json is a single-process index; skipping.')
            return 0
        raise SystemExit(f"[merge] {d} has neither pairs_shard*.json nor pairs.json")
    if len(pair_shards) != len(man_shards):
        raise SystemExit(f"[merge] Shard counts disagree: {len(pair_shards)} pair shards "
                         f"and {len(man_shards)} manifest shards; some shards may be incomplete."
                         f" Merge requires a complete dataset.")

    records, objects, failures, control_failures, intervention_failures = [], [], [], [], []
    args0 = cfg0 = gripper0 = None
    for _f, j in pair_shards:
        records.extend(j.get("records", []))
        s = j.get("summary", {})
        failures.extend(s.get("failures", []))
        control_failures.extend(s.get("control_failures", []))
        intervention_failures.extend(s.get("intervention_failures", []))
    for _f, j in man_shards:
        objects.extend(j.get("objects", []))
        if args0 is None:
            s = j.get("summary", {})
            args0 = s.get("args"); cfg0 = s.get("configuration_sha256")
            gripper0 = s.get("gripper_scale")


    shas = {j.get("summary", {}).get("configuration_sha256") for _f, j in man_shards}
    shas.discard(None)
    if len(shas) > 1:
        raise SystemExit(f"[merge] Shards have {len(shas)} different config hashes; refusing to merge")
    grippers = {j.get("summary", {}).get("gripper_scale") for _f, j in man_shards}
    if len(grippers) != 1 or not gripper0:
        raise SystemExit(f"[merge] Shards have missing or inconsistent gripper identifiers: {grippers}")

    usable = [r for r in records if not r.get("status")]
    # Remove duplicate samples.
    body = {}
    for o in objects:
        c = o.get("complexity")
        if c:
            body.setdefault(o.get("body_id", o["id"]), c)
    bins = {b: sum(c.get("complexity_bin") == b for c in body.values())
            for b in ("low", "medium", "high")}
    req = {b: sum(c.get("requested_complexity_bin") == b for c in body.values())
           for b in ("low", "medium", "high")}
    attempts = sum(c.get("proposal_attempts", 0) for c in body.values())
    accepted = sum(c.get("accepted_steps", 0) for c in body.values())

    summary = {
        "schema_version": 3,
        "n_pairs": len(usable), "n_objects": len(objects),
        "distinct_bases": len({r.get("base_id") for r in usable}),
        "failures": failures, "control_failures": control_failures,
        "intervention_failures": intervention_failures,
        "n_shards_merged": len(pair_shards),
        "proposal_statistics": {
            "proposal_attempts": attempts, "accepted_steps": accepted,
            "acceptance_rate": float(accepted / max(attempts, 1))},
        "complexity_bins": {"grown_bodies": {"requested": req, "realized": bins}},
        "configuration_sha256": cfg0,
        "gripper_scale": gripper0,
        "certificate_scope": "finite_resolution_geometry_and_stated_load_model",
    }
    if args0:
        a = dict(args0); a.pop("shard", None); a["shards_merged"] = len(pair_shards)
        summary["args"] = a

    (d / "pairs.json").write_text(
        json.dumps({"summary": summary, "records": records},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "manifest.json").write_text(
        json.dumps({"summary": summary, "objects": objects},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    if not keep_shards:
        for f, _ in pair_shards + man_shards:
            os.remove(f)

    print(f"[merge] Merged {len(pair_shards)} shards into pairs.json and manifest.json")
    print(f"        {len(usable)} pairs / {len(objects)} objects / "
          f"{summary['distinct_bases']} bases")
    print(f"        {len(failures)} failures / {len(control_failures)} uncertified controls"
          f"  {len(intervention_failures)} discarded interventions")
    print(f"        Complexity bins: requested={req} realized={bins}")
    return len(usable)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Merge indexes from parallel shards')
    ap.add_argument("--dir", required=True)
    ap.add_argument("--drop-shard-files", action="store_true",
                    help='Delete shard indexes after merging; defaults to retaining them')
    args = ap.parse_args(argv)
    n = merge(Path(args.dir), keep_shards=not args.drop_shard_files)
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

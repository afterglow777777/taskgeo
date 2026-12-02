#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reconstruct a minimal pairs.json index from the saved NPZ pairs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

REQUIRED = ("input_points", "input_roles", "gt_points", "T_world_from_grasp", "query")
BASE_RE = re.compile(r"^(base_\d{5})_")


def check(path: str):
    try:
        with np.load(path, allow_pickle=False) as z:
            for k in REQUIRED:
                z[k]
            qs = str(z["query_state"]) if "query_state" in z.files else None


            for k in ("target_points", "gt_points"):
                if k in z.files and len(z[k]) == 0:
                    return path, "empty", k
        return path, True, qs
    except Exception as exc:
        return path, False, f"{type(exc).__name__}: {exc}"


def main(argv=None):
    ap = argparse.ArgumentParser(description='Reconstruct a minimal pairs.json index from NPZ files')
    ap.add_argument("--data", required=True, help='Dataset directory containing pairs/')
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--verify-only", action="store_true",
                    help="Scan all NPZ for corrupt or empty targets without rewriting the index")
    ap.add_argument("--force", action="store_true",
                    help='Replace the existing pairs.json index')
    args = ap.parse_args(argv)

    data = Path(args.data)
    pairs_dir = data / "pairs"
    out = data / "pairs.json"
    if out.exists() and not (args.force or args.verify_only):
        raise SystemExit(f"[rebuild] {out} already exists. Use --force to replace it.")
    files = sorted(str(p) for p in pairs_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"[rebuild] No NPZ files in {pairs_dir}")
    print(f"[rebuild] Checking {len(files)} NPZ files with {args.jobs} workers", flush=True)

    good, bad, empty = [], [], []
    with Pool(args.jobs) as pool:
        for i, (path, ok, info) in enumerate(pool.imap_unordered(check, files, chunksize=256), 1):
            if ok == "empty":
                empty.append((path, info))
            else:
                (good if ok else bad).append((path, info))
            if i % 20000 == 0:
                print(f"  {i}/{len(files)}", flush=True)

    if args.verify_only:
        print(f"[rebuild] verify-only: good={len(good)} bad={len(bad)} empty={len(empty)}")
        if bad:
            print(f"  bad example: {Path(bad[0][0]).name}: {bad[0][1]}")
        if empty:
            print(f"  empty example: {Path(empty[0][0]).name}: {empty[0][1]}")
        return 0 if not (bad or empty) else 2

    if bad:
        bad_dir = data / "pairs_bad"
        bad_dir.mkdir(exist_ok=True)
        for path, info in bad:
            os.replace(path, bad_dir / Path(path).name)
        print(f"[rebuild] Moved {len(bad)} unreadable files to {bad_dir}; example: {bad[0][1][:80]}")

    if empty:
        empty_dir = data / "pairs_empty"
        empty_dir.mkdir(exist_ok=True)
        for path, _ in empty:
            os.replace(path, empty_dir / Path(path).name)
        kinds = Counter(k for _, k in empty)
        print(f"[rebuild] Moved {len(empty)} files with empty clouds {dict(kinds)} to {empty_dir}")

    records, unmatched = [], []
    for path, qs in sorted(good):
        stem = Path(path).stem
        m = BASE_RE.match(stem)
        if not m:
            unmatched.append(stem)
            continue
        rec = {"pair_id": stem, "base_id": m.group(1)}
        if qs is not None:
            rec["query_state"] = qs
        records.append(rec)
    if unmatched:
        raise SystemExit(f"[rebuild] {len(unmatched)} filenames lack a base_XXXXX_ prefix. "
                         f"Could not determine base_id: {unmatched[:3]}")

    per_base = Counter(r["base_id"] for r in records)
    counts = sorted(per_base.values())
    med = counts[len(counts) // 2]
    partial = sum(c < med / 2 for c in counts)
    summary = {
        "schema_version": 3,
        "reconstructed_from_npz": True,
        "note": "generation was stopped before shard indices were written; "
                "records carry only pair_id/base_id/query_state",
        "n_pairs": len(records),
        "distinct_bases": len(per_base),
        "n_unreadable_moved": len(bad),
        "n_empty_moved": len(empty),
        "failures": [],
        "control_failures": [],
    }
    out.write_text(json.dumps({"summary": summary, "records": records},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    qs_count = Counter(r.get("query_state") for r in records)
    print(f"[rebuild] Wrote {out}")
    print(f"          {len(records)} pairs / {len(per_base)} bases / median {med} pairs per base")
    print(f"          query_state distribution {dict(qs_count)}")
    if partial:
        print(f"          {partial} bases have less than half the median pair count. "
              f"The base-level split keeps incomplete variants together.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

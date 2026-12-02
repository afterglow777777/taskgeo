#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rebuild_index.py — 从 pairs/*.npz 重建最小的 pairs.json
=======================================================

生成器的每个分片只在**全部 base 做完之后**才写自己的 pairs_shardNNN.json。
生成被中途停掉时，已经落盘的 npz 都还在，但索引一个都没有。

训练只需要索引里的一样东西：`pair_id -> base_id` 映射，用来**按 base 划分**
train/val/test。没有它的话 grasp_reducer 会退化成每个文件各算一个 base，
同一物体的不同视角/变体会同时出现在训练集和测试集里（文件级划分泄漏）；
models/data.py 则直接报错。base_id 就是文件名的前缀 `base_XXXXX`。

同时做一件事：停机那一刻正在写的 npz 是截断的，np.load 会失败，DataLoader
读到时整个训练会崩。这里逐个完整读一遍（zip 成员读取会校验 CRC），
读不出来的挪到 pairs_bad/，不删除。

    python rebuild_index.py --data artifacts/rgi_scale/data

重建出的 records 只有 pair_id / base_id / query_state 三个字段；复杂度、
证书等元数据只存在于被停掉的进程内存里，无法恢复。依赖这些字段的分析
（例如按复杂度桶分层）在这份数据上会显示为缺失。
"""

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
                z[k]  # 完整读出每个成员，截断/CRC 错误在这里抛出
            qs = str(z["query_state"]) if "query_state" in z.files else None
            # 文件完好但点云为空：生成器在下采样前检查 target 非空，下采样后
            # 保留点可能全丢，存成 (0,3)。训练 stack 时会崩，按空样本处理。
            for k in ("target_points", "gt_points"):
                if k in z.files and len(z[k]) == 0:
                    return path, "empty", k
        return path, True, qs
    except Exception as exc:  # noqa: BLE001 —— 任何读不出来的都算坏文件
        return path, False, f"{type(exc).__name__}: {exc}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="从 npz 重建最小 pairs.json")
    ap.add_argument("--data", required=True, help="数据目录（含 pairs/ 子目录）")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--verify-only", action="store_true",
                    help="Scan all NPZ for corrupt or empty targets without rewriting the index")
    ap.add_argument("--force", action="store_true",
                    help="已存在 pairs.json 时也覆盖（默认拒绝，以免覆盖真正合并出的索引）")
    args = ap.parse_args(argv)

    data = Path(args.data)
    pairs_dir = data / "pairs"
    out = data / "pairs.json"
    if out.exists() and not (args.force or args.verify_only):
        raise SystemExit(f"[rebuild] {out} 已存在，不覆盖（确需覆盖加 --force）")
    files = sorted(str(p) for p in pairs_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"[rebuild] {pairs_dir} 下没有 npz")
    print(f"[rebuild] 检查 {len(files)} 个 npz（{args.jobs} 进程）…", flush=True)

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
        print(f"[rebuild] {len(bad)} 个文件读不出来，已挪到 {bad_dir}/（例：{bad[0][1][:80]}）")

    if empty:
        empty_dir = data / "pairs_empty"
        empty_dir.mkdir(exist_ok=True)
        for path, _ in empty:
            os.replace(path, empty_dir / Path(path).name)
        kinds = Counter(k for _, k in empty)
        print(f"[rebuild] {len(empty)} 个文件点云为空 {dict(kinds)}，已挪到 {empty_dir}/")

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
        raise SystemExit(f"[rebuild] {len(unmatched)} 个文件名不是 base_XXXXX_ 开头，"
                         f"无法确定 base_id：{unmatched[:3]}")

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
    print(f"[rebuild] 写出 {out}")
    print(f"          {len(records)} 对 / {len(per_base)} 个 base / 每 base 中位 {med} 对")
    print(f"          query_state 分布 {dict(qs_count)}")
    if partial:
        print(f"          {partial} 个 base 的 pair 数不到中位数一半 —— 停机时正在生成的 base，"
              f"只有部分变体，按 base 划分时无害")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

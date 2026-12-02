#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
merge_shards.py — 合并并行分片的索引文件
========================================

`growth_sampler.py --shards N` 让 N 个进程共享同一个输出目录：npz 文件名唯一，
不会相撞，但每个进程写自己的 `pairs_shardNNN.json` / `manifest_shardNNN.json`
（否则最后结束的那个会把别人的索引覆盖掉，静默丢掉大部分数据集）。

本脚本把这些分片索引合并成下游期望的单一 `pairs.json` / `manifest.json`。

    python merge_shards.py --dir artifacts/rgi_prod

汇总统计**在合并后重算**，不是把各分片的数字相加：中位数、去重后的 base 数、
acceptance rate 这些量没法靠加权平均从分片结果还原。
"""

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
            raise SystemExit(f"[merge] 读取失败 {f}: {type(exc).__name__}: {exc}")
    return out


def merge(d: Path, keep_shards: bool = True) -> int:
    pair_shards = _load_shards(d, "pairs")
    man_shards = _load_shards(d, "manifest")
    if not pair_shards:
        if (d / "pairs.json").is_file():
            print("[merge] 没有分片文件，但 pairs.json 已存在 —— 单进程产物，跳过")
            return 0
        raise SystemExit(f"[merge] {d} 下既没有 pairs_shard*.json 也没有 pairs.json")
    if len(pair_shards) != len(man_shards):
        raise SystemExit(f"[merge] 分片数不一致: pairs {len(pair_shards)} "
                         f"vs manifest {len(man_shards)} —— 可能有分片没跑完，"
                         f"不要在数据不全的情况下合并")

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

    # 所有分片必须来自同一份配置，否则合出来的是两个不同实验的混合物
    shas = {j.get("summary", {}).get("configuration_sha256") for _f, j in man_shards}
    shas.discard(None)
    if len(shas) > 1:
        raise SystemExit(f"[merge] 分片来自不同配置 (sha256 有 {len(shas)} 种)，拒绝合并")
    grippers = {j.get("summary", {}).get("gripper_scale") for _f, j in man_shards}
    if len(grippers) != 1 or not gripper0:
        raise SystemExit(f"[merge] 分片夹爪标识缺失或不一致: {grippers}")

    usable = [r for r in records if not r.get("status")]
    # 汇总在合并后重算：中位数/去重计数没法从分片结果加权还原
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

    print(f"[merge] {len(pair_shards)} 个分片 -> pairs.json / manifest.json")
    print(f"        {len(usable)} 对 / {len(objects)} 对象 / "
          f"{summary['distinct_bases']} 个 base")
    print(f"        失败 {len(failures)}  control 未认证 {len(control_failures)}"
          f"  negative 丢弃 {len(intervention_failures)}")
    print(f"        复杂度桶 requested={req} realized={bins}")
    return len(usable)


def main(argv=None):
    ap = argparse.ArgumentParser(description="合并并行分片的索引")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--drop-shard-files", action="store_true",
                    help="合并后删除 *_shardNNN.json（默认保留，便于排查）")
    args = ap.parse_args(argv)
    n = merge(Path(args.dir), keep_shards=not args.drop_shard_files)
    return 0 if n > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

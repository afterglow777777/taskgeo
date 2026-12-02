"""Join once-completed disjoint full-generation shards, retaining all failures."""
import argparse
import json
from pathlib import Path

from .reference import json_write


def merge(root, shard_count, base_list):
    root = Path(root)
    target = root / "dataset_manifest.json"
    if target.exists(): raise RuntimeError("Full manifest already consumed")
    shards = [json.loads((root / f"dataset_manifest_shard{i:03d}.json").read_text(encoding="utf-8-sig"))
              for i in range(shard_count)]
    baseline = shards[0]
    records, failed, controls, interventions, block_attempts = [], [], [], [], []
    pairs, objects = [], []
    for i, item in enumerate(shards):
        for key in ("train_bases", "val_bases", "source_identity", "source_settings", "mode"):
            if item[key] != baseline[key]: raise RuntimeError("Shard identity mismatch: " + key)
        if item["label_status"] != "PREPARED_PENDING_INTENT_AND_PILOT_GATES":
            raise RuntimeError("Shard sidecars have not completed")
        records.extend(item["records"])
        failed.extend(item["summary"]["failures"])
        controls.extend(item["summary"]["control_failures"])
        interventions.extend(item["summary"]["intervention_failures"])
        block_attempts.extend(item["summary"]["block_approach_attempts"])
        pairs.extend(json.loads((root / f"pairs_shard{i:03d}.json").read_text(encoding="utf-8-sig"))["records"])
        objects.extend(json.loads((root / f"manifest_shard{i:03d}.json").read_text(encoding="utf-8-sig"))["objects"])
    if len({r["file"] for r in records}) != len(records): raise RuntimeError("Duplicate output across shards")
    expected = json.loads(Path(base_list).read_text(encoding="utf-8-sig"))
    for split in ("train", "val"):
        if set(expected[split]) != set(baseline[split + "_bases"]): raise RuntimeError("Full base declaration changed")
    if len(expected["train"]) != 310 or len(expected["val"]) != 32:
        raise RuntimeError("Expected existing PGI 310 train + independent 32 heldout")
    baseline["records"] = records
    baseline["summary"] = dict(declared_base_count=342, exported_base_count=len({r["base_id"] for r in records}),
        failures=failed, control_failures=controls, intervention_failures=interventions,
        block_approach_attempts=block_attempts,
        records=len(records), cpu_seconds=sum(s["summary"]["cpu_seconds"] for s in shards),
        wall_seconds=sum(s["summary"]["wall_seconds"] for s in shards), wall_semantics="sum of shard wall times, not elapsed")
    json_write(target, baseline)
    json_write(root / "pairs.json", dict(summary=baseline["summary"], records=pairs))
    json_write(root / "manifest.json", dict(summary=baseline["summary"], objects=objects))
    return baseline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True); parser.add_argument("--shards", required=True, type=int)
    parser.add_argument("--base-list", required=True)
    args = parser.parse_args(argv)
    merge(args.data_root, args.shards, args.base_list)


if __name__ == "__main__": main()

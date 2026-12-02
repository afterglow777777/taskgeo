"""Freeze ordered S4/S7 indices and recipes before starting training."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "training"

from .contract import add_frozen_grasp, index_tip, make_plan, read_json, require, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tip-manifest", required=True)
    parser.add_argument("--mode", required=True, choices=("fingertip", "unified"))
    parser.add_argument("--source-lock", required=True)
    parser.add_argument("--frozen-root", required=True)
    parser.add_argument("--e60-config", required=True)
    parser.add_argument("--out", required=True, help="new immutable plan directory")
    parser.add_argument("--training-output", required=True)
    for key in ("train-index", "val-index", "train-hashes", "val-hashes", "train-cache", "val-cache",
                "train-manifest", "val-manifest"):
        parser.add_argument("--grab-" + key)
    args = parser.parse_args()
    out = Path(args.out)
    require(not out.exists() and not Path(args.training_output).exists(), "output already exists")
    index = index_tip(args.tip_manifest)
    config = read_json(args.e60_config)
    require(set(index["train_bases"]) == set(config["split_bases"]["train"]), "must retain all frozen 310 training IDs")
    expected_val = {"base_%05d" % n for n in range(50000, 50032)} - {"base_50004"}
    require(set(index["val_bases"]) == expected_val, "independent actual 31 validation IDs changed")
    if args.mode == "unified":
        fields = {key: getattr(args, "grab_" + key) for key in ("train_index", "val_index", "train_hashes",
                  "val_hashes", "train_cache", "val_cache", "train_manifest", "val_manifest")}
        require(all(value for key, value in fields.items() if not key.endswith("hashes")),
                "S7 requires real frozen grasp indices/caches/manifests")
        index = add_frozen_grasp(index, **fields)
    out.mkdir(parents=True)
    index_path = out / "TRAIN_INDEX.json"
    write_json(index_path, index, exclusive=True)
    plan = make_plan(index_path, args.source_lock, args.frozen_root, args.e60_config,
                     mode=args.mode, output=args.training_output)
    write_json(out / "TRAIN_PLAN.json", plan, exclusive=True)
    print(str(out / "TRAIN_PLAN.json"))


if __name__ == "__main__":
    main()

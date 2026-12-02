
"""Aggregate the frozen Fig. 3 Isaac records using the original breakdown metrics."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

METHODS = ("ours", "neugraspnet", "equigiga", "vgn", "economicgrasp", "icgnet",
           "contact_graspnet", "graspnet", "graspgen")
DATASETS = ("giga", "egad", "gso", "graspnet")
LAYOUTS = ("packed", "pile")


def flag(value):
    return {"True": 1, "False": 0}[value]


def metrics(data):
    physical_attempts = sum(int(row["physical_attempts"]) for row in data)
    initial_objects = sum(int(row["initial_objects"]) for row in data)
    return {
        "n": len(data),
        "FGSR": sum(flag(row["first_grasp_success"]) for row in data) / len(data),
        "GSR": (sum(int(row["physical_successes"]) for row in data) / physical_attempts
                if physical_attempts else None),
        "DR": sum(int(row["objects_removed"]) for row in data) / initial_objects,
        "clear": sum(flag(row["cleared"]) for row in data) / len(data),
    }


def summarize(path):
    by_method = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            method, scene_id = row["method"], row["scene_id"]
            if method not in METHODS or scene_id in by_method[method]:
                raise ValueError(f"Unknown method or duplicate episode: {method}/{scene_id}")
            if scene_id.split("/")[:2] != [row["dataset"], row["layout"]]:
                raise ValueError(f"Inconsistent scene key: {scene_id}")
            if int(row["initial_objects"]) != 5:
                raise ValueError(f"Expected five initial objects: {scene_id}")
            by_method[method][scene_id] = row
    common = set(by_method[METHODS[0]])
    if set(by_method) != set(METHODS) or any(set(g) != common for g in by_method.values()):
        raise ValueError("Expected exactly the same paired scenes across all nine methods")
    cells = tuple((ds, layout) for ds in DATASETS for layout in LAYOUTS)
    if Counter(tuple(scene.split("/")[:2]) for scene in common) != dict.fromkeys(cells, 20):
        raise ValueError("Expected 20 scenes in each of the eight settings")
    methods = {}
    for method in METHODS:
        rows = list(by_method[method].values())
        breakdown = {"all": metrics(rows)}
        for dataset in DATASETS:
            dataset_rows = [row for row in rows if row["dataset"] == dataset]
            breakdown[dataset] = metrics(dataset_rows)
            for layout in LAYOUTS:
                breakdown[f"{dataset}/{layout}"] = metrics(
                    [row for row in dataset_rows if row["layout"] == layout]
                )
        for layout in LAYOUTS:
            breakdown[layout] = metrics([row for row in rows if row["layout"] == layout])
        methods[method] = breakdown
    return {"paired_scenes": len(common), "datasets": list(DATASETS), "layouts": list(LAYOUTS), "methods": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="archived official breakdown JSON")
    args = parser.parse_args()
    report = summarize(args.episodes)
    if args.reference:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        if report != reference:
            raise SystemExit("Computed results differ from the frozen official reference")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

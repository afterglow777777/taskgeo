"""Recompute simulation metrics from the supplementary source-data CSVs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean, median


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def flag(value):
    if value not in ("True", "False"):
        raise ValueError(f"Invalid boolean: {value!r}")
    return value == "True"


def harmonic(values):
    return 0.0 if 0 in values else 1.0 / fmean(1.0 / value for value in values)


def pybullet(root):
    counts = read_rows(root / "per_setting_counts.csv")
    rounds = read_rows(root / "rounds.csv")
    by_setting = defaultdict(list)
    identities = set()
    for row in rounds:
        key = (row["method"], row["setting"])
        identity = (*key, row["scene_round"])
        if identity in identities:
            raise ValueError(f"Duplicate round: {identity}")
        identities.add(identity)
        by_setting[key].append(row)

    methods = defaultdict(dict)
    field_pairs = {
        "successes": "success_count",
        "initial_objects": "initial_objects",
        "executed": "execution_count",
        "planning_calls": "planning_calls",
        "no_output": "no_output_calls",
    }
    missing = []
    for row in counts:
        method, setting = row["name"], row["cell"]
        if setting in methods[method]:
            raise ValueError(f"Duplicate cell: {method}/{setting}")
        cell_rounds = by_setting.pop((method, setting), [])
        if flag(row["round_source_available"]):
            if len(cell_rounds) != int(row["rounds"]):
                raise ValueError(f"Round count mismatch: {method}/{setting}")
            for count_field, round_field in field_pairs.items():
                if row[count_field] and sum(int(r[round_field]) for r in cell_rounds) != int(row[count_field]):
                    raise ValueError(f"Count mismatch: {method}/{setting}/{count_field}")
        else:
            if cell_rounds:
                raise ValueError(f"Unexpected rounds: {method}/{setting}")
            missing.append([method, setting])
        successes, initial = int(row["successes"]), int(row["initial_objects"])
        executed = int(row["executed"]) if row["executed"] else None
        methods[method][setting] = {
            "successes": successes,
            "initial": initial,
            "executed": executed,
            "DR": successes / initial,
            "GSR": successes / executed if executed else None,
        }
    if by_setting:
        raise ValueError(f"Rounds without a setting: {list(by_setting)}")
    if len(methods) != 9 or any(len(cells) != 18 for cells in methods.values()):
        raise ValueError("Expected nine methods with 18 settings each")

    summaries = {}
    for method, settings in methods.items():
        cells = list(settings.values())
        dr = [row["DR"] for row in cells]
        gsr = [row["GSR"] for row in cells]
        successes = sum(row["successes"] for row in cells)
        total_objects = sum(row["initial"] for row in cells)
        complete = all(value is not None for value in gsr)
        summaries[method] = {
            "harmonic_DR_percent": 100 * harmonic(dr),
            "mean_DR_percent": 100 * fmean(dr),
            "pooled_DR_percent": 100 * successes / total_objects,
            "mean_GSR_percent": 100 * fmean(gsr) if complete else None,
            "pooled_GSR_percent": 100 * successes / sum(row["executed"] for row in cells) if complete else None,
            "per_setting_DR_percent": {name: 100 * row["DR"] for name, row in settings.items()},
        }
    return {"round_rows": len(rounds), "cells_without_rounds": missing, "methods": summaries}


def summarize_paired(values, threshold):
    return {
        "mean": fmean(values),
        "median": median(values),
        "outlier_threshold": threshold,
        "above_threshold": sum(value > threshold for value in values),
    }


def push_press(root):
    summaries = {}
    for task, expected in (("push", 90), ("press", 28)):
        rows = read_rows(root / f"{task}_scenes.csv")
        attempts = defaultdict(dict)
        for attempt in read_rows(root / f"{task}_candidate_attempts.csv"):
            key = (attempt["scene_id"], attempt["method"])
            rank = int(attempt["rank"])
            if rank in attempts[key]:
                raise ValueError(f"Duplicate attempt: {key}/{rank}")
            attempts[key][rank] = attempt
        if len(rows) != expected or len({row["scene_id"] for row in rows}) != expected:
            raise ValueError(f"Expected {expected} distinct {task} scenes")
        paired = []
        methods = ("taskgeo", "direct", "truth")
        for row in rows:
            for method in methods:
                key = (row["scene_id"], method)
                slots = attempts.pop(key, {})
                if set(slots) != {1, 2, 3}:
                    raise ValueError(f"Expected three candidate slots: {key}")
                observed = {
                    "first_valid": slots[1]["status"] == "verified_physical",
                    "candidate_available": any(flag(slot["candidate_available"]) for slot in slots.values()),
                    "any_success": any(flag(slot["success"]) for slot in slots.values()),
                }
                for field, value in observed.items():
                    if flag(row[f"{method}_{field}"]) != value:
                        raise ValueError(f"Candidate / scene mismatch: {key}/{field}")
            common = flag(row["taskgeo_first_valid"]) and flag(row["direct_first_valid"])
            if common != flag(row["paired_taskgeo_direct"]):
                raise ValueError(f"Incorrect pair status: {row['scene_id']}")
            if common:
                paired.append(row)
        if attempts:
            raise ValueError(f"Attempts without a scene or method: {list(attempts)}")
        thresholds = (
            {"tilt_deg": 10, "distance_error_mm": 10}
            if task == "push"
            else {"tilt_deg": 0.1, "tcp_slip_mm": 0.1}
        )
        summaries[task] = {
            "scenes": len(rows),
            "paired_scenes": len(paired),
            "paired_objects": len({row["object_id"] for row in paired}),
            "methods": {
                method: {
                    "candidate_coverage": sum(flag(row[f"{method}_candidate_available"]) for row in rows),
                    "any_success": sum(flag(row[f"{method}_any_success"]) for row in rows),
                    "valid_first_attempt": sum(flag(row[f"{method}_first_valid"]) for row in rows),
                    "paired_first_attempt_metrics": {
                        field: summarize_paired(
                            [float(row[f"{method}_first_{field}"]) for row in paired],
                            threshold,
                        )
                        for field, threshold in thresholds.items()
                    } if method != "truth" else None,
                }
                for method in methods
            },
        }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to the supplementary 08_raw_results directory")
    parser.add_argument("--experiment", choices=("pybullet", "push_press", "all"), default="all")
    args = parser.parse_args()
    checks = {"pybullet": pybullet, "push_press": push_press}
    result = {
        name: check(args.results / name)
        for name, check in checks.items()
        if args.experiment in ("all", name)
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Replay task selection on archived Fig. 4 predictions and feasibility records."""
import argparse
import csv
import json
import math
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    fixtures = parser.parse_args().fixtures

    for case in json.loads((fixtures / "recorded_candidates.json").read_text(encoding="utf-8")):
        candidates = sorted(case["records"], key=lambda row: row["original_stable_rank"])
        eligible = [row for row in candidates if row["task_feasible"]]
        original = candidates[0]
        selected = eligible[0] if eligible else original
        assert original["index"] == case["A_index"]
        assert selected["index"] == case["B_index"]
        assert len(eligible) == case["feasible_count"]
        print(f'{case["key"]}: {original["index"]} -> {selected["index"]} '
              f'(original rank {selected["original_stable_rank"]})')

    with (fixtures / "prediction_candidates.csv").open(encoding="utf-8", newline="") as f:
        candidates = sorted(csv.DictReader(f), key=lambda row: int(row["native_rank"]))
    eligible = [
        row for row in candidates
        if row["bilateral"] == "True" and row["lp_status"] == "optimal"
        and row["predicted_torque_capacity_Nm"]
    ]
    original = candidates[0]
    preferred = max(eligible, key=lambda row: float(row["predicted_torque_capacity_Nm"]))
    assert original["proposal_id"] == "110" and not original["predicted_torque_capacity_Nm"]
    assert preferred["proposal_id"] == "90" and preferred["native_rank"] == "4"
    assert len(eligible) == 11
    print(f'lever preference: {original["proposal_id"]} -> {preferred["proposal_id"]} '
          f'({float(preferred["predicted_torque_capacity_Nm"]):.2f} N m)')

    with (fixtures / "selection_sweep.csv").open(encoding="utf-8", newline="") as f:
        sweep = list(csv.DictReader(f))
    for run in sweep:
        threshold = 1.2 * float(run["task_torque_Nm"])
        assert math.isclose(threshold, float(run["predicted_threshold_Nm"]))
        picked = next(row for row in eligible
                      if float(row["predicted_torque_capacity_Nm"]) >= threshold - 1e-12)
        assert picked["proposal_id"] == run["selected_proposal"]
        assert picked["native_rank"] == run["native_rank"]
    print("historical threshold sweep: " + ", ".join(run["selected_proposal"] for run in sweep))


if __name__ == "__main__":
    main()

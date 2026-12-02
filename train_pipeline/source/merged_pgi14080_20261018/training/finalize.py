"""Root one-pass complete-epoch/fixed-final/source/RNG/cost verification.

This is a CPU engineering review. It never selects on synthetic validation
or public physical scores and never reruns a training phase.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "training"

from .contract import FINAL_PHASE, PHASES, RICH_PHASES, read_json, require, sha, validate_plan, write_json
from .dataset import CompleteDataset, load_precheck
from .frozen import load_frozen
from .run_stage import model_kwargs, require_meter, utc


def costs_once(ledger, prefix):
    import json
    with Path(ledger).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    costs = []
    for phase in ("precheck", *PHASES):
        tag = prefix + "_" + phase
        matches = [row for row in rows if row.get("tag") == tag]
        require(len(matches) == 1, "cost tag missing or duplicated: " + tag)
        row = matches[0]
        require(row.get("kind") == ("generate" if phase == "precheck" else "train")
                and row.get("exit_code") == 0, "actual cost phase failed or wrong kind")
        for key in ("wall_h", "cpu_h", "gpu_h"):
            require(isinstance(row.get(key), (int, float)) and math.isfinite(row[key]) and row[key] >= 0,
                    "missing/nonfinite measured cost: " + key)
        costs.append(row)
    return costs


def finite_tensors(torch, value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite_tensors(torch, item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tensors(torch, item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def verify(plan_path, ledger, tag_prefix, output, tag):
    require_meter(tag)
    require(not Path(output).exists(), "root final review already consumed")
    plan = read_json(plan_path)
    validate_plan(plan)
    index = read_json(plan["index_path"])
    rows = sum(record["split"] == "train" for record in index["records"])
    root = Path(plan["output"])
    chain = read_json(root / "CHAIN_TERMINAL.json")
    require(chain["status"] == "TRAINED_PENDING_ROOT_FINAL_VERIFY" and chain["plan_sha256"] == sha(plan_path),
            "no complete finite training chain")
    precheck = load_precheck(plan["index_path"], root / "INPUT_PRECHECK.json")
    api = load_frozen(plan["frozen_root"], plan["source_lock"])
    import torch
    costs = costs_once(ledger, tag_prefix)
    verified = {}
    for phase in PHASES:
        recipe = plan["recipes"][phase]
        path = root / phase / "final.pt"
        terminal = read_json(root / phase / "TERMINAL.json")
        require(path.name == "final.pt" and terminal["final_sha256"] == sha(path), "fixed-final checkpoint changed")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        require(saved.get("complete") is True and saved.get("final_epoch_only") is True
                and saved.get("selection_use") is False and saved["phase"] == phase
                and saved["epoch"] == recipe["start_epoch"] + recipe["epochs"], "incomplete/wrong checkpoint epoch")
        identity = saved["identity"]
        require(identity["plan_sha256"] == sha(plan_path) and identity["index_sha256"] == plan["index_sha256"]
                and identity["source_lock_sha256"] == plan["source_lock_sha256"]
                and identity["cost_tag"] == tag_prefix + "_" + phase
                and identity["adapter_sources"] == plan["adapter_sources"], "checkpoint provenance differs")
        history = saved["history"]
        import json
        with (root / phase / "history.jsonl").open(encoding="utf-8") as stream:
            disk_history = [json.loads(line) for line in stream if line.strip()]
        require(history == disk_history, "checkpoint history differs from actual epoch journal")
        steps = math.ceil(rows / recipe["batch_size"])
        require(len(history) == recipe["epochs"] and saved["steps_per_epoch"] == steps, "incomplete history")
        for number, record in enumerate(history, 1):
            require(record["epoch"] == number and record["samples"] == rows and record["batches"] == steps,
                    "missing/repeated/partial epoch")
            require(record["elapsed_s"] > 0 and record["fd_after"] is not None
                    and all(math.isfinite(v) for v in record["loss"].values()), "missing FD/time/finite loss")
            if phase not in RICH_PHASES:
                require(record["global_geometry_epoch"] == recipe["start_epoch"] + number, "wrong E30/E60 chronology")
        require(saved["scheduler"]["last_epoch"] == steps * recipe["epochs"], "skipped optimizer/scheduler update")
        require(all(key in saved for key in ("optimizer", "scheduler", "scaler", "rng")), "training state missing")
        require(set(saved["rng"]) == {"python", "numpy", "torch", "cuda"}
                and torch.is_tensor(saved["rng"]["torch"]) and saved["rng"]["torch"].dtype == torch.uint8
                and isinstance(saved["rng"]["cuda"], list) and saved["rng"]["cuda"]
                and all(torch.is_tensor(r) and r.dtype == torch.uint8 for r in saved["rng"]["cuda"]), "RNG incomplete")
        require(saved["optimizer"]["state"] and saved["scaler"]
                and finite_tensors(torch, saved["state_dict"]) and finite_tensors(torch, saved["optimizer"])
                and finite_tensors(torch, saved["scaler"]), "nonfinite/missing trained tensors or optimizer")
        for state in saved["optimizer"]["state"].values():
            require(float(state["step"]) == steps * recipe["epochs"], "optimizer skipped or repeated a real update")
        groups = saved["optimizer"]["param_groups"]
        peaks = ([recipe["backbone_lr"], recipe["rich_heads_lr"]] if phase in RICH_PHASES else [recipe["lr"]])
        require(len(groups) == len(peaks), "optimizer parameter grouping changed")
        for group, peak in zip(groups, peaks):
            require(group["initial_lr"] == peak and group["weight_decay"] == plan["shared"]["weight_decay"]
                    and math.isclose(group["lr"], peak * recipe["min_lr_ratio"], rel_tol=1e-10, abs_tol=1e-14),
                    "actual learning rate history/floor differs from frozen recipe")
        kwargs = model_kwargs(saved["config"])
        model = (api["rich_model"].RichTaskGeoNet(**kwargs, margin_scales=plan["margin_scales"])
                 if phase in RICH_PHASES else api["taskgeo"].TaskGeoNet(**kwargs))
        model.load_state_dict(saved["state_dict"], strict=True)
        require(saved["config"]["n_input"] == 2048 and saved["config"]["model"]["in_channels"] == 18,
                "model input architecture changed")
        parent_name = {"geometry30": None, "geometry60": "geometry30", "rich24": "geometry60", "rich60": None, "rich30c": None, "rich60c": None}[phase]
        parent = None if parent_name is None else root / parent_name / "final.pt"
        if recipe.get("parent_checkpoint"):
            parent = Path(recipe["parent_checkpoint"])
        require(identity["parent_checkpoint_sha256"] == (sha(parent) if parent else None), "wrong own E30/E60 initializer")
        probe = read_json(root / phase / "INPUT_PROBE_RECEIPT.json")
        require(probe["bytes_match"] is True and probe["input_probe_sha256"] == sha(root / phase / "INPUT_PROBE.npz"),
                "actual input save mismatch")
        # Recompute one representative row at its original epoch/index seed.
        # This is a model-input engineering check, not validation selection.
        dataset = CompleteDataset(index, api, saved["config"], split="train", rich=phase in RICH_PHASES,
                                  seed=recipe["seed"], source_stats=precheck["files"])
        try:
            expected = dataset[0]
            import numpy as np
            with np.load(root / phase / "INPUT_PROBE.npz", allow_pickle=False) as actual:
                require(set(actual.files) == set(expected)
                        and all(actual[key].dtype == expected[key].numpy().dtype
                                and actual[key].shape == tuple(expected[key].shape)
                                and actual[key].tobytes() == expected[key].numpy().tobytes() for key in expected),
                        "actual saved input tensor differs from frozen sampling/labels")
        finally:
            dataset.close()
        validation = saved["validation"]
        if phase != "geometry30":
            require(validation["rows"] == sum(r["split"] == "val" for r in index["records"])
                    and validation["selection_use"] is False and validation["engineering_only"] is True,
                    "validation changed split or selected checkpoint")
        verified[phase] = dict(final_sha256=sha(path), epochs=recipe["epochs"], rows_per_epoch=rows,
            updates=steps * recipe["epochs"], first_loss=history[0]["loss"]["total"],
            last_loss=history[-1]["loss"]["total"], max_fd=max(r["fd_after"] for r in history))
    geometry_declined = (verified["geometry60"]["last_loss"] < verified["geometry30"]["first_loss"]
                         if "geometry30" in verified else True)
    rich_declined = verified[FINAL_PHASE]["last_loss"] < verified[FINAL_PHASE]["first_loss"]
    result = dict(schema="root_paradigm_training_verification_v1", utc=utc(),
                  status="PASS" if geometry_declined and rich_declined else "ENGINEERING_GATE_FAILED_LOSS_NOT_DECLINED",
                  passed=geometry_declined and rich_declined, plan_sha256=sha(plan_path), mode=plan["mode"],
                  source_lock_sha256=plan["source_lock_sha256"], index_sha256=plan["index_sha256"],
                  precheck_sha256=sha(root / "INPUT_PRECHECK.json"), stages=verified, costs=costs,
                  cost_wall_h=sum(r["wall_h"] for r in costs), final_checkpoint=str(root / FINAL_PHASE / "final.pt"),
                  final_sha256=verified[FINAL_PHASE]["final_sha256"], public_results_use=False,
                  validation_selection_use=False, actual_cuda_inference_verified=False,
                  review_cost_tag=tag, review_cost_pending_outer_meter_exit=True)
    write_json(output, result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--tag-prefix", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tag", required=True, help="unique outer eval cost tag for this CPU review")
    args = parser.parse_args()
    result = verify(args.plan, args.ledger, args.tag_prefix, args.out, args.tag)
    print(result["status"])
    sys.exit(0 if result["passed"] else 2)


if __name__ == "__main__":
    main()

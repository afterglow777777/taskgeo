"""One finite measured training phase; no automatic resume or retry of a run."""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "training"

from .contract import FINAL_PHASE, PHASES, RICH_PHASES, read_json, require, sha, validate_plan, write_json
from .dataset import CompleteDataset, load_precheck, verify_files_once
from .frozen import load_frozen


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fd_count():
    path = Path("/proc/self/fd")
    return len(list(path.iterdir())) if path.is_dir() else None


def require_meter(expected_tag):
    """Check the actual ancestor, not a caller-controlled environment boolean."""
    require(sys.platform == "linux", "formal server training/precheck requires Linux")
    pid = os.getppid()
    for _ in range(64):
        if pid <= 0:
            break
        path = Path("/proc") / str(pid)
        try:
            argv = (path / "cmdline").read_bytes().decode().split("\0")
            if any(Path(a).name == "cost_meter.py" for a in argv) and "--tag" in argv:
                require(argv[argv.index("--tag") + 1] == expected_tag, "outer cost tag differs")
                return
            stat = (path / "stat").read_text().rsplit(")", 1)[1].split()
            pid = int(stat[1])
        except FileNotFoundError:
            break
    raise ValueError("one actual cost_meter ancestor required")


def model_kwargs(config):
    source = config["model"]
    return dict(k=source["k"], edge_dims=tuple(source["edge_dims"]), q_k=source["q_k"],
                q_feat=source["q_feat"], local_geo=source["local_geo"])


def set_seed(torch, seed):
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def strict_previous(torch, path, plan_sha, phase, epoch):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    require(checkpoint.get("complete") is True and checkpoint.get("phase") == phase
            and checkpoint.get("epoch") == epoch and checkpoint["identity"]["plan_sha256"] == plan_sha,
            "previous stage is incomplete or from another run")
    return checkpoint


def initialize(api, torch, plan, phase, output, config):
    kwargs = model_kwargs(config)
    parent_sha = None
    if phase in ("rich30c", "rich60c"):
        # continuation: rich30c from the unified rich60 epoch-11 state, rich60c from rich30c's final
        # (epoch 30) weights; same index and source lock required
        parent = Path(plan["recipes"][phase]["parent_checkpoint"])
        old = torch.load(parent, map_location="cpu", weights_only=False)
        require(old.get("phase") == {"rich30c": "rich60", "rich60c": "rich30c"}[phase]
                and old.get("epoch") == plan["recipes"][phase]["start_epoch"]
                and old["identity"]["index_sha256"] == plan["index_sha256"]
                and old["identity"]["source_lock_sha256"] == plan["source_lock_sha256"],
                "continuation parent is not the unified rich60 epoch-11 state on the same data")
        model = api["rich_model"].RichTaskGeoNet(**kwargs, margin_scales=plan["margin_scales"])
        model.load_state_dict(old["state_dict"], strict=True)
        parent_sha = sha(parent)
    elif phase in ("rich60", "rich30"):
        # cold; all frozen rich heads trained jointly from the declared seed
        model = api["rich_model"].RichTaskGeoNet(**kwargs, margin_scales=plan["margin_scales"])
    elif phase == "geometry30":
        model = api["taskgeo"].TaskGeoNet(**kwargs)  # cold; no historical grasp weights
    elif phase == "geometry60":
        parent = output.parent / "geometry30/final.pt"
        old = strict_previous(torch, parent, sha(plan["plan_path"]), "geometry30", 30)
        model = api["taskgeo"].TaskGeoNet(**kwargs)
        model.load_state_dict(old["state_dict"], strict=True)
        parent_sha = sha(parent)
    else:
        parent = output.parent / "geometry60/final.pt"
        old = strict_previous(torch, parent, sha(plan["plan_path"]), "geometry60", 60)
        model = api["train_taskgeo_rich"].model_from_e60("R", old, plan["margin_scales"])
        parent_sha = sha(parent)
    return model, parent_sha


def validate_once(api, torch, model, dataset, parameters, device, arm):
    loader = api["train_taskgeo_rich"].make_loader(dataset, parameters, 0, train=False)
    totals, coverage, seen = {}, {}, 0
    model.eval()
    with torch.no_grad():
        for original in loader:
            batch = api["train_taskgeo_rich"].batch_to_device(original, device)
            out = model(batch["x"], batch["queries"], batch["d_max"])
            total, parts, stats = api["train_taskgeo_rich"].loss_for(arm, out, batch, parameters)
            require(bool(torch.isfinite(total)), "validation nonfinite loss")
            size = int(batch["x"].shape[0])
            seen += size
            for key, value in {"total": total, **parts}.items():
                require(bool(torch.isfinite(value)), "validation nonfinite component")
                totals[key] = totals.get(key, 0.0) + float(value) * size
            for key, value in stats.items():
                coverage[key] = coverage.get(key, 0) + int(value)
    require(seen == len(dataset), "validation did not traverse every row")
    return dict(rows=seen, loss={k: v / seen for k, v in totals.items()}, coverage=coverage,
                selection_use=False, engineering_only=True)


def input_probe(dataset, output):
    """Disk round-trip of the real frozen sampler output; no extra augmentation."""
    import numpy as np
    first = dataset[0]
    second = dataset[0]
    arrays = {key: value.numpy() for key, value in first.items()}
    require(all(np.array_equal(arrays[k], second[k].numpy()) for k in arrays),
            "same epoch/index produced conflicting online noise")
    path = output / "INPUT_PROBE.npz"
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(arrays) and all(saved[k].tobytes() == arrays[k].tobytes() for k in arrays),
                "saved actual model tensors differ bytewise")
    return dict(source=dataset.records[0]["file"], source_sha256=dataset.records[0]["file_sha256"],
                input_probe_sha256=sha(path), keys=sorted(arrays), bytes_match=True,
                augmentation="frozen_make_example_online_once", scope="representative_actual_training_row")


def run(plan_path, phase, precheck, expected_tag):
    require_meter(expected_tag)
    plan = read_json(plan_path)
    validate_plan(plan)
    index = read_json(plan["index_path"])
    original_config = read_json(plan["e60_config"])
    config = {key: original_config[key] for key in ("norm_scale", "norm_scale_source", "noise", "scale_rules",
              "n_input", "n_queries_train", "model", "input_layout", "view_dir_convention")}
    config.update(split_bases={s: index[s + "_bases"] for s in ("train", "val")},
                  split={"n_train_pairs": sum(r["split"] == "train" for r in index["records"]),
                         "n_val_pairs": sum(r["split"] == "val" for r in index["records"])},
                  selection_rule="fixed_last_complete_epoch", reference_e60_config_sha256=plan["e60_config_sha256"])
    config.update({key: original_config[key] for key in ("gripper", "geometry_sha256", "margin_scales")})
    output = Path(plan["output"]) / phase
    require(not output.exists(), "output already consumed; never resume or relaunch it")
    output.mkdir(parents=True)
    identity = dict(plan_sha256=sha(plan_path), index_sha256=plan["index_sha256"],
                    source_lock_sha256=plan["source_lock_sha256"], e60_config_sha256=plan["e60_config_sha256"],
                    adapter_sources=plan["adapter_sources"],
                    phase=phase, cost_tag=expected_tag)
    write_json(output / "INTENT.json", dict(utc=utc(), identity=identity), exclusive=True)
    datasets = []
    started = time.perf_counter()
    try:
        receipt = load_precheck(plan["index_path"], precheck)
        api = load_frozen(plan["frozen_root"], plan["source_lock"])
        import torch
        require(torch.cuda.is_available(), "formal training requires actual CUDA, no CPU fallback")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        parameters = {**plan["shared"], **plan["recipes"][phase], "loss_weights": plan["loss_weights"],
                      "margin_scales": plan["margin_scales"]}
        if phase not in RICH_PHASES:
            parameters["backbone_lr"] = parameters["lr"]
        set_seed(torch, parameters["seed"])
        plan["plan_path"] = str(Path(plan_path).resolve())
        model, parent_sha = initialize(api, torch, plan, phase, output, config)
        # Initializing new heads must not change the original dropout/noise stream.
        set_seed(torch, parameters["seed"])
        arm = "R" if phase in RICH_PHASES else "G"
        device = torch.device("cuda")
        model.to(device)
        train = CompleteDataset(index, api, config, split="train", rich=arm == "R",
                                seed=parameters["seed"], source_stats=receipt["files"])
        val = CompleteDataset(index, api, config, split="val", rich=arm == "R",
                              seed=parameters["seed"], source_stats=receipt["files"])
        datasets.extend((train, val))
        probe = input_probe(train, output)
        write_json(output / "INPUT_PROBE_RECEIPT.json", probe, exclusive=True)
        train.close()  # Do not fork an already-open parent SQLite handle into workers.
        # Each continuation intentionally creates fresh optimizer/scheduler/scaler.
        optimizer = api["train_taskgeo_rich"].optimizer_for(model, arm, parameters)
        steps = math.ceil(len(train) / parameters["batch_size"])
        warmup = int(round(parameters["warmup_epochs"] * steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            api["train_select"].build_lr_lambda(warmup, steps * parameters["epochs"],
                                               parameters["min_lr_ratio"], "cosine"))
        scaler = torch.cuda.amp.GradScaler(enabled=parameters["amp"],
                                          init_scale=1024.0 if arm == "R" else 65536.0)
        history = []
        identity.update(parent_checkpoint_sha256=parent_sha, imported_sources=api["source_hashes"])
        for epoch in range(parameters["epochs"]):
            before = fd_count()
            record = api["train_taskgeo_rich"].train_epoch(arm, model, train, parameters, epoch,
                optimizer, scheduler, scaler, device, output / "progress.json", identity)
            record.update(fd_before=before, fd_after=fd_count(), utc=utc(),
                          global_geometry_epoch=parameters["start_epoch"] + epoch + 1 if arm == "G" else None)
            require(record["samples"] == len(train) and record["batches"] == steps,
                    "incomplete epoch or changed update count")
            history.append(record)
            checkpoint = dict(state_dict=model.state_dict(), config=config, phase=phase,
                epoch=parameters["start_epoch"] + epoch + 1, local_epoch=epoch + 1,
                steps_per_epoch=steps, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(), rng=api["train_taskgeo_rich"].rng_state(),
                identity=identity, history=history, selection_use=False, complete=False)
            api["train_taskgeo_rich"].save_torch_atomic(output / "last.pt", checkpoint)
            api["train_taskgeo_rich"].write_history(output / "history.jsonl", history)
            print(json.dumps({"phase": phase, "epoch": checkpoint["epoch"], "rows": record["samples"],
                              "loss": record["loss"]["total"], "fd_after": record["fd_after"],
                              "elapsed_s": record["elapsed_s"]}), flush=True)
        require(len(history) == parameters["epochs"] and scheduler.last_epoch == steps * parameters["epochs"],
                "final epoch/update count differs")
        # The user explicitly requested training only; no heldout model forward pass.
        validation = None
        final = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        final.update(complete=True, validation=validation, final_epoch_only=True,
                     mode=plan["mode"], loss_weights=plan["loss_weights"], margin_scales=plan["margin_scales"])
        api["train_taskgeo_rich"].save_torch_atomic(output / "final.pt", final)
        # Inspect what was actually saved, including optimizer/RNG provenance.
        saved = torch.load(output / "final.pt", map_location="cpu", weights_only=False)
        require(saved["identity"] == identity and len(saved["history"]) == parameters["epochs"]
                and set(saved["state_dict"]) == set(model.state_dict())
                and all(torch.equal(saved["state_dict"][k], model.state_dict()[k].detach().cpu()) for k in model.state_dict())
                and all(k in saved for k in ("optimizer", "scheduler", "scaler", "rng")), "checkpoint round-trip mismatch")
        declined = history[-1]["loss"]["total"] < history[0]["loss"]["total"]
        result = dict(schema="paradigm_training_phase_terminal_v1", status="COMPLETE", utc=utc(), phase=phase,
                      final_sha256=sha(output / "final.pt"), epoch=saved["epoch"], rows_per_epoch=len(train),
                      steps_per_epoch=steps, total_updates=steps * parameters["epochs"],
                      loss_declined=declined, validation=validation, input_probe=probe, identity=identity,
                      runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                   device=torch.cuda.get_device_name(), fd_after=fd_count()),
                      actual_elapsed_s=time.perf_counter() - started, root_final_verification_pending=True)
        result["evaluation_run"] = False
        write_json(output / "TERMINAL.json", result, exclusive=True)
    except BaseException:
        write_json(output / "STOPPED.json", dict(status="FAILED", utc=utc(), phase=phase, identity=identity,
                   error=traceback.format_exc(), elapsed_s=time.perf_counter() - started), exclusive=True)
        raise
    finally:
        for dataset in datasets:
            dataset.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("precheck", "run"))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--precheck", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if args.command == "precheck":
        require_meter(args.tag)
        plan = read_json(args.plan)
        validate_plan(plan)
        verify_files_once(plan["index_path"], args.precheck)
    else:
        require(args.phase in PHASES, "phase required")
        run(args.plan, args.phase, args.precheck, args.tag)


if __name__ == "__main__":
    main()

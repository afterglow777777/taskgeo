"""Fixed-budget TaskGeo G/R scratch training on frozen Panda pairs.

All paths are explicit.  This module imports the frozen v1 label/model code
read-only; it never imports a checkpoint as initialization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

COUNTS = (2, 4, 8, 16, 48, 128, 310)
LOSS_WEIGHTS = {k: 1.0 for k in
                ("keep", "obs_off", "surf", "q_off", "normal", "contact", "candidate")}
STEPS_PER_EPOCH = 1250
EPOCHS = 60
BATCH_SIZE = 32
SEED = 0
MAX_AMP_ATTEMPTS = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, obj: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def selected_pairs(data_root: Path, manifest: dict, count: int) -> tuple[list[str], dict, dict, list[str]]:
    """Use exactly the data_curve60 fixed base order, without a new split."""
    if (manifest["source_bases"], manifest["source_pairs"],
            manifest["base_order_seed"], manifest["base_order_salt"]) != (310, 182739, 0, 20260925):
        raise ValueError("data_curve60 population/order contract differs")
    order = manifest["base_order"]
    if len(order) != 310 or len(set(order)) != 310:
        raise ValueError("base order is not a 310-base permutation")
    if hashlib.sha256(json.dumps(order).encode()).hexdigest() != manifest["base_order_sha256"]:
        raise ValueError("base-order digest differs")
    metadata = read_json(data_root / "pairs.json")
    records = metadata["records"]
    if len(records) != 182739:
        raise ValueError("frozen pair count differs")
    row = next((r for r in manifest["base_counts"] if r["bases"] == count), None)
    if row is not None and set(row["base_ids"]) != set(order[:count]):
        raise ValueError("requested prefix differs from data_curve60 manifest")
    if len({r["pair_id"] for r in records}) != len(records):
        raise ValueError("duplicate pair IDs")
    if {r["base_id"] for r in records} != set(order):
        raise ValueError("pair population differs from frozen base order")
    selected = {r["pair_id"]: r["base_id"] for r in records if r["base_id"] in set(order[:count])}
    if row is not None and len(selected) != row["pairs"]:
        raise ValueError("subset pair count differs from data_curve60")
    # Original TaskGeo loader glob-sorts paths; preserve this index order.
    files = [str(data_root / "pairs" / (pid + ".npz")) for pid in sorted(selected)]
    view0 = {pid.rpartition("_view")[0]: path for path in files
             for pid in (Path(path).stem,) if pid.endswith("_view0")}
    if any(Path(path).stem.rpartition("_view")[0] not in view0 for path in files):
        raise ValueError("selected subset contains a pair without view0")
    base_of = {path: selected[Path(path).stem] for path in files}
    return files, view0, base_of, sorted(set(selected.values()))


def repeated_indices(n: int, epoch: int) -> list[int]:
    """Original seed+1000*epoch no-replacement draw, cyclically fill 40k.

    For n >= 40k this is byte-for-byte the old index sampling law.  For a
    smaller prefix it repeats that epoch's permutation; every batch has 32.
    """
    if n <= 0 or epoch < 0:
        raise ValueError("empty subset or negative epoch")
    draw = np.random.RandomState(SEED + 1000 * epoch).choice(n, min(n, 40000), replace=False)
    indices = np.resize(draw, 40000)
    return indices.tolist()


def checked_retry_scale(attempt: int, old_scale: float, new_scale: float,
                        max_attempts: int = MAX_AMP_ATTEMPTS) -> None:
    """Accept only GradScaler's real scale reduction and a bounded retry."""
    if not 1 <= attempt <= max_attempts:
        raise ValueError("invalid AMP attempt number")
    if not (math.isfinite(old_scale) and math.isfinite(new_scale)
            and 0 < new_scale < old_scale):
        raise FloatingPointError(f"AMP overflow did not reduce finite scale: {old_scale} -> {new_scale}")
    if attempt == max_attempts:
        raise FloatingPointError(
            f"AMP gradients overflowed on all {max_attempts} attempts; final scale {new_scale}")


def optimizer_batch(model, batch, optimizer, scheduler, scaler, forward_loss,
                    *, epoch: int, batch_index: int) -> dict:
    """Exactly one successful optimizer/scheduler update for this fixed batch.

    Finite-loss AMP gradient overflows are retried with the same forward RNG and
    mutable buffers.  GradScaler performs its usual scale decrease on skips.
    The original batch order and 75,000 successful-update budget are intact.
    """
    import torch

    state = {"python": random.getstate(), "numpy": np.random.get_state(),
             "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
             "buffers": [(buf, buf.detach().clone()) for buf in model.buffers()]}
    scales = []
    for attempt in range(1, MAX_AMP_ATTEMPTS + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=True):
            loss, parts = forward_loss(model, batch)
        if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(v)) for v in parts.values()):
            raise FloatingPointError(f"nonfinite loss at epoch {epoch+1}, batch {batch_index}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                           for p in model.parameters())
        old_scale = float(scaler.get_scale())
        if not grads_finite:
            scaler.step(optimizer)  # GradScaler found_inf: skip, leave weights/optimizer unchanged.
            scaler.update()
            new_scale = float(scaler.get_scale())
            scales.append({"attempt": attempt, "from": old_scale, "to": new_scale})
            print(json.dumps({"event": "amp_gradient_overflow", "epoch": epoch+1,
                              "batch": batch_index, "attempt": attempt,
                              "scale_before": old_scale, "scale_after": new_scale}), flush=True)
            checked_retry_scale(attempt, old_scale, new_scale)
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"])
            torch.cuda.set_rng_state_all(state["cuda"])
            with torch.no_grad():
                for target, saved in state["buffers"]:
                    target.copy_(saved)
            continue
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"nonfinite gradient norm at epoch {epoch+1}, batch {batch_index}")
        scaler.step(optimizer)
        scaler.update()
        if float(scaler.get_scale()) < old_scale:
            raise FloatingPointError("AMP skipped optimizer update despite finite unscaled gradients")
        params_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        if not params_finite:
            raise FloatingPointError(f"nonfinite parameter after optimizer update at epoch {epoch+1}, batch {batch_index}")
        scheduler.step()
        return {"loss": loss.detach(), "parts": {k: v.detach() for k, v in parts.items()},
                "gradients_finite": grads_finite, "parameters_finite": params_finite,
                "gradient_norm": float(norm), "amp_overflow_retries": len(scales),
                "amp_scale_decreases": scales}
    raise AssertionError("unreachable AMP retry path")


def validate_e60(first: dict, second: dict) -> None:
    a, b = first["args"], second["args"]
    expected = {"seed": 0, "batch_size": 32, "epoch_pairs": 40000,
                "n_queries": 1024, "weight_decay": 1e-4, "amp": True,
                "train_all": True, "init_from": ""}
    for cfg in (a, b):
        for key, value in expected.items():
            if cfg.get(key) != value:
                raise ValueError(f"E60 {key} differs from fixed prescription")
    for key, value in {"epochs": 30, "lr": 1e-3, "warmup_epochs": 1.0,
                       "min_lr_ratio": 0.02}.items():
        if a.get(key) != value:
            raise ValueError(f"E60 first-stage {key} differs")
    for key, value in {"epochs": 60, "start_epoch": 30, "lr": 1e-5,
                       "warmup_epochs": 0.1, "min_lr_ratio": 0.1}.items():
        if (not math.isclose(b.get(key), value, rel_tol=1e-12)
                if isinstance(value, float) else b.get(key) != value):
            raise ValueError(f"E60 second-stage {key} differs")
    if first["split"]["n_train_pairs"] != 182739 or first["split"]["train_bases"] != 310:
        raise ValueError("E60 first-stage population differs")
    if second["split_bases"]["train"] != first["split_bases"]["train"]:
        raise ValueError("E60 30/60 base identities differ")
    for key in ("model", "scale_rules", "norm_scale", "noise", "n_input", "n_queries_train"):
        if first.get(key) != second.get(key):
            raise ValueError(f"E60 30/60 {key} differs")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=("G", "R"), required=True)
    ap.add_argument("--bases", type=int, choices=COUNTS, required=True)
    for name in ("data-root", "data-curve-manifest", "first-config", "second-config",
                 "rich-root", "label-cache", "source-manifest", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--reference-config", type=Path,
                    help="old G final config for 16/48/128; required for these counts")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--preflight-only", action="store_true",
                    help="one real CUDA batch, separate report; no formal checkpoint")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_workers < 0 or args.num_workers > 6:
        raise ValueError("num-workers must fit the global six-worker training budget")
    if args.bases in (16, 48, 128) and args.reference_config is None:
        raise ValueError("old G reference config is required for 16/48/128")
    if args.arm == "G" and args.bases not in (2, 4, 8):
        raise ValueError("G16/48/128/310 are reused, not retrained by this entry point")
    paths = {key: getattr(args, key.replace("-", "_")) for key in
             ("data-root", "data-curve-manifest", "first-config", "second-config",
              "rich-root", "label-cache", "source-manifest", "out")}
    required_files = [paths[k] for k in ("data-curve-manifest", "first-config", "second-config",
                                        "label-cache", "source-manifest")]
    if args.reference_config:
        required_files.append(args.reference_config)
    required_files += [paths["data-root"] / n for n in
                       ("pairs.json", "preflight.ok", "file_hashes.jsonl", "config_used.json")]
    models = paths["rich-root"] / "backend" / "repo" / "models"
    sources = [paths["rich-root"] / n for n in
               ("rich_model.py", "rich_losses.py", "rich_dataset.py", "rich_labels.py")]
    sources += [models / n for n in ("taskgeo.py", "taskgeo_data.py", "train_taskgeo.py", "train_select.py")]
    absent = [str(p) for p in required_files + sources if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"missing frozen input: {absent}")
    first, second = read_json(paths["first-config"]), read_json(paths["second-config"])
    validate_e60(first, second)
    manifest = read_json(paths["data-curve-manifest"])
    if Path(manifest["source_root"]).resolve() != paths["data-root"].resolve():
        raise ValueError("data root differs from frozen data_curve60 source_root")
    for name, expected in manifest["source_identity"].items():
        if sha256(paths["data-root"] / name) != expected:
            raise ValueError(f"frozen data identity differs: {name}")
    files, view0, base_of, selected_bases = selected_pairs(paths["data-root"], manifest, args.bases)
    absent_pairs = [path for path in files if not Path(path).is_file()]
    if absent_pairs:
        raise FileNotFoundError(f"subset contains missing pair files: {absent_pairs[:3]}")
    with sqlite3.connect(paths["label-cache"].as_uri() + "?mode=ro", uri=True) as db:
        cached = {row[0] for row in db.execute("SELECT pair_id FROM labels")}
    missing_labels = [Path(path).stem for path in files if Path(path).stem not in cached]
    if missing_labels:
        raise ValueError(f"rich cache lacks selected pairs: {missing_labels[:3]}")
    if args.reference_config:
        reference = read_json(args.reference_config)
        if (reference["split_bases"]["train"] != sorted(set(selected_bases)) or
                reference["split"]["n_train_pairs"] != len(files)):
            raise ValueError("old G reference config refers to another subset")
        for key in ("model", "noise", "n_input", "n_queries_train", "input_layout",
                    "view_dir_convention"):
            if reference[key] != second[key]:
                raise ValueError(f"old G reference {key} differs from E60")
    else:
        reference = second if args.bases == 310 else None
    sys.path.insert(0, str(models))
    sys.path.insert(0, str(paths["rich-root"]))
    import torch
    from torch.utils.data import DataLoader, Sampler
    from taskgeo import TaskGeoNet
    from taskgeo_data import resolve_scale_rules, worker_init
    from train_select import build_lr_lambda
    from rich_dataset import RichTaskGeoDataset
    from rich_model import RichTaskGeoNet, DEFAULT_MARGIN_SCALES
    from rich_losses import compute_rich_losses
    from train_taskgeo import compute_losses

    if not torch.cuda.is_available():
        raise RuntimeError("real CUDA required; no local CPU substitute")
    if reference is None:
        orig = first["args"]
        base_rules = {"sigma_max_per_max_gap": orig["sigma_max_frac"],
                      "sigma_low_per_max_gap": orig["sigma_low_frac"],
                      "sigma_low_mass": orig["sigma_low_mass"],
                      "d_max_per_sigma_max": orig["dmax_frac"] / orig["sigma_max_frac"]}
        rules, resolved = resolve_scale_rules(files, view0, n_pairs=orig["scale_pairs"],
                                              seed=SEED, base_rules=base_rules)
        norm_scale = resolved["norm_scale_auto_m"]
    else:
        rules, norm_scale = reference["scale_rules"], reference["norm_scale"]
        resolved = reference["resolved_scale_mm"]
    if args.bases == 310 and (rules != second["scale_rules"] or norm_scale != second["norm_scale"]):
        raise ValueError("310 preprocessing differs from E60")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    model_cfg = second["model"]
    kwargs = dict(k=model_cfg["k"], edge_dims=tuple(model_cfg["edge_dims"]),
                  q_k=model_cfg["q_k"], q_feat=model_cfg["q_feat"], local_geo=model_cfg["local_geo"])
    model = (RichTaskGeoNet(**kwargs, margin_scales=DEFAULT_MARGIN_SCALES)
             if args.arm == "R" else TaskGeoNet(**kwargs)).cuda()
    # Match the original base-model random stream after extra R head creation.
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    ds = RichTaskGeoDataset(files, view0, rules, norm_scale,
                            cache_path=paths["label-cache"], source_manifest=paths["source-manifest"],
                            source_config=paths["data-root"] / "config_used.json",
                            n_queries=1024, train=True, seed=SEED, base_of=base_of)
    if len(ds) != len(files):
        raise RuntimeError("training dataset length differs")
    class FixedSampler(Sampler):
        def __init__(self):
            self.epoch = 0
        def __iter__(self):
            return iter(repeated_indices(len(ds), self.epoch))
        def __len__(self):
            return 40000
    sampler = FixedSampler()
    loader = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True,
                        num_workers=args.num_workers, pin_memory=True,
                        worker_init_fn=worker_init, persistent_workers=False,
                        generator=torch.Generator().manual_seed(SEED))
    if len(loader) != STEPS_PER_EPOCH:
        raise RuntimeError("fixed 1250-step epoch contract differs")
    identity = {str(p): sha256(p) for p in required_files + sources}
    identity["data_curve_manifest_sha256"] = sha256(paths["data-curve-manifest"])
    identity["label_cache_sha256"] = sha256(paths["label-cache"])
    identity["trainer_sha256"] = sha256(Path(__file__))
    identity["base_prefix"] = manifest["base_order_sha256"]
    split = dict(second["split"], n_files=len(files), n_bases=args.bases,
                 train_bases=args.bases, train_bases_before_fraction=args.bases,
                 n_train_pairs=len(files))
    config = dict(arm=args.arm, bases=args.bases, base_ids=selected_bases,
                  n_pairs=len(files), batch_size=BATCH_SIZE, steps_per_epoch=STEPS_PER_EPOCH,
                  total_steps=EPOCHS * STEPS_PER_EPOCH, seed=SEED, epochs=EPOCHS,
                  amp=True, num_workers=args.num_workers, first_config=first,
                  second_config=second, reference_config=reference,
                  model=second["model"], n_input=2048, n_queries_train=1024,
                  noise=second["noise"], input_layout=second["input_layout"],
                  view_dir_convention=second["view_dir_convention"],
                  split=split, split_bases={"train": selected_bases, "val": [], "test": []},
                  norm_scale=norm_scale, scale_rules=rules, resolved_scale_mm=resolved,
                  margin_scales=list(DEFAULT_MARGIN_SCALES), loss_weights=LOSS_WEIGHTS,
                  rich_plan={"margin_scales": list(DEFAULT_MARGIN_SCALES)},
                  selection_rule="final_epoch", selection_use=False,
                  evaluation_policy="train_only_external_physical", identity=identity,
                  amp_max_attempts_per_batch=MAX_AMP_ATTEMPTS,
                  sampling="RandomState(seed+1000*epoch) choice without replacement then cyclic resize to 40000")
    out = paths["out"]
    out.mkdir(parents=True, exist_ok=True)
    config_path, last_path = out / "config.json", out / "last.pt"
    def new_stage(stage: int):
        lr = 1e-3 if stage == 0 else 1e-5
        warmup = 1250 if stage == 0 else 125
        ratio = .02 if stage == 0 else .1
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, build_lr_lambda(warmup, 37500, ratio, "cosine"))
        scaler = torch.cuda.amp.GradScaler(enabled=True, **({"init_scale": 1024.0} if stage else {}))
        return opt, sched, scaler
    def forward_loss(active_model, batch):
        pred = (active_model.forward_rich(batch["x"], batch["queries"], batch["d_max"])
                if args.arm == "R" else active_model(batch["x"], batch["queries"], batch["d_max"]))
        if args.arm == "R":
            total, parts, _ = compute_rich_losses(pred, batch, LOSS_WEIGHTS, DEFAULT_MARGIN_SCALES)
        else:
            total, parts = compute_losses(pred, batch, {k: 1.0 for k in
                                                       ("keep", "obs_off", "surf", "q_off")})
        return total, parts
    if args.preflight_only:
        # This is a separate one-batch probe on a fresh model, before any
        # formal config/checkpoint is written.  It cannot advance the run.
        ds.set_epoch(0); sampler.epoch = 0; model.train()
        torch.backends.cudnn.benchmark = True
        optimizer, scheduler, scaler = new_stage(0)
        torch.cuda.reset_peak_memory_stats()
        report = {"mode": "preflight_only", "arm": args.arm, "bases": args.bases,
                  "batch_size": BATCH_SIZE, "identity": identity,
                  "trainer_sha256": identity["trainer_sha256"],
                  "formal_optimizer_steps": 0, "preflight_optimizer_steps": 0}
        try:
            cpu_batch = next(iter(loader))
            batch = {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value
                     for key, value in cpu_batch.items()}
            result = optimizer_batch(model, batch, optimizer, scheduler, scaler,
                                     forward_loss, epoch=0, batch_index=0)
            torch.cuda.synchronize()
            report.update(status="passed", preflight_optimizer_steps=1,
                          loss=float(result["loss"]),
                          parts={k: float(v) for k, v in result["parts"].items()},
                          gradients_finite=result["gradients_finite"],
                          parameters_finite=result["parameters_finite"],
                          gradient_norm=result["gradient_norm"],
                          amp_overflow_retries=result["amp_overflow_retries"],
                          amp_scale_decreases=result["amp_scale_decreases"])
        except BaseException as error:
            report.update(status="failed", error=repr(error))
            report.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                          peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))
            atomic_json(out / "preflight.json", report)
            print(json.dumps(report, ensure_ascii=False), flush=True)
            raise
        report.update(peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                      peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))
        atomic_json(out / "preflight.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("existing output config has another identity")
    if not config_path.exists():
        atomic_json(config_path, config)
    opt, sched, scaler = new_stage(0)
    history = []
    start_epoch = 0
    if last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        if ck["identity"] != identity or ck["config"] != config:
            raise RuntimeError("checkpoint provenance differs")
        if any(not bool(torch.isfinite(value).all()) for value in ck["state_dict"].values()):
            raise FloatingPointError("resume checkpoint contains nonfinite model tensor")
        start_epoch = int(ck["epoch"])
        if start_epoch not in range(1, 61) or ck["step"] != start_epoch * STEPS_PER_EPOCH:
            raise RuntimeError("checkpoint step or epoch differs")
        model.load_state_dict(ck["state_dict"], strict=True)
        history = ck["history"]
        if len(history) != start_epoch:
            raise RuntimeError("checkpoint history differs")
        opt, sched, scaler = new_stage(0 if start_epoch <= 30 else 1)
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        random.setstate(ck["rng_python"]); np.random.set_state(ck["rng_numpy"])
        torch.set_rng_state(ck["rng_torch"]); torch.cuda.set_rng_state_all(ck["rng_cuda"])
    if start_epoch == 60:
        print(json.dumps({"status": "already_complete", "checkpoint": str(last_path),
                          "sha256": sha256(last_path)}), flush=True)
        return
    torch.backends.cudnn.benchmark = True  # original E60 training setting
    for epoch in range(start_epoch, EPOCHS):
        if epoch == 30:
            opt, sched, scaler = new_stage(1)  # weights only, optimizer/scheduler/scaler reset
        ds.set_epoch(epoch)
        sampler.epoch = epoch
        model.train()
        sums = {}
        overflow_events = []
        started = time.time()
        for batch_idx, cpu_batch in enumerate(loader):
            batch = {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value
                     for key, value in cpu_batch.items()}
            try:
                result = optimizer_batch(model, batch, opt, sched, scaler,
                                         forward_loss, epoch=epoch, batch_index=batch_idx)
            except BaseException as error:
                atomic_json(out / "status.json", {"state": "failed", "arm": args.arm,
                                                  "bases": args.bases, "epoch": epoch+1,
                                                  "batch": batch_idx, "last_committed_epoch": epoch,
                                                  "error": repr(error), "identity": identity})
                raise
            loss, parts = result["loss"], result["parts"]
            if result["amp_overflow_retries"]:
                overflow_events.append({"batch": batch_idx,
                                        "scale_decreases": result["amp_scale_decreases"]})
            for key, value in {"total": loss, **parts}.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            if (batch_idx + 1) % 50 == 0:
                print(json.dumps({"arm": args.arm, "bases": args.bases, "epoch": epoch+1,
                                  "batch": batch_idx+1, "loss": float(loss.detach()),
                                  "step": epoch*STEPS_PER_EPOCH+batch_idx+1}), flush=True)
        if batch_idx + 1 != STEPS_PER_EPOCH:
            raise RuntimeError("epoch did not make exactly 1250 optimizer steps")
        history.append({"epoch": epoch+1, "step": (epoch+1)*STEPS_PER_EPOCH,
                        "loss": {k: v/STEPS_PER_EPOCH for k, v in sums.items()},
                        "elapsed_s": time.time()-started, "last_lr": opt.param_groups[0]["lr"],
                        "amp_overflow_retries": sum(len(e["scale_decreases"]) for e in overflow_events),
                        "amp_overflow_events": overflow_events})
        ck = dict(state_dict=model.state_dict(), config=config, identity=identity,
                  arm=args.arm, selection_use=False,
                  epoch=epoch+1, step=(epoch+1)*STEPS_PER_EPOCH,
                  optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                  scaler=scaler.state_dict(), history=history,
                  rng_python=random.getstate(), rng_numpy=np.random.get_state(),
                  rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all())
        temp = last_path.with_name("last.pt.tmp")
        torch.save(ck, temp)
        os.replace(temp, last_path)
        atomic_json(out / "status.json", {"state": "complete" if epoch == 59 else "running",
                                          "arm": args.arm, "bases": args.bases,
                                          "epoch": epoch+1, "step": (epoch+1)*STEPS_PER_EPOCH,
                                          "last_sha256": sha256(last_path), "identity": identity})
        print(json.dumps({"checkpoint": str(last_path), "epoch": epoch+1,
                          "step": (epoch+1)*STEPS_PER_EPOCH}), flush=True)


if __name__ == "__main__":
    main()

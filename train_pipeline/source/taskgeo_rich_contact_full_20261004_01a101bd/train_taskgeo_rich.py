"""Frozen E60-start G/R training with auditable epoch-boundary recovery.

G trains the four original TaskGeo losses.  R uses the identical data stream
and start checkpoint, adding rich supervision.  Neither arm selects an epoch
from validation results; only a complete epoch 24 may become final.pt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "backend" / "repo" / "models"
if str(MODELS) not in sys.path:
    sys.path.insert(0, str(MODELS))
from taskgeo import TaskGeoNet, VIS_UNKNOWN  # noqa: E402
from train_taskgeo import compute_losses as compute_e60_losses  # noqa: E402
from train_select import build_lr_lambda  # noqa: E402
from rich_dataset import RichTaskGeoDataset  # noqa: E402
from rich_model import RichTaskGeoNet, MARGIN_NAMES  # noqa: E402
from rich_losses import compute_rich_losses  # noqa: E402


REQUIRED_PLAN = {
    "seed": 20261004, "epochs": 24, "epoch_pairs": 0, "batch_size": 16,
    "n_queries": 1024, "num_workers": 8, "amp": True,
    "backbone_lr": 2e-5, "rich_heads_lr": 5e-4,
    "warmup_epochs": 2, "min_lr_ratio": 0.05,
    "weight_decay": 1e-4, "gradient_clip_norm": 5.0,
    "cuda_memory_fraction": 0.28,
    "checkpoint_selection": "fixed_final_epoch_24",
    "formal_results_may_influence_training": False,
}
LEGACY_KEYS = ("keep", "obs_off", "surf", "q_off")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(plan_path: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else plan_path.parent / p


def write_json_atomic(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_torch_atomic(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def write_history(path: Path, records: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    for key, expected in REQUIRED_PLAN.items():
        if plan.get(key) != expected:
            raise ValueError(f"frozen plan {key}: expected {expected!r}, got {plan.get(key)!r}")
    if plan.get("arms") != ["G", "R"] or plan.get("validation", {}).get("selection_use") is not False:
        raise ValueError("plan arms and validation selection policy differ from frozen protocol")
    if plan.get("loss_weights") != {"keep": 1.0, "obs_off": 1.0, "surf": 1.0,
                                     "q_off": 1.0, "normal": 1.0, "contact": 1.0,
                                     "candidate": 1.0}:
        raise ValueError("rich loss weights differ from frozen plan")
    if len(plan.get("margin_scales", [])) != len(MARGIN_NAMES):
        raise ValueError("five fixed margin scales are required")
    return plan


def read_index(path: Path, expected_pairs: int | None = None,
               expected_bases: int | None = None) -> dict:
    index = json.loads(path.read_text(encoding="utf-8"))
    files = index["files"]
    if len(files) != len(set(files)) or index["n_pairs"] != len(files):
        raise ValueError("index pair count or uniqueness mismatch")
    if expected_pairs is not None and len(files) != expected_pairs:
        raise ValueError(f"expected {expected_pairs} train pairs, got {len(files)}")
    if expected_bases is not None and index["n_bases"] != expected_bases:
        raise ValueError("train base count differs from frozen E60 configuration")
    if not all(Path(p).is_absolute() for p in files):
        raise ValueError("index files must be absolute paths")
    if set(index["base_of"]) != set(files):
        raise ValueError("base_of does not cover exactly the ordered files")
    if len(set(index["base_of"].values())) != index["n_bases"]:
        raise ValueError("base count does not match base_of")
    return index


def read_source_checkpoint(path: Path, expected_hash: str) -> dict:
    actual_hash = sha256_file(path)
    if actual_hash.lower() != expected_hash.lower():
        raise ValueError(f"E60 checkpoint SHA256 mismatch: {actual_hash}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or ckpt.get("epoch") != 60 or "state_dict" not in ckpt:
        raise ValueError("source is not a complete E60 checkpoint")
    return ckpt


def model_from_e60(arm: str, ckpt: dict, scales: list[float]) -> torch.nn.Module:
    cfg = ckpt["config"]
    spec = cfg["model"]
    if cfg.get("n_input") != 2048 or cfg.get("n_queries_train") != 1024 or spec.get("arch") != 2:
        raise ValueError("E60 model/input contract differs from frozen rich plan")
    kwargs = dict(k=spec["k"], edge_dims=tuple(spec["edge_dims"]),
                  q_k=spec["q_k"], q_feat=spec["q_feat"], local_geo=spec["local_geo"])
    model = RichTaskGeoNet(**kwargs, margin_scales=scales) if arm == "R" else TaskGeoNet(**kwargs)
    if arm == "R":
        base_keys = set(TaskGeoNet(**kwargs).state_dict())
        if set(ckpt["state_dict"]) != base_keys:
            raise RuntimeError("R start does not have exactly the E60 base keys")
        incompat = model.load_state_dict(ckpt["state_dict"], strict=False)
        expected_missing = set(model.state_dict()) - base_keys
        if set(incompat.missing_keys) != expected_missing or incompat.unexpected_keys:
            raise RuntimeError("R start did not load every E60 backbone tensor")
    else:
        model.load_state_dict(ckpt["state_dict"], strict=True)
    return model


class EpochPermutation(Sampler[int]):
    def __init__(self, n: int, seed: int, epoch: int):
        self.n, self.seed, self.epoch = int(n), int(seed), int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, 5]))
        return iter(rng.permutation(self.n).tolist())

    def __len__(self) -> int:
        return self.n


def make_loader(ds: RichTaskGeoDataset, plan: dict, epoch: int, train: bool) -> DataLoader:
    sampler = EpochPermutation(len(ds), plan["seed"], epoch) if train else None
    generator = torch.Generator().manual_seed(plan["seed"] + epoch * 1009 + (0 if train else 99991))
    return DataLoader(ds, batch_size=plan["batch_size"], sampler=sampler,
                      shuffle=False, drop_last=False, num_workers=plan["num_workers"],
                      persistent_workers=False, pin_memory=torch.cuda.is_available(),
                      generator=generator)


def make_dataset(index: dict, plan: dict, plan_path: Path, ckpt: dict,
                 validation: bool) -> RichTaskGeoDataset:
    v = plan["validation"] if validation else plan
    return RichTaskGeoDataset(index["files"], index["view0"],
                              ckpt["config"]["scale_rules"], ckpt["config"]["norm_scale"],
                              cache_path=resolve(plan_path, v["label_cache"]),
                              source_manifest=resolve(plan_path, v["source_manifest"]),
                              n_queries=plan["n_queries"], train=not validation,
                              seed=plan["seed"], base_of=index["base_of"])


def batch_to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def loss_for(arm: str, out: dict, batch: dict, plan: dict):
    if arm == "R":
        return compute_rich_losses(out, batch, plan["loss_weights"], plan["margin_scales"])
    total, parts = compute_e60_losses(out, batch,
                                      {k: plan["loss_weights"][k] for k in LEGACY_KEYS})
    return total, parts, {}


def optimizer_for(model: torch.nn.Module, arm: str, plan: dict):
    if arm == "G":
        groups = [{"params": list(model.parameters()), "lr": plan["backbone_lr"]}]
    else:
        rich = [p for name, p in model.named_parameters() if name.startswith((
            "rich_point_head.", "rich_candidate_head."))]
        base = [p for name, p in model.named_parameters() if not name.startswith((
            "rich_point_head.", "rich_candidate_head."))]
        if not rich or not base or len({id(p) for p in rich + base}) != len(list(model.parameters())):
            raise RuntimeError("R optimizer partition is incomplete")
        groups = [{"params": base, "lr": plan["backbone_lr"]},
                  {"params": rich, "lr": plan["rich_heads_lr"]}]
    return torch.optim.AdamW(groups, weight_decay=plan["weight_decay"])


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def identity_for(plan_path: Path, plan: dict, index_path: Path) -> dict:
    val = plan["validation"]
    paths = {
        "plan": plan_path, "index": index_path,
        "source_manifest": resolve(plan_path, plan["source_manifest"]),
        "file_hashes": resolve(plan_path, plan["file_hashes"]),
        "label_cache": resolve(plan_path, plan["label_cache"]),
        "label_report": resolve(plan_path, plan["label_report"]),
        "validation_index": resolve(plan_path, val["index"]),
        "validation_source_manifest": resolve(plan_path, val["source_manifest"]),
        "validation_label_cache": resolve(plan_path, val["label_cache"]),
        "rich_model_source": ROOT / "rich_model.py",
        "rich_losses_source": ROOT / "rich_losses.py",
        "rich_labels_source": ROOT / "rich_labels.py",
        "rich_dataset_source": ROOT / "rich_dataset.py",
        "rich_train_source": ROOT / "train_taskgeo_rich.py",
        "e60_train_source": MODELS / "train_taskgeo.py",
        "e60_train_select_source": MODELS / "train_select.py",
        "e60_taskgeo_source": MODELS / "taskgeo.py",
        "e60_data_source": MODELS / "taskgeo_data.py",
    }
    val_config = paths["validation_source_manifest"].parent / "config_used.json"
    paths["validation_source_config"] = val_config
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"required frozen training identity file missing: {missing}")
    return {k + "_sha256": sha256_file(p) for k, p in paths.items()}


def _batch_replay_state(model: torch.nn.Module) -> tuple[torch.Tensor, list[torch.Tensor] | None,
                                                          list[tuple[torch.Tensor, torch.Tensor]]]:
    """Snapshot stochastic streams and BatchNorm statistics before a forward."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    buffers = []
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            for key in ("running_mean", "running_var", "num_batches_tracked"):
                buf = getattr(module, key, None)
                if buf is not None:
                    buffers.append((buf, buf.detach().clone()))
    return cpu, cuda, buffers


def _restore_batch_replay_state(state) -> None:
    cpu, cuda, buffers = state
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    with torch.no_grad():
        for target, saved in buffers:
            target.copy_(saved)


def optimizer_batch(arm: str, model: torch.nn.Module, batch: dict, plan: dict,
                    optimizer, scheduler, scaler, device: torch.device,
                    epoch: int, batch_idx: int) -> tuple[torch.Tensor, dict, dict, int]:
    """One successful optimizer/scheduler step, retrying only AMP grad overflow.

    A failed attempt does not update weights or scheduler.  Restoring forward
    RNG and BatchNorm buffers makes its retry the same stochastic example.
    """
    replay = _batch_replay_state(model)
    retries = 0
    for attempt in range(6):  # initial try plus at most five scale reductions
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=plan["amp"] and device.type == "cuda"):
            out = (model.forward_rich(batch["x"], batch["queries"], batch["d_max"])
                   if arm == "R" else model(batch["x"], batch["queries"], batch["d_max"]))
            loss, parts, stats = loss_for(arm, out, batch, plan)
        if not bool(torch.isfinite(loss)) or any(not bool(torch.isfinite(v)) for v in parts.values()):
            raise FloatingPointError(f"nonfinite loss at epoch={epoch + 1} batch={batch_idx}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                          for p in model.parameters())
        if not grad_finite:
            if not scaler.is_enabled() or attempt == 5:
                raise FloatingPointError(
                    f"nonfinite gradient after {attempt} AMP retries at epoch={epoch + 1} batch={batch_idx}")
            prior_scale = scaler.get_scale()
            scaler.step(optimizer)  # found_inf from unscale_: skips the update
            scaler.update()
            if not scaler.get_scale() < prior_scale:
                raise RuntimeError("AMP overflow did not reduce loss scale")
            retries += 1
            _restore_batch_replay_state(replay)
            continue
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), plan["gradient_clip_norm"])
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f"nonfinite gradient norm at epoch={epoch + 1} batch={batch_idx}")
        prior_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < prior_scale:
            raise FloatingPointError("AMP skipped a step despite finite gradients")
        scheduler.step()
        return loss.detach(), {k: v.detach() for k, v in parts.items()}, stats, retries
    raise AssertionError("unreachable AMP retry path")


def train_epoch(arm: str, model: torch.nn.Module, ds: RichTaskGeoDataset,
                plan: dict, epoch: int, optimizer, scheduler, scaler,
                device: torch.device, progress_path: Path, identity: dict,
                replayed_uncommitted: bool = False) -> dict:
    ds.set_epoch(epoch)
    loader = make_loader(ds, plan, epoch, train=True)
    model.train()
    sums = defaultdict(float)
    coverage = defaultdict(int)
    n_seen = 0
    overflow_retries = 0
    t0 = time.perf_counter()
    write_json_atomic(progress_path,
                      {"status": "in_epoch", "committed_epoch": epoch,
                       "active_epoch": epoch + 1, "batches_done": 0,
                       "batches_total": len(loader), "samples_seen": 0,
                       "replayed_uncommitted_epoch": replayed_uncommitted,
                       "identity": identity, "heartbeat_unix": time.time()})
    for batch_idx, cpu_batch in enumerate(loader):
        batch = batch_to_device(cpu_batch, device)
        loss, parts, stats, retries = optimizer_batch(
            arm, model, batch, plan, optimizer, scheduler, scaler, device, epoch, batch_idx)
        overflow_retries += retries
        size = int(batch["x"].shape[0])
        n_seen += size
        sums["total"] += float(loss.detach()) * size
        for key, value in parts.items():
            sums[key] += float(value.detach()) * size
        for key, value in stats.items():
            coverage[key] += int(value)
        if (batch_idx + 1) % 100 == 0 or batch_idx + 1 == len(loader):
            heartbeat = {"status": "in_epoch", "committed_epoch": epoch,
                         "active_epoch": epoch + 1, "batches_done": batch_idx + 1,
                         "batches_total": len(loader), "samples_seen": n_seen,
                         "amp_overflow_retries": overflow_retries,
                         "loss_running": sums["total"] / n_seen,
                         "elapsed_s": time.perf_counter() - t0,
                         "replayed_uncommitted_epoch": replayed_uncommitted,
                         "identity": identity, "heartbeat_unix": time.time()}
            write_json_atomic(progress_path, heartbeat)
            print(json.dumps({k: heartbeat[k] for k in (
                "active_epoch", "batches_done", "batches_total", "samples_seen",
                "amp_overflow_retries", "loss_running", "elapsed_s")}), flush=True)
    if n_seen != len(ds):
        raise RuntimeError(f"epoch {epoch + 1}: used {n_seen} of {len(ds)} samples")
    return {"epoch": epoch + 1, "samples": n_seen, "batches": len(loader),
            "loss": {k: v / n_seen for k, v in sums.items()},
            "coverage": dict(coverage), "elapsed_s": time.perf_counter() - t0,
            "amp_overflow_retries": overflow_retries,
            "replayed_uncommitted_epoch": replayed_uncommitted,
            "lr": [float(g["lr"]) for g in optimizer.param_groups],
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None}


def validate_once(arm: str, model: torch.nn.Module, plan: dict,
                  plan_path: Path, source: dict, device: torch.device) -> dict:
    v = plan["validation"]
    required = {k: resolve(plan_path, v[k]) for k in ("index", "source_manifest", "label_cache")}
    missing = [str(p) for p in required.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"independent validation resources missing: {missing}")
    index = read_index(required["index"])
    if set(index["files"]) & set(json.loads(resolve(plan_path, plan["index"]).read_text(encoding="utf-8"))["files"]):
        raise ValueError("validation contains training pair paths")
    ds = make_dataset(index, plan, plan_path, source, validation=True)
    loader = make_loader(ds, plan, 0, train=False)
    model.eval()
    sums = defaultdict(float)
    counts = defaultdict(int)
    n_seen = 0
    with torch.no_grad():
        for cpu_batch in loader:
            batch = batch_to_device(cpu_batch, device)
            with torch.cuda.amp.autocast(enabled=plan["amp"] and device.type == "cuda"):
                out = model.forward_rich(batch["x"], batch["queries"], batch["d_max"]) if arm == "R" else model(batch["x"], batch["queries"], batch["d_max"])
                loss, parts, stats = loss_for(arm, out, batch, plan)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite independent validation loss")
            size = int(batch["x"].shape[0]); n_seen += size
            for key in LEGACY_KEYS:
                sums["geometry_loss_" + key] += float(parts[key]) * size
            for key, value in stats.items():
                counts[key] += int(value)
            if arm == "R":
                nm = batch["normal_mask"].bool() & torch.isfinite(batch["normal"]).all(-1)
                if bool(nm.any()):
                    dot = (out["normal"][nm] * batch["normal"][nm]).sum(-1).abs().clamp(max=1.0)
                    sums["normal_angle_abs_deg"] += float(torch.rad2deg(torch.acos(dot)).sum())
                    sums["normal_vector_norm"] += float(out["normal"].norm(dim=-1)[nm].sum())
                    counts["normal_metric_count"] += int(nm.sum())
                cm = batch["contact_mask"].bool() & torch.isfinite(batch["contact_weight"])
                if bool(cm.any()):
                    sums["contact_soft_mae"] += float((out["contact_logits"].sigmoid()[cm] - batch["contact_weight"][cm]).abs().sum())
                    counts["contact_metric_count"] += int(cm.sum())
                mm = batch["candidate_mask"].bool() & torch.isfinite(batch["candidate_margin"])
                for j, name in enumerate(MARGIN_NAMES):
                    mask = mm[:, j]
                    if bool(mask.any()):
                        sums[name + "_mae"] += float((out["margins"][:, j][mask] - batch["candidate_margin"][:, j][mask]).abs().sum())
                        counts[name + "_metric_count"] += int(mask.sum())
    if n_seen != len(ds):
        raise RuntimeError("independent validation did not cover every pair")
    metrics = {key: sums[key] / n_seen for key in sums if key.startswith("geometry_loss_")}
    if arm == "R":
        for key in ("normal_angle_abs_deg", "normal_vector_norm", "contact_soft_mae") + tuple(n + "_mae" for n in MARGIN_NAMES):
            count_key = ("normal_metric_count" if key.startswith("normal") else
                         "contact_metric_count" if key.startswith("contact") else key[:-4] + "_metric_count")
            metrics[key] = sums[key] / counts[count_key] if counts[count_key] else None
    return {"selection_use": False, "pairs": n_seen, "metrics": metrics,
            "coverage": dict(counts),
            "identity": {k + "_sha256": sha256_file(p) for k, p in required.items()},
            "rich_available": arm == "R"}


def run(arm: str, plan_path: Path, dry_run: bool = False,
        synthetic_step: bool = False) -> None:
    plan_path = plan_path.resolve()
    plan = read_plan(plan_path)
    source_path = resolve(plan_path, plan["init_checkpoint"])
    source = read_source_checkpoint(source_path, plan["init_checkpoint_sha256"])
    random.seed(plan["seed"]); np.random.seed(plan["seed"]); torch.manual_seed(plan["seed"])
    model = model_from_e60(arm, source, plan["margin_scales"])
    # R initializes extra heads.  Reset stochastic training streams afterward
    # so G/R share the same dropout sequence from their common E60 backbone.
    random.seed(plan["seed"]); np.random.seed(plan["seed"]); torch.manual_seed(plan["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(plan["seed"])
    if dry_run or synthetic_step:
        model.eval()
        with torch.no_grad():
            x = torch.randn(1, 32, 18); q = torch.randn(1, 16, 3); d = torch.tensor([0.02])
            out = model.forward_rich(x, q, d) if arm == "R" else model(x, q, d)
        if any(not bool(torch.isfinite(t).all()) for t in out.values()):
            raise FloatingPointError("dry-run model output is nonfinite")
        result = {"status": "dry_run_pass", "arm": arm, "source_epoch": source["epoch"],
                  "source_sha256": plan["init_checkpoint_sha256"],
                  "output_shapes": {k: list(v.shape) for k, v in out.items()}}
        if synthetic_step:
            model.train()
            batch = {"x": x, "queries": q, "d_max": d,
                     "keep": torch.randint(0, 2, (1, 32)).float(),
                     "obs_off": torch.zeros(1, 32, 3),
                     "q_state": torch.full((1, 16), VIS_UNKNOWN, dtype=torch.long),
                     "q_label": torch.randint(0, 2, (1, 16)).float(),
                     "q_off": torch.zeros(1, 16, 3),
                     "normal": torch.nn.functional.normalize(torch.randn(1, 32, 3), dim=-1),
                     "normal_mask": torch.ones(1, 32, dtype=torch.bool),
                     "contact_weight": torch.rand(1, 32, 2),
                     "contact_mask": torch.ones(1, 32, 2, dtype=torch.bool),
                     "candidate_margin": torch.zeros(1, 5),
                     "candidate_mask": torch.ones(1, 5, dtype=torch.bool)}
            optimizer = optimizer_for(model, arm, plan)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
            scaler = torch.cuda.amp.GradScaler(enabled=False)
            before = scheduler.last_epoch
            loss, _, coverage, retries = optimizer_batch(
                arm, model, batch, plan, optimizer, scheduler, scaler,
                torch.device("cpu"), 0, 0)
            if not bool(torch.isfinite(loss)) or scheduler.last_epoch != before + 1 or retries != 0:
                raise RuntimeError("synthetic optimizer/scheduler step failed")
            result.update(status="synthetic_step_pass", loss=float(loss), coverage=coverage)
        print(json.dumps(result, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError("formal full-data training requires CUDA")
    torch.cuda.set_per_process_memory_fraction(plan["cuda_memory_fraction"])
    device = torch.device("cuda")
    model = model.to(device)
    index_path = resolve(plan_path, plan["index"])
    index = read_index(index_path, expected_pairs=182739, expected_bases=310)
    if source["config"]["split"]["n_train_pairs"] != len(index["files"]):
        raise ValueError("training index differs from source E60 pair count")
    identity = identity_for(plan_path, plan, index_path)
    identity["init_checkpoint_sha256"] = plan["init_checkpoint_sha256"]
    v = plan["validation"]
    val_required = {k: resolve(plan_path, v[k]) for k in ("index", "source_manifest", "label_cache")}
    val_missing = [str(p) for p in val_required.values() if not p.is_file()]
    if val_missing:
        raise FileNotFoundError(f"independent validation must exist before training: {val_missing}")
    val_index = read_index(val_required["index"])
    if set(val_index["files"]) & set(index["files"]):
        raise ValueError("validation index overlaps training pairs")
    if set(val_index["base_of"].values()) & set(index["base_of"].values()):
        raise ValueError("validation index overlaps training base identities")
    # Check cache/source provenance now so a 24-epoch run cannot finish with
    # an unusable independent validation dataset.
    val_ds = make_dataset(val_index, plan, plan_path, source, validation=True)
    del val_ds
    ds = make_dataset(index, plan, plan_path, source, validation=False)
    if len(ds) != len(index["files"]):
        raise RuntimeError("dataset differs from frozen ordered index")
    optimizer = optimizer_for(model, arm, plan)
    steps_per_epoch = math.ceil(len(ds) / plan["batch_size"])
    lr_lambda = build_lr_lambda(steps_per_epoch * plan["warmup_epochs"],
                                steps_per_epoch * plan["epochs"], plan["min_lr_ratio"], "cosine")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=plan["amp"], init_scale=1024.0)
    out_dir = resolve(plan_path, plan["output_dir"]) / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "final.pt").exists():
        final = torch.load(out_dir / "final.pt", map_location="cpu", weights_only=False)
        if (final.get("arm") != arm or final.get("identity") != identity or
                final.get("epoch") != plan["epochs"] or final.get("selection_use") is not False):
            raise RuntimeError("existing final.pt disagrees with frozen run identity")
        print(json.dumps({"arm": arm, "status": "already_finalized",
                          "epoch": final["epoch"]}), flush=True)
        return
    last = out_dir / "last.pt"
    start_epoch, history = 0, []
    progress_path = out_dir / "progress.json"
    previous_progress = (json.loads(progress_path.read_text(encoding="utf-8"))
                         if progress_path.exists() else {})
    if last.exists():
        resume = torch.load(last, map_location="cpu", weights_only=False)
        if resume.get("arm") != arm or resume.get("identity") != identity or resume.get("steps_per_epoch") != steps_per_epoch:
            raise RuntimeError("last.pt provenance or training geometry mismatch")
        model.load_state_dict(resume["state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        restore_rng(resume["rng"])
        start_epoch = int(resume["epoch"])
        history = resume["history"]
        if len(history) != start_epoch or [r["epoch"] for r in history] != list(range(1, start_epoch + 1)):
            raise RuntimeError("last.pt epoch/history mismatch")
        write_history(out_dir / "history.jsonl", history)
    else:
        write_history(out_dir / "history.jsonl", history)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    runtime = {"torch": torch.__version__, "cuda": torch.version.cuda,
               "device": torch.cuda.get_device_name(device), "num_workers": plan["num_workers"],
               "batch_size": plan["batch_size"], "amp": plan["amp"],
               "memory_fraction": plan["cuda_memory_fraction"]}
    for epoch in range(start_epoch, plan["epochs"]):
        torch.cuda.reset_peak_memory_stats()
        replayed = (previous_progress.get("status") == "in_epoch" and
                    previous_progress.get("identity") == identity and
                    previous_progress.get("active_epoch") == epoch + 1 and
                    previous_progress.get("committed_epoch") == epoch)
        if replayed:
            print(json.dumps({"arm": arm, "status": "replay_uncommitted_epoch",
                              "epoch": epoch + 1,
                              "prior_batches_done": previous_progress.get("batches_done")}), flush=True)
        record = train_epoch(arm, model, ds, plan, epoch, optimizer, scheduler, scaler,
                             device, progress_path, identity, replayed_uncommitted=replayed)
        previous_progress = {}
        history.append(record)
        checkpoint = {"state_dict": model.state_dict(),
                      "config": {**source["config"], "rich_plan": plan},
                      "arm": arm, "epoch": epoch + 1,
                      "steps_per_epoch": steps_per_epoch,
                      "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                      "scaler": scaler.state_dict(), "rng": rng_state(),
                      "identity": identity, "history": history, "runtime": runtime}
        save_torch_atomic(last, checkpoint)
        write_history(out_dir / "history.jsonl", history)
        write_json_atomic(progress_path,
                          {"arm": arm, "status": "epoch_committed",
                           "committed_epoch": epoch + 1, "epochs": plan["epochs"],
                           "last_epoch": record, "identity": identity, "runtime": runtime})
        print(json.dumps({"arm": arm, "epoch": epoch + 1,
                          "samples": record["samples"], "loss": record["loss"]["total"],
                          "elapsed_s": record["elapsed_s"]}), flush=True)
    if len(history) != plan["epochs"] or any(r["samples"] != len(ds) for r in history):
        raise RuntimeError("cannot finalize: not every epoch used all ordered pairs")
    validation = validate_once(arm, model, plan, plan_path, source, device)
    write_json_atomic(out_dir / "validation.json", validation)
    final = torch.load(last, map_location="cpu", weights_only=False)
    final["validation"] = validation
    final["selection_use"] = False
    save_torch_atomic(out_dir / "final.pt", final)
    write_json_atomic(progress_path,
                      {"arm": arm, "status": "finalized",
                       "committed_epoch": plan["epochs"], "epochs": plan["epochs"],
                       "finalized": True, "identity": identity, "validation": validation,
                       "runtime": runtime})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("G", "R"))
    parser.add_argument("--config", default=str(ROOT / "train_plan.json"))
    parser.add_argument("--dry-run", action="store_true", help="CPU config/source-load/forward check only")
    parser.add_argument("--synthetic-step", action="store_true",
                        help="CPU config/source-load plus one in-memory forward/backward check")
    args = parser.parse_args()
    plan_path = Path(args.config)
    try:
        run(args.arm, plan_path, dry_run=args.dry_run,
            synthetic_step=args.synthetic_step)
    except Exception as exc:
        if not (args.dry_run or args.synthetic_step):
            try:
                plan = read_plan(plan_path.resolve())
                out_dir = resolve(plan_path.resolve(), plan["output_dir"]) / args.arm
                out_dir.mkdir(parents=True, exist_ok=True)
                write_json_atomic(out_dir / "failure.json",
                                  {"arm": args.arm, "error": repr(exc),
                                   "traceback": traceback.format_exc(), "time_unix": time.time()})
            except Exception:
                pass
        raise


if __name__ == "__main__":
    main()

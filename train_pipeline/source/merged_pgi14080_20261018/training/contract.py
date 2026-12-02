"""Plans and indices for fingertip S4 and grasp+fingertip S7.

This module does not import Torch or inspect physical evaluation results.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

# 2026-10-15 user decision: the current recipe is single-stage, all rich heads
# from cold initialization, 60 complete epochs (as the repaired310 and
# push/press formal60 runs), not the historical E30+E60+rich24 chain.
# Loss terms/weights stay the frozen rich losses; only the schedule changes.
# 2026-10-16 (user): the unified rich60 run (batch 64) was too slow; keep its 11 complete
# epochs and finish 30 epochs in total at batch 128 ("rich30c" = epochs 12-30). The peak LR
# continues the rich60 cosine at epoch 11 and is scaled by sqrt(128/64) for Adam-type
# optimizers (Malladi et al. 2022, SDE scaling rule); the fresh optimizer gets a 1-epoch
# linear warmup (Goyal et al. 2017). rich60 stays declared so the 48-base model verifies.
# 2026-10-18 (user): continue the unified model for 30 more epochs with the same settings as
# rich30c (batch 128, same peak LR, 1-epoch warmup, cosine to 1%), from rich30c's final weights
# ("rich60c" = epochs 31-60). rich30c stays declared so its checkpoint remains verifiable.
# This isolated PGI run follows the user's current instruction: cold rich
# initialization, large batch/LR, first 30 full epochs, no evaluation.
PHASES = ("rich30",)
RICH_PHASES = ("rich30",)
_RICH60_COSINE_AT_11 = 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * 11 / 60))
FINAL_PHASE = PHASES[-1]
GEOMETRY_KEYS = ("x", "keep", "obs_off", "queries", "q_state", "q_label", "q_off", "d_max")
RICH_KEYS = ("normal", "normal_mask", "contact_weight", "contact_mask", "candidate_margin", "candidate_mask")
LOSS_WEIGHTS = dict.fromkeys(("keep", "obs_off", "surf", "q_off", "normal", "contact", "candidate"), 1.0)
MARGIN_SCALES = [0.4, 1.0, 0.00175, 1.0, 0.00875]
BATCH_CANDIDATES = (256, 192, 160, 128)


def recipe_for_batch(batch):
    require(batch in BATCH_CANDIDATES, "batch outside the bounded authorized probe")
    lr = 1e-3 * _RICH60_COSINE_AT_11 * 2 ** .5 * (batch / 128) ** .5
    return dict(rich30=dict(epochs=30, start_epoch=0, batch_size=batch,
        backbone_lr=lr, rich_heads_lr=lr, num_workers=8, seed=20261004,
        warmup_epochs=1.0, min_lr_ratio=0.01,
        initialization="cold_rich_all_heads_declared_seed"))
SHARED = dict(n_queries=1024, amp=True, weight_decay=1e-4, gradient_clip_norm=5.0,
              drop_last=False, epoch_pairs=0, persistent_workers=False,
              checkpoint_selection="fixed_last_complete_epoch", validation_selection_use=False)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    else:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        os.replace(temporary, path)


def local_path(root, value):
    path = Path(value)
    path = path if path.is_absolute() else Path(root) / path
    return str(path.resolve())


def complete_steps(n_rows, batch_size):
    require(n_rows > 0 and batch_size > 0, "nonempty corpus and positive batch required")
    return math.ceil(n_rows / batch_size)


def make_plan(index_path, source_lock, frozen_root, e60_config, *, mode, output):
    require(mode in ("fingertip", "unified"), "only S4 fingertip / S7 unified supported")
    index = read_json(index_path)
    validate_index(index)
    require(index["mode"] == mode and index["scope"] == "full", "formal plan requires full matching index")
    config = read_json(e60_config)
    require(config.get("n_input") == 2048 and config.get("n_queries_train") == 1024,
            "frozen E60 point/query interface changed")
    require(config.get("model", {}).get("in_channels") == 18 and config["model"].get("arch") == 2,
            "frozen E60 architecture changed")
    n = sum(row["split"] == "train" for row in index["records"])
    selection_path = Path(__file__).resolve().parents[1] / "BATCH_SELECTION.json"
    selection = read_json(selection_path)
    require(selection.get("passed") is True, "batch memory probe must pass before plan freeze")
    recipes = recipe_for_batch(selection["batch_size"])
    reference = {p: {"new_steps_per_epoch": complete_steps(n, recipes[p]["batch_size"]),
                     "new_total_updates": complete_steps(n, recipes[p]["batch_size"]) * recipes[p]["epochs"],
                     "reference_recipe": "current unified large-batch/LR policy, user authorized cold 30 epochs"}
                 for p in PHASES}
    adapter_root = Path(__file__).resolve().parents[1]
    adapter_files = sorted(list((adapter_root / "training").glob("*.py"))
                           + list((adapter_root / "inference").glob("*.py")))
    adapter_files.extend([adapter_root / "labels/tip_labels.py", adapter_root / "generation/reference.py"])
    adapter_files.extend((adapter_root / "generation").glob("*.py"))
    adapter_files.extend((adapter_root / "ops").glob("*.py"))
    adapter_files.extend([adapter_root / "gripper.json", adapter_root / "SOURCE_GENERATOR_CONFIG.json"])
    adapter_files = sorted(set(adapter_files))
    adapter_sources = {str(path.resolve()): sha(path) for path in adapter_files}
    return dict(schema="paradigm_aligned_training_plan_v1", mode=mode, phases=list(PHASES),
                index_path=str(Path(index_path).resolve()), index_sha256=sha(index_path),
                source_lock=str(Path(source_lock).resolve()), source_lock_sha256=sha(source_lock),
                frozen_root=str(Path(frozen_root).resolve()), e60_config=str(Path(e60_config).resolve()),
                e60_config_sha256=sha(e60_config), output=str(Path(output).resolve()),
                recipes=recipes, shared=SHARED, loss_weights=LOSS_WEIGHTS,
                margin_scales=MARGIN_SCALES, update_comparison=reference,
                adapter_sources=adapter_sources,
                batch_selection_path=str(selection_path), batch_selection_sha256=sha(selection_path),
                evaluation_run=False,
                selection_use=False, public_results_use=False, frozen_grasp_checkpoints_are_reference_only=True)


def validate_plan(plan):
    require(plan.get("schema") == "paradigm_aligned_training_plan_v1", "unknown plan schema")
    require(sha(plan["batch_selection_path"]) == plan["batch_selection_sha256"], "batch selection changed")
    selection = read_json(plan["batch_selection_path"])
    require(selection.get("passed") is True and plan.get("phases") == list(PHASES)
            and plan.get("recipes") == recipe_for_batch(selection["batch_size"]),
            "authorized 30-epoch large-batch recipe changed")
    require(plan.get("evaluation_run") is False, "this run is explicitly training only")
    require(plan.get("shared") == SHARED and plan.get("loss_weights") == LOSS_WEIGHTS,
            "frozen sampling/loss policy changed")
    require(plan.get("margin_scales") == MARGIN_SCALES and plan.get("selection_use") is False
            and plan.get("public_results_use") is False, "selection/input policy changed")
    for key in ("index", "source_lock", "e60_config"):
        require(sha(plan[key + "_path"] if key == "index" else plan[key]) == plan[key + "_sha256"],
                key + " changed after plan freeze")
    require(plan.get("adapter_sources"), "independent adapters must be frozen before training")
    for path, expected in plan["adapter_sources"].items():
        require(sha(path) == expected, "training/inference adapter changed during frozen run: " + path)


def validate_index(index):
    require(index.get("schema") == "paradigm_aligned_training_index_v1", "unknown index schema")
    require(index.get("mode") in ("fingertip", "unified") and index.get("scope") in ("pilot", "full"),
            "unknown corpus mode/scope")
    require(index.get("augmentation") == "frozen_make_example_online_once", "online noise policy changed")
    rows = index["records"]
    require(rows and len({r["file"] for r in rows}) == len(rows), "duplicate or empty rows")
    train = {r["base_id"] for r in rows if r["split"] == "train"}
    val = {r["base_id"] for r in rows if r["split"] == "val"}
    require(train and val and not train & val, "train/val base identity overlap or empty split")
    require(train == set(index["train_bases"]) and val == set(index["val_bases"]), "base lists differ from rows")
    for row in rows:
        require(row["split"] in ("train", "val") and row["mode"] in ("grasp", "fingertip"), "row split/mode invalid")
        require(Path(row["file"]).is_absolute() and Path(row["view0_file"]).is_absolute(), "absolute indexed paths required")
        require(row["pair_id"] == Path(row["file"]).stem, "pair_id must be unique NPZ stem including view")
        require(row["rich"]["kind"] in ("npz", "sqlite"), "rich label source missing")
        for key in ("file_sha256", "view0_sha256"):
            require(isinstance(row.get(key), str) and len(row[key]) == 64, "missing immutable NPZ SHA")
        if row["mode"] == "fingertip":
            require(row["rich"]["kind"] == "npz", "fingertip requires independent rich sidecar")
    require(index["mode"] == "unified" or all(r["mode"] == "fingertip" for r in rows), "grasp rows in S4 index")
    if index["mode"] == "unified":
        require({r["mode"] for r in rows} == {"grasp", "fingertip"}, "S7 must include both data modes")


def index_tip(manifest_path, *, scope="full"):
    manifest = read_json(manifest_path)
    root = Path(manifest_path).parent
    records = []
    for original in manifest["records"]:
        if original.get("training_eligible", True) is not True:
            continue  # The generator retains every excluded/unknown row in its own manifest.
        file = local_path(root, original["file"])
        label = local_path(root, original["label_file"])
        records.append(dict(pair_id=Path(file).stem, file=file,
                            view0_file=local_path(root, original["view0_file"]),
                            file_sha256=original["file_sha256"], view0_sha256=original["view0_sha256"],
                            base_id=original["base_id"], split=original["split"], mode="fingertip",
                            rich=dict(kind="npz", path=label, sha256=original["label_sha256"])))
    result = dict(schema="paradigm_aligned_training_index_v1", mode="fingertip", scope=scope,
                  augmentation="frozen_make_example_online_once", records=records,
                  train_bases=sorted({r["base_id"] for r in records if r["split"] == "train"}),
                  val_bases=sorted({r["base_id"] for r in records if r["split"] == "val"}),
                  sources={str(Path(manifest_path).resolve()): sha(manifest_path)})
    validate_index(result)
    return result


def add_frozen_grasp(index, *, train_index, val_index, train_hashes, val_hashes,
                     train_cache, val_cache, train_manifest, val_manifest):
    """Use existing ordered grasp rows/caches; do not relabel or repartition them."""
    for split, idx_path, hash_path, cache, manifest in (
            ("train", train_index, train_hashes, train_cache, train_manifest),
            ("val", val_index, val_hashes, val_cache, val_manifest)):
        old = read_json(idx_path)
        cache_sha, manifest_sha = sha(cache), sha(manifest)
        hashes = {}
        if hash_path:
            with Path(hash_path).open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    require(record["pair_id"] not in hashes, "duplicate frozen grasp SHA row")
                    hashes[record["pair_id"]] = record["sha256"]
        else:
            import sqlite3
            with sqlite3.connect(Path(cache).resolve().as_uri() + "?mode=ro", uri=True) as database:
                hashes = dict(database.execute("SELECT pair_id,source_sha FROM labels"))
        config_path = Path(manifest).parent / "config_used.json"
        config_sha = sha(config_path)
        for file in old["files"]:
            file = str(Path(file).resolve())
            pid, _, view = Path(file).stem.rpartition("_view")
            require(pid and view.isdigit(), "frozen view identifier missing")
            view0 = str(Path(old["view0"][pid]).resolve())
            index["records"].append(dict(pair_id=Path(file).stem, file=file, view0_file=view0,
                file_sha256=hashes[Path(file).stem], view0_sha256=hashes[Path(view0).stem],
                base_id=old["base_of"][file], split=split, mode="grasp",
                rich=dict(kind="sqlite", path=str(Path(cache).resolve()), sha256=cache_sha,
                          source_manifest=str(Path(manifest).resolve()), source_manifest_sha256=manifest_sha,
                          source_config_sha256=config_sha)))
        for path in (idx_path, hash_path, cache, manifest, config_path):
            if path is None:
                continue
            index["sources"][str(Path(path).resolve())] = (cache_sha if path == cache else
                                                       manifest_sha if path == manifest else
                                                       config_sha if path == config_path else sha(path))
    index["mode"] = "unified"
    for split in ("train", "val"):
        index[split + "_bases"] = sorted({r["base_id"] for r in index["records"] if r["split"] == split})
    validate_index(index)
    return index

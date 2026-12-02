"""Load only the source-locked frozen implementation, without copying it."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from .contract import read_json, require, sha

CONSUMED = ("rich_model.py", "rich_losses.py", "rich_labels.py", "rich_inference.py",
            "train_taskgeo_rich.py", "backend/repo/models/taskgeo.py",
            "backend/repo/models/taskgeo_data.py", "backend/repo/models/train_taskgeo.py",
            "backend/repo/models/train_select.py", "backend/repo/models/data.py")


def check_frozen(root, lock_path):
    root = Path(root).resolve()
    lock = read_json(lock_path)
    require(lock.get("schema") == "paradigm_aligned_source_lock_v1", "S1 source lock required")
    production = lock["production_roots"]["frozen_rich"].rstrip("/")
    checked = {}
    for rel in CONSUMED:
        expected = lock["sources"].get(production + "/" + rel)
        require(expected is not None, "S1 source closure missing: " + rel)
        actual = sha(root / rel)
        require(actual == expected, "frozen source mismatch: " + rel)
        checked[rel] = actual
    return checked


def load_frozen(root, lock_path):
    checked = check_frozen(root, lock_path)
    root = Path(root).resolve()
    for path in (root, root / "backend/repo/models"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    modules = {}
    for name in ("taskgeo", "taskgeo_data", "data", "train_taskgeo", "train_select",
                 "rich_model", "rich_losses", "rich_labels", "rich_inference", "train_taskgeo_rich"):
        module = importlib.import_module(name)
        expected = root / ("backend/repo/models" if name in
                           ("taskgeo", "taskgeo_data", "data", "train_taskgeo", "train_select") else "") / (name + ".py")
        require(Path(module.__file__).resolve() == expected.resolve(), "foreign sys.modules import: " + name)
        modules[name] = module
    modules["source_hashes"] = checked
    return modules

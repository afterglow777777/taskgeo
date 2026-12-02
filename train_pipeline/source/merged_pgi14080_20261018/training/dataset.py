"""Joint data adapter: original make_example once, independent rich sidecars.

No metadata, roles, certificate states, task names or global geometry are
returned as training tensors. SQLite connections are per worker and read only.
"""
from __future__ import annotations

import io
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

from .contract import GEOMETRY_KEYS, RICH_KEYS, read_json, require, sha, validate_index


PGI_PROFILE = "PGI14080_design_v1"
PGI_LABEL_SHA = "14301146fc8bba30e97612bf769e4ab35e14829b2cd764093de2e834f7c17067"
PGI_GEOMETRY_SHA = "3258b2d7f65d05270421fb02320ce7396374d44b463e3f9f05acba74d5fd196d"
PGI_LABEL_VERSION = "rich-contact-labels-v3-PGI14080-design-v1"
PGI_SOURCE_FILES = ("rich_labels.py", "backend/repo/models/taskgeo_data.py",
                    "backend/repo/models/taskgeo.py", "backend/repo/graspnet_bench/taskgeo_scorer.py")


def verify_pgi_profile(index):
    """Verify PGI provenance without importing its modules or rebuilding labels.

    The existing full input precheck hashes the cache itself. This check binds
    that SHA in index.sources and reads only its immutable provenance metadata.
    The external lock is exactly the profile without lock_path/lock_sha256.
    """
    profile = index.get("pgi_label_profile")
    if profile is None:
        require(not any(r["rich"].get("label_profile") for r in index["records"]),
                "cache label profile has no independent source lock")
        return None
    require(profile.get("name") == PGI_PROFILE, "unknown PGI label profile")
    require(profile.get("label_source_sha256") == PGI_LABEL_SHA
            and profile.get("label_version") == PGI_LABEL_VERSION,
            "unapproved PGI label algorithm")
    require(profile.get("geometry_sha256") == PGI_GEOMETRY_SHA, "unapproved PGI geometry")
    sources = index.get("sources", {})

    def bound(path, expected, *, hash_file=True):
        require(Path(path).is_absolute(), "PGI source path must be absolute")
        require(sources.get(path) == expected, "PGI source absent from index lock: " + path)
        if hash_file:
            require(sha(path) == expected, "PGI locked source changed: " + path)

    root = Path(profile["source_root"])
    require(root.is_absolute(), "PGI source root must be absolute")
    mapping = profile["source_sha256"]
    require(set(mapping) == set(PGI_SOURCE_FILES), "PGI four-file source closure changed")
    for relative, expected in mapping.items():
        bound(str(root / relative), expected)
    aggregate = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    require(aggregate == PGI_LABEL_SHA, "PGI source closure does not match cached algorithm")
    for kind in ("geometry", "manifest", "config", "cache", "lock"):
        bound(profile[kind + "_path"], profile[kind + "_sha256"], hash_file=kind != "cache")
    require(read_json(profile["lock_path"]) == {k: v for k, v in profile.items()
                                               if k not in ("lock_path", "lock_sha256")},
            "PGI independent profile lock differs")
    manifest = read_json(profile["manifest_path"])
    require(manifest.get("geometry_sha256") == PGI_GEOMETRY_SHA, "PGI manifest geometry differs")
    geometry = read_json(profile["geometry_path"])
    config = read_json(profile["config_path"])["config"]
    require(config["gripper"] == geometry["gripper"] and config["physics"] == geometry["physics"],
            "PGI data geometry or physics differs from approved design")
    selected = 0
    for row in index["records"]:
        source = row["rich"]
        declared = source.get("label_profile")
        require(declared in (None, PGI_PROFILE), "unknown cache label profile")
        if declared != PGI_PROFILE:
            require(source["path"] != profile["cache_path"], "PGI cache lacks explicit profile")
            continue
        require(row["mode"] == "grasp" and source["kind"] == "sqlite", "PGI cache used for wrong mode")
        require(source["path"] == profile["cache_path"] and source["sha256"] == profile["cache_sha256"]
                and source["source_manifest"] == profile["manifest_path"]
                and source["source_manifest_sha256"] == profile["manifest_sha256"]
                and source["source_config_sha256"] == profile["config_sha256"],
                "PGI row provenance differs from locked profile")
        selected += 1
    require(selected, "PGI profile has no explicitly bound cache rows")
    connection = sqlite3.connect(Path(profile["cache_path"]).as_uri() + "?mode=ro", uri=True)
    try:
        meta = dict(connection.execute("SELECT key,value FROM meta"))
    finally:
        connection.close()
    for key, expected in (("label_version", PGI_LABEL_VERSION), ("label_source_sha", PGI_LABEL_SHA),
                          ("source_manifest_sha", profile["manifest_sha256"]),
                          ("source_config_sha", profile["config_sha256"])):
        require(meta.get(key) == expected, "PGI cache provenance mismatch: " + key)
    return dict(profile)


def rich_arrays(arrays, n_points, mode):
    require(set(arrays) == set(RICH_KEYS), "sidecar contains extra or missing training labels")
    result = {k: np.asarray(arrays[k]) for k in RICH_KEYS}
    expected = dict(normal=(n_points, 3), normal_mask=(n_points,),
                    contact_weight=(n_points, 2), contact_mask=(n_points, 2),
                    candidate_margin=(5,), candidate_mask=(5,))
    for key, shape in expected.items():
        require(result[key].shape == shape, "rich label shape changed: " + key)
        if key.endswith("mask"):
            require(result[key].dtype == np.bool_, "known masks must be boolean: " + key)
    for key, mask in (("normal", "normal_mask"), ("contact_weight", "contact_mask"),
                      ("candidate_margin", "candidate_mask")):
        selected = result[key][result[mask]]
        require(np.isfinite(selected).all(), "nonfinite known label: " + key)
    require(((result["contact_weight"][result["contact_mask"]] >= 0)
             & (result["contact_weight"][result["contact_mask"]] <= 1)).all(), "contact target outside [0,1]")
    if mode == "fingertip":
        require(not result["candidate_mask"][3:].any(), "fingertip load/width must be unknown")
    return result


def verify_files_once(index_path, receipt_path):
    """One full input SHA pass; subsequent phases use size/mtime identity."""
    index = read_json(index_path)
    validate_index(index)
    verify_pgi_profile(index)
    expected = dict(index.get("sources", {}))
    for row in index["records"]:
        entries = {row["file"]: row["file_sha256"], row["view0_file"]: row["view0_sha256"],
                   row["rich"]["path"]: row["rich"]["sha256"]}
        for path, value in entries.items():
            require(path not in expected or expected[path] == value, "conflicting input SHA: " + path)
            expected[path] = value
    files = {}
    for path, value in expected.items():
        require(sha(path) == value, "training input changed: " + path)
        stat = Path(path).stat()
        files[path] = dict(sha256=value, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    from .contract import write_json
    write_json(receipt_path, dict(schema="paradigm_training_input_precheck_v1", verified=True,
                                 index_sha256=sha(index_path), files=files), exclusive=True)
    write_json(Path(receipt_path).with_name("INPUT_PRECHECK_IDENTITY.json"),
               dict(receipt_sha256=sha(receipt_path), index_sha256=sha(index_path)), exclusive=True)
    return files


def load_precheck(index_path, receipt_path):
    receipt = read_json(receipt_path)
    require(receipt.get("verified") is True and receipt["index_sha256"] == sha(index_path), "precheck/index changed")
    identity = read_json(Path(receipt_path).with_name("INPUT_PRECHECK_IDENTITY.json"))
    require(identity["receipt_sha256"] == sha(receipt_path) and identity["index_sha256"] == sha(index_path),
            "precheck receipt changed")
    # The actual dataset traversal checks stat for every row it consumes.
    # Do not perform another full input traversal at each phase boundary.
    return receipt


class CompleteDataset:
    def __init__(self, index, api, config, *, split, rich, seed, source_stats):
        validate_index(index)
        self.pgi_profile = verify_pgi_profile(index)
        self.records = [r for r in index["records"] if r["split"] == split]
        require(self.records, "empty requested split")
        self.api, self.config = api, config
        self.train, self.rich, self.seed = split == "train", bool(rich), int(seed)
        self.epoch, self.source_stats, self.connections = 0, source_stats, {}
        if self.pgi_profile is not None:
            for path, expected in index["sources"].items():
                require(path in source_stats and source_stats[path]["sha256"] == expected,
                        "PGI sources missing from actual full input precheck: " + path)
                self._stat(path)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        require(epoch >= 0, "negative epoch")
        self.epoch = int(epoch)

    def __getstate__(self):
        # Only a path to the already locked frozen root crosses spawned workers.
        state = self.__dict__.copy()
        state["connections"] = {}
        # Linux DataLoader uses fork. Spawn reconstructs imported modules by name.
        state["api"] = {k: getattr(v, "__name__", v) for k, v in self.api.items()}
        return state

    def _stat(self, path):
        expected = self.source_stats[path]
        current = Path(path).stat()
        require((current.st_size, current.st_mtime_ns) == (expected["size"], expected["mtime_ns"]),
                "input changed during training: " + path)

    def _labels(self, row):
        source = row["rich"]
        self._stat(source["path"])
        if source["kind"] == "npz":
            from labels.tip_labels import load_labels
            return load_labels(source["path"], expected_input_sha=row["file_sha256"])
        key = (os.getpid(), source["path"])
        if key not in self.connections:
            connection = sqlite3.connect(Path(source["path"]).as_uri() + "?mode=ro", uri=True)
            meta = dict(connection.execute("SELECT key,value FROM meta"))
            require(meta.get("source_manifest_sha") == source["source_manifest_sha256"], "grasp cache provenance changed")
            require(meta.get("source_config_sha") == source["source_config_sha256"], "grasp generator config changed")
            if source.get("label_profile") == PGI_PROFILE:
                require(self.pgi_profile is not None and meta.get("label_source_sha") == PGI_LABEL_SHA
                        and meta.get("label_version") == PGI_LABEL_VERSION,
                        "PGI grasp label algorithm changed")
            else:
                require(meta.get("label_source_sha") == self.api["rich_labels"].label_source_sha(), "grasp label algorithm changed")
            self.connections[key] = connection
        entry = self.connections[key].execute(
            "SELECT source_sha,payload,n_points FROM labels WHERE pair_id=?", (row["pair_id"],)).fetchone()
        require(entry is not None and entry[0] == row["file_sha256"], "missing or foreign frozen grasp cache row")
        with np.load(io.BytesIO(entry[1]), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def __getitem__(self, idx):
        if isinstance(self.api["taskgeo_data"], str):
            import importlib
            self.api = {k: importlib.import_module(v) if k != "source_hashes" else v for k, v in self.api.items()}
        row = self.records[int(idx)]
        self._stat(row["file"])
        self._stat(row["view0_file"])
        sample = self.api["taskgeo_data"].load_sample(row["file"], row["view0_file"])
        query = np.asarray(sample["query"])
        require(query.shape == (12,) and np.isfinite(query).all(), "invalid local query")
        require(query[11] == 2 if row["mode"] == "fingertip" else query[11] in (0, 1), "wrong query mode")
        require(len(sample["points"]) == self.config["n_input"], "saved input point count changed")
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, int(idx), 17])
                                    if self.train else [self.seed, int(idx)])
        out = self.api["taskgeo_data"].make_example(sample, self.config["scale_rules"],
            self.config["norm_scale"], self.config["n_queries_train"], rng, extras=False)
        require(set(out) == set(GEOMETRY_KEYS), "frozen geometry tensor interface changed or leaked metadata")
        require(out["x"].shape == (self.config["n_input"], 18), "18-channel local input changed")
        if self.rich:
            arrays = rich_arrays(self._labels(row), len(sample["points"]), row["mode"])
            import torch
            out.update({k: torch.from_numpy(v.astype(bool if k.endswith("mask") else np.float32))
                        for k, v in arrays.items()})
        require(set(out) == set(GEOMETRY_KEYS) | (set(RICH_KEYS) if self.rich else set()), "training field allowlist violated")
        return out

    def close(self):
        for connection in getattr(self, "connections", {}).values():
            connection.close()
        self.connections = {}

    def __del__(self):
        self.close()

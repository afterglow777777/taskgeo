"""TaskGeo dataset with offline rich supervision and unchanged original inputs.

The four original heads keep their exact labels and sampling.  Additional
arrays are training targets only.  ``normal`` is an unoriented unit vector in
the grasp frame; use ``1-abs(dot(pred, target))`` under ``normal_mask``.
``contact_weight`` has shape [N,2] for -x/+x fingers and is a sampled geometric
proxy in [0,1], not measured force or a physical-success label.  Candidate
margins have units: mu/support/load dimensionless, clearance/width metres.
Each margin has its own validity mask.  Missing/UNKNOWN is never a negative.
Train-time noise/query draws use SeedSequence([seed, epoch, idx, 17]); call
``set_epoch(e)`` before each epoch and use non-persistent DataLoader workers.
Matched R/G runs then see identical draws for the same pair/epoch while the
original TaskGeo sampling law and target definitions remain unchanged.
"""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "backend" / "repo" / "models"
if str(MODELS) not in sys.path:
    sys.path.insert(0, str(MODELS))
from taskgeo_data import TaskGeoDataset, load_sample, make_example, split_pid  # noqa: E402
from rich_labels import (LABEL_VERSION, TARGET_NAMES, decode_labels, label_source_sha,
                         load_source_frame, sha256_file)  # noqa: E402


class RichTaskGeoDataset(TaskGeoDataset):
    """Original TaskGeoDataset contract plus cached point/candidate targets.

    The original ``make_example`` is called exactly once with the original
    generator and RNG rules.  It perturbs P without reordering it, so cached
    targets built from ordered clean P remain aligned with ``x`` even after
    noise.  The cache holds no model inputs.  Dataset workers open their own
    read-only SQLite connection; per-sample checks use stat, not source SHA.
    """

    def __init__(self, files, view0_of_pid, rules, norm_scale, *,
                 cache_path: str | Path, source_manifest: str | Path,
                 source_config: str | Path | None = None,
                 n_queries: int = 1024, train: bool = True, seed: int = 0,
                 extras: bool = False, base_refs=None, base_of=None,
                 val_sigma_frac=None):
        super().__init__(files, view0_of_pid, rules, norm_scale,
                         n_queries=n_queries, train=train, seed=seed,
                         extras=extras, base_refs=base_refs, base_of=base_of,
                         val_sigma_frac=val_sigma_frac)
        self.cache_path = Path(cache_path).resolve()
        self.source_manifest = Path(source_manifest).resolve()
        self.source_config = (Path(source_config).resolve() if source_config is not None
                              else self.source_manifest.parent / "config_used.json")
        if not self.cache_path.is_file() or not self.source_manifest.is_file():
            raise FileNotFoundError("rich cache and frozen source manifest are required")
        self.manifest_sha = sha256_file(self.source_manifest)
        self.frame_sign, self.source_config_sha = load_source_frame(self.source_config)
        with sqlite3.connect(self.cache_path) as db:
            meta = dict(db.execute("SELECT key,value FROM meta"))
            n_rows = int(db.execute("SELECT COUNT(*) FROM labels").fetchone()[0])
        if (meta.get("label_version") != LABEL_VERSION or
                meta.get("source_manifest_sha") != self.manifest_sha or
                meta.get("source_config_sha") != self.source_config_sha or
                meta.get("label_source_sha") != label_source_sha()):
            raise ValueError("cache algorithm/source manifest mismatch")
        if n_rows < len(self.files):
            raise ValueError(f"cache has {n_rows} rows for {len(self.files)} requested files")
        self._db = None
        self._db_pid = None
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = int(epoch)

    def _connection(self):
        pid = os.getpid()
        if self._db is None or self._db_pid != pid:
            if self._db is not None:
                self._db.close()
            self._db = sqlite3.connect(self.cache_path.as_uri() + "?mode=ro", uri=True)
            self._db_pid = pid
        return self._db

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_db"] = None
        state["_db_pid"] = None
        return state

    def __del__(self):
        db = getattr(self, "_db", None)
        if db is not None:
            db.close()

    def __getitem__(self, idx: int) -> dict:
        path = self.files[idx]
        pid, _ = split_pid(path)
        s = load_sample(path, self.view0[pid])
        if self.train:
            rng = np.random.default_rng(np.random.SeedSequence(
                [self.seed, self.epoch, int(idx), 17]))
            sigma_frac = None
        else:
            rng = np.random.default_rng([self.seed, int(idx)])
            sigma_frac = self.val_sigma_frac
        base_ref = self.base_refs.get(self.base_of.get(path, ""), None)
        out = make_example(s, self.rules, self.norm_scale, self.n_queries, rng,
                           sigma_frac=sigma_frac, extras=self.extras, base_ref=base_ref)
        pair_id = Path(path).stem
        row = self._connection().execute(
            "SELECT source_path,source_size,source_mtime_ns,payload,n_points FROM labels WHERE pair_id=?",
            (pair_id,)).fetchone()
        if row is None:
            raise KeyError(f"rich cache has no row for {pair_id}")
        source_path, size, mtime_ns, blob, n_points = row
        stat = os.stat(path)
        if (Path(source_path).resolve() != Path(path).resolve() or
                (size, mtime_ns) != (stat.st_size, stat.st_mtime_ns)):
            raise ValueError(f"source pair changed after label cache: {pair_id}")
        labels = decode_labels(blob)
        if len(s["points"]) != n_points or out["x"].shape[0] != n_points:
            raise ValueError(f"point order/length mismatch for {pair_id}")
        out["normal"] = torch.from_numpy(labels["normal"].astype(np.float32))
        out["normal_mask"] = torch.from_numpy(labels["normal_mask"].astype(bool))
        out["contact_weight"] = torch.from_numpy(labels["contact_weight"].astype(np.float32))
        out["contact_mask"] = torch.from_numpy(labels["contact_mask"].astype(bool))
        margin = labels["candidate_margin"].astype(np.float32)
        mask = labels["candidate_mask"].astype(bool)
        out["candidate_margin"] = torch.from_numpy(margin)
        out["candidate_mask"] = torch.from_numpy(mask)
        for j, name in enumerate(TARGET_NAMES):
            out[name] = torch.tensor(float(margin[j]), dtype=torch.float32)
            out[name + "_mask"] = torch.tensor(bool(mask[j]), dtype=torch.bool)
        return out

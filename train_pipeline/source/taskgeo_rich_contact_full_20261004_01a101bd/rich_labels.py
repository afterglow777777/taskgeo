"""Offline, auditable auxiliary labels for the frozen TaskGeo schema-v3 pairs.

All arrays are supervision only.  The original model input is made by
``models.taskgeo_data.make_example``; no certificate, role, or intervention
field is added to it.  Coordinates are the generator grasp frame in metres:
x closes the fingers, y spans the pad, and z is the approach direction.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import math
import os
import sqlite3
import sys
from collections import Counter, deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
REPO = BACKEND / "repo"
MODELS = ROOT / "backend" / "repo" / "models"
for source_dir in (MODELS, REPO, BACKEND):
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
from taskgeo_data import _to_grasp, list_pair_files, load_records, split_pid  # noqa: E402
from panda_contact import pad_masks  # noqa: E402
from graspnet_bench.taskgeo_scorer import generator_frame_sign  # noqa: E402
import taskgeo_data as _taskgeo_data  # noqa: E402
import panda_contact as _panda_contact  # noqa: E402

if Path(_taskgeo_data.__file__).resolve() != (MODELS / "taskgeo_data.py").resolve():
    raise RuntimeError("taskgeo_data import does not resolve to the frozen backend")
if Path(_panda_contact.__file__).resolve() != (BACKEND / "panda_contact.py").resolve():
    raise RuntimeError("panda_contact import does not resolve to the frozen backend")

LABEL_VERSION = "rich-contact-labels-v3"
TARGET_NAMES = ("mu_margin", "support_margin", "clearance_margin",
                "load_margin", "width_margin")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(obj: object) -> str:
    def normalize(value):
        if isinstance(value, float) and not math.isfinite(value):
            return ("__nonfinite_pos_inf__" if value > 0 else
                    "__nonfinite_neg_inf__" if value < 0 else "__nonfinite_nan__")
        if isinstance(value, dict):
            return {str(k): normalize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]
        return value
    data = json.dumps(normalize(obj), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def label_source_sha() -> str:
    """Lock the code, Panda inward mesh, and collision-frame conversion."""
    paths = (ROOT / "rich_labels.py", BACKEND / "panda_contact.py",
             BACKEND / "panda_collision_check.py", BACKEND / "panda_collision" / "finger.obj",
             BACKEND / "panda_config" / "franka_panda.json",
             MODELS / "taskgeo_data.py", MODELS / "taskgeo.py",
             REPO / "graspnet_bench" / "taskgeo_scorer.py")
    return canonical_sha({str(p.relative_to(ROOT)): sha256_file(p) for p in paths})


def finite_number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _candidate_targets(z: np.lib.npyio.NpzFile, record: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """One margin and one validity bit per candidate target, never per point."""
    values = np.zeros(len(TARGET_NAMES), np.float32)
    valid = np.zeros(len(TARGET_NAMES), bool)
    issues: list[str] = []
    if record.get("query_state") not in ("valid", "invalid"):
        return values, valid, ["query_state:unknown_or_missing"]
    cert = record.get("reference_certificate") or {}
    pad = cert.get("pad_detail") or {}
    sides = pad.get("sides") or {}
    q = np.asarray(z["query"], np.float64).reshape(-1) if "query" in z.files else np.array([])
    known_pad = pad.get("state") in ("valid", "invalid")

    def side(name: str) -> dict:
        item = sides.get(name)
        return item if isinstance(item, dict) else {}

    two = (side("-1"), side("1"))
    observed = all(s.get("observed") is True for s in two)
    angle = [finite_number(s.get("normal_angle_deg")) for s in two]
    area = [finite_number(s.get("area_m2")) for s in two]
    cone = finite_number(pad.get("cone_half_angle_deg"))
    min_area = finite_number(pad.get("area_min_m2"))
    mu_cert = (math.tan(math.radians(cone)) - math.tan(math.radians(max(angle)))
               if known_pad and observed and cone is not None and
               all(a is not None and 0 <= a < 90 for a in angle) and 0 <= cone < 90
               else None)
    support_cert = (min(area) / min_area - 1.0
                    if known_pad and observed and min_area is not None and min_area > 0 and
                    all(a is not None and a >= 0 for a in area) else None)

    margins = record.get("margins") or {}

    def npz_scalar(key: str) -> float | None:
        if key not in z.files:
            return None
        v = np.asarray(z[key])
        return finite_number(v.item()) if v.size == 1 else None

    def checked_npz(index: int, key: str, cert_value: float | None) -> None:
        raw = npz_scalar(key)
        if key in z.files and raw is None:
            issues.append(f"{key}:nonfinite_or_bad_shape")
        if raw is not None and cert_value is not None:
            tolerance = max(2e-5, 2e-4 * abs(cert_value))
            if abs(raw - cert_value) > tolerance:
                issues.append(f"{key}:certificate_mismatch")
                return
        # Unknown/missing certificate never becomes a valid NPZ-only target.
        if cert_value is not None:
            values[index] = raw if raw is not None else cert_value
            valid[index] = True

    checked_npz(0, "m_mu", mu_cert)
    checked_npz(1, "m_support", support_cert)

    # m_clearance is the original generator's candidate clearance margin. It
    # has no equivalent in pad_detail; compare with record margins if present.
    clearance_record = finite_number(margins.get("m_clearance"))
    clearance_npz = npz_scalar("m_clearance")
    if "m_clearance" in z.files and clearance_npz is None:
        issues.append("m_clearance:nonfinite_or_bad_shape")
    if clearance_npz is not None and clearance_record is not None and abs(clearance_npz - clearance_record) > max(2e-5, 2e-4 * abs(clearance_record)):
        issues.append("m_clearance:record_mismatch")
    elif cert.get("geometric_state") in ("valid", "invalid") and (clearance_npz is not None or clearance_record is not None):
        values[2] = clearance_npz if clearance_npz is not None else clearance_record
        valid[2] = True

    load = finite_number(cert.get("load_factor"))
    if cert.get("load_factor") is not None and load is None:
        issues.append("load_factor:nonfinite_censored")
    if cert.get("load_state") in ("valid", "invalid") and load is not None and load >= 0:
        values[3] = load - 1.0  # external_wrench_margin has threshold lambda=1.
        valid[3] = True

    width = finite_number(pad.get("closing_width_m"))
    if width is not None and known_pad and observed and len(q) == 12 and np.all(np.isfinite(q[:3])) and q[1] >= 0 and q[2] > q[1]:
        values[4] = min(width - float(q[1]), float(q[2]) - width)
        valid[4] = True
    elif pad.get("closing_width_m") is not None and width is None:
        issues.append("closing_width_m:nonfinite_censored")
    return values, valid, issues


def _reference_normals(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Undirected local PCA normals with conservative sparse/edge masks."""
    F = np.asarray(F, np.float64).reshape(-1, 3)
    n = len(F)
    normals = np.zeros((n, 3), np.float32)
    good = np.zeros(n, bool)
    if n < 12 or not np.all(np.isfinite(F)):
        return normals, good, float("nan")
    U, inverse = np.unique(F, axis=0, return_inverse=True)
    if len(U) < 12:
        return normals, good, float("nan")
    tree = cKDTree(U)
    d2, _ = tree.query(U, k=2)
    spacing = float(np.median(d2[:, 1]))
    if not math.isfinite(spacing) or spacing <= 0:
        return normals, good, spacing
    k = min(12, len(U))
    dist, idx = tree.query(U, k=k)
    neighbor = U[idx]
    centered = neighbor - neighbor.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", centered, centered) / k
    eig, vec = np.linalg.eigh(cov)
    # Reject an undersampled neighborhood, a line, or an ambiguous corner.
    good_u = ((dist[:, -1] <= 5.0 * spacing) &
            (eig[:, 1] > 1e-12) &
            (eig[:, 1] / np.maximum(eig[:, 2], 1e-12) >= 0.08) &
            (eig[:, 0] / np.maximum(eig[:, 1], 1e-12) <= 0.25))
    good = good_u[inverse]
    normals[good] = vec[inverse[good], :, 0].astype(np.float32)
    return normals, good, spacing


def _point_targets(P: np.ndarray, F: np.ndarray, q: np.ndarray, cert: dict,
                   normals: np.ndarray, normal_good: np.ndarray,
                   spacing: float, frame_sign: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map complete F evidence to the *same ordered clean P* used by make_example.

    Contact weights are geometric proximity to the two certified first-contact
    planes inside the original rectangular analytic pad footprint. They are not
    exact-field support cells, forces, or observed physical contacts.
    """
    P = np.asarray(P, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.float64).reshape(-1, 3)
    N = len(P)
    point_n = np.zeros((N, 3), np.float32)
    point_n_mask = np.zeros(N, bool)
    weights = np.zeros((N, 2), np.float32)
    weight_mask = np.zeros((N, 2), bool)
    if not len(F) or not math.isfinite(spacing) or len(q) != 12:
        return point_n, point_n_mask, weights, weight_mask
    dist, idx = cKDTree(F).query(P, k=1)
    point_n_mask = normal_good[idx] & (dist <= 2.0 * spacing)
    point_n[point_n_mask] = normals[idx[point_n_mask]]

    pad = cert.get("pad_detail") or {}
    if pad.get("state") not in ("valid", "invalid"):
        return point_n, point_n_mask, weights, weight_mask
    sides = pad.get("sides") or {}
    width, depth = float(q[3]), float(q[4])
    if not all(math.isfinite(x) and x > 0 for x in (width, depth)):
        return point_n, point_n_mask, weights, weight_mask
    # Certificate/P/F are in the generator frame. The Panda inward mesh is in
    # the planner frame, so convert with generator_frame_sign(actual config):
    # for this Panda profile [1,-1,-1]. Mesh planner-z -3.468..50.125 mm
    # therefore becomes generator-z -50.125..3.468 mm. Intersect the mesh
    # footprint with the analytic certificate rectangle ±q[4]/2.
    analytic_yz = (np.abs(P[:, 1]) <= width / 2.0) & (np.abs(P[:, 2]) <= depth / 2.0)
    mesh_yz = pad_masks(P * frame_sign)
    # An exact-field plane may miss sparse P. Cap the kernel instead of turning
    # a large nearest-neighbor spacing into a broad false contact patch.
    sigma = min(0.003, max(0.0005, 0.75 * spacing))
    for j, sign in enumerate((-1, 1)):
        side = sides.get(str(sign)) or {}
        xc = finite_number(side.get("x_contact"))
        if side.get("observed") is not True or xc is None or xc < 0:
            continue
        delta = np.abs(sign * P[:, 0] - xc)
        yz = analytic_yz & mesh_yz[j]
        local = point_n_mask & yz & (delta <= 3.0 * sigma)
        # A pointwise target is usable only if the observed sample resolves
        # this side of the pad; no observed support means UNKNOWN for this view.
        if np.count_nonzero(local) < 3:
            continue
        weights[:, j] = (np.exp(-0.5 * (delta / sigma) ** 2) * yz * point_n_mask).astype(np.float32)
        weight_mask[:, j] = point_n_mask
    return point_n, point_n_mask, weights, weight_mask


def build_labels(path: str, view0_path: str, record: dict, *,
                 frame_sign: np.ndarray) -> tuple[dict[str, np.ndarray], list[str]]:
    """Read one source pair and return labels aligned with original input order."""
    with np.load(path, allow_pickle=False) as z:
        T = np.asarray(z["T_world_from_grasp"], np.float64)
        P = _to_grasp(z["input_points"], T)
        q = np.asarray(z["query"], np.float64).reshape(12)
        cand, cand_mask, issues = _candidate_targets(z, record)
    with np.load(view0_path, allow_pickle=False) as z0:
        F = _to_grasp(z0["gt_points"], z0["T_world_from_grasp"])
    frame_sign = np.asarray(frame_sign, np.float64).reshape(3)
    if not np.all(np.isin(frame_sign, (-1.0, 1.0))) or frame_sign[0] != 1.0:
        raise ValueError("frame_sign must be a valid closing-axis-preserving sign transform")
    normals, normal_good, spacing = _reference_normals(F)
    contact_cert = (record.get("reference_certificate") or {}) if record.get("query_state") in ("valid", "invalid") else {}
    pn, pn_mask, cw, cw_mask = _point_targets(P, F, q, contact_cert,
                                             normals, normal_good, spacing, frame_sign)
    return {"normal": pn, "normal_mask": pn_mask, "contact_weight": cw,
            "contact_mask": cw_mask, "candidate_margin": cand,
            "candidate_mask": cand_mask}, issues


def _encode(labels: dict[str, np.ndarray]) -> bytes:
    f = io.BytesIO()
    np.savez_compressed(f, **labels)
    return f.getvalue()


def decode_labels(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def _init_db(db: sqlite3.Connection) -> None:
    db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("""CREATE TABLE IF NOT EXISTS labels (
        pair_id TEXT PRIMARY KEY, source_path TEXT NOT NULL, source_sha TEXT NOT NULL,
        source_size INTEGER NOT NULL, source_mtime_ns INTEGER NOT NULL,
        view0_sha TEXT NOT NULL, record_sha TEXT NOT NULL,
        payload BLOB NOT NULL, n_points INTEGER NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS coverage (
        pair_id TEXT PRIMARY KEY, n_points INTEGER NOT NULL,
        normal_valid INTEGER NOT NULL, contact_valid INTEGER NOT NULL,
        mu_valid INTEGER NOT NULL, support_valid INTEGER NOT NULL,
        clearance_valid INTEGER NOT NULL, load_valid INTEGER NOT NULL,
        width_valid INTEGER NOT NULL, values_json TEXT NOT NULL,
        query_state TEXT NOT NULL, pad_state TEXT NOT NULL,
        load_state TEXT NOT NULL, geometric_state TEXT NOT NULL,
        issues_json TEXT NOT NULL)""")


def _meta(db: sqlite3.Connection) -> dict[str, str]:
    return dict(db.execute("SELECT key,value FROM meta"))


def _compute_batch(jobs: list[tuple]) -> list[tuple]:
    """Pure worker computation: no SQLite connection or database writes."""
    result = []
    for pair_id, file, view0, record, size, mtime_ns, vsha, rsha, frame_sign in jobs:
        labels, issues = build_labels(file, view0, record, frame_sign=frame_sign)
        if labels["normal"].shape[0] != labels["contact_weight"].shape[0]:
            raise AssertionError(f"point label lengths diverged for {pair_id}")
        cert = record.get("reference_certificate") or {}
        pad = cert.get("pad_detail") or {}
        states = tuple(str(x or "missing") for x in
                       (record.get("query_state"), pad.get("state"),
                        cert.get("load_state"), cert.get("geometric_state")))
        result.append((pair_id, str(Path(file).resolve()), sha256_file(file), size,
                       mtime_ns, vsha, rsha, _encode(labels),
                       len(labels["normal"]), int(labels["normal_mask"].sum()),
                       int(labels["contact_mask"].sum()),
                       tuple(map(int, labels["candidate_mask"])),
                       tuple(map(float, labels["candidate_margin"])), states, issues))
    return result


def _coverage_report(db: sqlite3.Connection) -> dict:
    aggregate = db.execute("""SELECT COUNT(*),SUM(n_points),SUM(normal_valid),SUM(contact_valid),
        SUM(mu_valid),SUM(support_valid),SUM(clearance_valid),SUM(load_valid),SUM(width_valid)
        FROM coverage""").fetchone()
    margin_values: list[list[float]] = [[] for _ in TARGET_NAMES]
    state_counts = {key: Counter() for key in ("query", "pad", "load", "geometric")}
    issue_counts: Counter = Counter()
    for row in db.execute("""SELECT mu_valid,support_valid,clearance_valid,load_valid,width_valid,
            values_json,query_state,pad_state,load_state,geometric_state,issues_json FROM coverage"""):
        flags = row[:5]
        values = json.loads(row[5])
        for j, use in enumerate(flags):
            if use:
                margin_values[j].append(float(values[j]))
        for key, state in zip(state_counts, row[6:10]):
            state_counts[key][state] += 1
        issue_counts.update(json.loads(row[10]))
    stats = {}
    for name, vals in zip(TARGET_NAMES, margin_values):
        x = np.asarray(vals, dtype=np.float64)
        stats[name] = ({"valid": len(x), "min": float(x.min()), "p50": float(np.quantile(x, .5)),
                        "p90": float(np.quantile(x, .9)), "max": float(x.max()),
                        "positive": int((x > 0).sum()), "nonpositive": int((x <= 0).sum())}
                       if len(x) else {"valid": 0, "min": None, "p50": None, "p90": None,
                                       "max": None, "positive": 0, "nonpositive": 0})
    return {"cache_rows": int(aggregate[0] or 0), "total_points": int(aggregate[1] or 0),
            "normal_valid_points": int(aggregate[2] or 0),
            "contact_valid_elements": int(aggregate[3] or 0),
            "candidate_valid": dict(zip(TARGET_NAMES, [int(x or 0) for x in aggregate[4:]])),
            "margin_stats": stats, "certificate_state_counts":
            {k: dict(v) for k, v in state_counts.items()}, "issue_counts": dict(issue_counts)}


def load_source_frame(source_config: str | Path) -> tuple[tuple[float, float, float], str]:
    """Resolve generator/planner frame from the frozen data's actual config."""
    path = Path(source_config)
    if not path.is_file():
        raise ValueError(f"missing source config_used.json: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = data.get("config") if isinstance(data, dict) else None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("gripper"), dict):
        raise ValueError("source_config must contain config.gripper")
    sign = tuple(float(x) for x in generator_frame_sign(cfg))
    if len(sign) != 3 or sign[0] != 1.0 or any(x not in (-1.0, 1.0) for x in sign):
        raise ValueError("unsupported generator frame transform")
    return sign, sha256_file(path)


def build_label_cache(files: list[str], view0_map: dict[str, str], records: dict[str, dict],
                      cache_path: str | Path, *, source_manifest: str | Path,
                      source_config: str | Path | None = None,
                      report_path: str | Path | None = None, workers: int = 8,
                      batch_size: int = 32) -> dict:
    """Build or resume one SQLite cache; originals are read only.

    ``source_manifest`` must be the immutable training freeze manifest. Per
    pair NPZ SHA, matching view0 SHA, and canonical record SHA are stored in
    each row. Resumption checks size/mtime plus record/view0 hashes before
    skipping; training reads these rows without rehashing 182739 NPZs each
    epoch. A changed manifest or label algorithm requires a new cache path.
    """
    manifest_path = Path(source_manifest)
    if not manifest_path.is_file():
        raise ValueError("source_manifest must name an existing file")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "frozen":
        raise ValueError("source_manifest must be a frozen JSON manifest")
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be positive")
    manifest_sha = sha256_file(manifest_path)
    label_sha = label_source_sha()
    config_path = Path(source_config) if source_config is not None else manifest_path.parent / "config_used.json"
    frame_sign, config_sha = load_source_frame(config_path)
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    _init_db(db)
    old_meta = _meta(db)
    expected = {"label_version": LABEL_VERSION, "source_manifest_sha": manifest_sha,
                "label_source_sha": label_sha, "source_config_sha": config_sha}
    if old_meta and any(old_meta.get(k) != v for k, v in expected.items()):
        db.close()
        raise ValueError("cache algorithm/source manifest mismatch; use a new cache path")
    for k, v in expected.items():
        db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (k, v))
    db.commit()

    counts: Counter = Counter()
    view0_sha_cache: dict[str, str] = {}
    def needed_jobs():
        for file in files:
            pid, _ = split_pid(file)
            pair_id = Path(file).stem
            if pair_id not in records:
                raise ValueError(f"missing source record for {pair_id}")
            record = records[pair_id]
            view0 = view0_map.get(pid)
            if view0 is None or not Path(view0).is_file():
                raise ValueError(f"missing view0 F for {pair_id}")
            rsha = canonical_sha(record)
            if view0 not in view0_sha_cache:
                view0_sha_cache[view0] = sha256_file(view0)
            vsha = view0_sha_cache[view0]
            stat = os.stat(file)
            previous = db.execute("SELECT source_size,source_mtime_ns,view0_sha,record_sha FROM labels WHERE pair_id=?",
                                  (pair_id,)).fetchone()
            if previous == (stat.st_size, stat.st_mtime_ns, vsha, rsha):
                counts["unchanged"] += 1
                continue
            yield (pair_id, file, view0, record, stat.st_size, stat.st_mtime_ns,
                   vsha, rsha, frame_sign)

    def batches():
        batch = []
        for job in needed_jobs():
            batch.append(job)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    def save_batch(rows):
        for (pair_id, file, sha, size, mtime_ns, vsha, rsha, blob, n_points,
             normal_valid, contact_valid, flags, values, states, issues) in rows:
            db.execute("INSERT OR REPLACE INTO labels VALUES (?,?,?,?,?,?,?,?,?)",
                       (pair_id, file, sha, size, mtime_ns, vsha, rsha,
                        sqlite3.Binary(blob), n_points))
            db.execute("INSERT OR REPLACE INTO coverage VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (pair_id, n_points, normal_valid, contact_valid, *flags,
                        json.dumps(values), *states, json.dumps(issues, ensure_ascii=False)))
            counts["built"] += 1
        db.commit()

    try:
        if workers == 1:
            for batch in batches():
                save_batch(_compute_batch(batch))
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending = deque()
                for batch in batches():
                    pending.append(pool.submit(_compute_batch, batch))
                    if len(pending) >= 2 * workers:
                        save_batch(pending.popleft().result())
                while pending:
                    save_batch(pending.popleft().result())
        coverage = _coverage_report(db)
    finally:
        db.close()
    report = {"label_version": LABEL_VERSION, "source_manifest": str(manifest_path.resolve()),
              "source_manifest_sha256": manifest_sha, "label_source_sha256": label_sha,
              "source_config": str(config_path.resolve()), "source_config_sha256": config_sha,
              "generator_to_planner_frame_sign": list(frame_sign),
              "cache_path": str(path.resolve()), "requested_pairs": len(files),
              "run_counts": dict(counts), "workers": workers, "batch_size": batch_size,
              "point_contact_definition": "generator-frame exact certificate x_contact plane intersected with centred analytic pad and Panda inward mesh after generator-to-planner sign transform; sparse-point Gaussian proxy, not physical force",
              "analytic_pad_z_m_for_panda": [-0.02685, 0.02685],
              "planner_panda_inward_mesh_z_m": [-0.003468304, 0.0501247],
              "generator_panda_inward_mesh_z_m": [-0.0501247, 0.003468304],
              **coverage}
    if report_path is not None:
        Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Frozen schema-v3 data root with pairs.json")
    parser.add_argument("--source-manifest", required=True, help="Original freeze_manifest.json")
    parser.add_argument("--source-config", help="Original config_used.json (default: beside manifest)")
    parser.add_argument("--cache", required=True, help="SQLite output under this research directory")
    parser.add_argument("--report", required=True, help="JSON coverage/provenance output")
    parser.add_argument("--workers", type=int, default=8, help="Pure label-computation processes (default 8)")
    parser.add_argument("--batch-size", type=int, default=32, help="Pairs per worker batch (default 32)")
    args = parser.parse_args()
    cache = Path(args.cache).resolve()
    if ROOT not in cache.parents:
        parser.error("--cache must be inside this research directory")
    report_path = Path(args.report).resolve()
    if ROOT not in report_path.parents:
        parser.error("--report must be inside this research directory")
    files = list_pair_files(args.data_root)
    records = load_records(args.data_root)
    view0 = {pid: file for file in files for pid, view in [split_pid(file)] if view == 0}
    print(json.dumps(build_label_cache(files, view0, records, cache,
                                       source_manifest=args.source_manifest,
                                       source_config=args.source_config,
                                       report_path=report_path, workers=args.workers,
                                       batch_size=args.batch_size), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _cli()

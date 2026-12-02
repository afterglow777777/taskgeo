"""Six frozen rich-head arrays, adapted only to the true fingertip contact face."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

from generation.reference import RICH, ROOT, json_write, sha256_file

KEYS = ("normal", "normal_mask", "contact_weight", "contact_mask", "candidate_margin", "candidate_mask")
MODEL_INPUT_KEYS = frozenset(("x", "keep", "obs_off", "queries", "q_state", "q_label", "q_off", "d_max"))


def load_labels(path, expected_input_sha=None):
    """Pure numpy loader; no mesh, generator, certificate or role dependency."""
    with np.load(path, allow_pickle=False) as data:
        allowed = set(KEYS) | {"source_input_sha256", "label_schema"}
        if set(data.files) != allowed:
            raise ValueError("Unexpected sidecar fields")
        if str(data["label_schema"]) != "paradigm_aligned_tip_rich_v1":
            raise ValueError("Unsupported sidecar schema")
        if expected_input_sha is not None and str(data["source_input_sha256"]) != expected_input_sha:
            raise ValueError("Sidecar is not bound to the ordered input file")
        output = {key: data[key].copy() for key in KEYS}
    n = len(output["normal"])
    shape = {"normal": (n, 3), "normal_mask": (n,), "contact_weight": (n, 2),
             "contact_mask": (n, 2), "candidate_margin": (5,), "candidate_mask": (5,)}
    for key, value in output.items():
        if value.shape != shape[key]: raise ValueError("Sidecar shape mismatch: " + key)
        if not np.all(np.isfinite(value)): raise ValueError("Nonfinite sidecar: " + key)
    if output["candidate_mask"][3:].any():
        raise ValueError("Tip load/width became known")
    return output


def assert_tensor_whitelist(example, rich_arrays=None):
    if set(example) != MODEL_INPUT_KEYS:
        raise ValueError("make_example tensor whitelist changed: " + str(set(example) ^ MODEL_INPUT_KEYS))
    if rich_arrays is not None and set(rich_arrays) != set(KEYS):
        raise ValueError("Auxiliary label whitelist changed")
    if tuple(example["x"].shape)[-1] != 18:
        raise ValueError("Expected xyz + query12 + view direction")


def _to_frame(points, transform):
    return (np.asarray(points, float) - transform[:3, 3]) @ transform[:3, :3]


def point_labels(points, F, certificate, geometry, reference_normals):
    """Use the actual frozen reference-normal function, preserving clean P order."""
    P, F = np.asarray(points, float), np.asarray(F, float)
    normals, good, spacing = reference_normals(F)
    n = len(P)
    point_normal = np.zeros((n, 3), np.float32)
    normal_mask = np.zeros(n, bool)
    weight = np.zeros((n, 2), np.float32)
    contact_mask = np.zeros((n, 2), bool)
    if len(F) and np.isfinite(spacing):
        distance, index = cKDTree(F).query(P, k=1)
        normal_mask = good[index] & (distance <= 2 * spacing)
        point_normal[normal_mask] = normals[index[normal_mask]]
        stop = certificate.get("stop_m")
        if stop is not None and np.isfinite(stop):
            # Same sparse Gaussian width/cap/min-3 rule as frozen _point_targets.
            sigma = min(.003, max(.0005, .75 * spacing))
            face_distance = geometry.contact_distance(P, float(stop))
            for j in range(2):
                patch = normal_mask & (face_distance[:, j] <= 3 * sigma)
                if np.count_nonzero(patch) < 3: continue
                weight[:, j] = (np.exp(-.5 * (face_distance[:, j] / sigma) ** 2) * normal_mask).astype(np.float32)
                contact_mask[:, j] = normal_mask
    margin, margin_mask = np.zeros(5, np.float32), np.zeros(5, bool)
    for j, name in enumerate(("m_mu", "m_support", "m_clearance")):
        value = certificate.get("margins", {}).get(name)
        if value is not None and np.isfinite(value):
            margin[j], margin_mask[j] = float(value), True
    return dict(normal=point_normal, normal_mask=normal_mask, contact_weight=weight,
                contact_mask=contact_mask, candidate_margin=margin, candidate_mask=margin_mask)


def prepare_labels(data_root, manifest_name="dataset_manifest.json", rich_root=RICH):
    """Run once after generation in a separate clean process, then close handles."""
    root, rich = Path(data_root), Path(rich_root)
    path = root / manifest_name
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    lock = json.loads((ROOT / "SOURCE_LOCK.json").read_text(encoding="utf-8-sig"))
    expected = [sha for name, sha in lock["sources"].items() if name.endswith("/rich_labels.py")]
    if len(expected) != 1 or sha256_file(rich / "rich_labels.py") != expected[0]:
        raise RuntimeError("Reference normal code differs from frozen S1 rich labels")
    # Bind the frozen distance helper; the front triangles belong to the PGI
    # instance, not to the helper's historical Panda mesh loader.
    from generation.geometry import load_tip_geometry
    geometry = load_tip_geometry()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(rich))
    labels = importlib.import_module("rich_labels")
    if Path(labels.__file__).resolve() != (rich / "rich_labels.py").resolve():
        raise RuntimeError("Frozen rich-label import collision")
    prepared, skipped = [], []
    for row in manifest["records"]:
        if "status" in row:
            skipped.append(row); continue
        input_file = root / row["file"]
        full_file = root / row["view0_file"]
        with np.load(input_file, allow_pickle=False) as data:
            transform = np.asarray(data["T_world_from_grasp"])
            P = _to_frame(data["input_points"], transform)
            if data["query"].shape != (12,) or not np.array_equal(data["query"], geometry.query12()):
                raise ValueError("Pair is not the declared mode-2 query")
        with np.load(full_file, allow_pickle=False) as full:
            F = _to_frame(full["gt_points"], full["T_world_from_grasp"])
        if sha256_file(input_file) != row["file_sha256"] or sha256_file(full_file) != row["view0_sha256"]:
            raise RuntimeError("Source pair changed before label preparation")
        output = point_labels(P, F, row["reference_certificate"], geometry, labels._reference_normals)
        sidecar = root / row["label_file"]
        if sidecar.exists(): raise RuntimeError("Sidecar already consumed: " + str(sidecar))
        np.savez_compressed(sidecar, **output, source_input_sha256=np.array(row["file_sha256"]),
                            label_schema=np.array("paradigm_aligned_tip_rich_v1"))
        load_labels(sidecar, row["file_sha256"])
        prepared.append(dict(row, label_sha256=sha256_file(sidecar)))
    manifest["records"] = prepared
    manifest["skipped_pair_records"] = skipped
    manifest["label_status"] = "PREPARED_PENDING_INTENT_AND_PILOT_GATES"
    manifest["label_source_identity"] = {"frozen_rich_labels_sha256": sha256_file(rich / "rich_labels.py"),
                                         "adapter_sha256": sha256_file(__file__)}
    json_write(path, manifest)
    return dict(prepared=len(prepared), skipped=len(skipped))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--manifest", default="dataset_manifest.json")
    parser.add_argument("--rich-root", default=str(RICH))
    args = parser.parse_args(argv)
    print(json.dumps(prepare_labels(args.data_root, args.manifest, args.rich_root)))


if __name__ == "__main__": main()

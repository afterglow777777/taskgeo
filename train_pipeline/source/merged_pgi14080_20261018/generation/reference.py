"""Resolve the S1 byte-identical generator and explicitly delegate grasp mode."""
from functools import lru_cache
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT.parent / "taskgeo_push_press_physics_20261008_01a101bd"
REFERENCE = ROOT / "reference_snapshot" / "generator"
RICH = ROOT.parent / "taskgeo_rich_contact_full_20261004_01a101bd"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


@lru_cache(maxsize=1)
def load_generator():
    identity = json.loads((ROOT / "reference_snapshot" / "GENERATOR_REFERENCE.json")
                          .read_text(encoding="utf-8-sig"))
    if not identity.get("all12_original_hashes_matched"):
        raise RuntimeError("The original production generator has not passed S1")
    for relative, expected in identity["files"].items():
        if sha256_file(REFERENCE / relative) != expected:
            raise RuntimeError("Frozen generator changed: " + relative)
    sys.dont_write_bytecode = True
    for name in ("inverse_pipeline", "solid_growth", "window_pair", "rgi14_spec",
                 "grasp_metrics", "contact_core", "nextgen_diversity"):
        old = sys.modules.get(name)
        if old is not None and Path(old.__file__).resolve() != (REFERENCE / (name + ".py")).resolve():
            raise RuntimeError("Generator import collision: " + name)
    sys.path.insert(0, str(REFERENCE))
    module = importlib.import_module("inverse_pipeline")
    if Path(module.__file__).resolve() != (REFERENCE / "inverse_pipeline.py").resolve():
        raise RuntimeError("inverse_pipeline did not resolve to S1 reference")
    return module


def source_settings(path=None):
    source = Path(path) if path else ROOT / "SOURCE_GENERATOR_CONFIG.json"
    settings = json.loads(source.read_text(encoding="utf-8-sig"))
    if "config" not in settings or "args" not in settings:
        raise ValueError("Expected the actual source generator config/args record")
    lock = json.loads((ROOT / "SOURCE_LOCK.json").read_text(encoding="utf-8-sig"))
    expected = [sha for name, sha in lock["sources"].items() if name.endswith("/SOURCE_GENERATOR_CONFIG.json")]
    if len(expected) != 1 or sha256_file(source) != expected[0]:
        raise RuntimeError("Generator settings differ from the PGI derived source lock")
    return settings, {"file": str(source), "sha256": sha256_file(source)}


def delegate_grasp(argv):
    """No new draw, tensor operation or monkeypatch precedes the old entry point."""
    return load_generator().main(list(argv))


def source_identity():
    source = ROOT / "reference_snapshot" / "GENERATOR_REFERENCE.json"
    return {"generator_reference_sha256": sha256_file(source),
            "generator_files": json.loads(source.read_text(encoding="utf-8-sig"))["files"]}

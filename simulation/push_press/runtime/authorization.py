"""New-root physical authorization; never accepts an old E approval."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n")


def require_native_authorization(job):
    path = Path(job["paradigm_authorization_json"]).resolve()
    if ROOT not in path.parents or sha(path) != job["paradigm_authorization_sha256"]:
        raise RuntimeError("new-root physical approval path/hash required")
    lock = read(path)
    if lock.get("schema") != "paradigm_physical_root_v1" or lock.get("status") not in (
            "ROOT_FROZEN_SYNTHETIC_ENGINEERING", "ROOT_FROZEN_PUBLIC_S6", "ROOT_FROZEN_UNIFIED_S7", "ROOT_FROZEN_DELIVERY_S8"):
        raise RuntimeError("candidate/planning evidence is not native permission")
    if job["scene_id"] not in lock["scene_ids"] or job["task"] not in ("push", "press"):
        raise RuntimeError("native scene was not declared")
    if job["phase"] not in ("acquisition", "execution"):
        raise RuntimeError("unknown native phase")
    if job["phase"] == "execution" and (job["method"] not in ("truth", "taskgeo", "direct")
            or int(job["attempt_rank"]) not in (0, 1, 2)):
        raise RuntimeError("same three-attempt budget required")
    for source, expected in lock["source_sha256"].items():
        if sha(source) != expected:
            raise RuntimeError("frozen source changed: " + source)
    for source, expected in job["required_file_sha256"].items():
        if sha(source) != expected:
            raise RuntimeError("physical job input changed: " + source)
    return lock

"""Load byte-identical vendored geometry / TaskGeo code without changing PATH."""
from pathlib import Path
import sys
import hashlib
import json

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor"


def source_hashes():
    return {str(p.relative_to(HERE)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(HERE.rglob("*.py")) if "__pycache__" not in p.parts}


def source_identity():
    manifest = json.loads((HERE / "vendor_manifest.json").read_text(encoding="utf-8-sig"))
    for row in manifest:
        path = HERE / row["relative_path"]
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != row["sha256"]:
            raise RuntimeError(f"Frozen vendor source changed: {path}")
    return manifest


def load_geometry_source():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from solid_growth import Solid, Grower, GrowthConfig, primitive, sample_surface, write_ply
    return Solid, Grower, GrowthConfig, primitive, sample_surface, write_ply


def load_model_source():
    models = VENDOR / "models"
    if str(models) not in sys.path:
        sys.path.insert(0, str(models))
    from taskgeo import TaskGeoNet, VIS_FREE, VIS_OBSERVED, VIS_UNKNOWN
    from taskgeo import visibility_state, bounded_offset, surface_residual, clip_norm
    return TaskGeoNet, visibility_state, surface_residual, clip_norm


def load_collision_source():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import panda_collision_check
    return panda_collision_check

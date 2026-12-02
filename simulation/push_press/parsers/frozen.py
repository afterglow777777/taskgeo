"""Read-only imports of the existing geometry/runtime implementations.

No data-v2 labels, 31-D features, old learned gates or old weights are used.
The nomination helpers are used only for measured PCA, raw hand sweep and
prequalification. New task nomination and scoring live in this package.
"""
import importlib
import importlib.util
import hashlib
import os
from pathlib import Path
import sys
from functools import lru_cache

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "contract_v2"
OLD_STAGE = CONTRACT / "press_support"
FROZEN_RICH = Path(os.environ.get("TASKGEO_FROZEN_RICH_ROOT", ROOT / "frozen_rich")).resolve()


def load_path(alias, path, package=False):
    path = Path(path).resolve()
    if alias in sys.modules:
        module = sys.modules[alias]
        if Path(module.__file__).resolve() != path:
            raise RuntimeError("wrong cached frozen module: " + alias)
        return module
    spec = importlib.util.spec_from_file_location(alias, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    value = importlib.util.module_from_spec(spec)
    sys.modules[alias] = value
    try:
        spec.loader.exec_module(value)
    except BaseException:
        del sys.modules[alias]
        raise
    return value


@lru_cache(None)
def contract(name):
    snapshot = Path(os.environ.get("TASKGEO_SNAPSHOT", ROOT / "geometry_snapshot")).resolve()
    existing = os.environ.get("TASKGEO_SNAPSHOT")
    if existing and Path(existing).resolve() != snapshot.resolve():
        raise RuntimeError("TASKGEO_SNAPSHOT names another project")
    os.environ["TASKGEO_SNAPSHOT"] = str(snapshot)
    if str(CONTRACT) not in sys.path:
        sys.path.insert(0, str(CONTRACT))
    package = importlib.import_module("contract_v2")
    if Path(package.__file__).resolve() != CONTRACT / "contract_v2/__init__.py":
        raise RuntimeError("wrong cached contract_v2 package")
    return importlib.import_module("contract_v2." + name)


@lru_cache(None)
def nomination():
    contract("tools")
    return load_path("_paradigm_frozen_nomination", CONTRACT / "data_v2/nominate.py")


@lru_cache(None)
def pressure_lp():
    contract("tools")
    alias = "_paradigm_frozen_v221"
    root = OLD_STAGE / "press_v22_1/contract_v2"
    package = load_path(alias, root / "__init__.py", package=True)
    # The frozen package has a second, relative v2 path in __path__.
    if Path(package.__file__).resolve() != root / "__init__.py":
        raise RuntimeError("wrong pressure certificate source")
    return importlib.import_module(alias + ".certify_v22_1")


@lru_cache(None)
def physical_contacts():
    return load_path("_paradigm_frozen_physical_contacts",
                     CONTRACT / "physics_v2/runtime/contact_v2.py")


@lru_cache(None)
def patch_reference():
    for folder in (FROZEN_RICH / "backend", FROZEN_RICH / "backend/repo"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return load_path("_paradigm_frozen_prob_patch", FROZEN_RICH / "backend/prob_patch.py")


@lru_cache(None)
def support_reference():
    # Archived generator SHA-256: 60e65d3131baa66066fd58b69ab194bca3e817b61996fddbc2d58e493422d00c
    # Validate the English release copy before loading it.
    path = ROOT / "reference_snapshot/generator/grasp_metrics.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "94b24bb6ea98599c5d5c53cbb7a66222eee083bac9d2bb68f5beda4b4248a2d9":
        raise RuntimeError("Frozen support implementation changed")
    return load_path("_paradigm_grasp_metrics", path)


def geometric_tool():
    return contract("tools").tool("front", .002)

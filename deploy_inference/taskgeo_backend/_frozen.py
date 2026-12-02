# -*- coding: utf-8 -*-
"""Locate and import the frozen R planner sources (read-only, never modified).

The frozen tree is found from ``TASKGEO_FROZEN_ROOT`` or, by default, the
bundled byte-identical copy ``<repo>/frozen_runtime`` (see
tools/make_frozen_bundle.py and frozen_runtime/FROZEN_MANIFEST.json).

``setup()`` reproduces the sys.path layout the frozen modules expect:
    ROOT, ROOT/backend/repo, ROOT/backend   (rich_planner.py's own inserts)
    ROOT/inference_acceleration_20261005     (Oct-5 GPU ports, imported by name)
    ROOT/physics_snapshot/GIGA/src           (vgn; appended so it shadows nothing)
"""
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = PACKAGE_DIR.parent / 'frozen_runtime'
_DONE = {}


def frozen_root() -> Path:
    return Path(os.environ.get('TASKGEO_FROZEN_ROOT', str(DEFAULT_ROOT))).resolve()


def setup(verify: bool = False) -> Path:
    root = frozen_root()
    if _DONE.get('root') == root:
        return root
    if not (root / 'rich_inference.py').is_file():
        raise FileNotFoundError(f'frozen R planner sources not found under {root}; '
                                'set TASKGEO_FROZEN_ROOT')
    if verify:
        verify_manifest(root)
    for folder in (root / 'backend', root / 'backend' / 'repo', root,
                   root / 'inference_acceleration_20261005', root / 'backend' / 'repo' / 'models'):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    # rich_planner/rich_inference/gpu_inference re-insert these; keep the same order
    order = [str(root), str(root / 'backend' / 'repo'), str(root / 'backend')]
    for p in reversed(order):
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    vgn = root / 'physics_snapshot' / 'GIGA' / 'src'
    if vgn.is_dir() and str(vgn) not in sys.path:
        sys.path.append(str(vgn))
    _DONE['root'] = root
    return root


def verify_manifest(root: Path = None) -> dict:
    """Re-hash every bundled frozen file against FROZEN_MANIFEST.json."""
    root = Path(root or frozen_root())
    path = root / 'FROZEN_MANIFEST.json'
    if not path.is_file():
        return {'manifest': False}
    manifest = json.loads(path.read_text(encoding='utf-8'))
    bad = []
    for rel, rec in manifest['files'].items():
        h = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        if h != rec['sha256']:
            bad.append(rel)
    if bad:
        raise RuntimeError(f'frozen runtime files changed: {bad[:10]}')
    return {'manifest': True, 'files': len(manifest['files'])}


def calibration_checkpoint() -> Path:
    return frozen_root() / 'checkpoint' / 'all310_cosine_final_e60.pt'


@contextmanager
def trusted_load():
    """torch>=2.6 defaults torch.load to weights_only=True; the frozen
    TaskGeoPredictor.load (all310 E60 checkpoint) predates that and pickles a
    config.  Only for our own bundled/delivered checkpoints."""
    old = os.environ.get('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')
    os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
    try:
        yield
    finally:
        if old is None:
            os.environ.pop('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', None)
        else:
            os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = old

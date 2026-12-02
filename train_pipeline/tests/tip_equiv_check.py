"""Old loops vs tip_fast on real seed solids, with a fake GPU field that is deliberately WRONG.

Run with cwd = <workspace>/<tag>_merged:  python -B tip_equiv_check.py [n_seeds] [delta]
The fake wrapper adds `delta` to every call it would send to the GPU (>= MIN_POINTS points), so a
point evaluated on the other path than in the original loop shifts its surface by delta and changes
the output. Equal outputs therefore show that the batched code keeps the routing point by point.
Prints one JSON line; exit code 1 on any difference.
"""
import json
import sys
import time
import types
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.cwd()))
from generation import tip                              # noqa: E402
from generation.geometry import load_tip_geometry       # noqa: E402
from generation.reference import load_generator, source_settings  # noqa: E402

load_generator()
import solid_growth  # noqa: E402  (imported by the generator loader)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
DELTA = float(sys.argv[2]) if len(sys.argv) > 2 else 2e-5
Solid = solid_growth.Solid
plain = Solid.value
calls = dict(gpu=0, cpu=0)


def install(min_points, delta):
    fake = types.ModuleType("gpu_field")
    fake.MIN_POINTS = min_points
    sys.modules["gpu_field"] = fake
    original = plain
    backend = calls

    def value(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or len(X) < fake.MIN_POINTS or not self.positive:
            backend["cpu"] += 1
            return original(self, X)
        backend["gpu"] += 1
        return original(self, X) + delta
    Solid.value = value


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
    return type(a) == type(b) and (a == b or (a != a and b != b))


cfg = deepcopy(source_settings()[0]["config"])
geometry = load_tip_geometry()
seeds, bi = [], 0
while len(seeds) < N and bi < 20 * N:   # seeds are drawn with the plain numpy field
    rng = np.random.default_rng(np.random.SeedSequence([20261108, bi, 0]))
    try:
        seeds.append((bi,) + tuple(tip.seed_template(cfg, rng, bi, geometry)[:2]))
    except RuntimeError:
        pass
    bi += 1
report, bad = [], 0
for min_points, delta in ((512, DELTA), (1, DELTA), (10 ** 9, DELTA), (512, 0.0)):
    install(min_points, delta)
    for bi, seed, gp in seeds:
        row = dict(min_points=min_points, delta=delta, base=bi)
        for name, loop, fast in (("heightmap", lambda: tip._field_heightmap_loop(seed, gp, geometry),
                                  lambda: tip.field_heightmap(seed, gp, geometry)),):
            for label, f in (("loop", loop), ("fast", fast)):
                calls.update(gpu=0, cpu=0)
                t = time.perf_counter()
                row[label] = f()
                row[label + "_s"] = round(time.perf_counter() - t, 3)
                row[label + "_calls"] = dict(calls)
            ok = same(row.pop("loop"), row.pop("fast"))
            row[name + "_equal"] = ok
            bad += not ok
        pts = gp["tcp"] + np.random.default_rng(bi).normal(scale=.02, size=(500, 3))
        for stop in (-0.06, -0.02, 0.0, 0.004, 0.012):
            a = tip._sweep_check_loop(pts, gp, stop, geometry, seed)
            b = tip.sweep_check(pts, gp, stop, geometry, seed)
            ok = a == b and type(a[0]) is type(b[0]) and type(a[1]) is type(b[1])
            row.setdefault("sweep", []).append([stop, a[0], a[1], ok])
            bad += not ok
        report.append(row)
print(json.dumps(dict(passed=bad == 0, differences=bad, stats=tip.FAST_STATS, rows=report)))
sys.exit(1 if bad else 0)

"""tip_fast v1: fewer, larger field calls in generation/tip.py with bit-identical results.

field_heightmap and sweep_check called Solid.value once per approach step (4-5e4 small calls per
base, about 1 ms fixed GPU cost each). The replacement evaluates many steps per call and then takes
the first hit / any entry on the arrays.

Exactness: the GPU field matches numpy only to 1e-10, and the gpu_field wrapper sends a call to the
GPU iff it has >= MIN_POINTS points (and the solid has positive primitives). The batched code
reproduces that routing point by point: a step whose original call would have had fewer than
MIN_POINTS active rays is evaluated with the numpy field, every other step on the GPU. Steps,
step accumulation (z += step), the 16 bisection steps, the break conditions and the clearance rule
(minimum over the whole travel when nothing is hit, 0 when hit) are unchanged. Without the GPU
field, or with TIP_FAST=0, the original loops run unchanged.

Standalone use (no package import): python tip_fast.py <merged_dir> patches <merged_dir>/generation/tip.py
"""
import sys
from pathlib import Path

RENAMES = [
    ("def field_heightmap(solid, gp, geometry=None):\n", "def _field_heightmap_loop(solid, gp, geometry=None):\n"),
    ("def sweep_check(points, gp, stop_m, geometry=None, solid=None):\n",
     "def _sweep_check_loop(points, gp, stop_m, geometry=None, solid=None):\n"),
]
ANCHOR_END = "        raise RuntimeError(\"Frozen query list did not supply the declared count\")\n    return selected\n"
MARK = "# ---- tip_fast v1"

BLOCK = r'''

# ---- tip_fast v1 (taskgeo_train): the loops above with fewer, larger field calls; same bits ----
import os as _os
import sys as _sys

_FAST_GPU_POINTS = int(_os.environ.get("TIP_FAST_GPU_POINTS", 1 << 21))   # points per GPU call
_FAST_CPU_POINTS = int(_os.environ.get("TIP_FAST_CPU_POINTS", 1 << 14))   # points per numpy call
FAST_STATS = dict(fast_heightmaps=0, fast_sweeps=0, loop_heightmaps=0, loop_sweeps=0)


def _field_route(solid):
    """(numpy field, MIN_POINTS, GPU allowed) when gpu_field wraps Solid.value, else None."""
    if _os.environ.get("TIP_FAST", "1") == "0" or "gpu_field" not in _sys.modules:
        return None
    from solid_growth import Solid
    fn = Solid.value
    code = getattr(fn, "__code__", None)
    if (type(solid) is not Solid or code is None or "original" not in code.co_freevars
            or not hasattr(_sys.modules["gpu_field"], "MIN_POINTS")):
        return None
    original = fn.__closure__[code.co_freevars.index("original")].cell_contents
    return original, int(_sys.modules["gpu_field"].MIN_POINTS), bool(solid.positive)


def _field(solid, route, X, on_gpu):
    """Field at X as the original calls gave it: through the GPU wrapper (every part >= MIN_POINTS)
    or the numpy field, which is per point and so independent of how points are grouped."""
    original, min_points, _ = route
    cap = _FAST_GPU_POINTS if on_gpu else _FAST_CPU_POINTS
    parts = np.array_split(X, max(1, -(-len(X) // cap)))
    if on_gpu:
        if any(len(p) < min_points for p in parts):
            raise AssertionError("tip_fast: GPU part below MIN_POINTS")
        return np.concatenate([solid.value(p) for p in parts])
    return np.concatenate([original(solid, p) for p in parts])


def field_heightmap(solid, gp, geometry=None):
    """Exact CSG first hits on 3x3 sub-rays; fixed 0.5 mm front cells."""
    geometry = geometry or load_tip_geometry()
    inv = load_generator()
    grid = geometry.front_grid(CELL_M)
    offsets = ((np.arange(3) + .5) / 3 - .5) * CELL_M
    shift = np.stack(np.meshgrid(offsets, offsets, indexing="ij"), -1).reshape(-1, 2)
    xy = (grid["xy"][:, None] + shift).reshape(-1, 2)
    fz, owners = geometry.front_projection(xy)
    value = _column_solid(solid, geometry, gp)
    route = _field_route(value)
    if route is None:
        FAST_STATS["loop_heightmaps"] += 1
        return _field_heightmap_loop(solid, gp, geometry)
    FAST_STATS["fast_heightmaps"] += 1
    from solid_growth import bounds
    all_bounds = []
    for primitive in value.positive + value.negative:
        lo, hi = bounds(primitive)
        kappa = inv._field_lower_bound_factor(primitive)
        if kappa <= 0:
            raise ValueError("No frozen field-distance bound for this tip ray primitive")
        noise = float(primitive.get("noise") or 0.) if value.noise_scale > 0 else 0.
        dilate = (value.blend / 4 + noise) / kappa + 1e-5
        all_bounds.append((lo - dilate, hi + dilate))
    if not all_bounds:
        raise ValueError("Empty material in tip columns")
    world_corners = np.array([[x, y, z] for lo, hi in all_bounds
                             for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    local_corners = (world_corners - gp["tcp"]) @ gp["R"]
    start = max(float(local_corners[:, 2].min()) - .0004, float(np.nanmin(fz)) - APPROACH_M)
    end = float(local_corners[:, 2].max()) + .0004
    step = max(1e-4, float(gp["spec"].max_open_m) / 200.)
    R, tcp = gp["R"], gp["tcp"]
    _, min_points, gpu_ok = route
    zs = []
    z = start
    while z <= end:            # the loop's z sequence, accumulated the same way
        zs.append(z)
        z += step
    hits = np.full(len(xy), np.nan)
    active = np.flatnonzero(owners.any(1))
    groups = []                # (step index, rays whose first hit is at that step)
    k = 0
    while len(active) and k < len(zs):
        n = len(active)
        on_gpu = gpu_ok and n >= min_points
        b = max(1, min(len(zs) - k, (_FAST_GPU_POINTS if on_gpu else _FAST_CPU_POINTS) // n))
        block = np.empty((b, n, 3))
        block[:, :, :2] = xy[active][None]
        block[:, :, 2] = np.asarray(zs[k:k + b])[:, None]
        inside = (_field(value, route, block.reshape(-1, 3) @ R.T + tcp, on_gpu) <= 0).reshape(b, n)
        first = np.where(inside.any(0), inside.argmax(0), b)
        stop = b
        if on_gpu:             # later steps whose call would have been small ran on numpy
            counts = n - np.concatenate([[0], np.cumsum(np.bincount(first, minlength=b + 1))[:b - 1]])
            small = np.flatnonzero(counts < min_points)
            if len(small):
                stop = int(small[0])
        hit = first < stop
        for j in np.unique(first[hit]):
            groups.append((k + int(j), active[hit & (first == j)]))
        active = active[~hit]
        k += stop
    if groups:
        rays = np.concatenate([g for _, g in groups])
        lo = np.concatenate([np.full(len(g), zs[i] - step) for i, g in groups])
        hi = np.concatenate([np.full(len(g), zs[i]) for i, g in groups])
        big = np.concatenate([np.full(len(g), gpu_ok and len(g) >= min_points) for _, g in groups])
        for _ in range(16):
            mid = (lo + hi) / 2
            X = np.c_[xy[rays], mid] @ R.T + tcp
            v = np.empty(len(rays))
            if big.any():
                v[big] = _field(value, route, X[big], True)
            if not big.all():
                v[~big] = _field(value, route, X[~big], False)
            inside_mid = v <= 0
            hi = np.where(inside_mid, mid, hi); lo = np.where(inside_mid, lo, mid)
        hits[rays] = (lo + hi) / 2
    gaps = (hits - fz).reshape(-1, 9)
    chosen = np.argmin(np.where(np.isfinite(gaps), gaps, np.inf), axis=1)
    rows = np.arange(len(grid["xy"])) * 9 + chosen
    return {"side": -1, "h": -hits[rows], "y": xy[rows, 0], "z": xy[rows, 1],
            "front_z": fz[rows], "cell_m": CELL_M, "cell_yz_m": (CELL_M, CELL_M),
            "source": "exact_field", "saturated": False, "rays_per_cell": 9}


def sweep_check(points, gp, stop_m, geometry=None, solid=None):
    """Actual frozen finger surface samples swept through exact CSG; no palm/table."""
    if solid is None: raise ValueError("Exact-field sweep requires the actual solid")
    route = _field_route(solid)
    if route is None:
        FAST_STATS["loop_sweeps"] += 1
        return _sweep_check_loop(points, gp, stop_m, geometry, solid)
    FAST_STATS["fast_sweeps"] += 1
    geometry = geometry or load_tip_geometry()
    local = (np.asarray(points) - gp["tcp"]) @ gp["R"]
    from scipy.spatial import cKDTree
    tree = cKDTree(local)
    clearance = np.inf
    if stop_m < -APPROACH_M: return True, 0.
    n = max(1, int(np.ceil((APPROACH_M + stop_m) / CELL_M)))
    travel = np.linspace(-APPROACH_M, float(stop_m), n + 1)
    _, min_points, gpu_ok = route
    for _, samples, is_tool in geometry.finger_surface_samples():
        samples = samples[~is_tool]
        if not len(samples): continue
        on_gpu = gpu_ok and len(samples) >= min_points      # every original call had len(samples) points
        b = max(1, (_FAST_GPU_POINTS if on_gpu else _FAST_CPU_POINTS) // len(samples))
        for a in range(0, len(travel), b):
            shift = np.zeros((len(travel[a:a + b]), 1, 3))
            shift[:, 0, 2] = travel[a:a + b]
            swept = (samples[None] + shift).reshape(-1, 3)
            if (_field(solid, route, swept @ gp["R"].T + gp["tcp"], on_gpu) < 0).any():
                return True, 0.           # blocked: clearance is 0 whatever came before
            if len(local): clearance = min(clearance, float(tree.query(swept, k=1)[0].min()))
    return False, None if not np.isfinite(clearance) else float(clearance)
'''


def _rep(s, old, new, name):
    if s.count(old) != 1:
        raise AssertionError("%s: expected 1 match, found %d: %r" % (name, s.count(old), old[:80]))
    return s.replace(old, new)


def patch_text(s, name="tip.py"):
    if MARK in s:
        raise AssertionError(name + ": tip_fast already applied")
    for old, new in RENAMES:
        s = _rep(s, old, new, name)
    s = _rep(s, ANCHOR_END, ANCHOR_END + BLOCK, name)
    return s


def patch_file(path):
    path = Path(path)
    path.write_bytes(patch_text(path.read_bytes().decode("utf-8"), str(path)).encode("utf-8"))


if __name__ == "__main__":
    patch_file(Path(sys.argv[1]) / "generation/tip.py")
    print("tip_fast v1 applied to", Path(sys.argv[1]) / "generation/tip.py")

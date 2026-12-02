"""Double-precision GPU evaluation of Solid.value, with the formulas of solid_growth.field_value.

Large point sets run in one compiled kernel. Small ones stay in numpy, which is
faster for them and keeps exact checks such as the contact poles untouched.
Any failure falls back to numpy. Set GPU_FIELD_CHECK=1 to compare every GPU
result with numpy and write the worst difference on exit.
"""
import atexit
import json
import os
import sys
import time

import numpy as np
import warp as wp

wp.config.verbose = False
wp.set_module_options({'enable_backward': False})

F = wp.float64
MIN_POINTS = int(os.environ.get('GPU_FIELD_MIN_POINTS', 512))
TOLERANCE = 1e-10
CHECK = bool(os.environ.get('GPU_FIELD_CHECK'))
KINDS = dict(capsule=0, tube=1, ellipsoid=2, box=3, cylinder=4, superquadric=5)
WIDTH = 21


@wp.func
def clip01(x: F) -> F:
    return wp.min(wp.max(x, wp.float64(0.0)), wp.float64(1.0))


@wp.func
def norm3(a: F, b: F, c: F) -> F:
    return wp.sqrt(a * a + b * b + c * c)


@wp.func
def field(kind: int, P: wp.array2d(dtype=F), m: int, x: F, y: F, z: F) -> F:
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    if kind == 0:  # capsule
        dx, dy, dz = x - P[m, 0], y - P[m, 1], z - P[m, 2]
        vx, vy, vz = P[m, 3], P[m, 4], P[m, 5]
        t = clip01((dx * vx + dy * vy + dz * vz) / P[m, 6])
        return norm3(dx - t * vx, dy - t * vy, dz - t * vz) - P[m, 7]
    if kind == 1:  # tube
        dx, dy, dz = x - P[m, 0], y - P[m, 1], z - P[m, 2]
        length = P[m, 9]
        raw = (dx * P[m, 6] + dy * P[m, 7] + dz * P[m, 8]) / length
        t = clip01(raw)
        qx, qy, qz = dx - t * P[m, 3], dy - t * P[m, 4], dz - t * P[m, 5]
        ru = (one - t) * P[m, 16] + t * P[m, 18]
        rv = (one - t) * P[m, 17] + t * P[m, 19]
        axial = zero
        if raw < zero:
            axial = -raw * length
        elif raw > one:
            axial = (raw - one) * length
        rmin = wp.min(ru, rv)
        a = (qx * P[m, 10] + qy * P[m, 11] + qz * P[m, 12]) / ru
        b = (qx * P[m, 13] + qy * P[m, 14] + qz * P[m, 15]) / rv
        c = axial / rmin
        return (wp.sqrt(a * a + b * b + c * c) - one) * rmin
    # numpy computes q @ R, the projection of q on the columns of R.
    sx, sy, sz = x - P[m, 0], y - P[m, 1], z - P[m, 2]
    qx = sx * P[m, 3] + sy * P[m, 6] + sz * P[m, 9]
    qy = sx * P[m, 4] + sy * P[m, 7] + sz * P[m, 10]
    qz = sx * P[m, 5] + sy * P[m, 8] + sz * P[m, 11]
    if kind == 2:  # ellipsoid
        return (norm3(qx / P[m, 12], qy / P[m, 13], qz / P[m, 14]) - one) * P[m, 15]
    if kind == 3:  # box
        dx, dy, dz = wp.abs(qx) - P[m, 12], wp.abs(qy) - P[m, 13], wp.abs(qz) - P[m, 14]
        inner = wp.min(wp.max(wp.max(dx, dy), dz), zero)
        return norm3(wp.max(dx, zero), wp.max(dy, zero), wp.max(dz, zero)) + inner
    if kind == 4:  # cylinder
        d0 = wp.abs(qx) - P[m, 12]
        d1 = wp.sqrt(qy * qy + qz * qz) - P[m, 13]
        a, b = wp.max(d0, zero), wp.max(d1, zero)
        return wp.sqrt(a * a + b * b) + wp.min(wp.max(d0, d1), zero)
    # superquadric
    size_a, size_b, size_c = P[m, 12], P[m, 13], P[m, 14]
    e1, e2 = P[m, 15], P[m, 16]
    warped = qx
    if P[m, 20] != zero:
        warped = qx - qy * (P[m, 17] + P[m, 18] * wp.tanh(qx / size_a))
    ex = wp.abs(warped) / size_a
    eyz = wp.pow(wp.abs(qy) / size_b, e2) + wp.pow(wp.abs(qz) / size_c, e2)
    total = wp.pow(ex, e1) + wp.pow(eyz, e1 / e2)
    return (wp.pow(total, one / e1) - one) * P[m, 19]


@wp.func
def hash3(ix: wp.int64, iy: wp.int64, iz: wp.int64, seed: wp.int64) -> F:
    # Unsigned products keep the low 64 bits, the same bits as numpy's wrapping int64.
    h = (wp.uint64(ix) * wp.uint64(374761393) + wp.uint64(iy) * wp.uint64(668265263)
         + wp.uint64(iz) * wp.uint64(2147483647) + wp.uint64(seed) * wp.uint64(1013904223))
    h = h & wp.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> wp.uint64(13))) * wp.uint64(1274126177)) & wp.uint64(0xFFFFFFFF)
    h = h ^ (h >> wp.uint64(16))
    return wp.float64(h & wp.uint64(0xFFFFFF)) / wp.float64(16777215.0) * wp.float64(2.0) - wp.float64(1.0)


@wp.func
def noise_octave(x: F, y: F, z: F, s: F, seed: wp.int64) -> F:
    one = wp.float64(1.0)
    three = wp.float64(3.0)
    two = wp.float64(2.0)
    px, py, pz = x / s, y / s, z / s
    bx, by, bz = wp.floor(px), wp.floor(py), wp.floor(pz)
    ix, iy, iz = wp.int64(bx), wp.int64(by), wp.int64(bz)
    fx, fy, fz = px - bx, py - by, pz - bz
    ux = fx * fx * (three - two * fx)
    uy = fy * fy * (three - two * fy)
    uz = fz * fz * (three - two * fz)
    acc = wp.float64(0.0)
    for dz in range(2):
        for dy in range(2):
            for dx in range(2):
                wx = ux if dx == 1 else one - ux
                wy = uy if dy == 1 else one - uy
                wz = uz if dz == 1 else one - uz
                acc = acc + wx * wy * wz * hash3(ix + wp.int64(dx), iy + wp.int64(dy), iz + wp.int64(dz), seed)
    return acc


@wp.func
def noise(x: F, y: F, z: F, scale: F, seed: wp.int64) -> F:
    first = noise_octave(x, y, z, scale, seed)
    second = noise_octave(x, y, z, scale * wp.float64(0.45), seed + wp.int64(977))
    return (first + wp.float64(0.5) * second) / wp.float64(1.5)


@wp.func
def smin(a: F, b: F, k: F) -> F:
    half = wp.float64(0.5)
    one = wp.float64(1.0)
    h = clip01(half + half * (b - a) / k)
    return b * (one - h) + a * h - k * h * (one - h)


@wp.kernel
def evaluate(X: wp.array(dtype=wp.vec3d), K: wp.array(dtype=int), amp: wp.array(dtype=F), P: wp.array2d(dtype=F),
             positive: int, total: int, blend: F, noisy: int, scale: F, seed: wp.int64, out: wp.array(dtype=F)):
    i = wp.tid()
    x, y, z = X[i][0], X[i][1], X[i][2]
    zero = wp.float64(0.0)
    n = zero
    if noisy == 1:
        n = noise(x, y, z, scale, seed)
    v = field(K[0], P, 0, x, y, z)
    if noisy == 1 and amp[0] != zero:
        v = v - amp[0] * n
    for m in range(1, positive):
        f = field(K[m], P, m, x, y, z)
        if noisy == 1 and amp[m] != zero:
            f = f - amp[m] * n
        if blend > zero:
            v = smin(v, f, blend)
        else:
            v = wp.min(v, f)
    for m in range(positive, total):
        f = field(K[m], P, m, x, y, z)
        if blend > zero:
            v = -smin(-v, f, blend)
        else:
            v = wp.max(v, -f)
    out[i] = v


def pack(p):
    """One row of kernel parameters; derived terms match field_value."""
    kind = p['kind']
    row = np.zeros(WIDTH)
    if kind == 'capsule':
        a, b = np.asarray(p['a'], float), np.asarray(p['b'], float)
        v = b - a
        row[:3], row[3:6], row[6], row[7] = a, v, max(v @ v, 1e-20), p['r']
        return row
    if kind == 'tube':
        a, b = np.asarray(p['a'], float), np.asarray(p['b'], float)
        axis = b - a
        length = max(float(np.sqrt(axis.dot(axis))), 1e-20)
        axis = axis / length
        u = np.asarray(p['u'], float)
        v = np.array([axis[1] * u[2] - axis[2] * u[1], axis[2] * u[0] - axis[0] * u[2], axis[0] * u[1] - axis[1] * u[0]])
        v /= max(float(np.sqrt(v.dot(v))), 1e-20)
        row[:3], row[3:6], row[6:9], row[9], row[10:13], row[13:16] = a, b - a, axis, length, u, v
        row[16:18], row[18:20] = p['r0'][:2], p['r1'][:2]
        return row
    row[:3] = p['center']
    row[3:12] = (np.asarray(p['R'], float) if 'R' in p else np.eye(3)).ravel()
    if kind == 'ellipsoid':
        axes = np.asarray(p['axes'], float)
        row[12:15], row[15] = axes, axes.min()
    elif kind == 'box':
        row[12:15] = p['half']
    elif kind == 'cylinder':
        row[12], row[13] = p['half_length'], p['r']
    elif kind == 'superquadric':
        size_a, size_b, size_c = p['axes']
        shear, asym = float(p.get('shear_y', 0.0)), float(p.get('shear_asym_y', 0.0))
        row[12:15] = size_a, size_b, size_c
        row[15] = min(max(float(p['e1']), 0.8), 64.0)
        row[16] = min(max(float(p['e2']), 0.8), 64.0)
        row[17:21] = shear, asym, min(size_a, size_b, size_c), float(bool(shear or asym))
    else:
        raise ValueError(kind)
    return row


class Backend:
    def __init__(self):
        wp.init()
        self.device = 'cuda:0'
        self.cache = {}
        self.calls = self.points = 0
        self.seconds = 0.0
        self.worst = 0.0
        self.fallbacks = 0

    def packed(self, solid):
        prims = list(solid.positive) + list(solid.negative)
        key = tuple(map(id, prims)) + (len(solid.positive),)
        entry = self.cache.get(key)
        if entry is None:
            kinds = np.array([KINDS[p['kind']] for p in prims], np.int32)
            amp = np.array([float(p.get('noise') or 0.0) for p in prims])
            rows = np.stack([pack(p) for p in prims])
            # Holding prims keeps their ids from being reused while the entry lives.
            entry = (prims, wp.array(kinds, dtype=int, device=self.device), wp.array(amp, dtype=F, device=self.device),
                     wp.array(rows, dtype=F, device=self.device), bool(amp[:len(solid.positive)].any()))
            if len(self.cache) >= 32:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = entry
        return entry

    def value(self, solid, X):
        t = time.perf_counter()
        _, kinds, amp, rows, any_noise = self.packed(solid)
        noisy = int(solid.noise_scale > 0 and any_noise)
        points = wp.array(np.asarray(X, np.float64), dtype=wp.vec3d, device=self.device)
        out = wp.empty(len(X), dtype=F, device=self.device)
        wp.launch(evaluate, dim=len(X), inputs=[points, kinds, amp, rows, len(solid.positive), len(solid.positive) + len(solid.negative),
                                                wp.float64(solid.blend), noisy, wp.float64(max(solid.noise_scale, 1e-9)),
                                                wp.int64(int(solid.noise_seed)), out], device=self.device)
        result = out.numpy().copy()
        self.seconds += time.perf_counter() - t
        self.calls += 1
        self.points += len(X)
        return result


def install(Solid):
    original = Solid.value
    backend = Backend()

    def value(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or len(X) < MIN_POINTS or not self.positive:
            return original(self, X)
        try:
            result = backend.value(self, X)
        except (KeyError, ValueError, RuntimeError):
            backend.fallbacks += 1
            return original(self, X)
        if CHECK:
            exact = original(self, X)
            worst = float(np.max(np.abs(result - exact)))
            backend.worst = max(backend.worst, worst)
            if not worst <= TOLERANCE:
                raise AssertionError(f'GPU field differs from numpy by {worst}')
        return result

    Solid.value = value

    def report():
        print(json.dumps(dict(gpu_field_calls=backend.calls, points=backend.points, seconds=round(backend.seconds, 2),
                              worst_difference=backend.worst, checked=CHECK, fallbacks=backend.fallbacks)), file=sys.stderr, flush=True)

    atexit.register(report)

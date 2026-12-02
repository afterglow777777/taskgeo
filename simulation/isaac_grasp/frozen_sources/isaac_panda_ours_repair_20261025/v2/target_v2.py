"""E2: identify the grasped-object target from ground-truth collision meshes (CPU only).

At the commanded contact pose, every object's collision-mesh surface samples are
counted inside the region between the two Panda finger pads; the object with the most
samples is the execution target.  The region, in the contact frame (closing +x, pad +y,
approach +z, origin at the inner-patch centroid TCP), is

    |x| <= opening / 2,   y, z inside the measured inner-patch bounds

where the patch bounds come from the asset-locked Panda collision finger (faces 11, 25,
27).  Samples are drawn on collision.obj (the mesh PhysX decomposes) at a fixed areal
spacing, so counts are proportional to surface area inside the region.

The target is used only by the executor (non-target contact rule) and for reporting;
success itself counts whatever object is actually held.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from common_v2 import TARGET_SAMPLE_MAX, TARGET_SAMPLE_SPACING_M, V2

CACHE = V2 / "cache" / "target_samples"


def read_obj(path):
    vertices, faces = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                parts = [p.split("/")[0] for p in line.split()[1:]]
                for k in range(1, len(parts) - 1):          # fan-triangulate polygons
                    faces.append((parts[0], parts[k], parts[k + 1]))
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64) - 1
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or (len(f) and (f.min() < 0 or f.max() >= len(v))):
        raise ValueError(f"malformed OBJ: {path}")
    return v, f


def surface_samples(vertices, faces, spacing=TARGET_SAMPLE_SPACING_M, cap=TARGET_SAMPLE_MAX, seed=0):
    tri = vertices[faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    total = float(area.sum())
    n = int(min(cap, max(200, np.ceil(total / spacing ** 2))))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=n, p=area / total)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    a, b, c = tri[pick, 0], tri[pick, 1], tri[pick, 2]
    pts = (1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c
    return pts, total


def object_samples(asset_dir) -> dict:
    """Cached collision-surface samples in the object root frame (== USD collision mesh frame)."""
    path = Path(asset_dir) / "collision.obj"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = CACHE / f"{sha}.npz"
    if cache.is_file():
        with np.load(cache) as z:
            return dict(points=z["points"].copy(), area_m2=float(z["area_m2"]), collision_sha256=sha)
    v, f = read_obj(path)
    pts, area = surface_samples(v, f, seed=int(sha[:8], 16))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, points=pts, area_m2=area)
    tmp.replace(cache)
    return dict(points=pts, area_m2=area, collision_sha256=sha)


def pad_region_contact_frame(geometry):
    """(y_lo, y_hi, z_lo, z_hi) of the measured inner patch in the contact frame."""
    b = np.asarray(geometry.inner_patch_bounds_finger_m, dtype=np.float64)   # finger frame, rows lo/hi
    # contact y = -(Panda hand x); contact z = hand z - contact TCP z (panda_hand.PGI_FROM_PANDA)
    y_lo, y_hi = -b[1, 0], -b[0, 0]
    tcp_z = float(geometry.contact_tcp_in_hand_m[2])
    z_lo = b[0, 2] + geometry.finger_joint_z_m - tcp_z
    z_hi = b[1, 2] + geometry.finger_joint_z_m - tcp_z
    return float(y_lo), float(y_hi), float(z_lo), float(z_hi)


def pad_counts(T_world_contact, opening_m, samples_world: dict, region) -> dict:
    T = np.asarray(T_world_contact, dtype=np.float64)
    y_lo, y_hi, z_lo, z_hi = region
    counts = {}
    for name, P in samples_world.items():
        local = (np.asarray(P) - T[:3, 3]) @ T[:3, :3]
        inside = ((np.abs(local[:, 0]) <= opening_m / 2) & (local[:, 1] >= y_lo) & (local[:, 1] <= y_hi) &
                  (local[:, 2] >= z_lo) & (local[:, 2] <= z_hi))
        counts[name] = int(inside.sum())
    return counts


def pick_target(counts: dict):
    """Object with the most samples between the pads; None if the region is empty.

    Ties (equal non-zero counts) resolve to the lexicographically first name, so the
    result is deterministic.
    """
    best = max(counts.values(), default=0)
    if best <= 0:
        return None
    return sorted(n for n, c in counts.items() if c == best)[0]


def world_samples(local_samples: dict, poses: dict) -> dict:
    out = {}
    for name, s in local_samples.items():
        T = np.asarray(poses[name], dtype=np.float64)
        out[name] = s["points"] @ T[:3, :3].T + T[:3, 3]
    return out


def identify(T_world_contact, opening_m, local_samples, poses, geometry) -> dict:
    region = pad_region_contact_frame(geometry)
    counts = pad_counts(T_world_contact, opening_m, world_samples(local_samples, poses), region)
    return dict(target=pick_target(counts), counts=counts, opening_m=float(opening_m),
                region_contact_frame=dict(x_half=float(opening_m) / 2, y=region[:2], z=region[2:]),
                rule="argmax collision-surface samples between pads at commanded pose")

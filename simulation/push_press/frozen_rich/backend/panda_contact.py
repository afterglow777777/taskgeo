"""Observed first contacts on the GIGA Panda finger's inward collision faces.

Coordinates are the planner grasp frame: x closes, y is pad width, z approaches.
The loaded mesh/offsets are the same ones used by panda_collision_check.
"""
from functools import lru_cache
from pathlib import Path
import math

import numpy as np

from graspnet_bench.direct_scorer import smallest_friction_ge
from panda_collision_check import TCP_BODY_Z_M, BASE_INERTIAL_Z_M, FINGER_JOINT_Z_M


@lru_cache(maxsize=1)
def _pad_triangles():
    path = Path(__file__).resolve().parent / "panda_collision" / "finger.obj"
    lines = path.read_text().splitlines()
    vertices = np.asarray([[float(x) for x in line.split()[1:4]]
                           for line in lines if line.startswith("v ")])
    faces = np.asarray([[int(x.split("/")[0]) - 1 for x in line.split()[1:4]]
                        for line in lines if line.startswith("f ")])
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Only the inward-facing friction surface, not the finger side or back.
    inward = triangles[normals[:, 1] < -0.9]
    z_offset = FINGER_JOINT_Z_M - TCP_BODY_Z_M - BASE_INERTIAL_Z_M
    return tuple(np.stack((-sign * inward[:, :, 0],
                           inward[:, :, 2] + z_offset), axis=-1)
                 for sign in (-1., 1.))


def _inside_triangles(yz, triangles, tolerance=0.001):
    """2-D inward-pad footprint, with a 1 mm edge allowance for depth noise."""
    if not len(yz):
        return np.zeros(0, dtype=bool)
    inside = np.zeros(len(yz), dtype=bool)
    for tri in triangles:
        a, b, c = tri
        ab, ac = b - a, c - a
        den = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(den) < 1e-12:
            continue
        d = yz - a
        u = (d[:, 0] * ac[1] - d[:, 1] * ac[0]) / den
        v = (ab[0] * d[:, 1] - ab[1] * d[:, 0]) / den
        inside |= (u >= 0) & (v >= 0) & (u + v <= 1)
        for start, end in ((a, b), (b, c), (c, a)):
            edge = end - start
            t = np.clip(((yz - start) @ edge) / (edge @ edge), 0., 1.)
            inside |= np.sum((yz - start - t[:, None] * edge) ** 2, axis=1) <= tolerance ** 2
    return inside


def pad_masks(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    return tuple(_inside_triangles(points[:, 1:3], tri) for tri in _pad_triangles())


def repair_contacts(raw, points, keep_prob, keep_thresh=0.7):
    """Replace the axis contact/normal by the observed Panda closure layer.

    The original official collision/empty decisions remain in ``raw``. The
    returned normal is a TaskGeo-probability-weighted observed plane fit; no
    completed point can certify friction or invent a first contact.
    """
    P = np.asarray(points, dtype=float).reshape(-1, 3)
    p = np.asarray(keep_prob, dtype=float).reshape(-1)
    if len(P) != len(p):
        raise ValueError("keep_prob must align with observed points")
    masks = pad_masks(P)
    capture = float(raw.get("capture_radius", 0.002))
    capture = max(0.001, min(capture, 0.004))
    contacts = np.full((2, 3), np.nan)
    angles = [float("nan"), float("nan")]
    for jaw in (0, 1):
        eligible = masks[jaw] & (p >= keep_thresh)
        # GIGA starts each closure at q=0.04 m per finger. Material outside
        # this 80 mm opening cannot become an inward-face closure contact.
        eligible &= (P[:, 0] >= -0.04) & (P[:, 0] <= 0.04)
        eligible &= (P[:, 0] <= 0) if jaw == 0 else (P[:, 0] >= 0)
        if not eligible.any():
            continue
        hit = int(np.argmin(np.where(eligible, P[:, 0], np.inf)) if jaw == 0 else
                  np.argmax(np.where(eligible, P[:, 0], -np.inf)))
        contacts[jaw] = P[hit]
        layer = eligible & (np.abs(P[:, 0] - P[hit, 0]) <= capture)
        layer &= np.sum((P[:, 1:3] - P[hit, 1:3]) ** 2, axis=1) <= 0.012 ** 2
        Q, w = P[layer], p[layer]
        if len(Q) < 4 or w.sum() <= 0:
            continue
        center = np.average(Q, axis=0, weights=w)
        covariance = ((Q - center) * w[:, None]).T @ (Q - center) / w.sum()
        values, vectors = np.linalg.eigh(covariance)
        if values[1] <= 1e-9:
            continue
        nx = abs(float(vectors[0, 0]))
        angles[jaw] = float(math.degrees(math.acos(min(1., nx))))
    found = all(np.isfinite(angles))
    demand = max(math.tan(math.radians(a)) for a in angles) if found else float("inf")
    mu = smallest_friction_ge(demand) if found else None
    result = dict(raw)
    result.update(contacts=contacts, jaw_alpha=angles,
                  jaw_found=[bool(np.all(np.isfinite(c))) for c in contacts],
                  found=bool(found and mu is not None), mu=float(mu) if mu is not None else -1.,
                  contact_geometry="giga_panda_inward_mesh_v1",
                  panda_capture_radius=capture)
    return result

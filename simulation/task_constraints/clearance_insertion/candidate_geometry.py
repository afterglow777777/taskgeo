"""Extract frozen candidate geometry for load and motion queries.

The cached local coordinates use the canonical grasp frame: x closes the
fingers, y spans the pads, z is the approach direction, and the origin is the
canonical TCP. Callers must put the *real frozen backend* on ``sys.path`` so
``panda_contact.pad_masks`` and ``prob_patch.BOX_M`` use its finger mesh.
"""

import numpy as np


MAX_REPRESENTATIVES_PER_JAW = 12


def _array(arrays, index, name, shape_tail):
    key = f"{index}_{name}"
    if key not in arrays:
        raise KeyError(f"candidate array missing: {key}")
    value = np.asarray(arrays[key], dtype=float)
    if value.ndim != len(shape_tail) + 1 or value.shape[1:] != shape_tail:
        raise ValueError(f"{key} has invalid shape: {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{key} contains non-finite values")
    return value


def _transform(record):
    T = np.asarray(record["T_world_canonical"], dtype=float)
    if T.shape != (4, 4) or not np.all(np.isfinite(T)):
        raise ValueError("T_world_canonical must be a finite 4x4 matrix")
    if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("invalid homogeneous transform")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or np.linalg.det(R) < 0.999:
        raise ValueError("T_world_canonical rotation must be proper")
    return R, T[:3, 3]


def _representatives(points, limit=MAX_REPRESENTATIVES_PER_JAW):
    """Order-independent pad extrema followed by farthest-point coverage."""
    points = np.unique(points, axis=0)  # lexicographic order breaks all ties
    if len(points) <= limit:
        return points
    selected = set()
    # Pad footprint directions, then the two closing-axis extremes.
    directions = np.array([[0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
                           [0, 1, 1], [0, 1, -1], [0, -1, 1], [0, -1, -1],
                           [1, 0, 0], [-1, 0, 0]], dtype=float)
    for direction in directions:
        selected.add(int(np.argmax(points @ direction)))
    while len(selected) < limit:
        chosen = points[sorted(selected)]
        distance2 = np.min(np.sum((points[:, None] - chosen[None]) ** 2, axis=2), axis=1)
        distance2[list(selected)] = -1.0
        selected.add(int(np.argmax(distance2)))
    return points[sorted(selected)]


def extract_contact_geometry(record, arrays):
    """Return LP points/normals/jaw IDs in world coordinates for one candidate.

    ``arrays`` is the cached NPZ or a mapping with ``{index}_...`` fields.
    ``patch_weights`` only requires positive per-jaw geometric confidence;
    its magnitude is never a force or pressure budget. No extra probability
    threshold is imposed: ``patch_points_local`` were already selected by the
    frozen planner's keep threshold. An absent jaw yields no invented contacts.
    """
    from panda_contact import pad_masks
    from prob_patch import BOX_M

    index = int(record["index"])
    R, t = _transform(record)
    points = _array(arrays, index, "patch_points_local", (3,))
    weights = _array(arrays, index, "patch_weights", (2,))
    contacts = _array(arrays, index, "contacts_local", (3,))
    normals = _array(arrays, index, "jaw_normals_local", (3,))
    if weights.shape[0] != len(points) or contacts.shape != (2, 3) or normals.shape != (2, 3):
        raise ValueError("candidate contact arrays are not aligned")
    capture = float(record["capture_radius_m"])
    if not np.isfinite(capture) or capture < 0:
        raise ValueError("capture_radius_m must be nonnegative and finite")
    mid = float(np.mean(contacts[:, 0]))
    masks = pad_masks(points)
    if len(masks) != 2 or any(np.asarray(m).shape != (len(points),) for m in masks):
        raise ValueError("frozen pad_masks returned invalid masks")

    world_points, world_normals, jaw_ids, per_jaw = [], [], [], []
    for jaw in (0, 1):
        d = points - contacts[jaw]
        use = (np.all(np.abs(d) <= BOX_M, axis=1) & np.asarray(masks[jaw], bool)
               & (np.abs(d[:, 0]) <= capture) & (weights[:, jaw] > 0))
        use &= (points[:, 0] <= mid) if jaw == 0 else (points[:, 0] >= mid)
        patch = np.unique(points[use], axis=0)
        normal = normals[jaw]
        norm = np.linalg.norm(normal)
        inward_axis = 1.0 if jaw == 0 else -1.0
        if norm <= 0 or normal[0] == 0:
            representative = np.empty((0, 3))
            normal_valid = False
        else:
            representative = _representatives(patch)
            normal = normal / norm
            if normal[0] * inward_axis < 0:
                normal = -normal
            normal_valid = True
        per_jaw.append({"jaw_id": jaw, "n_patch_unique": int(len(patch)),
                        "n_representatives": int(len(representative)),
                        "normal_valid": normal_valid,
                        "pad_extent_yz_m": (np.ptp(patch[:, 1:3], axis=0).tolist()
                                            if len(patch) else [0.0, 0.0])})
        if len(representative):
            world_points.append(representative @ R.T + t)
            world_normals.append(np.tile(normal @ R.T, (len(representative), 1)))
            jaw_ids.append(np.full(len(representative), jaw, dtype=int))
    return {"points_world": (np.concatenate(world_points) if world_points else np.empty((0, 3))),
            "normals_world": (np.concatenate(world_normals) if world_normals else np.empty((0, 3))),
            "jaw_ids": (np.concatenate(jaw_ids) if jaw_ids else np.empty(0, dtype=int)),
            "reference_point_world": t.copy(),
            "diagnostics": {"candidate_index": index, "n_patch_input": int(len(points)),
                            "capture_radius_m": capture, "per_jaw": per_jaw}}


def completed_object_points_world(observed_object_points_world, record, arrays):
    """Append this candidate's frozen TCP-local completion to the observation.

    ``completion_local`` has already been selected by the frozen R rich-contact
    planner's ``_final`` call to ``completion_points(pred, corrected,
    keep_prob, sign)``. Its saved confidence changes neither
    coordinates nor the number of points here; no geometry is regenerated.
    """
    observed = np.asarray(observed_object_points_world, dtype=float)
    if observed.ndim != 2 or observed.shape[1] != 3 or not np.all(np.isfinite(observed)):
        raise ValueError("observed_object_points_world must be finite Nx3")
    index = int(record["index"])
    local = _array(arrays, index, "completion_local", (3,))
    confidence = np.asarray(arrays[f"{index}_completion_conf"], dtype=float)
    if confidence.shape != (len(local),) or not np.all(np.isfinite(confidence)):
        raise ValueError("completion_conf must align with completion_local")
    R, t = _transform(record)
    return np.concatenate((observed, local @ R.T + t), axis=0)

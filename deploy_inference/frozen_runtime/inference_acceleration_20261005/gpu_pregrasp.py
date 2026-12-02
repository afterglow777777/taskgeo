# -*- coding: utf-8 -*-
"""Bounded FP64 GPU port of panda_collision_check.check_pregrasp.

Torch is imported only on use. Original CPU mesh loading/closed validation and
pose validation are reused. No sweep, candidate ordering or veto rule changes.
"""
import numpy as np

_MESH_CACHE = {}
_EPS = 128 * np.finfo(np.float64).eps
# Optional audit telemetry; output dict and decisions remain unchanged. The
# intended caller evaluates candidates sequentially, as in the original veto.
backend_counts = {'gpu': 0, 'cpu_fallback': 0}
last_backend = None
last_fallback_reason = None


def _torch():
    import torch
    return torch


def _meshes(device):
    from panda_collision_check import open_hand_meshes
    torch = _torch()
    resolved = torch.device(device)
    if resolved.type == 'cuda' and resolved.index is None:
        resolved = torch.device('cuda', torch.cuda.current_device())
    key = str(resolved)
    if key not in _MESH_CACHE:
        cached = {}
        for name, (vertices, faces) in open_hand_meshes().items():
            V = torch.as_tensor(vertices, dtype=torch.float64, device=resolved)
            F = torch.as_tensor(faces.astype(np.int64), dtype=torch.int64, device=resolved)
            T = V[F]
            yz = T[..., 1:3]
            a, b = yz[:, 1] - yz[:, 0], yz[:, 2] - yz[:, 0]
            det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            ab, ac = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
            normal = torch.cross(ab, ac, dim=-1)
            n2 = normal.square().sum(-1)
            d00, d01, d11 = ab.square().sum(-1), (ab * ac).sum(-1), ac.square().sum(-1)
            den = d00 * d11 - d01.square()
            # A nearly singular face whose barycentric denominator underflows
            # or whose original skip guard is ambiguous is decided on CPU.
            ambiguous = ((det.abs() - 1e-14).abs() <= _EPS * 1e-14).any()
            ambiguous |= ((n2 - 1e-20).abs() <= _EPS * 1e-20).any()
            ambiguous |= ((n2 >= 1e-20) & (den.abs() <= _EPS * (d00 * d11).abs())).any()
            cached[name] = {'vertices': V, 'triangles': T, 'low': V.amin(0), 'high': V.amax(0),
                            'yzlow': yz.amin(1), 'yzhigh': yz.amax(1), 'a': a, 'b': b,
                            'det': det, 'ab': ab, 'ac': ac, 'normal': normal, 'n2': n2,
                            'd00': d00, 'd01': d01, 'd11': d11, 'den': den,
                            'ambiguous': bool(ambiguous.item())}
        _MESH_CACHE[key] = cached
    return resolved, _MESH_CACHE[key]


def _inside(points, mesh, point_chunk, face_chunk):
    torch = _torch()
    inside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    ambiguity = torch.zeros((), dtype=torch.bool, device=points.device)
    low, high = mesh['low'], mesh['high']
    candidates = ((points >= low) & (points <= high)).all(-1)
    # Inspect AABB faces only when other coordinates also lie near the box.
    near_box = ((points >= low - _EPS) & (points <= high + _EPS)).all(-1)
    near_face = (((points - low).abs() <= _EPS) | ((points - high).abs() <= _EPS)).any(-1)
    ambiguity |= (near_box & near_face).any()
    indices = candidates.nonzero(as_tuple=False).flatten()
    for start in range(0, len(indices), point_chunk):
        idx = indices[start:start + point_chunk]
        q = points[idx].clone()
        # Preserve the exact original deterministic ray perturbation.
        q[:, 1] += 1e-9
        q[:, 2] += 7e-10
        crossings = torch.zeros(len(q), dtype=torch.int64, device=q.device)
        for fstart in range(0, len(mesh['triangles']), face_chunk):
            stop = fstart + face_chunk
            tri = mesh['triangles'][fstart:stop]
            det = mesh['det'][fstart:stop]
            valid = det.abs() >= 1e-14
            safe_det = torch.where(valid, det, torch.ones_like(det))
            yzlow, yzhigh = mesh['yzlow'][fstart:stop], mesh['yzhigh'][fstart:stop]
            possible = ((q[:, None, 1:3] >= yzlow) & (q[:, None, 1:3] <= yzhigh)).all(-1)
            possible &= valid[None]
            # Projected AABB boundary can change which faces enter parity.
            near_yz = ((q[:, None, 1:3] >= yzlow - _EPS) &
                       (q[:, None, 1:3] <= yzhigh + _EPS)).all(-1) & valid[None]
            near_yz_face = (((q[:, None, 1:3] - yzlow).abs() <= _EPS) |
                            ((q[:, None, 1:3] - yzhigh).abs() <= _EPS)).any(-1)
            ambiguity |= (near_yz & near_yz_face).any()
            d = q[:, None, 1:3] - tri[None, :, 0, 1:3]
            a, b = mesh['a'][fstart:stop], mesh['b'][fstart:stop]
            u = (d[..., 0] * b[:, 1] - d[..., 1] * b[:, 0]) / safe_det
            v = (a[:, 0] * d[..., 1] - a[:, 1] * d[..., 0]) / safe_det
            hit = possible & (u >= 0.) & (v >= 0.) & (u + v <= 1.)
            xhit = tri[:, 0, 0] + u * (tri[:, 1, 0] - tri[:, 0, 0]) + v * (tri[:, 2, 0] - tri[:, 0, 0])
            edge_boundary = (u.abs() <= _EPS) | (v.abs() <= _EPS) | ((u + v - 1.).abs() <= _EPS)
            ambiguity |= (possible & edge_boundary).any()
            ambiguity |= (hit & ((xhit - q[:, None, 0]).abs() <= _EPS)).any()
            crossings += (hit & (xhit > q[:, None, 0])).sum(-1)
        # int64 preserves the same parity as the reference int16 wrapping.
        inside[idx] = crossings % 2 == 1
    return inside, ambiguity


def _distance(points, mesh, point_chunk, face_chunk):
    """Exact original face projection plus three clipped edge distances."""
    torch = _torch()
    distances = torch.full((len(points),), float('inf'), dtype=torch.float64, device=points.device)
    ambiguity = torch.zeros((), dtype=torch.bool, device=points.device)
    for start in range(0, len(points), point_chunk):
        P = points[start:start + point_chunk]
        best = torch.full((len(P),), float('inf'), dtype=torch.float64, device=P.device)
        for fstart in range(0, len(mesh['triangles']), face_chunk):
            stop = fstart + face_chunk
            T = mesh['triangles'][fstart:stop]
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            ab, ac = mesh['ab'][fstart:stop], mesh['ac'][fstart:stop]
            n, n2 = mesh['normal'][fstart:stop], mesh['n2'][fstart:stop]
            valid = n2 >= 1e-20
            safe_n2 = torch.where(valid, n2, torch.ones_like(n2))
            ap = P[:, None] - a
            height = (ap * n).sum(-1) / safe_n2
            projected = P[:, None] - height[..., None] * n
            rel = projected - a
            d00, d01, d11 = mesh['d00'][fstart:stop], mesh['d01'][fstart:stop], mesh['d11'][fstart:stop]
            d20, d21 = (rel * ab).sum(-1), (rel * ac).sum(-1)
            den = mesh['den'][fstart:stop]
            safe_den = torch.where(valid & (den != 0), den, torch.ones_like(den))
            u = (d11 * d20 - d01 * d21) / safe_den
            v = (d00 * d21 - d01 * d20) / safe_den
            on_face = valid[None] & (den != 0)[None] & (u >= 0.) & (v >= 0.) & (u + v <= 1.)
            face_d = height.abs() * safe_n2.sqrt()
            pair_best = torch.where(on_face, face_d, float('inf'))
            ambiguity |= (valid[None] & ((u.abs() <= _EPS) | (v.abs() <= _EPS) |
                                        ((u + v - 1.).abs() <= _EPS))).any()
            for begin, end in ((a, b), (b, c), (c, a)):
                edge = end - begin
                edge2 = edge.square().sum(-1)
                safe_edge2 = torch.where(valid & (edge2 != 0), edge2, torch.ones_like(edge2))
                t = (((P[:, None] - begin) * edge).sum(-1) / safe_edge2).clamp(0., 1.)
                distance = torch.linalg.vector_norm(P[:, None] - (begin + t[..., None] * edge), dim=-1)
                distance = torch.where(valid[None], distance, float('inf'))
                pair_best = torch.minimum(pair_best, distance)
            best = torch.minimum(best, pair_best.amin(-1))
        distances[start:start + len(P)] = best
    return distances, ambiguity


def check_pregrasp(grasp, observed_world, table_z=.05,
                   initial_veto_points=3, penetration_floor_m=.002,
                   veto_table=False, device='cuda', point_chunk=2048, face_chunk=128):
    """Same complete dict/rules as the original, before any caller veto walk.

    Chunk dimensions bound point x triangle intermediates for both parity and
    distances. CUDA resources are cached by explicit resolved device identity.
    Ambiguous geometry/decision boundaries run the original complete CPU check.
    """
    global last_backend, last_fallback_reason
    import panda_collision_check as original
    torch = _torch()
    tcp, rot = original._pose_arrays(grasp)
    observed = np.asarray(observed_world, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(observed)):
        raise ValueError('Non-finite observed points')
    if not isinstance(point_chunk, int) or not isinstance(face_chunk, int) or point_chunk <= 0 or face_chunk <= 0:
        raise ValueError('point_chunk and face_chunk must be positive integers')

    last_backend, last_fallback_reason = None, None

    def cpu(reason):
        global last_backend, last_fallback_reason
        result = original.check_pregrasp(grasp, observed, table_z=table_z,
                                        initial_veto_points=initial_veto_points,
                                        penetration_floor_m=penetration_floor_m, veto_table=veto_table)
        backend_counts['cpu_fallback'] += 1
        last_backend, last_fallback_reason = 'cpu_fallback', reason
        return result

    if not np.isfinite(table_z) or not np.isfinite(penetration_floor_m):
        return cpu('nonfinite_threshold')
    with torch.no_grad():
        resolved, meshes = _meshes(device)
        if any(m['ambiguous'] for m in meshes.values()):
            return cpu('mesh_numerical_boundary')
        R = torch.as_tensor(rot, dtype=torch.float64, device=resolved)
        tcp_gpu = torch.as_tensor(tcp, dtype=torch.float64, device=resolved)
        offset = torch.tensor([0., 0., original.TCP_BODY_Z_M + original.BASE_INERTIAL_Z_M + original.PREGRASP_M],
                              dtype=torch.float64, device=resolved)
        origin = tcp_gpu - R @ offset
        P = torch.as_tensor(observed, dtype=torch.float64, device=resolved)
        local = (P - origin) @ R
        if not bool(torch.isfinite(local).all().item()):
            return cpu('nonfinite_transformed_points')
        summaries = []
        ambiguity = torch.zeros((), dtype=torch.bool, device=resolved)
        for name, mesh in meshes.items():
            inside, near_inside = _inside(local, mesh, point_chunk, face_chunk)
            depths, near_distance = _distance(local[inside], mesh, point_chunk, face_chunk)
            count = inside.sum()
            deep_count = (depths > penetration_floor_m).sum()
            max_depth = depths.amax() if len(depths) else torch.zeros((), dtype=torch.float64, device=resolved)
            clearance = ((mesh['vertices'] @ R.T)[:, 2] + origin[2] - table_z).amin()
            ambiguity |= near_inside | near_distance
            ambiguity |= ((depths - penetration_floor_m).abs() <= _EPS * max(1., abs(penetration_floor_m))).any()
            ambiguity |= (clearance + penetration_floor_m).abs() <= _EPS * max(1., abs(penetration_floor_m), abs(table_z))
            summaries.append((name, count, deep_count, max_depth, clearance))
        if bool(ambiguity.item()):
            return cpu('inside_distance_or_table_boundary')
        # One small result transfer; every scene/triangle operation stayed GPU.
        values = torch.stack([torch.stack((count.to(torch.float64), deep_count.to(torch.float64), max_depth, clearance))
                              for _, count, deep_count, max_depth, clearance in summaries]).cpu().numpy()
    counts, deep_counts, max_depths, clearances = {}, {}, {}, {}
    for (name, *_), value in zip(summaries, values):
        counts[name], deep_counts[name] = int(value[0]), int(value[1])
        max_depths[name], clearances[name] = float(value[2]), float(value[3])
    deep_total = sum(deep_counts.values())
    min_clearance = min(clearances.values())
    reasons = []
    if deep_total >= initial_veto_points:
        reasons.append('observed_mesh_penetration')
    table_risk = min_clearance < -penetration_floor_m
    if veto_table and table_risk:
        reasons.append('table_plane_penetration')
    backend_counts['gpu'] += 1
    last_backend = 'gpu'
    return {'reject': bool(reasons), 'reasons': reasons,
            'observed_points': int(len(observed)), 'intrusion_points': counts,
            'deep_intrusion_points': deep_counts, 'max_depth_m': max_depths,
            'penetration_floor_m': float(penetration_floor_m),
            'table_clearance_m': clearances, 'min_table_clearance_m': min_clearance,
            'table_risk_diagnostic': bool(table_risk), 'unobserved_space': 'unknown'}

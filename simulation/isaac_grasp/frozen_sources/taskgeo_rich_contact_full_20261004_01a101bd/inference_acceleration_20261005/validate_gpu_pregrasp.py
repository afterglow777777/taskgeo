# -*- coding: utf-8 -*-
"""Bounded CPU/CUDA safety comparison; run after timing experiments finish."""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'backend'), str(ROOT / 'backend' / 'repo'), str(HERE)]


def _rotation(z=0., y=0.):
    cz, sz, cy, sy = math.cos(z), math.sin(z), math.cos(y), math.sin(y)
    Z = np.array([[cz, -sz, 0.], [sz, cz, 0.], [0., 0., 1.]])
    Y = np.array([[cy, 0., sy], [0., 1., 0.], [-sy, 0., cy]])
    return Z @ Y


def _pose(local, rotation=None, tcp=None):
    import panda_collision_check as cpu
    R = np.eye(3) if rotation is None else rotation
    tcp = np.array([.17, -.23, .55]) if tcp is None else tcp
    offset = cpu.TCP_BODY_Z_M + cpu.BASE_INERTIAL_Z_M + cpu.PREGRASP_M
    origin = tcp - R @ np.array([0., 0., offset])
    grasp = {'pose': {'translation': tcp.tolist(), 'rotation': R.tolist()}}
    world = np.asarray(local, float).reshape(-1, 3) @ R.T + origin
    return grasp, world


def _deep_points(vertices, faces, rng, other_meshes=()):
    import panda_collision_check as cpu
    # Original reference chooses the test input; no assumed convex interior.
    for _ in range(4):
        trial = rng.uniform(vertices.min(0), vertices.max(0), size=(4096, 3))
        selected = trial[cpu.points_inside_mesh(trial, vertices, faces)]
        depth = cpu.surface_distance(selected, vertices, faces)
        selected = selected[depth > .0022]
        for other_v, other_f in other_meshes:
            selected = selected[~cpu.points_inside_mesh(selected, other_v, other_f)]
        if len(selected) >= 10:
            return selected[:10]
    raise RuntimeError('Cannot find 10 independently certified deep mesh points')


def _floor_anchor(vertices, faces, other_meshes=()):
    import panda_collision_check as cpu
    T = vertices[faces]
    normal = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    size = np.linalg.norm(normal, axis=1)
    T, normal, size = T[size > 1e-10], normal[size > 1e-10], size[size > 1e-10]
    normal = normal / size[:, None]
    centers = T.mean(1)
    trials = np.concatenate((centers + .002 * normal, centers - .002 * normal))
    bases = np.concatenate((centers, centers))
    directions = np.concatenate((normal, -normal))
    inside = cpu.points_inside_mesh(trials, vertices, faces)
    depth = cpu.surface_distance(trials[inside], vertices, faces)
    matches = np.flatnonzero(inside)[np.abs(depth - .002) < 1e-12]
    for index in matches:
        points = bases[index] + np.array([.002 - 1e-10, .002 + 1e-10])[:, None] * directions[index]
        d = cpu.surface_distance(points, vertices, faces)
        other_inside = any(cpu.points_inside_mesh(points, other_v, other_f).any() for other_v, other_f in other_meshes)
        if not other_inside and cpu.points_inside_mesh(points, vertices, faces).all() and np.max(np.abs(d - [.002 - 1e-10, .002 + 1e-10])) < 1e-12:
            return bases[index], directions[index]
    raise RuntimeError('Cannot construct reference-certified 2mm penetration boundary')


def _cases():
    import panda_collision_check as cpu
    rng = np.random.default_rng(20261005)
    cases, certified = [], {}

    def add(name, local, rotation=None, tcp=None, **kwargs):
        grasp, world = _pose(local, rotation, tcp)
        cases.append((name, grasp, world, kwargs))

    add('empty_scene', np.empty((0, 3)))
    add('far_from_all_meshes', np.full((20, 3), 2.))
    meshes = cpu.open_hand_meshes()
    for name, (V, F) in meshes.items():
        other_meshes = [geometry for other_name, geometry in meshes.items() if other_name != name]
        deep = _deep_points(V, F, rng, other_meshes)
        certified[name] = deep
        for count in (1, 2, 3, 10):
            add(name + '_deep_' + str(count), deep[:count])
        T = V[F]
        normals = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        sizes = np.linalg.norm(normals, axis=1)
        first = int(np.flatnonzero(sizes > 1e-10)[0])
        tri, normal = T[first], normals[first] / sizes[first]
        locations = {'face': tri.mean(0), 'edge': (tri[0] + tri[1]) / 2., 'vertex': tri[0]}
        for kind, point in locations.items():
            for direction in (-1., 1.):
                add(name + '_' + kind + ('_minus' if direction < 0 else '_plus') + '_1e10',
                    [point + direction * 1e-10 * normal])
        anchor, direction = _floor_anchor(V, F, other_meshes)
        for offset in (-1e-10, 1e-10):
            # Three equal deep observations isolate the original >=3 veto rule.
            point = anchor + (.002 + offset) * direction
            add(name + '_floor_' + ('below' if offset < 0 else 'above'), np.repeat(point[None], 3, axis=0))
    for veto in (False, True):
        add('table_veto_' + str(veto), [], tcp=np.array([.17, -.23, .08]), veto_table=veto)
    palm = certified['palm']
    for index, (z, y) in enumerate(((.37, 0.), (0., .41), (.37, -.29), (-1.1, .72))):
        add('proper_rotated_' + str(index), palm[:3], rotation=_rotation(z, y))
    if len(cases) != 44:
        raise RuntimeError('Unexpected case count: ' + str(len(cases)))
    return cases


def _compare(expected, actual, path='', errors=None, max_delta=None):
    errors = [] if errors is None else errors
    max_delta = [0.] if max_delta is None else max_delta
    numeric_roots = {'max_depth_m', 'table_clearance_m', 'min_table_clearance_m'}
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(expected) != set(actual):
            errors.append(path + ': dictionary keys differ')
            return errors, max_delta[0]
        for key in expected:
            _compare(expected[key], actual[key], path + '/' + key, errors, max_delta)
    elif isinstance(expected, list):
        if actual != expected:
            errors.append(path + ': list differs')
    elif path.split('/')[1] in numeric_roots:
        delta = abs(float(actual) - float(expected))
        max_delta[0] = max(max_delta[0], delta)
        if not np.isfinite(delta) or delta > 2e-9:
            errors.append(path + ': numeric delta ' + repr(delta))
    elif type(actual) is not type(expected) or actual != expected:
        errors.append(path + ': exact value/type differs')
    return errors, max_delta[0]


def _pad_validation(device):
    import torch
    from panda_contact import _pad_triangles, pad_masks
    import gpu_postprocess as gpu
    rng = np.random.default_rng(310)
    arrays, labels = [], []

    def add(label, yz):
        yz = np.asarray(yz, float).reshape(-1, 2)
        arrays.append(np.column_stack((np.zeros(len(yz)), yz)))
        labels.append(label)

    add('random_yz', rng.uniform([-.025, -.02], [.025, .07], size=(4096, 2)))
    add('empty', np.empty((0, 2)))
    for jaw, triangles in enumerate(_pad_triangles()):
        add('jaw_' + str(jaw) + '_vertices', triangles.reshape(-1, 2))
        add('jaw_' + str(jaw) + '_centroids', triangles.mean(1))
        for tri_index, tri in enumerate(triangles):
            for edge_index, (start, end) in enumerate(((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))):
                edge = end - start
                normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
                midpoint = (start + end) / 2.
                samples = [midpoint]
                for side in (-1., 1.):
                    for delta in (-1e-10, 0., 1e-10):
                        samples.append(midpoint + side * (.001 + delta) * normal)
                add('jaw_%d_tri_%d_edge_%d_1mm' % (jaw, tri_index, edge_index), samples)
    P = gpu._pack(arrays, device)
    valid = gpu._length_mask(arrays, device)
    with torch.no_grad():
        mask, ambiguous = gpu._pad_masks_gpu(P, valid)
    mask, ambiguous = mask.cpu().numpy(), ambiguous.cpu().numpy()
    results, failures, raw_total, mismatch_points = [], [], 0, []
    for index, (label, points) in enumerate(zip(labels, arrays)):
        expected = np.stack(pad_masks(points), axis=0)
        actual = mask[index, :, :len(points)]
        mismatch = int(np.count_nonzero(expected != actual))
        if mismatch:
            mismatch_points.extend(points[np.any(expected != actual, axis=0)])
        padding_true = int(np.count_nonzero(mask[index, :, len(points):]))
        raw_total += mismatch
        # The primitive marks ambiguity; contacts_batch / patch_batch then
        # replace the entire row via the original CPU function. Unguarded
        # mismatches are failures. Record raw diffs instead of concealing them.
        effective = expected if ambiguous[index] else actual
        effective_mismatch = int(np.count_nonzero(expected != effective))
        passed = padding_true == 0 and effective_mismatch == 0 and (mismatch == 0 or bool(ambiguous[index]))
        results.append({'name': label, 'points': len(points), 'raw_mask_mismatches': mismatch,
                        'ambiguous_row': bool(ambiguous[index]), 'padding_true': padding_true,
                        'effective_reference_mismatches': effective_mismatch, 'passed': passed})
        if not passed:
            failures.append(label)
    unguarded_points = 0
    if mismatch_points:
        # Audit every raw mismatch individually, preventing an unrelated edge
        # elsewhere in a ragged row from concealing an unguarded discrepancy.
        single = torch.as_tensor(np.asarray(mismatch_points)[:, None, :], dtype=torch.float64, device=device)
        with torch.no_grad():
            _, single_ambiguous = gpu._pad_masks_gpu(single, torch.ones(single.shape[:2], dtype=torch.bool, device=device))
        unguarded_points = int((~single_ambiguous).sum().item())
        if unguarded_points:
            failures.append('raw mismatch points without their own ambiguity guard')
    ordinary_gpu_rows = sum(row['points'] > 0 and not row['ambiguous_row'] and row['raw_mask_mismatches'] == 0 for row in results)
    if ordinary_gpu_rows == 0:
        failures.append('no nonempty unambiguous GPU primitive row')
    return {'passed': not failures, 'failures': failures, 'raw_mask_mismatches': raw_total,
            'ambiguous_rows': int(ambiguous.sum()), 'rows': results,
            'unguarded_mismatch_points': unguarded_points, 'unambiguous_nonempty_gpu_rows': ordinary_gpu_rows,
            'fallback_contract': 'Primitive flags row ambiguity; contacts/patch caller runs original whole-row CPU formula. Any raw mismatch on an unguarded row fails.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', default=str(HERE / 'GPU_PREGRASP_VALIDATION.json'))
    args = parser.parse_args()
    report = {'schema': 'gpu_pregrasp_validation_v1', 'passed': False, 'cases': [], 'errors': []}
    try:
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
        if torch.device(args.device).type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('This validation requires an actual CUDA device')
        target = torch.device(args.device)
        allocator_index = torch.cuda.current_device() if target.index is None else target.index
        torch.cuda.set_per_process_memory_fraction(.15, device=allocator_index)
        import panda_collision_check as cpu
        import gpu_pregrasp as gpu
        report['runtime'] = {'torch': torch.__version__, 'cuda': torch.version.cuda, 'device': args.device,
                             'gpu_name': torch.cuda.get_device_name(args.device), 'threads': 4,
                             'memory_fraction': .15, 'numeric_atol': 2e-9}
        baseline = dict(gpu.backend_counts)
        for name, grasp, points, kwargs in _cases():
            try:
                expected = cpu.check_pregrasp(grasp, points, **kwargs)
                deep_total = sum(expected['deep_intrusion_points'].values())
                if '_deep_' in name:
                    target = int(name.rsplit('_', 1)[1])
                    if deep_total != target or expected['reject'] != (target >= 3):
                        raise AssertionError('Deep-point case does not isolate the original >=3 threshold')
                if '_floor_' in name:
                    target = 0 if name.endswith('_below') else 3
                    if deep_total != target or expected['reject'] != bool(target):
                        raise AssertionError('Penetration boundary case does not isolate strict >2mm')
                actual = gpu.check_pregrasp(grasp, points, device=args.device, **kwargs)
                errors, delta = _compare(expected, actual)
                case = {'name': name, 'passed': not errors, 'backend': gpu.last_backend,
                        'fallback_reason': gpu.last_fallback_reason, 'max_numeric_delta': delta,
                        'expected': expected, 'actual': actual, 'errors': errors}
            except Exception:
                case = {'name': name, 'passed': False, 'errors': [traceback.format_exc(limit=5)]}
            report['cases'].append(case)
        report['backend_counts'] = {key: gpu.backend_counts[key] - baseline[key] for key in baseline}
        ordinary = [case for case in report['cases'] if '_deep_' in case['name'] or case['name'].startswith('proper_rotated_')]
        report['ordinary_gpu_cases'] = sum(case.get('backend') == 'gpu' for case in ordinary)
        if report['ordinary_gpu_cases'] == 0:
            report['errors'].append('No certified non-boundary ordinary case executed on GPU')
        report['pad_masks'] = _pad_validation(args.device)
        report['passed'] = (len(report['cases']) == 44 and all(case['passed'] for case in report['cases']) and
                            report['pad_masks']['passed'] and not report['errors'])
        report['peak_allocated_bytes'] = int(torch.cuda.max_memory_allocated(args.device))
    except Exception:
        report['errors'].append(traceback.format_exc(limit=8))
    output = Path(args.output)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'cases': len(report['cases']),
                      'ordinary_gpu_cases': report.get('ordinary_gpu_cases', 0),
                      'backend_counts': report.get('backend_counts'), 'output': str(output)}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

"""Bounded GPU regression for scene safety masks and original SOR + MLS.

No planner, checkpoint, formal experiment, or physical executor is started.
Results are saved even when an assertion or CUDA operation fails.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / 'backend' / 'repo'), str(ROOT / 'backend'), str(ROOT), str(HERE)]


def scene_cases():
    rng = np.random.default_rng(20261005)
    pred = np.array([[x, y, .035] for x in (-.02, .02)
                     for y in np.linspace(-.006, .006, 7)])
    inner = np.array([[0., y, -.01] for y in np.linspace(-.006, .006, 10)])
    cases = []

    def add(name, scene, width=.06, depth=.02, points=None, view=None, virtual=False, expected=None):
        cases.append({'name': name, 'args': (pred if points is None else points, scene,
                     width, view, None, None, virtual, 'official', depth), 'expected': expected})

    add('empty_scene', np.empty((0, 3)), expected={'collision': False, 'empty': True})
    add('inner_9_rejects_empty', inner[:9], expected={'collision': False, 'empty': True})
    add('inner_10_accepts_nonempty', inner, expected={'collision': False, 'empty': False})
    add('scene_duplicates_do_not_invent_10_inner', np.repeat(inner[:1], 10, axis=0),
        expected={'collision': False, 'empty': True})

    # One point on either side of each strict finger/back-bar face.  The other
    # ten observed points establish nonempty independently of that test point.
    faces = [
        ('left_outer_x', [-.04, 0., -.01], 0, 1.),
        ('left_inner_x', [-.03, 0., -.01], 0, -1.),
        ('right_inner_x', [.03, 0., -.01], 0, 1.),
        ('right_outer_x', [.04, 0., -.01], 0, -1.),
        ('finger_low_y', [.035, -.01, -.01], 1, 1.),
        ('finger_high_y', [.035, .01, -.01], 1, -1.),
        ('finger_low_z', [.035, 0., -.04], 2, 1.),
        ('finger_tip_z', [.035, 0., 0.], 2, -1.),
        ('bar_low_x', [-.04, 0., -.045], 0, 1.),
        ('bar_high_x', [.04, 0., -.045], 0, -1.),
        ('bar_low_y', [0., -.01, -.045], 1, 1.),
        ('bar_high_y', [0., .01, -.045], 1, -1.),
        ('bar_low_z', [0., 0., -.05], 2, 1.),
        ('bar_high_z', [0., 0., -.04], 2, -1.),
    ]
    for name, point, axis, inward in faces:
        for delta in (-1e-10, 0., 1e-10):
            probe = np.array(point, float).copy()
            probe[axis] += delta
            # At the finger's bottom z face, the negative-side point enters
            # the adjacent back bar. Both sides collide; only the exact shared
            # face is excluded by the original union's strict comparisons.
            collision = bool(delta != 0) if name == 'finger_low_z' else bool(inward * delta > 0)
            add('%s_delta_%+.1e' % (name, delta), np.r_[inner, probe[None]],
                expected={'collision': collision, 'empty': False})

    add('negative_width_clips_to_zero_finger', np.r_[inner, [[-.005, 0., -.01]]], width=-.03,
        expected={'collision': True, 'empty': False})
    add('oversize_width_clips_to_100mm_finger', np.r_[inner, [[.055, 0., -.01]]], width=.2,
        expected={'collision': True, 'empty': False})
    add('zero_width_center_inner_is_inclusive', inner, width=0.,
        expected={'collision': False, 'empty': False})
    virtual_pred = np.r_[pred, [[.035, 0., -.01]]]
    for virtual in (False, True):
        add('virtual_evidence_%s' % virtual, inner, points=virtual_pred, virtual=virtual,
            expected={'collision': virtual, 'empty': False})
    for name, view, seen in (
            ('none', None, [True, True]), ('zero', np.zeros(3), [True, True]),
            ('left', [-1., 0., 0.], [True, False]), ('right', [1., 0., 0.], [False, True]),
            ('sideways', [0., 1., 0.], [False, False]),
            ('subnorm_threshold', [1e-13, 0., 0.], [True, True]),
            ('atnorm_threshold', [1e-12, 0., 0.], [False, True])):
        add('view_' + name, inner, view=view, expected={'jaw_seen': seen})
    for n in (0, 1, 11):
        add('too_few_unique_%d' % n, inner, points=pred[:n], view=[1., 0., 0.],
            expected={'reason': 'too_few_points', 'jaw_seen': [True, True]})
    add('too_few_duplicate_rows_30', inner, points=np.repeat(pred[:1], 30, axis=0),
        expected={'reason': 'too_few_points'})
    add('too_few_duplicate_rows_22', inner, points=np.r_[pred[:11], pred[:11]],
        expected={'reason': 'too_few_points'})

    grid = np.array([[x, y, 0.] for x in np.linspace(-1e-5, 1e-5, 4)
                     for y in np.linspace(-1e-5, 1e-5, 4)])
    for name, points in (
            ('exact_duplicates', np.r_[grid, grid]),
            ('near_duplicates_1e-14', np.r_[grid, grid + [1e-14, 0., 0.]]),
            ('near_scale_1e-9', grid * 1e-4),
            ('large_offset_direct_distances', grid + [1e3, -1e3, 1e3])):
        add('spacing_' + name, inner, points=points)
    views = [None, np.zeros(3), [-1., 0., 0.], [1., 0., 0.], [0., 1., 0.]]
    for i in range(48):
        points = rng.uniform(-.065, .065, size=((12, 17, 80, 200)[i % 4], 3))
        scene = rng.uniform(-.08, .04, size=((0, 9, 10, 63, 400)[i % 5], 3))
        add('random_%02d' % i, scene, width=(-.02, 0., .02, .06, .1, .25)[i % 6],
            depth=(-.01, 0., .01, .02, .04)[i % 5], points=points,
            view=views[i % 5], virtual=bool(i % 2))
    return cases


def check_scenes(report, device):
    import raw_scene_evidence as raw
    cases = scene_cases()
    references = [raw.drop_in_score_one_task(case['args']) for case in cases]
    for case, reference in zip(cases, references):
        for key, expected in (case['expected'] or {}).items():
            try:
                np.testing.assert_equal(reference[key], expected)
            except AssertionError as exc:
                report['errors'].append('CPU intent fixture %s.%s: %s' % (case['name'], key, exc))
    report['scene'] = {'n_cases': len(cases), 'configurations': []}
    # A tiny block exercises query/reference distance chunking, not only the
    # usual one-block fast path.  Both spacing variants retain exact masks.
    for spacing, block in (('cpu', 2_000_000), ('cuda', 2_000_000), ('cuda', 37)):
        fallback = {'calls': 0, 'candidates': 0}
        original = raw.gc.collision_empty_masks

        def counted(scene, grasps, *args, **kwargs):
            fallback['calls'] += 1
            fallback['candidates'] += len(grasps)
            return original(scene, grasps, *args, **kwargs)

        t = time.perf_counter()
        # Scoped instrumentation counts actual CPU collision fallback calls;
        # its side effect invokes the original function without changing masks.
        with patch.object(raw.gc, 'collision_empty_masks', side_effect=counted):
            outputs = raw.score_scene_batch([case['args'] for case in cases], device=device,
                                           spacing_device=spacing, max_pair_elems=block)
        entries, worst = [], 0.
        if len(outputs) != len(cases):
            report['errors'].append('scene batch returned wrong result count')
        for case, expected, actual in zip(cases, references, outputs):
            error = 0.
            if expected.get('reason') == 'too_few_points':
                try:
                    np.testing.assert_equal(actual, expected)
                except AssertionError as exc:
                    report['errors'].append('%s too-few result: %s' % (case['name'], exc))
            else:
                for key in ('collision', 'empty', 'jaw_seen'):
                    try:
                        np.testing.assert_equal(actual[key], expected[key])
                    except AssertionError as exc:
                        report['errors'].append('%s/%s %s: %s' % (spacing, case['name'], key, exc))
                error = abs(float(actual['capture_radius']) - float(expected['capture_radius']))
                tolerance = 0. if spacing == 'cpu' else 1e-12
                if not np.isfinite(error) or error > tolerance:
                    report['errors'].append('%s/%s capture error %r > %g' % (spacing, case['name'], error, tolerance))
                if np.isfinite(error):
                    worst = max(worst, error)
            entries.append({'name': case['name'], 'collision': bool(actual['collision']),
                            'empty': actual.get('empty'), 'jaw_seen': actual['jaw_seen'],
                            'too_few': actual.get('reason') == 'too_few_points',
                            'capture_abs_error': float(error) if np.isfinite(error) else str(error)})
        report['scene']['configurations'].append({'spacing_device': spacing, 'max_pair_elems': block,
            'elapsed_s': time.perf_counter() - t, 'cpu_collision_fallback': fallback,
            'worst_capture_abs_error': worst, 'cases': entries})


def denoise_cases():
    rng = np.random.default_rng(5102026)
    cases = []
    for n in (0, 11, 21, 24, 40, 200):
        xy = rng.uniform([-.03, -.017], [.03, .017], size=(n, 2))
        cases.append(('plane_%d' % n, np.c_[xy, np.full(n, .02)]))
        x = np.linspace(-.03, .03, n)
        cases.append(('near_degenerate_%d' % n, np.c_[x, 1e-12 * np.sin(x * 100.), 1e-14 * np.cos(x * 90.)]))
        cases.append(('irregular_%d' % n, rng.normal(0., [.024, .009, .004], size=(n, 3))))
    core = rng.normal(0., [.02, .009, .003], size=(199, 3))
    cases.append(('outlier_200', np.r_[core, [[.4, -.3, .3]]]))
    cases.append(('duplicates_40', np.repeat([[.01, .02, .03]], 40, axis=0)))
    return cases


def check_denoise(report, device):
    from gpu_denoise import denoise_batch
    from realcad.common import denoise
    cases = denoise_cases()
    references = [denoise(P) for _, P in cases]
    for (name, P), reference in zip(cases, references):
        if len(P) <= 21:
            np.testing.assert_equal(reference, P)
        if name == 'outlier_200' and len(reference) >= len(P):
            report['errors'].append('CPU outlier fixture did not remove the deliberately distant point')
    report['denoise'] = {'n_cases': len(cases), 'configurations': []}
    for chunk in (4096, 37):
        t = time.perf_counter()
        outputs = denoise_batch([P for _, P in cases], device=device, chunk_size=chunk)
        entries, worst = [], 0.
        if len(outputs) != len(cases):
            report['errors'].append('denoise batch returned wrong result count')
        for (name, P), expected, actual in zip(cases, references, outputs):
            shape_equal = actual.shape == expected.shape
            finite_equal = shape_equal and np.array_equal(np.isfinite(actual), np.isfinite(expected))
            error = float(np.max(np.abs(actual - expected))) if shape_equal and actual.size else 0.
            if not shape_equal or not finite_equal or not np.isfinite(error) or error > 2e-9:
                report['errors'].append('denoise/%d/%s shape=%s finite=%s error=%r' % (chunk, name, shape_equal, finite_equal, error))
            if shape_equal and np.isfinite(error):
                worst = max(worst, error)
            entries.append({'name': name, 'input_n': len(P), 'cpu_output_shape': list(expected.shape),
                'gpu_output_shape': list(actual.shape), 'shape_equal': shape_equal,
                'finite_mask_equal': finite_equal,
                'max_coordinate_abs_error': error if np.isfinite(error) else str(error)})
        report['denoise']['configurations'].append({'chunk_size': chunk,
            'elapsed_s': time.perf_counter() - t, 'gpu_fallback_stats': dict(denoise_batch.last_stats),
            'worst_coordinate_abs_error': worst, 'cases': entries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', type=Path, default=HERE / 'GPU_PRIMITIVE_VALIDATION.json')
    args = parser.parse_args()
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'RUNNING',
              'scope': 'GPU primitive synthetic regression; no physical or generalization claim',
              'errors': [], 'device': args.device, 'memory_fraction': .15, 'threads': 4,
              'tolerances': {'capture_abs_error_m': 1e-12, 'denoise_coordinate_abs_error_m': 2e-9}}
    started = time.perf_counter()
    try:
        import torch
        torch.set_num_threads(4)
        if not args.device.startswith('cuda') or not torch.cuda.is_available():
            raise RuntimeError('This validation requires a real CUDA device')
        target = torch.device(args.device)
        allocator_index = torch.cuda.current_device() if target.index is None else target.index
        torch.cuda.set_per_process_memory_fraction(.15, allocator_index)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(args.device)
        report['runtime'] = {'python': sys.version, 'numpy': np.__version__,
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu_name': torch.cuda.get_device_name(args.device)}
        check_scenes(report, args.device)
        check_denoise(report, args.device)
        torch.cuda.synchronize(args.device)
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(args.device)
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(args.device)
    except Exception as exc:
        report['errors'].append('%s: %s' % (type(exc).__name__, exc))
        report['traceback'] = traceback.format_exc()
    report['status'] = 'PASS' if not report['errors'] else 'FAIL'
    report['elapsed_s'] = time.perf_counter() - started
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'output': str(args.output),
                     'errors': len(report['errors']), 'elapsed_s': report['elapsed_s']}))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())

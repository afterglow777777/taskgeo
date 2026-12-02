# -*- coding: utf-8 -*-
"""Read-only payload verification; write only the own delivery verdict JSON."""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify():
    package = HERE/'gpu_inference_acceleration.zip'
    actual_sha = sha(package.read_bytes())
    expected_sha = (HERE/'gpu_inference_acceleration.zip.sha256').read_text().split()[0]
    require(actual_sha == expected_sha, 'Package total SHA256 mismatch')
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), 'Duplicate ZIP path')
        for entry in archive.infolist():
            p, w = PurePosixPath(entry.filename), PureWindowsPath(entry.filename)
            require(not p.is_absolute() and not w.is_absolute() and not w.drive
                    and '..' not in p.parts and '..' not in w.parts
                    and '\\' not in entry.filename,
                    'Unsafe archive path: '+entry.filename)
            mode = entry.external_attr >> 16
            require(not stat.S_ISLNK(mode), 'ZIP symbolic link: '+entry.filename)
            require(not entry.is_dir(), 'Unexpected directory member')
        manifest = json.loads(archive.read('PACKAGE_MANIFEST.json'))
        files = manifest['files']
        require(set(names) == set(files)|{'PACKAGE_MANIFEST.json'}, 'Manifest member mismatch')
        for name, identity in files.items():
            data = archive.read(name)
            require(len(data) == identity['bytes'] and sha(data) == identity['sha256'],
                    'Payload identity mismatch: '+name)

        def read(name):
            return json.loads(archive.read(name))

        benchmark = read('matched_eight.json')
        performance = read('PERFORMANCE_SUMMARY.json')
        local = read('LOCAL_BENCHMARK_VERIFICATION.json')
        primitive = read('GPU_PRIMITIVE_VALIDATION.json')
        mesh = read('GPU_PREGRASP_VALIDATION.json')
        lock = read('frozen_source_verify_final.json')
        config = read('RECOMMENDED_CONFIG.json')
        cli = read('accepted_cli_result.json')
        live = read('benchmark_live.json')
        require(benchmark['status'] == 'complete', 'Benchmark incomplete')
        records = benchmark['records']
        require(len(records) == 96 and all(r['agreement']['passed'] for r in records),
                'Required accepted planner replays missing')
        cases = set(r['case'] for r in records)
        configs = benchmark['configuration']
        require(len(cases) == 8 and len(configs) == 6, 'Replay grid mismatch')
        expected = {(c, cfg, rep) for c in cases for cfg in configs for rep in range(2)}
        keys = [(r['case'], r['configuration'], r['repeat']) for r in records]
        require(len(set(keys)) == len(keys) and set(keys) == expected, 'Duplicate/missing replay')
        for name in configs:
            rows = [r for r in records if r['configuration'] == name]
            median, p90 = np.percentile([r['elapsed_s'] for r in rows], [50, 90])
            saved = performance['configurations'][name]
            require(saved['calls'] == 16 and saved['median_s'] == float(median)
                    and saved['p90_s'] == float(p90), 'Timing recomputation mismatch: '+name)
            for field, key in [('candidate_score_max_abs', 'candidate_score_max_abs'),
                               ('selected_pose_max_abs', 'selected_pose_max_abs')]:
                require(saved[field] == max(r['agreement'][key] for r in rows),
                        'Equality error summary mismatch: '+name)
        require(performance['source_sha256'] == sha(archive.read('matched_eight.json')),
                'Statistics source SHA mismatch')
        for name, expected in benchmark['new_source_sha256'].items():
            require(sha(archive.read(name)) == expected, 'Executed source mismatch: '+name)
            require(sha((HERE/name).read_bytes()) == expected, 'Local source differs: '+name)
        require(local['server_local_statistics_exact']
                and all(local['used_new_source_hashes'].values()), 'Independent verification missing')
        require(live['status'] == 'complete' and not live['matching_process_alive'],
                'Benchmark process did not stop')
        require(primitive['status'] == 'PASS' and not primitive['errors']
                and primitive['scene']['n_cases'] == 115 and primitive['denoise']['n_cases'] == 20,
                'CUDA primitives did not pass')
        require(mesh['passed'] and not mesh['errors'] and len(mesh['cases']) == 44
                and all(c['passed'] for c in mesh['cases']) and mesh['pad_masks']['passed']
                and len(mesh['pad_masks']['rows']) == 36, 'CUDA Panda checks did not pass')
        require(lock['status'] == 'verified'
                and lock['code_sha256'] == config['frozen_runtime_lock_sha256']
                == benchmark['frozen_runtime_lock_sha256'], 'Original frozen code identity mismatch')
        require(config['checkpoint_sha256'] == benchmark['checkpoint_sha256']
                and not config['formal_experiment_modified']
                and not config['physical_evaluation_rerun'], 'Checkpoint/protocol identity mismatch')
        require(cli['number_of_outputs'] == 1 and not cli['physical_execution']
                and cli['diagnostics']['compact_patch']['top'] == 233, 'CLI acceptance missing')
        for c in cases:
            data = archive.read('fixtures/'+c+'/observation.npz')
            with np.load(io.BytesIO(data), allow_pickle=False) as observation:
                require(set(observation.files) >= {'cloud_world', 'camera_extrinsic'}, 'Bad fixture schema')
                count = len(observation['cloud_world'])
                require(all(r['n_cloud'] == count for r in records if r['case'] == c),
                        'Fixture point count mismatch: '+c)
        return dict(status='PASS', package_sha256=actual_sha, payload_files=len(files),
                    all_payload_sha256_verified=True, unsafe_paths_or_symlinks=0,
                    accepted_planner_calls=96, saved_observations=8,
                    timing_percentiles_independently_recomputed=True,
                    executed_source_hashes=len(benchmark['new_source_sha256']),
                    source_hashes_match=True, cuda_scene_cases=115, cuda_denoise_cases=20,
                    panda_mesh_cases=44, pad_mask_rows=36,
                    original_frozen_code_verified=True, checkpoint_verified=True,
                    benchmark_process_stopped=True, formal_experiment_modified=False,
                    physical_rerun=False)


if __name__ == '__main__':
    result = verify()
    (HERE/'DELIVERY_VERIFICATION.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))

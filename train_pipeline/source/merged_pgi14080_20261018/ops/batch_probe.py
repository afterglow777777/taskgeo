"""Disposable real-data CUDA batch admission; never save or reuse probe weights."""
from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.contract import (BATCH_CANDIDATES, LOSS_WEIGHTS, SHARED, read_json,
                               recipe_for_batch, require, sha, write_json)
from training.dataset import CompleteDataset, verify_pgi_profile
from training.frozen import load_frozen
from training.run_stage import model_kwargs, set_seed

FROZEN_RICH = ROOT.parent / 'taskgeo_rich_contact_full_20261004_01a101bd'
HEADROOM_BYTES = 2 * 1024 ** 3


def representative_indices(records, batch_size):
    """Keep original train-dataset indices and span each declared domain."""
    require(batch_size in BATCH_CANDIDATES and batch_size % 2 == 0, 'unauthorized batch')
    training = [row for row in records if row['split'] == 'train']
    selected = []
    for domain in ('grasp', 'fingertip'):
        ids = [i for i, row in enumerate(training) if row['mode'] == domain]
        count = batch_size // 2
        require(len(ids) >= count, 'not enough distinct real training rows: ' + domain)
        selected.extend(ids[(j * (len(ids) - 1)) // (count - 1)] for j in range(count))
    # Interleave the domains without changing the underlying dataset indices.
    half = batch_size // 2
    return [selected[j + offset] for j in range(half) for offset in (0, half)]


def probe(batch_size, result):
    import torch
    from torch.utils.data import default_collate

    require(torch.cuda.is_available(), 'actual CUDA required; no CPU fallback')
    index_path, config_path, lock_path = (ROOT / name for name in
                                        ('TRAIN_INDEX.json', 'E60_CONFIG.json', 'SOURCE_LOCK.json'))
    index, config = read_json(index_path), read_json(config_path)
    require(verify_pgi_profile(index) is not None, 'explicit PGI provenance profile required')
    require(config.get('geometry_sha256') == index['pgi_label_profile']['geometry_sha256'],
            'probe model/config geometry differs from PGI data')
    api = load_frozen(FROZEN_RICH, lock_path)
    parameters = {**SHARED, **recipe_for_batch(batch_size)['rich30'],
                  'loss_weights': LOSS_WEIGHTS, 'margin_scales': config['margin_scales']}
    require(parameters['seed'] == 20261004 and parameters['epochs'] == 30
            and parameters['warmup_epochs'] == 1.0 and parameters['min_lr_ratio'] == .01,
            'probe schedule differs from authorized training')
    rows = [row for row in index['records'] if row['split'] == 'train']
    ids = representative_indices(index['records'], batch_size)
    expected = dict(index['sources'])
    for i in ids:
        row = rows[i]
        for path, digest in ((row['file'], row['file_sha256']),
                             (row['view0_file'], row['view0_sha256']),
                             (row['rich']['path'], row['rich']['sha256'])):
            require(path not in expected or expected[path] == digest, 'conflicting probe source SHA')
            expected[path] = digest
        # Hash every selected actual NPZ/view0 (including selected rich NPZ),
        # while leaving the full immutable SQLite scan to formal precheck.
    selected_npz = {path for i in ids for path in
                    (rows[i]['file'], rows[i]['view0_file'])}
    selected_npz.update(rows[i]['rich']['path'] for i in ids if rows[i]['rich']['kind'] == 'npz')
    for path in selected_npz:
        require(sha(path) == expected[path], 'actual probe NPZ changed: ' + path)
    source_stats = {}
    for path, digest in expected.items():
        stat = Path(path).stat()
        source_stats[path] = dict(sha256=digest, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    result.update(index_sha256=sha(index_path), config_sha256=sha(config_path),
                  source_lock_sha256=sha(lock_path), imported_sources=api['source_hashes'],
                  batch_size=batch_size, peak_lr=parameters['backbone_lr'],
                  recipe=parameters, full_training_rows=len(rows), selected_dataset_indices=ids,
                  selected_rows=[dict(dataset_index=i, file=rows[i]['file'],
                                      sha256=rows[i]['file_sha256'], base_id=rows[i]['base_id'],
                                      mode=rows[i]['mode']) for i in ids],
                  selected_domain_counts={'grasp': batch_size // 2, 'fingertip': batch_size // 2},
                  npz_sha_verified=len(selected_npz), weights_saved=False,
                  probe_state_reused_for_training=False, evaluation_steps=0)
    dataset = None
    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        set_seed(torch, parameters['seed'])
        model = api['rich_model'].RichTaskGeoNet(**model_kwargs(config),
                                               margin_scales=config['margin_scales'])
        set_seed(torch, parameters['seed'])
        device = torch.device('cuda')
        model.to(device)
        model.train()
        dataset = CompleteDataset(index, api, config, split='train', rich=True,
                                  seed=parameters['seed'], source_stats=source_stats)
        dataset.set_epoch(0)
        cpu_batch = default_collate([dataset[i] for i in ids])
        require(cpu_batch['x'].shape == (batch_size, config['n_input'], 18),
                'representative batch tensor shape changed')
        result['batch_shapes'] = {key: list(value.shape) for key, value in cpu_batch.items()}
        optimizer = api['train_taskgeo_rich'].optimizer_for(model, 'R', parameters)
        steps = math.ceil(len(dataset) / batch_size)
        warmup = int(round(parameters['warmup_epochs'] * steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            api['train_select'].build_lr_lambda(warmup, steps * parameters['epochs'],
                                               parameters['min_lr_ratio'], 'cosine'))
        scaler = torch.cuda.amp.GradScaler(enabled=parameters['amp'], init_scale=1024.0)
        result.update(full_epoch_steps=steps, warmup_steps=warmup,
                      total_schedule_steps=steps * parameters['epochs'])
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial_free, total = torch.cuda.mem_get_info()
        result['memory_before'] = dict(free_bytes=initial_free, total_bytes=total)
        measurements = []
        for step in range(3):
            # Keep exactly the same real batch shape for all three disposable
            # updates; frozen optimizer_batch owns AMP/retries/clip/scheduler.
            batch = api['train_taskgeo_rich'].batch_to_device(cpu_batch, device)
            loss, parts, counts, retries = api['train_taskgeo_rich'].optimizer_batch(
                'R', model, batch, parameters, optimizer, scheduler, scaler, device,
                epoch=0, batch_idx=step)
            torch.cuda.synchronize()
            require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(v)) for v in parts.values()),
                    'nonfinite successful probe step')
            free, total = torch.cuda.mem_get_info()
            measurements.append(dict(step=step + 1, finite=True, loss=float(loss),
                parts={key: float(value) for key, value in parts.items()},
                coverage={key: int(value) for key, value in counts.items()}, amp_retries=int(retries),
                learning_rates=[group['lr'] for group in optimizer.param_groups],
                free_bytes=free, total_bytes=total))
            result['steps'] = measurements
            result['finite_steps'] = len(measurements)
            result['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            result['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
            del batch, loss, parts
        result['minimum_available_headroom_bytes'] = min(row['free_bytes'] for row in measurements)
        passed = result['minimum_available_headroom_bytes'] >= HEADROOM_BYTES
        result.update(status='PASSED' if passed else 'INSUFFICIENT_HEADROOM', passed=passed)
        return 0 if passed else 2
    finally:
        if dataset is not None:
            dataset.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', required=True, type=int, choices=BATCH_CANDIDATES)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    require(not args.output.exists(), 'probe output already exists; preserve it')
    started = time.perf_counter()
    result = dict(schema='merged_pgi_batch_probe_v1', status='FAILED', passed=False,
                  batch_size=args.batch_size, finite_steps=0, required_headroom_bytes=HEADROOM_BYTES,
                  weights_saved=False, probe_state_reused_for_training=False, evaluation_steps=0)
    try:
        code = probe(args.batch_size, result)
    except Exception as exc:
        torch = sys.modules.get('torch')
        oom_type = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', ())
        oom = isinstance(exc, oom_type) or (
            isinstance(exc, RuntimeError) and 'out of memory' in str(exc).lower()
            and 'cuda' in str(exc).lower())
        result.update(status='OOM' if oom else 'FAILED', passed=False,
                      error=repr(exc), traceback=traceback.format_exc())
        if torch is not None and torch.cuda.is_available():
            result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
        code = 2 if oom else 1
    result['elapsed_s'] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result, exclusive=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())

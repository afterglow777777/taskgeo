"""Grasp data for gripper_cheap: one base per process, same law as PGI, then freeze and label."""
import importlib.util
import json
import math
import os
import pathlib
import shutil
import subprocess
import time
import traceback

R = pathlib.Path(__file__).resolve().parents[1]
F = R / 'stages/full310_E60'
ME = R.parent / 'gripper_cheap_merged'
spec = importlib.util.spec_from_file_location('cheap_pipeline', R / 'ops/pipeline.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
TRAIN, VAL, BOUND = 310, 32, 768
TARGET = TRAIN + VAL
RETRIES = 2
data = R / 'data/train'
logs = R / 'logs'
EV = R / 'evidence'


def quota():
    limits = [len(os.sched_getaffinity(0))]
    p = pathlib.Path('/sys/fs/cgroup/cpu.max')
    if p.exists():
        a, b = p.read_text().split()
        if a != 'max':
            limits.append(int(a) / int(b))
    p = pathlib.Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    if p.exists() and int(p.read_text()) > 0:
        limits.append(int(p.read_text()) / int(p.with_name('cpu.cfs_period_us').read_text()))
    return max(1, math.floor(min(limits)))


def info(i):
    """A base counts only when both of its index files are complete."""
    try:
        pairs = json.loads((data / f'pairs_shard{i:03d}.json').read_text())
        json.loads((data / f'manifest_shard{i:03d}.json').read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    usable = [r for r in pairs['records'] if 'status' not in r]
    assert len(usable) == pairs['summary']['n_pairs'], 'Exported pair count differs from index'
    return dict(pairs=len(usable), accepted=bool(usable), failures=pairs['summary'].get('failures', []),
                cpu_s=pairs['summary'].get('cpu_seconds'))


def quarantine(i):
    """Move partial output of a crashed base aside so the index stays exact."""
    q = R / 'quarantine' / f'{i:03d}'
    q.mkdir(parents=True, exist_ok=True)
    for p in (data / 'pairs').glob(f'base_{50000 + i:05d}_*'):
        shutil.move(str(p), str(q / p.name))


def generate():
    workers = int(os.environ.get('GEN_WORKERS', quota()))
    (data / 'pairs').mkdir(parents=True, exist_ok=True)
    logs.mkdir(exist_ok=True)
    EV.mkdir(exist_ok=True)
    done, crashed, live, handles, attempts = {}, {}, {}, {}, {}
    for i in range(BOUND):
        v = info(i)
        if v:
            done[i] = v
        else:
            quarantine(i)  # A previous run stopped inside this base.
    next_id = (max(done) + 1) if done else 0
    redo = [i for i in range(next_id) if i not in done]
    start = time.time()
    last = 0
    while True:
        accepted = sum(v['accepted'] for v in done.values())
        while len(live) < workers and accepted + len(live) < TARGET:
            if redo:
                i = redo.pop(0)
            else:
                i = next_id
                next_id += 1
                assert i < BOUND, 'Too many rejected candidates; stop for diagnosis'
            cmd = old.gen_cmd(data, BOUND, 50000, i, BOUND)
            h = (logs / f'base{50000 + i:05d}.log').open('ab', buffering=0)
            live[i] = subprocess.Popen(cmd, cwd=R, env=old.ENV, stdout=h, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL)
            handles[i] = h
        for i, p in list(live.items()):
            code = p.poll()
            if code is None:
                continue
            handles.pop(i).close()
            del live[i]
            v = info(i)
            if v:
                done[i] = v
                continue
            attempts[i] = attempts.get(i, 0) + 1
            quarantine(i)
            for name in (f'pairs_shard{i:03d}.json', f'manifest_shard{i:03d}.json'):
                if (data / name).exists():
                    (data / name).unlink()
            if attempts[i] <= RETRIES:
                redo.append(i)
            else:
                crashed[i] = dict(exit=code, attempts=attempts[i])
        if time.time() - last >= 30 or not live:
            last = time.time()
            accepted = sum(v['accepted'] for v in done.values())
            pairs = sum(v['pairs'] for v in done.values())
            elapsed = time.time() - start
            old.write(EV / 'grasp_generation_status.json', dict(
                stage='grasp_generation', updated=time.time(), workers=workers, accepted=accepted, target=TARGET,
                rejected=sum(not v['accepted'] for v in done.values()), running=len(live), crashed=crashed,
                pairs=pairs, elapsed_s=elapsed, eta_h=(TARGET - accepted) * elapsed / max(accepted, 1) / 3600))
        if not live and not redo and accepted >= TARGET:
            break
        time.sleep(5)
    old.write(EV / 'grasp_generation_receipt.json', dict(
        accepted=accepted, done={str(k): v for k, v in done.items()}, crashed=crashed,
        gen_cmd=old.gen_cmd(data, BOUND, 50000, 0, BOUND)))
    old.run([old.PY, '-B', str(R / 'generator/merge_shards.py'), '--dir', str(data)], logs / 'merge.log')


def freeze():
    (F / 'data').mkdir(parents=True, exist_ok=True)
    (F / 'evidence').mkdir(exist_ok=True)
    (F / 'logs').mkdir(exist_ok=True)
    link = F / 'data/train'
    if not link.exists():
        link.symlink_to(data, target_is_directory=True)
    records, files, v0, base_of, bases = old.index_data(link)
    bases = sorted(bases)
    assert len(bases) >= TARGET, 'Need 310 train plus 32 heldout bases'
    train_bases, held_bases = bases[:TRAIN], bases[TRAIN:TARGET]
    a, b = set(train_bases), set(held_bases)
    train = [p for p in files if base_of[p] in a]
    held = [p for p in files if base_of[p] in b]
    old.write(F / 'data/index.json', dict(train=train, heldout=held, view0=v0, base_of=base_of,
                                          train_bases=train_bases, heldout_bases=held_bases,
                                          unused_generated_bases=bases[TARGET:]))
    old.write(ME / 'BASE_SPLITS.json', dict(train=train_bases, val=held_bases))
    old.freeze_manifest(link, train + held, F / 'data/freeze_manifest.json')
    t = time.time()
    old.labels(link, train + held, v0, records, F / 'data/freeze_manifest.json', F / 'data/labels.sqlite',
               F / 'evidence/rich_label_coverage.json', quota())
    old.write(EV / 'grasp_stage_complete.json', dict(train_pairs=len(train), heldout_pairs=len(held),
                                                     label_hours=(time.time() - t) / 3600, finished=time.time()))


if __name__ == '__main__':
    try:
        if not (R / 'data/train/pairs.json').exists():
            generate()
        if not (EV / 'grasp_stage_complete.json').exists():
            freeze()
    except BaseException:
        old.write(EV / 'grasp_stage_failure.json', dict(error=traceback.format_exc(), time=time.time()))
        raise

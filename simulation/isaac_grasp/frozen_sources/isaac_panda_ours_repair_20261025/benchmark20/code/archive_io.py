"""Archive only closed outputs; release them only after a verified local-copy ACK."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
from pathlib import PureWindowsPath
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time

Q = Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025/benchmark20')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as s:
        for b in iter(lambda: s.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(d, indent=2) + '\n'); tmp.replace(p)


def pack_episode(row):
    jid = row['id']; base = (Q / 'results' / jid).resolve()
    assert base.is_relative_to((Q / 'results').resolve())
    assert base == Path(row['output']).resolve().parent
    safe = jid.replace('/', '_')
    outbox = Q / 'outbox'; outbox.mkdir(exist_ok=True)
    archive = outbox / f'{safe}.tar.gz'; ready = archive.with_suffix('.json')
    if ready.exists():
        return
    shared = (Q / 'shared' / row['scene']).resolve()
    assert shared.is_relative_to((Q / 'shared').resolve())
    files = sorted([p for p in base.rglob('*') if p.is_file()] +
                   [p for p in shared.glob('observation.*') if p.is_file()] +
                   list((Q / 'logs').glob(f'{safe}_try*.log')))
    assert all(p.resolve().is_relative_to(Q.resolve()) and not p.is_symlink() for p in files)
    manifest = {str(p.relative_to(Q)): dict(sha256=sha(p), bytes=p.stat().st_size) for p in files}
    payload = dict(job_id=jid, chosen_output=row['output'], status=row['status'],
                   plan_sha256=sha(Q / 'evidence/plan.json'), files=manifest)
    temp = archive.with_suffix('.partial')
    with tarfile.open(temp, 'w:gz', compresslevel=1) as tar:
        data = json.dumps(payload, indent=2).encode()
        info = tarfile.TarInfo('archive_manifest.json'); info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for p in files:
            tar.add(p, arcname=str(p.relative_to(Q)), recursive=False)
    temp.replace(archive)
    save(ready, dict(job_id=jid, archive=str(archive), sha256=sha(archive), bytes=archive.stat().st_size,
                     files=len(files), status=row['status'], chosen_output=row['output'], created=time.time()))


def acknowledge(d):
    jid = d['job_id']; safe = jid.replace('/', '_')
    archive = Q / 'outbox' / f'{safe}.tar.gz'
    assert archive.resolve().is_relative_to((Q / 'outbox').resolve())
    index_path = Q / 'evidence/archive_index' / f'{safe}.json'
    if not archive.exists() and index_path.exists():
        prior = json.loads(index_path.read_text())
        assert prior['sha256'] == d['sha256']
        archive.with_suffix('.json').unlink(missing_ok=True)
        return prior
    ready = archive.with_suffix('.json')
    meta = json.loads(ready.read_text())
    assert d['sha256'] == meta['sha256'] == sha(archive)
    with tarfile.open(archive, 'r:gz') as tar:
        payload = json.load(tar.extractfile('archive_manifest.json'))
    assert payload['job_id'] == jid
    assert payload['plan_sha256'] == d['plan_sha256'] == sha(Q / 'evidence/plan.json')
    storage = json.loads((Q / 'evidence/plan.json').read_text())['storage']
    assert PureWindowsPath(d['local_archive']).is_relative_to(PureWindowsPath(storage['local_root']))
    base = (Q / 'results' / jid).resolve()
    assert base.is_relative_to((Q / 'results').resolve())
    assert base == Path(meta['chosen_output']).resolve().parent
    # Refuse release if any archived raw file changed after packing.
    for name, receipt in payload['files'].items():
        p = (Q / name).resolve()
        assert p.is_relative_to(Q.resolve()), name
        if not p.exists() and index_path.exists() and (p.is_relative_to(base) or p.parent == Q / 'logs'):
            prior = json.loads(index_path.read_text())
            assert prior['sha256'] == d['sha256'] and prior['local_archive'] == d['local_archive']
            continue
        assert sha(p) == receipt['sha256'], name
    keep = {}
    for trydir in base.iterdir():
        if trydir.is_dir():
            for name in ['paired_episode.json', 'runtime_install.json', 'initial_state.json', 'FAILED.json']:
                p = trydir / name
                if p.exists():
                    keep[p.relative_to(base)] = p.read_bytes()
    # A manifest-backed, verified local copy is durable before any raw release.
    index = dict(meta, local_archive=d['local_archive'], local_verified=d['verified_at'],
                 release_status='in_progress', all_members_verified=True)
    save(index_path, index)
    # Leave small receipts in place so controller readers never see a missing result.
    for p in base.rglob('*'):
        if p.is_file() and p.relative_to(base) not in keep:
            assert p.resolve().is_relative_to(base)
            p.unlink()
    for p in sorted(base.rglob('*'), key=lambda x: len(x.parts), reverse=True):
        if p.is_dir():
            try:
                p.rmdir()
            except OSError:
                pass
    for name in payload['files']:
        p = (Q / name).resolve()
        if p.parent == Q / 'logs':
            p.unlink(missing_ok=True)
    index.update(release_status='complete', remote_release=time.time())
    save(index_path, index)
    save(base / 'offloaded.json', index)
    archive.unlink(); ready.unlink()
    return index


if __name__ == '__main__':
    print(json.dumps(acknowledge(json.load(sys.stdin))))

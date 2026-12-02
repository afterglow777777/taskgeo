"""Prepare an isolated, frozen 160-scene / nine-method queue; never start it."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import time

R = Path(f'{_ARTIFACT_ROOT}/isaac_panda_ours_repair_20261025')
Q = R / 'benchmark20'
B = R.parent / 'multi_dataset_benchmark_20261024'
T = R.parent / 'evaluation_takeover_20261023'
METHODS = ['ours', 'neugraspnet', 'equigiga', 'vgn', 'economicgrasp', 'icgnet',
           'contact_graspnet', 'graspnet', 'graspgen']
DATASETS = ['giga', 'egad', 'gso', 'graspnet']
LAYOUTS = ['packed', 'pile']
ISAAC = f'{_ARTIFACT_ROOT}/env_isaaclab/bin/python'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as s:
        for b in iter(lambda: s.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n')


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def main():
    assert not (Q / 'evidence/plan.json').exists(), 'existing plan must not be overwritten'
    lock = json.loads((R / 'evidence/original_isaac_rules_lock.json').read_text())
    for path, digest in lock['original_sources'].items():
        assert sha(path) == digest, path
    for d in ['code', 'logs', 'results', 'services', 'shared', 'evidence', 'config/methods']:
        (Q / d).mkdir(parents=True, exist_ok=True)
    shutil.copy2(R / 'evidence/original_isaac_rules_lock.json', Q / 'evidence/original_isaac_rules_lock.json')
    # This is byte-identical to the accepted prelim400 executor construction.
    text = (R / 'code/executor_paired.py').read_text()
    text = replace_once(text, 'PHYSICS_DT_S = 0.01', 'PHYSICS_DT_S = 0.0025\nHELD_BILATERAL_STEPS = 320')
    text = replace_once(text, 'recent = deque(maxlen=100)', 'recent = deque(maxlen=400)')
    (Q / 'code/executor400.py').write_text(text)
    original = next((R / 'prelim400/results').rglob('executor400.py'))
    assert sha(original) == sha(Q / 'code/executor400.py'), 'executor differs from accepted first-grasp executor'
    # Preserve one second of settling/capture at 400 Hz rather than 100 old steps.
    sensor = (R / 'runtime/single_depth_sensor.py').read_text()
    sensor = replace_once(sensor, 'PROTOCOL = "isaac_panda_view60_single_v1"',
                          'PROTOCOL = "isaac_panda_normal30_single_400hz_v1"')
    sensor = replace_once(sensor, 'PHYSICS_STEPS = 100', 'PHYSICS_STEPS = 400')
    sensor = replace_once(sensor, 'np.isclose(dt, .01, atol=1e-10)', 'np.isclose(dt, .0025, atol=1e-10)')
    sensor = sensor.replace('declared 100 Hz physics', 'declared 400 Hz physics')
    (Q / 'code/single_depth_sensor.py').write_text(sensor)
    obs = (R / 'runtime/realchain_observation_single.py').read_text()
    obs = replace_once(obs, 'np.isclose(dt, .01, atol=1e-10)', 'np.isclose(dt, .0025, atol=1e-10)')
    obs = obs.replace('requires 100 Hz physics', 'requires 400 Hz physics')
    (Q / 'code/realchain_observation_single.py').write_text(obs)
    key = Q / 'rpc.authkey'
    if not key.exists():
        key.write_bytes(os.urandom(32)); key.chmod(0o600)
    scenes = []
    for dataset in DATASETS:
        for layout in LAYOUTS:
            seed = int.from_bytes(hashlib.sha256(f'isaac20:20261025:{dataset}:{layout}'.encode()).digest()[:8], 'little')
            # Exclude the 000--002 diagnosis cohort. Selection never reads a method result.
            indices = random.Random(seed).sample(range(3, 100), 20)
            for ordinal, index in enumerate(indices):
                src = B / 'scene_bank/snapshots' / dataset / layout / f'scene_{index:03d}.json'
                d = json.loads(src.read_text())
                assert (d['dataset'], d['layout'], d['scene_index']) == (dataset, layout, index)
                assert len(d['objects']) == 5 and d['settle']['status'] == 'passed'
                dest = Q / 'snapshots' / dataset / layout / src.name
                dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dest)
                shutil.copy2(str(src) + '.sha256', str(dest) + '.sha256')
                scenes.append(dict(scene=f'{dataset}/{layout}/{index:03d}', dataset=dataset, layout=layout,
                                   index=index, ordinal=ordinal, snapshot=str(dest), snapshot_sha256=sha(dest),
                                   source_snapshot=str(src), composition_seed=d['seed_inputs'],
                                   objects=[dict(object_id=x['object_id'], prepared_dataset=x['prepared_dataset'],
                                                 asset_sha256=x['asset_sha256']) for x in d['objects']]))
    save(Q / 'evidence/scene_manifest.json', scenes)
    for method in METHODS[2:]:
        reg = json.loads((B / 'config/methods' / f'{method}.json').read_text())
        save(Q / 'config/methods' / f'{method}.json', reg)
    neu = dict(method='neugraspnet', startup_timeout_s=300, command=[
        str(T / 'envs/neu001/bin/python'), str(Q / 'code/neu_worker.py'), '--method', 'neugraspnet',
        '--port', '{port}', '--authkey-file', '{authkey_file}', '--legacy-adapter',
        str(T / 'baseline_adapter/server.py'), '--source-root', str(T / 'build_sources/neu/protocol'),
        '--checkpoint', str(T / 'public_weight_neu_checkpoint_003/neugraspnet_pile_efficient.pt'),
        '--out', str(T / 'baseline_adapter/services/isaac20_20261025/neugraspnet')], env={})
    save(Q / 'config/methods/neugraspnet.json', neu)
    ours = dict(method='ours', startup_timeout_s=600, command=[ISAAC, '-B', str(R / 'code/ours_repaired.py'),
        '--port', '{port}', '--authkey-file', '{authkey_file}', '--out', str(Q / 'services/ours')], env={})
    save(Q / 'config/methods/ours.json', ours)
    jobs = [dict(id=m + '/' + s['scene'], method=m, **s,
                 phase=0 if s['dataset'] == 'egad' and s['ordinal'] == 0 else 1)
            for s in scenes for m in METHODS]
    # Lock every implementation file actually reused by the runner/services.
    paths = list((R / 'code').glob('*.py')) + list((R / 'v2').glob('*.py')) + list((R / 'runtime').glob('*.py'))
    paths += list((B / 'planners').rglob('*.py')) + list((B / 'runtime').glob('*.py'))
    paths += list((T / 'baseline_adapter').glob('*.py')) + list((Q / 'code').glob('*.py'))
    paths += list((Q / 'config/methods').glob('*.json'))
    source_lock = {str(p): sha(p) for p in sorted(set(paths))}
    save(Q / 'evidence/source_lock.json', source_lock)
    for method in METHODS:
        reg = json.loads((Q / 'config/methods' / f'{method}.json').read_text())
        command = reg['command']
        assert Path(command[0]).is_file(), command[0]
        for flag in ['--checkpoint', '--pile-checkpoint', '--packed-checkpoint', '--source-root', '--config']:
            if flag in command:
                assert Path(command[command.index(flag) + 1]).exists(), command
    plan = dict(experiment='isaac_panda_original_rules_20scenes_v1', created=time.time(),
                methods=METHODS, datasets=DATASETS, layouts=LAYOUTS, scenes_per_cell=20,
                unique_scenes=len(scenes), scene_evaluations=len(jobs), initial_objects=5,
                camera_angle_from_normal_deg=30, camera_elevation_above_table_deg=60,
                camera_policy='Retain existing free_hand_world CAM_EYE and CAM_TARGET; verify optical axis angle numerically.',
                physics_hz=400, control_hz=20, observation_settle_s=1,
                rules=lock['rules'], actuation=lock['common_actuation'], native_top_k=60,
                model_seed=20261025, failure_stop=3, success_resets_failure_streak=True,
                no_candidate_consumes_decision=True, no_candidate_counts_as_physical_grasp=False,
                model_or_infrastructure_errors_invalidate=True, max_decisions=15,
                no_training=True, candidate_pose_adjustment=False, selection='native order then first common-gate survivor',
                input='same single RGB-D frame; each method retains native preprocessing and trained checkpoint',
                first_observation='byte-identical cache, fresh-world after-capture pose verified for every method',
                source_lock_sha256=sha(Q / 'evidence/source_lock.json'),
                scene_manifest_sha256=sha(Q / 'evidence/scene_manifest.json'),
                adapter_stage='18 committed episodes: EGAD first selected packed and pile scene for all 9 methods; structural acceptance only, never gated by success rate',
                metrics=dict(FGSR='first decision success / valid scenes; absent/gate-rejected proposal counts as unsuccessful',
                             GSR='successful physical attempts / physical attempts, with separate planning-decision counts',
                             DR='objects cleared / (5 * valid scenes)',
                             complete_scene='fully cleared scenes / valid scenes'), jobs=jobs)
    assert len(scenes) == 160 and len(jobs) == 1440 and sum(j['phase'] == 0 for j in jobs) == 18
    save(Q / 'evidence/plan.json', plan)
    print(json.dumps(dict(scenes=160, jobs=1440, methods=METHODS, source_files=len(source_lock),
                          plan_sha256=sha(Q / 'evidence/plan.json'))))


if __name__ == '__main__':
    main()

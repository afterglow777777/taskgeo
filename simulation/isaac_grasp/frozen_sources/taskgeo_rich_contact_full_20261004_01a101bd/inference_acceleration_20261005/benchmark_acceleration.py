# -*- coding: utf-8 -*-
"""Matched frozen-cloud engineering benchmark, without physics or IPC.

Every timing encloses the complete planner call, its original diagnostics and
CUDA completion. Each configuration independently proposes/ranks/vetoes.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURES = ROOT/'analysis_visualization_20261005'
for folder in (ROOT, ROOT/'backend', ROOT/'backend/repo', HERE):
    sys.path.insert(0, str(folder))


CONFIGS = {
    'original_b16': dict(kind='original', batch=16),
    'original_b32': dict(kind='original', batch=32),
    'original_b64': dict(kind='original', batch=64),
    'lean_cpu_b64': dict(kind='accelerated', batch=64),
    'gpu_contact_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True),
    'gpu_infer_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True, infer_gpu=True),
    'gpu_denoise_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True,
                            infer_gpu=True, denoise_gpu=True),
    'gpu_all_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True, infer_gpu=True,
                       denoise_gpu=True, windows_gpu=True, candidates_gpu=True, veto_gpu=True,
                       spacing_gpu=True, visibility_gpu=True, completion_gpu=True, occlusion_gpu=True),
    'gpu_all_wide_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True, infer_gpu=True,
                       denoise_gpu=True, windows_gpu=True, candidates_gpu=True, veto_gpu=True,
                       spacing_gpu=True, visibility_gpu=True, completion_gpu=True, occlusion_gpu=True,
                       candidate_pose_chunk=1024, wide_knn=True),
    'gpu_all_wide_b32': dict(kind='accelerated', batch=32, scene_gpu=True, post_gpu=True, infer_gpu=True,
                       denoise_gpu=True, windows_gpu=True, candidates_gpu=True, veto_gpu=True,
                       spacing_gpu=True, visibility_gpu=True, completion_gpu=True, occlusion_gpu=True,
                       candidate_pose_chunk=1024, wide_knn=True),
    'gpu_hybrid_b64': dict(kind='accelerated', batch=64, scene_gpu=True, post_gpu=True, infer_gpu=True,
                       denoise_gpu=True, windows_gpu=True, visibility_gpu=True, wide_knn=True),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if hasattr(value, 'tolist'):
        return clean(value.tolist())
    if isinstance(value, float) and not (-float('inf') < value < float('inf')):
        return None
    return value


def write(path, value):
    text = json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def compare(reference, current):
    import numpy as np
    ga, sa, _, da = reference['output']
    gb, sb, _, db = current['output']
    a, b = da.get('candidates', []), db.get('candidates', [])
    ids = [x['proposal_id'] for x in a] == [x['proposal_id'] for x in b]
    discrete = [(x['valid'], x['tier'], x['rejection_reasons']) for x in a] == [
                (x['valid'], x['tier'], x['rejection_reasons']) for x in b]
    score_error = max([abs(x['score']-y['score']) for x,y in zip(a,b)] or [0.]) if len(a)==len(b) else float('inf')
    order_a = sorted([x['proposal_id'] for x in a if x['valid']], key=lambda i: -next(x['score'] for x in a if x['proposal_id']==i))
    order_b = sorted([x['proposal_id'] for x in b if x['valid']], key=lambda i: -next(x['score'] for x in b if x['proposal_id']==i))
    pick = da.get('compact_patch', {}).get('top') == db.get('compact_patch', {}).get('top')
    count_equal = da.get('counts') == db.get('counts')
    pose_error = 0. if len(ga)==len(gb)==0 else float('inf')
    if len(ga)==len(gb) and len(ga):
        pose_error = max(max(float(np.max(np.abs(x.pose.rotation.as_matrix()-y.pose.rotation.as_matrix()))),
                             float(np.max(np.abs(x.pose.translation-y.pose.translation))),
                             abs(float(x.width-y.width))) for x,y in zip(ga,gb))
    data_error, finite_masks = {}, True
    if len(reference['rows']) == len(current['rows']):
        for arow, brow in zip(reference['rows'], current['rows']):
            if ('invalid' in arow) != ('invalid' in brow):
                finite_masks = False
                continue
            if 'invalid' in arow:
                continue
            for field in ('raw', 'corrected', 'keep_prob', 'contact_weight'):
                X, Y = np.asarray(arow[field]), np.asarray(brow[field])
                error = float(np.max(np.abs(X-Y))) if X.shape==Y.shape and X.size else (0. if X.shape==Y.shape else float('inf'))
                data_error[field] = max(data_error.get(field, 0.), error)
            for field in ('contacts','jaw_normals'):
                X, Y = np.asarray(arow['res'][field]), np.asarray(brow['res'][field])
                equal_finite = np.array_equal(np.isfinite(X), np.isfinite(Y))
                finite_masks &= equal_finite
                if equal_finite and np.any(np.isfinite(X)):
                    if field == 'jaw_normals':
                        error = float(np.nanmax(np.minimum(np.linalg.norm(X-Y,axis=-1), np.linalg.norm(X+Y,axis=-1))))
                    else:
                        error = float(np.max(np.abs(X[np.isfinite(X)]-Y[np.isfinite(Y)])))
                    data_error[field] = max(data_error.get(field,0.), error)
    passed = ids and discrete and pick and count_equal and order_a==order_b and score_error <= 2e-6 and pose_error <= 1e-10 and finite_masks
    return dict(passed=passed, candidate_ids_order_exact=ids, valid_tier_reasons_exact=discrete,
                all_candidate_rank_exact=order_a==order_b, selected_id_exact=pick,
                consumption_counts_exact=count_equal, finite_masks_exact=finite_masks,
                candidate_score_max_abs=score_error, selected_pose_max_abs=pose_error,
                intermediate_max_abs=data_error, reference_counts=da.get('counts') if not count_equal else None,
                changed_counts=db.get('counts') if not count_equal else None)


def run(args):
    import numpy as np
    import torch
    from rich_planner import ConnectedPlanner
    from accelerated_planner import AcceleratedPlanner
    import main_runtime
    require(torch.cuda.is_available(), 'CUDA is required, CPU fallback is not a GPU test')
    main_identity = main_runtime.verify()
    subprocess.run([sys.executable, '-B', str(ROOT/'lock_runtime_repair1.py'), '--verify'], check=True, capture_output=True)
    subprocess.run([sys.executable, '-B', str(ROOT/'planner_dependencies.py'), '--verify'], check=True, capture_output=True)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    selection = json.loads((FIXTURES/'paired_snapshot.json').read_text())
    source_lock = json.loads((ROOT/'runtime_source_lock.json').read_text())
    require(sha(ROOT/'runtime_source_lock.json') == selection['runtime_lock_sha256'], 'Frozen source lock changed')
    ckpt = ROOT/source_lock['checkpoint_paths']['R']
    require(sha(ckpt)==source_lock['checkpoint_sha256']['R'], 'Frozen checkpoint changed')
    class Original(ConnectedPlanner):
        def _final(self, rows, variant):
            out = super()._final(rows,variant)
            if variant == self.method:
                self.primary_scores = out
            return out
    original = Original('R', checkpoint=str(ckpt), model_batch=16)
    engines = {}
    for name in args.configs:
        config = dict(CONFIGS[name])
        kind, batch = config.pop('kind'), config.pop('batch')
        if kind == 'original':
            engine = Original.__new__(Original)
            engine.__dict__.update(original.__dict__)
            engine.model_batch = batch
        else:
            engine = AcceleratedPlanner.__new__(AcceleratedPlanner)
            engine.__dict__.update(original.__dict__)
            engine.model_batch = batch
            engine.device = original.scorer.predictor.device
            engine.switches = dict(scene_gpu=False,post_gpu=False,infer_gpu=False,windows_gpu=False,
                denoise_gpu=False,candidates_gpu=False,veto_gpu=False,spacing_gpu=False,
                visibility_gpu=False,completion_gpu=False,occlusion_gpu=False,
                wide_knn=False,candidate_pose_chunk=64)
            engine.switches.update(config)
        engines[name] = engine
    report = dict(schema='frozen_r_gpu_acceleration_v1', status='running', started=time.time(),
                  configuration=args.configs, config_definitions={n:CONFIGS[n] for n in args.configs},
                  device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  original_runtime_identity_sha=main_identity, checkpoint_sha256=sha(ckpt),
                  frozen_runtime_lock_sha256=sha(ROOT/'runtime_source_lock.json'),
                  original_lock_batch=source_lock['model_batch'], measurement_cpu_torch_threads=4,
                  memory_fraction=args.memory_fraction, repetitions=args.repetitions,
                  cases=args.cases, timings_include='complete planner + original alternative diagnostic + CUDA synchronize; saved-cloud loading/model loading excluded',
                  load_caveat='interleaved same-process engineering benchmark on a shared server; no physical rerun, no controlled historical speed claim',
                  new_source_sha256={p.name:sha(p) for p in HERE.glob('*.py')}, records=[])
    write(HERE/(args.output+'.json'),report)
    def timed(engine, cloud, camera):
        import gpu_postprocess, gpu_pregrasp
        before_post = dict(gpu_postprocess.backend_counts)
        before_veto = dict(gpu_pregrasp.backend_counts)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        free_before, total = torch.cuda.mem_get_info()
        t = time.perf_counter()
        with torch.inference_mode():
            output = engine.plan_from_points(cloud, camera_extrinsic=camera)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-t
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        counters = dict(postprocess={k:v-before_post[k] for k,v in gpu_postprocess.backend_counts.items()},
                        pregrasp={k:v-before_veto[k] for k,v in gpu_pregrasp.backend_counts.items()})
        if getattr(engine,'switches',{}).get('candidates_gpu'):
            import gpu_candidates
            counters['sampler'] = dict(getattr(gpu_candidates,'last_stats',{}))
        return dict(output=output, rows=copy.deepcopy(engine.last_rows), elapsed_s=elapsed, backend_counts=counters,
                    peak_allocated_gib=peak_alloc/2**30,peak_reserved_gib=peak_reserved/2**30,
                    free_before_gib=free_before/2**30)
    # Warm one complete original call; checkpoint/model are shared by all engines.
    first_case = selection['cases'][0]
    with np.load(FIXTURES/first_case['path']/'observation.npz') as data:
        cloud,camera = data['cloud_world'].copy(),data['camera_extrinsic'].copy()
    timed(original,cloud,camera)
    # Warm each engineering implementation before collecting steady-state timings.
    warm_reference=timed(original,cloud,camera)
    for name,engine in engines.items():
        warm=timed(engine,cloud,camera)
        require(compare(warm_reference,warm)['passed'], 'Warmup output agreement failed: '+name)
    for case_index, case in enumerate(selection['cases'][:args.cases]):
        with np.load(FIXTURES/case['path']/'observation.npz') as data:
            cloud,camera = data['cloud_world'].copy(),data['camera_extrinsic'].copy()
        reference = timed(original,cloud,camera)
        # The saved original R records are independently checked before testing changes.
        trial=case['first_trials']['R']
        old=trial['planner_diagnostics']
        require(reference['output'][3]['compact_patch']['top']==old['compact_patch']['top'], 'Original selected ID does not match saved R')
        require([x['proposal_id'] for x in reference['output'][3]['candidates']]==[x['proposal_id'] for x in old['candidates']], 'Original candidate IDs changed')
        require(max(abs(x['score']-y['score']) for x,y in zip(reference['output'][3]['candidates'],old['candidates']))<=2e-6,'Original scores do not match saved R')
        for repeat in range(args.repetitions):
            names=list(args.configs)
            offset=(case_index+repeat)%len(names)
            names=names[offset:]+names[:offset]
            if repeat%2:
                names.reverse()
            for name in names:
                report['current']=dict(case=case['case_id'], configuration=name, repeat=repeat, updated=time.time())
                write(HERE/(args.output+'.json'),report)
                result=timed(engines[name],cloud,camera)
                agreement=compare(reference,result)
                diag=result['output'][3]
                record=dict(case=case['case_id'],configuration=name,repeat=repeat,elapsed_s=result['elapsed_s'],
                    native_primary_s=result['output'][2],module_s=diag['times'],agreement=agreement,
                    peak_allocated_gib=result['peak_allocated_gib'],peak_reserved_gib=result['peak_reserved_gib'],
                    free_before_gib=result['free_before_gib'],n_cloud=len(cloud),n_candidates=len(diag['candidates']),
                    selected_proposal_id=diag['compact_patch']['top'],counts=diag['counts'],
                    denoise_gpu_stats=diag.get('denoise_gpu_stats',{}),backend_counts=result['backend_counts'])
                report['records'].append(record)
                write(HERE/(args.output+'.json'),report)
                print(json.dumps(clean(record),ensure_ascii=False),flush=True)
                require(agreement['passed'], 'Output agreement failed: '+case['case_id']+'/'+name)
    require(sha(ROOT/'runtime_source_lock.json')==report['frozen_runtime_lock_sha256'], 'Frozen source lock changed during replay')
    subprocess.run([sys.executable,'-B',str(ROOT/'lock_runtime_repair1.py'),'--verify'],check=True,capture_output=True)
    report['status']='complete'
    report['completed']=time.time()
    write(HERE/(args.output+'.json'),report)
    print(json.dumps(dict(status='complete',records=len(report['records']),output=args.output)),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--configs',nargs='+',choices=list(CONFIGS),default=list(CONFIGS))
    ap.add_argument('--cases',type=int,default=1)
    ap.add_argument('--repetitions',type=int,default=1)
    ap.add_argument('--output',default='probe')
    ap.add_argument('--memory-fraction',type=float,default=.4)
    args=ap.parse_args()
    try:
        run(args)
    except BaseException as exc:
        path=HERE/(args.output+'.json')
        saved=json.loads(path.read_text()) if path.exists() else dict(records=[])
        saved.update(status='failed',error=str(exc),traceback=traceback.format_exc(),failed=time.time())
        write(path,saved)
        traceback.print_exc()
        sys.exit(1)

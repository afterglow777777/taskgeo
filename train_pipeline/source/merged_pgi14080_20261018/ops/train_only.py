"""Wait for new data, admit a large batch, train exactly 30 epochs, stop."""
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from training.contract import (BATCH_CANDIDATES, read_json, sha, write_json, make_plan, validate_plan)
from ops.generate_full_cpu import group_usage, quota

ROOT=Path(__file__).resolve().parents[1]
PY=sys.executable
FROZEN=ROOT.parent/'taskgeo_rich_contact_full_20261004_01a101bd'
METER=ROOT.parent/'taskgeo_multitask_contact_demo_20261008_01a101bd/runtime/cost_meter.py'
LEDGER=ROOT.parent/'cost_ledger.jsonl'


def state(status,**values):
    write_json(ROOT/'TRAINING_STATUS.json',dict(status=status,updated_unix=time.time(),
               evaluation_run=False,**values))


def measured(args,tag,kind,log):
    command=[PY,'-B',str(METER),'run','--tag',tag,'--kind',kind,'--ledger',str(LEDGER),
             '--',PY,'-B','-u',*map(str,args)]
    with Path(log).open('xb') as stream:
        return subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT).returncode


def wait_for_data():
    while not (ROOT/'GENERATION_COMPLETE.json').exists():
        if (ROOT/'GENERATION_FAILED_FULLCPU.json').exists():raise RuntimeError('PGI generation failed; training forbidden')
        if not (ROOT/'GENERATION_STATUS.json').exists():raise RuntimeError('No active generation receipt')
        receipt=read_json(ROOT/'GENERATION_STATUS.json')
        if receipt.get('updated_unix',0)<time.time()-180:raise RuntimeError('Generation controller heartbeat is stale')
        state('WAITING_FOR_GENERATION',generation=receipt)
        time.sleep(30)
    assert read_json(ROOT/'GENERATION_COMPLETE.json')['status']=='COMPLETE'


def competing_work():
    old=ROOT.parent/'taskgeo_push_press_physics_20261008_01a101bd/paradigm_aligned_20261014'
    grasp=old.parent/'grasp_results_curve_20261011/unified_r30c_v1'
    found=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
        try:
            if (proc/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':continue
            command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if (str(old) in command or str(grasp) in command or
                ((proc/'cwd').resolve()==old and 'control/unified_chain.py' in command)):
                found.append(dict(pid=int(proc.name),command=command[:600]))
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    return found


def wait_for_gpu():
    cpu_total=quota();previous_cpu=group_usage();previous_time=time.monotonic();idle=0
    while True:
        time.sleep(5 if idle else 15)
        current_cpu=group_usage();current_time=time.monotonic()
        used=max(0,(current_cpu-previous_cpu)/(current_time-previous_time))
        previous_cpu,previous_time=current_cpu,current_time
        # Free memory alone does not show whether another job owns the GPU.
        text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total,utilization.gpu',
                 '--format=csv,noheader,nounits'],text=True).strip().splitlines()
        assert len(text)==1,'This run was prepared for one GPU'
        free,total,utilization=(int(x.strip()) for x in text[0].split(','))
        other=competing_work()
        available=free>=24576 and utilization<=5 and used<=cpu_total-9 and not other
        idle=idle+1 if available else 0
        admission=dict(free_mib=free,total_mib=total,gpu_utilization_percent=utilization,
            cpu_quota=cpu_total,cpu_used_cores=used,reserved_cpu_cores=9,
            competing_processes=other,consecutive_idle_samples=idle,observed_unix=time.time())
        if idle>=3:return admission
        state('WAITING_FOR_RESOURCE_ADMISSION',resource_admission=admission)


def assert_recipe(plan):
    old=read_json(ROOT.parent/'taskgeo_push_press_physics_20261008_01a101bd/paradigm_aligned_20261014/runs/S7_unified_r60c_plan/TRAIN_PLAN.json')
    new=plan['recipes']['rich30'];ref=old['recipes']['rich60c']
    assert plan['shared']==old['shared'] and plan['loss_weights']==old['loss_weights']
    for key in ('num_workers','seed','warmup_epochs','min_lr_ratio'):
        assert new[key]==ref[key]
    assert new['epochs']==30 and new['start_epoch']==0 and 'parent_checkpoint' not in new
    assert new['backbone_lr']==ref['backbone_lr']*(new['batch_size']/ref['batch_size'])**.5
    assert new['rich_heads_lr']==new['backbone_lr']
    config=read_json(ROOT/'E60_CONFIG.json');refconfig=read_json(old['e60_config'])
    for key in ('noise','scale_rules','n_input','n_queries_train','model','input_layout','view_dir_convention'):
        assert config[key]==refconfig[key], 'Unrequested data/model change: '+key
    assert math.isclose(config['norm_scale'],config['scale_rules']['norm_scale_per_max_gap']*.07,rel_tol=1e-12)
    write_json(ROOT/'PARAMETER_EQUIVALENCE.json',dict(passed=True,baseline_plan_path=str(ROOT.parent/
        'taskgeo_push_press_physics_20261008_01a101bd/paradigm_aligned_20261014/runs/S7_unified_r60c_plan/TRAIN_PLAN.json'),
        baseline_plan_sha256=sha(ROOT.parent/'taskgeo_push_press_physics_20261008_01a101bd/paradigm_aligned_20261014/runs/S7_unified_r60c_plan/TRAIN_PLAN.json'),
        unchanged=['architecture','seven_loss_weights','AdamW','weight_decay','AMP','gradient_clip','n_queries',
                   'sampling_noise','scale_rules','workers','seed','warmup1','cosine_floor1percent','full_epochs'],
        user_changes=['PGI geometry and data','cold initialization on new gripper','first30 epochs',
                      'batch admitted by real CUDA memory probe','same square-root LR scaling','no evaluation'],
        recipe=new),exclusive=True)


def verify_complete(plan_path):
    import torch
    plan=read_json(plan_path);validate_plan(plan)
    output=Path(plan['output']);terminal=read_json(output/'CHAIN_TERMINAL.json')
    result=read_json(output/'rich30/TERMINAL.json');file=output/'rich30/final.pt'
    assert terminal['status']=='TRAINED_PENDING_ROOT_FINAL_VERIFY'
    digest=sha(file);assert digest==terminal['final_sha256']==result['final_sha256']
    checkpoint=torch.load(file,map_location='cpu',weights_only=False)
    rows=sum(x['split']=='train' for x in read_json(plan['index_path'])['records'])
    steps=math.ceil(rows/plan['recipes']['rich30']['batch_size'])
    assert checkpoint['complete'] is True and checkpoint['phase']=='rich30' and checkpoint['epoch']==30
    assert len(checkpoint['history'])==30 and checkpoint['scheduler']['last_epoch']==30*steps
    assert all(x['samples']==rows and x['batches']==steps for x in checkpoint['history'])
    assert checkpoint['identity']['plan_sha256']==sha(plan_path)
    assert checkpoint['identity']['index_sha256']==plan['index_sha256']
    assert checkpoint['identity']['source_lock_sha256']==plan['source_lock_sha256']
    assert checkpoint['identity']['parent_checkpoint_sha256'] is None
    assert all(torch.isfinite(v).all().item() for v in checkpoint['state_dict'].values())
    assert checkpoint['validation'] is None and result['evaluation_run'] is False
    assert all(k in checkpoint for k in ('optimizer','scheduler','scaler','rng'))
    receipt=dict(status='COMPLETE',passed=True,checkpoint=str(file),checkpoint_sha256=digest,
        epoch=30,rows_per_epoch=rows,total_updates=steps*30,recipe=plan['recipes']['rich30'],
        verification='CPU saved-checkpoint, source identity, complete data passes and optimizer updates; no model evaluation',
        evaluation_run=False,finished_unix=time.time())
    write_json(ROOT/'COMPLETE.json',receipt,exclusive=True)
    state('COMPLETE',**{k:v for k,v in receipt.items() if k not in ('status','evaluation_run')})


def main():
    try:
        assert not (ROOT/'TRAIN_PLAN.json').exists(), 'Never restart a consumed training plan'
        state('WAITING_FOR_GENERATION');wait_for_data()
        state('PREPARING_IMMUTABLE_INPUT_INDEX')
        code=measured(['-m','ops.prepare_inputs'],'merged_pgi14080_20261018_prepare_index','generate',ROOT/'PREPARE_INPUTS.log')
        assert code==0,'Merged PGI input preparation failed'
        # Freeze the same automatic normalization rule using the new max gap.
        config=read_json(ROOT/'E60_CONFIG.json');geo=read_json(ROOT/'gripper.json')
        config['gripper']=geo['gripper'];config['geometry_status']=geo['geometry_status']
        write_json(ROOT/'E60_CONFIG.json',config)
        selected=None
        for batch in BATCH_CANDIDATES:
            admission=wait_for_gpu()
            state('BATCH_MEMORY_PROBE',candidate_batch=batch,gpu_admission=admission)
            path=ROOT/f'BATCH_PROBE_{batch}.json'
            code=measured(['-m','ops.batch_probe','--batch-size',batch,'--output',path],
                         f'merged_pgi14080_20261018_probe_b{batch}','train',ROOT/f'BATCH_PROBE_{batch}.log')
            assert path.is_file(),'Probe produced no machine receipt'
            actual=read_json(path)
            if code==0 and actual.get('passed') is True:
                selected=dict(passed=True,batch_size=batch,probe_path=str(path),probe_sha256=sha(path),
                    index_sha256=sha(ROOT/'TRAIN_INDEX.json'),discard_probe_weights=True,
                    selection='largest successful tested batch; same sqrt LR scaling',gpu_admission=admission)
                break
            if code!=2:raise RuntimeError('Batch probe failed for a non-memory reason: '+str(path))
        assert selected is not None,'No authorized batch fits with 2 GiB headroom'
        write_json(ROOT/'BATCH_SELECTION.json',selected,exclusive=True)
        plan=make_plan(ROOT/'TRAIN_INDEX.json',ROOT/'SOURCE_LOCK.json',FROZEN,ROOT/'E60_CONFIG.json',
                       mode='unified',output=ROOT/'training_run')
        assert_recipe(plan)
        plan_path=ROOT/'TRAIN_PLAN.json';write_json(plan_path,plan,exclusive=True)
        authorization=ROOT/'TRAIN_ONLY_AUTHORIZATION.json'
        write_json(authorization,dict(passed=True,gate='USER_TRAIN_ONLY',plan_sha256=sha(plan_path),
            evaluation_authorized=False,scope='User requested PGI merged large-batch/LR first30; no evaluation',
            actual_input_receipt_sha256=sha(ROOT/'ROW_ACCOUNTING.json'),
            actual_generation_complete_sha256=sha(ROOT/'GENERATION_COMPLETE.json'),
            actual_parameter_equivalence_sha256=sha(ROOT/'PARAMETER_EQUIVALENCE.json')),
            exclusive=True)
        admission=wait_for_gpu()
        write_json(ROOT/'TRAINING_GPU_ADMISSION.json',admission,exclusive=True)
        state('TRAINING',recipe=plan['recipes']['rich30'],plan=str(plan_path),resource_admission=admission)
        command=[PY,'-B','-u',str(ROOT/'training/launch_training.py'),'launch','--plan',str(plan_path),
            '--gate-receipt',str(authorization),'--cost-meter',str(METER),'--ledger',str(LEDGER),
            '--tag-prefix','merged_pgi14080_20261018_train']
        with (ROOT/'TRAIN_LAUNCH.log').open('xb') as stream:
            subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,check=True)
        birth=read_json(ROOT/'training_run/LAUNCH.json')
        while not (ROOT/'training_run/CHAIN_TERMINAL.json').exists():
            if (ROOT/'training_run/CHAIN_STOPPED.json').exists():raise RuntimeError('Training stopped; see chain receipt')
            p=Path('/proc')/str(birth['pid'])
            assert p.exists() and int((p/'stat').read_text().rsplit(')',1)[1].split()[19])==birth['start_tick'], 'Training controller disappeared'
            progress=ROOT/'training_run/rich30/progress.json'
            state('TRAINING',recipe=plan['recipes']['rich30'],progress=read_json(progress) if progress.exists() else None)
            time.sleep(30)
        state('VERIFYING_SAVED_CHECKPOINT');verify_complete(plan_path)
    except BaseException:
        write_json(ROOT/'TRAINING_FAILED.json',dict(status='FAILED',error=traceback.format_exc(),
                   no_automatic_retry=True,evaluation_run=False,updated_unix=time.time()),exclusive=True)
        state('FAILED');raise


if __name__=='__main__':main()

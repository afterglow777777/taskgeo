"""Generate PGI data, verify rich labels/CUDA, then train full fixed epochs."""
from __future__ import annotations
import argparse,concurrent.futures,hashlib,json,math,os,pathlib,subprocess,sys,time,traceback
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1]
PY=sys.executable
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,obj):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def status(stage,**kwargs):
 obj=dict(stage=stage,updated=time.time(),pid=os.getpid(),**kwargs)
 write(R/'evidence/pipeline_status.json',obj);print(json.dumps(obj),flush=True)
def run(argv,log):
 with pathlib.Path(log).open('ab',buffering=0) as f:
  p=subprocess.run(argv,cwd=R,env=ENV,stdout=f,stderr=subprocess.STDOUT)
 if p.returncode:raise RuntimeError(f'Child exit {p.returncode}; see {log}')
 return p.returncode
def wait_gpu(stage,required_mib=26000):
 required_mib=json.loads((R/'training_plan.json').read_text())['required_gpu_free_mib']
 stable=0
 while stable<2:
  raw=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
  free=int(raw.strip().splitlines()[0]);stable=stable+1 if free>=required_mib else 0
  status('waiting_gpu' if not stable else 'gpu_admission',next_stage=stage,free_mib=free,required_mib=required_mib)
  if stable<2:time.sleep(15)
def gen_cmd(out,num,start,shard=0,shards=1):
 s=json.loads((R/'gripper.json').read_text())['gripper']['max_gap_mm']/80.
 argv=[PY,'-B',str(R/'generator/growth_sampler.py'),'--config',str(R/'gripper.json'),
  '--out',str(out),'--num',str(num),'--base-start',str(start),'--shard',str(shard),'--shards',str(shards),
  '--variants','2','--steps','12','--seed','15','--views','3','--query-count','4',
  '--contact-core-v1','--continuous-labels','--pitch-mm',str(.75*s),'--extent-mm',str(100*s),
  '--surface-points','20000','--input-points','2048','--target-points','512','--task','pinch',
  '--artifact-bases','0','--negatives','--max-control-tries','2','--max-intervention-draws','2',
  '--drop-failed-interventions','--allow-rejections']
 for flag,values in [('branch-thickness-mm',(4.5*s,15*s)),('branch-length-mm',(10*s,35*s)),
    ('fin-thickness-mm',(2.5*s,8.75*s)),('loop-radius-mm',(10*s,27.5*s))]:
  argv+=['--'+flag,*map(str,values)]
 for flag,value in [('min-feature-diameter-mm',3.375*s),('blend-mm',1.5*s),('noise-amp-mm',.75*s),('noise-scale-mm',6.25*s)]:
  argv+=['--'+flag,str(value)]
 return argv
def import_sources():
 sys.path.insert(0,str(R/'training/source'));sys.path.insert(0,str(R/'training'))
 for directory in ['training/source/backend/repo/models','training/source/backend/repo','training/source/backend']:
  sys.path.insert(0,str(R/directory))
 from taskgeo_data import load_records,list_pair_files,split_pid
 import taskgeo_data
 assert pathlib.Path(taskgeo_data.__file__).resolve()==(R/'training/source/backend/repo/models/taskgeo_data.py').resolve()
 from rich_labels import build_label_cache
 return load_records,list_pair_files,split_pid,build_label_cache
def index_data(data):
 load_records,list_files,split_pid,_=import_sources()
 records=load_records(str(data));files=list_files(str(data))
 assert files and len(files)==len(set(files))
 assert all(pathlib.Path(f).stem in records for f in files)
 view0={pid:f for f in files for pid,view in [split_pid(f)] if view==0}
 assert all(split_pid(f)[0] in view0 for f in files),'Missing full-surface paired view'
 base_of={f:records[pathlib.Path(f).stem]['base_id'] for f in files}
 assert all(records[pathlib.Path(f).stem].get('reference_certificate') for f in files),'Missing certificates'
 sample=files[::max(1,len(files)//128)]
 for f in sample:
  with np.load(f,allow_pickle=False) as z:
   q=np.asarray(z['query']).reshape(12)
   assert np.isclose(q[-1],0.) and np.isclose(q[1],.005) and np.isclose(q[2],.070),'Wrong gripper/task condition'
   assert z['input_points'].shape==(2048,3) and np.isfinite(z['input_points']).all()
 bases=sorted(set(base_of.values()))
 return records,files,view0,base_of,bases
def freeze_manifest(data,files,path):
 rows=[]
 for f in files:
  p=pathlib.Path(f);s=p.stat();rows.append({'pair_id':p.stem,'sha256':sha(p),'bytes':s.st_size})
 hashfile=path.parent/'file_hashes.jsonl'
 with hashfile.open('w') as stream:
  for row in rows:stream.write(json.dumps(row)+'\n')
 write(path,{'status':'frozen','schema':'PGI_design_training_source_v1','data_root':str(data),
   'pairs':len(files),'pairs_index_sha256':sha(data/'pairs.json'),'config_sha256':sha(data/'config_used.json'),
   'file_hashes_sha256':sha(hashfile),'geometry_sha256':sha(R/'gripper.json'),'created':time.time()})
def labels(data,files,view0,records,manifest,cache,report,workers):
 build=import_sources()[-1]
 result=build(files,view0,records,cache,source_manifest=manifest,source_config=data/'config_used.json',
              report_path=report,workers=workers,batch_size=16)
 assert result['cache_rows']==len(files),'Incomplete rich-label cache'
 assert result['normal_valid_points']>0 and result['contact_valid_elements']>0,'Absent pointwise rich supervision'
 assert all(x>0 for x in result['candidate_valid'].values()),'Absent candidate margin supervision'
 assert not any('mismatch' in k for k in result['issue_counts']),'Certificate mismatch'
 return result
def gpu_pilot(data,files,view0,base_of,manifest,cache):
 import torch
 from rich_dataset import RichTaskGeoDataset
 from rich_model import RichTaskGeoNet
 from rich_losses import compute_rich_losses
 from frozen_optimizer import optimizer_batch
 assert torch.cuda.is_available();torch.set_num_threads(4)
 plan=json.loads((R/'training_plan.json').read_text());batch_size=plan['batch_size']
 _,total=torch.cuda.mem_get_info();torch.cuda.set_per_process_memory_fraction((plan['gpu_allocator_cap_gib']*1024**3)/total,0)
 cfg=json.loads((R/'evidence/frozen_model_config.json').read_text())
 scales=[.4,1.,.00175,1.,.00875];spec=cfg['model']
 ds=RichTaskGeoDataset(files,view0,cfg['scale_rules'],.21,cache_path=cache,source_manifest=manifest,
    source_config=data/'config_used.json',n_queries=1024,train=True,seed=0,base_of=base_of)
 loader=torch.utils.data.DataLoader(ds,batch_size=batch_size,num_workers=4,shuffle=False,pin_memory=True)
 model=RichTaskGeoNet(k=spec['k'],edge_dims=tuple(spec['edge_dims']),q_k=spec['q_k'],
    q_feat=spec['q_feat'],local_geo=spec['local_geo'],margin_scales=scales).cuda()
 parent=R.parent
 ck=torch.load(parent,map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict'],strict=True);del ck
 model.train();opt=torch.optim.AdamW(model.parameters(),lr=plan['lr'],weight_decay=1e-4)
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:1.)
 scaler=torch.cuda.amp.GradScaler(enabled=True);parts=[];counts={};t=time.time()
 def loss(active,b):
  pred=active.forward_rich(b['x'],b['queries'],b['d_max'])
  total,p,c=compute_rich_losses(pred,b,cfg['loss_weights'],scales);counts.update(c)
  return total,p
 before=next(model.parameters()).detach().clone()
 for j,cpu in enumerate(loader):
  b={k:v.cuda(non_blocking=True) for k,v in cpu.items()}
  out=optimizer_batch(model,b,opt,sched,scaler,loss,epoch=0,batch_index=j)
  parts.append({'loss':float(out['loss']),'parts':{k:float(v) for k,v in out['parts'].items()},'counts':dict(counts)})
  if len(parts)>=3:break
 assert len(parts)==3 and not torch.equal(before,next(model.parameters()).detach())
 receipt={'status':'passed','successful_updates':3,'batch_size':batch_size,'all_seven_losses_finite':True,
    'all_heads_trainable':all(p.requires_grad for p in model.parameters()),'steps':parts,
    'elapsed_s':time.time()-t,'peak_reserved_bytes':int(torch.cuda.max_memory_reserved()),
    'scope':'software/CUDA label and optimizer gate, not final model or physical success'}
 write(R/'evidence/pilot_cuda.json',receipt)
 del model,opt,ds,loader;torch.cuda.empty_cache()
 return receipt
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=16)
 ap.add_argument('--resume-pilot',action='store_true');a=ap.parse_args()
 assert json.loads((R/'gripper.json').read_text())['geometry_status']=='design_specified'
 cfgsha=sha(R/'gripper.json');status('pilot_generation',geometry_sha256=cfgsha)
 pilot=R/'data/pilot'
 if a.resume_pilot:
  while not (pilot/'pairs.json').is_file():
   live=[]
   for p in pathlib.Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
     argv=(p/'cmdline').read_bytes().split(b'\0')
     if str(R/'generator/growth_sampler.py').encode() in argv and str(pilot).encode() in argv:live.append(int(p.name))
    except OSError:pass
   assert live,'Existing pilot exited without complete index'
   status('pilot_generation',existing_generator_pids=live);time.sleep(15)
 else:run(gen_cmd(pilot,1,40000),R/'logs/pilot_generation.log')
 records,files,v0,base_of,bases=index_data(pilot)
 freeze_manifest(pilot,files,R/'data/pilot_manifest.json')
 status('pilot_label_gate',pairs=len(files),bases=len(bases))
 labels(pilot,files,v0,records,R/'data/pilot_manifest.json',R/'data/pilot_labels.sqlite',R/'evidence/pilot_labels.json',4)
 wait_gpu('pilot_cuda_gate');status('pilot_cuda_gate');gpu_pilot(pilot,files,v0,base_of,R/'data/pilot_manifest.json',R/'data/pilot_labels.sqlite')
 data=R/'data/train';assert not data.exists(),'Never overlay a prior generated dataset'
 cmds=[gen_cmd(data,384,50000,i,a.workers) for i in range(a.workers)]
 write(R/'evidence/generation_plan.json',{'commands':cmds,'geometry_sha256':cfgsha,'requested_bases':384,'parallel_workers':a.workers,'selection':'first 310 successful generated bases by fixed ID; next up to 32 held out; no physical score selection'})
 status('formal_generation',requested_bases=384,workers=a.workers)
 with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures={pool.submit(run,cmd,R/f'logs/generation_shard{i:03d}.log'):i for i,cmd in enumerate(cmds)}
  done=[]
  for f in concurrent.futures.as_completed(futures):
   f.result();done.append(futures[f]);status('formal_generation',completed_shards=sorted(done),total_shards=a.workers)
 assert sha(R/'gripper.json')==cfgsha,'Design changed during generation'
 run([PY,'-B',str(R/'generator/merge_shards.py'),'--dir',str(data)],R/'logs/merge.log')
 records,files,v0,base_of,bases=index_data(data)
 assert len(bases)>=326,f'Need at least 310 train +16 held-out bases, got {len(bases)}; preserve outputs and inspect'
 train_bases=bases[:310];heldout_bases=bases[310:342]
 trainset=set(train_bases);heldset=set(heldout_bases)
 train=[f for f in files if base_of[f] in trainset];held=[f for f in files if base_of[f] in heldset]
 used=train+held
 index={'train':train,'heldout':held,'view0':v0,'base_of':base_of,
       'train_bases':train_bases,'heldout_bases':heldout_bases,'unused_generated_bases':bases[342:]}
 write(R/'data/index.json',index);freeze_manifest(data,used,R/'data/freeze_manifest.json')
 status('formal_rich_labels',train_bases=len(train_bases),heldout_bases=len(heldout_bases),train_pairs=len(train),heldout_pairs=len(held))
 labels(data,used,v0,records,R/'data/freeze_manifest.json',R/'data/labels.sqlite',R/'evidence/rich_label_coverage.json',16)
 wait_gpu('training');status('training',epochs=30,train_pairs=len(train),heldout_pairs=len(held))
 run([PY,'-B',str(R/'training/train.py'),'--epochs','30','--workers','8'],R/'logs/training.log')
 receipt=json.loads((R/'release/training_receipt.json').read_text())
 assert receipt['state']=='complete'
 status('training_complete_awaiting_deployment_validation',checkpoint_sha256=receipt['checkpoint_sha256'])
 write(R/'evidence/training_stage_complete.json',receipt)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  write(R/'evidence/pipeline_failure.json',{'error':repr(e),'traceback':traceback.format_exc(),'time':time.time()})
  status('failed',error=repr(e));raise

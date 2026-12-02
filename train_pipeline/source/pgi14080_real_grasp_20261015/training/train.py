"""Full-pass PGI-140-80 adaptation of the frozen R310 network and seven losses."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUN_ROOT=ROOT
SOURCE=HERE/'source'
sys.path.insert(0,str(SOURCE))
sys.path.insert(0,str(HERE))
from rich_dataset import RichTaskGeoDataset
from rich_model import RichTaskGeoNet
from rich_losses import compute_rich_losses
from frozen_optimizer import optimizer_batch
from taskgeo_data import worker_init
import torch

class Coverage(RichTaskGeoDataset):
    def __getitem__(self,i):
        row=super().__getitem__(i);row['pair_index']=torch.tensor(i);return row

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)

def checkpoint(path,obj):
    temp=path.with_suffix('.pt.tmp');torch.save(obj,temp);os.replace(temp,path)

def dataset(index,which,cfg,train,experiment_root=ROOT):
    cls=Coverage if train else RichTaskGeoDataset
    return cls(index[which],index['view0'],cfg['scale_rules'],cfg['norm_scale'],
        cache_path=experiment_root/'data/labels.sqlite',source_manifest=experiment_root/'data/freeze_manifest.json',
        source_config=experiment_root/'data/train/config_used.json',n_queries=1024,train=train,seed=0,
        base_of=index['base_of'])

def parse_arguments(argv=None):
    global RUN_ROOT
    bootstrap=argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--experiment-root',type=Path,default=ROOT)
    known,_=bootstrap.parse_known_args(argv)
    RUN_ROOT=known.experiment_root.resolve()
    plan=json.loads((RUN_ROOT/'training_plan.json').read_text())
    ap=argparse.ArgumentParser()
    ap.add_argument('--experiment-root',type=Path,default=RUN_ROOT)
    ap.add_argument('--epochs',type=int,default=plan['epochs'])
    ap.add_argument('--workers',type=int,default=plan['workers'])
    ap.add_argument('--expected-train-bases',type=int,default=plan['train_bases'])
    args=ap.parse_args(argv);args.experiment_root=args.experiment_root.resolve()
    assert args.expected_train_bases>0 and args.expected_train_bases==plan['train_bases'],'Expected train-base count differs from training plan'
    return args,plan

def validate_index(index,expected_train_bases,experiment_root):
    assert index['train'] and index['heldout'],'Empty training or held-out split'
    train_bases=set(index['train_bases']);heldout_bases=set(index['heldout_bases'])
    assert len(index['train_bases'])==len(train_bases)==expected_train_bases,'Training base count differs from expected experiment'
    assert len(index['heldout_bases'])==len(heldout_bases),'Duplicate held-out base IDs'
    assert not train_bases&heldout_bases,'Base leakage'
    assert len(index['train'])==len(set(index['train'])) and len(index['heldout'])==len(set(index['heldout'])),'Duplicate pair paths'
    assert {index['base_of'][p] for p in index['train']}==train_bases,'Training files do not cover declared bases'
    assert {index['base_of'][p] for p in index['heldout']}==heldout_bases,'Held-out files do not cover declared bases'
    data_root=(experiment_root/'data/train').resolve()
    assert all(data_root in Path(p).resolve().parents for p in index['train']+index['heldout']),'Pair paths escape selected experiment data snapshot'

@torch.no_grad()
def evaluate(model,ds,cfg,limit=128):
    model.eval()
    indices=np.linspace(0,len(ds)-1,min(limit,len(ds)),dtype=int).tolist()
    loader=torch.utils.data.DataLoader(ds,batch_size=16,sampler=indices,num_workers=4,
        pin_memory=True,worker_init_fn=worker_init)
    sums={};seen=0;tp=fp=fn=0;normal_n=contact_n=0
    for cpu in loader:
        b={k:v.cuda(non_blocking=True) for k,v in cpu.items()}
        with torch.cuda.amp.autocast(enabled=True):
            pred=model.forward_rich(b['x'],b['queries'],b['d_max'])
            loss,parts,counts=compute_rich_losses(pred,b,cfg['loss_weights'],cfg['margin_scales'])
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite held-out loss')
        n=len(b['x']);seen+=n
        for k,v in dict(total=loss,**parts).items():sums[k]=sums.get(k,0.)+float(v)*n
        keep=pred['keep_logit']>=0;label=b['keep']>.5
        tp+=int((keep&label).sum());fp+=int((keep&~label).sum());fn+=int((~keep&label).sum())
        normal_n+=counts['normal_valid'];contact_n+=counts['contact_valid']
    model.train()
    return {'pairs':seen,'keep_f1':2*tp/max(2*tp+fp+fn,1),'loss':{k:v/seen for k,v in sums.items()},
            'normal_valid':normal_n,'contact_valid':contact_n,'scope':'synthetic held-out bases, no physical/generalization certification'}

def main():
    a,plan=parse_arguments();root=a.experiment_root
    batch_size=plan['batch_size'];lr=plan['lr'];min_lr=plan['min_lr']
    assert torch.cuda.is_available(),'Training requires CUDA'
    _,device_total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((plan['gpu_allocator_cap_gib']*1024**3)/device_total,0)
    out=root/'training/run';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'last.pt').exists(),'Do not overwrite a previous training run'
    index=json.loads((root/'data/index.json').read_text())
    validate_index(index,a.expected_train_bases,root)
    cfg=copy.deepcopy(json.loads((root/'evidence/frozen_model_config.json').read_text()))
    cfg={k:cfg[k] for k in ['model','noise','input_layout','view_dir_convention','n_input','n_queries_train','scale_rules','loss_weights']}
    actual=json.loads((root/'gripper.json').read_text())
    assert actual.get('geometry_status') in ('file_verified','design_specified'),'Approved geometry is required'
    source_cfg=json.loads((root/'data/train/config_used.json').read_text())['config']
    manifest=json.loads((root/'data/freeze_manifest.json').read_text())
    assert source_cfg['gripper']==actual['gripper'],'Data and deployment gripper differ'
    assert source_cfg['physics']==actual['physics'],'Data and deployment physics differ'
    assert manifest['geometry_sha256']==sha(root/'gripper.json'),'Data freeze geometry identity differs'
    gap=actual['gripper']['max_gap_mm']/1000.
    scales=actual['margin_scales']
    assert np.allclose(scales,[.4,1.,.002*(gap/.08),1.,.01*(gap/.08)],rtol=1e-7,atol=1e-10)
    cfg.update(norm_scale=cfg['scale_rules']['norm_scale_per_max_gap']*gap,margin_scales=scales,
        rich_plan={'margin_scales':scales},
        gripper=actual['gripper'],geometry=actual.get('geometry'),
        geometry_status=actual['geometry_status'],geometry_sha256=sha(root/'gripper.json'),
        generator_frame_sign=[1.,-1.,-1.],arm='R',selection_use=False,
        selection_rule='fixed_final_epoch_no_simulation_selection',seed=0,
        training_kind='PGI14080_frozen_R310_warm_start_new_geometry',
        training={'epochs':a.epochs,'batch_size':batch_size,'num_workers':a.workers,
                  'lr':lr,'min_lr':min_lr,'weight_decay':1e-4,'amp':True,
                  'coverage':'all training pairs once per epoch including final partial batch',
                  'optimizer_state':'fresh AdamW for new gripper distribution',
                  'initialization':'frozen R310 parameters, all heads trainable',
                  'train_pairs':len(index['train']),'heldout_pairs':len(index['heldout']),
                  'train_bases':index['train_bases'],'heldout_bases':index['heldout_bases']})
    parent=Path('artifacts/taskgeo_frozen_R310full30_giga_20261008_01a101bd/release/last.pt')
    expected='ae243f0a4526a151fb3eae0d5a43e9a519a25db9713144f8dc80a65d3f2e643d'
    assert sha(parent)==expected,'Frozen initialization changed'
    identity={'parent_checkpoint_sha256':expected,'index_sha256':sha(root/'data/index.json'),
              'source_manifest_sha256':sha(root/'data/freeze_manifest.json'),
              'training_plan_sha256':sha(root/'training_plan.json'),
              'label_cache_sha256':sha(root/'data/labels.sqlite'),
              'experiment_root':str(root),'source_root':str(ROOT),
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in list(SOURCE.glob('*.py'))+[Path(__file__),HERE/'frozen_optimizer.py']}}
    cfg['identity']=identity;write(out/'config.json',cfg)
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    spec=cfg['model']
    model=RichTaskGeoNet(k=spec['k'],edge_dims=tuple(spec['edge_dims']),q_k=spec['q_k'],
        q_feat=spec['q_feat'],local_geo=spec['local_geo'],margin_scales=cfg['margin_scales']).cuda()
    saved=torch.load(parent,map_location='cpu',weights_only=False)
    model.load_state_dict(saved['state_dict'],strict=True);del saved
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
    ds=dataset(index,'train',cfg,True,root);val=dataset(index,'heldout',cfg,False,root)
    steps_epoch=math.ceil(len(ds)/batch_size);total_steps=steps_epoch*a.epochs
    min_ratio=min_lr/lr
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda step:min_ratio+(1-min_ratio)*.5*(1+math.cos(math.pi*min(step,total_steps)/total_steps)))
    scaler=torch.cuda.amp.GradScaler(enabled=True)
    model.train();initial=evaluate(model,val,cfg);write(out/'heldout_before.json',initial)
    history=[];updates=0;began=time.time();torch.cuda.reset_peak_memory_stats()
    def forward(active,batch):
        pred=active.forward_rich(batch['x'],batch['queries'],batch['d_max'])
        total,parts,_=compute_rich_losses(pred,batch,cfg['loss_weights'],cfg['margin_scales'])
        return total,parts
    for epoch in range(a.epochs):
        ds.set_epoch(epoch)
        order=np.random.RandomState(1000*epoch).permutation(len(ds)).tolist()
        loader=torch.utils.data.DataLoader(ds,batch_size=batch_size,sampler=order,num_workers=a.workers,
            drop_last=False,pin_memory=True,persistent_workers=False,worker_init_fn=worker_init,
            generator=torch.Generator().manual_seed(0))
        visits=np.zeros(len(ds),dtype=np.int8);sums={};seen=0;retries=0;t=time.time()
        for j,cpu in enumerate(loader):
            ids=cpu.pop('pair_index').numpy();b={k:v.cuda(non_blocking=True) for k,v in cpu.items()}
            result=optimizer_batch(model,b,opt,schedule,scaler,forward,epoch=epoch,batch_index=j)
            n=len(ids);seen+=n;np.add.at(visits,ids,1);updates+=1;retries+=result['amp_overflow_retries']
            for key,value in dict(total=result['loss'],**result['parts']).items():sums[key]=sums.get(key,0.)+float(value)*n
            if (j+1)%25==0 or j==0 or j+1==len(loader):
                status={'state':'running','epoch':epoch+1,'epochs':a.epochs,'batch':j+1,
                        'batches':len(loader),'successful_updates':updates,'total_updates':total_steps,
                        'samples_seen':seen,'loss':sums['total']/seen,'updated':time.time(),
                        'elapsed_s':time.time()-began,'peak_reserved_bytes':int(torch.cuda.max_memory_reserved())}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
        assert seen==len(ds) and np.all(visits==1),'Incomplete full-pass coverage'
        row={'epoch':epoch+1,'successful_updates':updates,'pairs_seen':seen,'all_pairs_once':True,
             'pair_order_sha256':hashlib.sha256(np.asarray(order,dtype='<i8').tobytes()).hexdigest(),
             'loss':{k:v/seen for k,v in sums.items()},'last_lr':opt.param_groups[0]['lr'],
             'amp_overflow_retries':retries,'elapsed_s':time.time()-t}
        history.append(row)
        state={'state_dict':model.state_dict(),'config':cfg,'identity':identity,'arm':'R',
               'epoch':epoch+1,'step':updates,'selection_use':False,'history':history,
               'optimizer':opt.state_dict(),'scheduler':schedule.state_dict(),'scaler':scaler.state_dict(),
               'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
               'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()}
        checkpoint(out/'last.pt',state);write(out/'history.json',history)
    final=evaluate(model,val,cfg);write(out/'heldout_after.json',final)
    release=root/'release';release.mkdir(exist_ok=True)
    checkpoint(release/'model.pt',{'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'config':cfg,'epoch':a.epochs,'step':updates,'arm':'R','selection_use':False})
    write(release/'config.json',cfg)
    # Only reopen our own just-written export; old Torch cannot restricted-load
    # ordinary float configuration values. The portable package uses this same path.
    exported=torch.load(release/'model.pt',map_location='cpu',weights_only=False)
    assert all(torch.equal(exported['state_dict'][k],v.detach().cpu()) for k,v in model.state_dict().items())
    receipt={'state':'complete','epochs':a.epochs,'successful_updates':updates,
        'all_epochs_full_coverage':all(r['all_pairs_once'] for r in history),
        'checkpoint_sha256':sha(release/'model.pt'),'training_checkpoint_sha256':sha(out/'last.pt'),
        'initialization_sha256':expected,'heldout_before':initial,'heldout_after':final,
        'elapsed_s':time.time()-began,'finished':time.time(),'physical_validation':False}
    write(out/'status.json',receipt);write(release/'training_receipt.json',receipt)
    print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as error:
        if isinstance(error,SystemExit) and error.code==0:raise
        import traceback
        write(RUN_ROOT/'training/run/failure.json',{'error':repr(error),'traceback':traceback.format_exc(),'time':time.time()})
        raise

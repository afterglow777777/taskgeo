"""Reference existing PGI grasp files and newly generated tip files; no relabel."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from training.contract import read_json, sha, write_json, validate_index
from training.dataset import (PGI_PROFILE, PGI_LABEL_VERSION, PGI_LABEL_SHA,
                              PGI_GEOMETRY_SHA, PGI_SOURCE_FILES, verify_pgi_profile)

ROOT=Path(__file__).resolve().parents[1]
PGI=ROOT.parent/'pgi14080_real_grasp_20261015'
DATA=PGI/'stages/full310_E60/data'


def create_profile():
    root=PGI/'training/source'
    mapping={rel:sha(root/rel) for rel in PGI_SOURCE_FILES}
    aggregate=hashlib.sha256(json.dumps(mapping,sort_keys=True,separators=(',',':'),
                              ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    assert aggregate==PGI_LABEL_SHA, 'Existing PGI cached label algorithm changed'
    assert sha(PGI/'gripper.json')==sha(ROOT/'gripper.json')==PGI_GEOMETRY_SHA
    paths=dict(geometry=PGI/'gripper.json',manifest=DATA/'freeze_manifest.json',
               config=PGI/'data/train/config_used.json',cache=DATA/'labels.sqlite')
    profile=dict(name=PGI_PROFILE,source_root=str(root),source_sha256=mapping,
                 label_source_sha256=aggregate,label_version=PGI_LABEL_VERSION)
    for key,p in paths.items():profile.update({key+'_path':str(p),key+'_sha256':sha(p)})
    lock=ROOT/'PGI_LABEL_PROFILE_LOCK.json'
    if lock.exists():assert read_json(lock)==profile
    else:write_json(lock,profile,exclusive=True)
    profile.update(lock_path=str(lock),lock_sha256=sha(lock))
    sources={str(root/rel):h for rel,h in mapping.items()}
    sources.update({str(p):profile[k+'_sha256'] for k,p in paths.items()})
    sources[str(lock)]=sha(lock)
    return profile,sources


def rich_source(profile):
    return dict(kind='sqlite',path=profile['cache_path'],sha256=profile['cache_sha256'],
                source_manifest=profile['manifest_path'],source_manifest_sha256=profile['manifest_sha256'],
                source_config_sha256=profile['config_sha256'],label_profile=PGI_PROFILE)


def check_profile():
    profile,sources=create_profile()
    index=dict(sources=sources,pgi_label_profile=profile,
               records=[dict(mode='grasp',rich=rich_source(profile))])
    assert verify_pgi_profile(index)==profile
    write_json(ROOT/'PGI_PROFILE_VERIFIED.json',dict(passed=True,label_source_sha256=PGI_LABEL_SHA,
                geometry_sha256=PGI_GEOMETRY_SHA,profile_lock_sha256=profile['lock_sha256']),exclusive=True)
    return profile,sources


def build_index():
    import numpy as np
    from generation.geometry import load_tip_geometry
    from labels.tip_labels import load_labels
    assert (ROOT/'GENERATION_COMPLETE.json').is_file()
    profile,sources=create_profile()
    records=[];failed=set();tip_manifests=read_json(ROOT/'TIP_MANIFESTS.json')
    query=load_tip_geometry().query12()
    usable=dict(normal=0,contact=0,candidate=0);probed=0
    assert sha(ROOT/'TIP_MANIFESTS.json')==read_json(ROOT/'GENERATION_COMPLETE.json')['manifests_sha256']
    split=read_json(ROOT/'BASE_SPLITS.json')
    # Preserve the original 8-shard concatenation order, independent of which
    # CPU worker finishes first. Each base's RNG and generated data are unchanged.
    order=sorted(tip_manifests['manifests'],key=lambda x:(x['rank']%8,x['rank']))
    for info in order:
        p=Path(info['path']);assert sha(p)==info['sha256']
        m=read_json(p);assert len(m['records'])==info['rows']
        assert m['train_bases']==split['train'] and m['val_bases']==split['val']
        sources[str(p)]=info['sha256']
        failed.update(x['base_id'] for x in m['summary']['failures'])
        selected=m['records'][:1]+m['records'][-1:] if m['records'] else []
        for example in {row['pair_id']:row for row in selected}.values():
            with np.load(p.parent/example['file'],allow_pickle=False) as pair:
                assert pair['input_points'].shape==(2048,3) and np.array_equal(pair['query'],query)
            arrays=load_labels(p.parent/example['label_file'],example['file_sha256'])
            for name,key in [('normal','normal_mask'),('contact','contact_mask'),('candidate','candidate_mask')]:
                usable[name]+=int(arrays[key].sum())
            probed+=1
        for row in m['records']:
            if row.get('training_eligible',True) is not True:continue
            assert row['base_id']==info['base'] and 'status' not in row
            root=p.parent;file=root/row['file']
            records.append(dict(pair_id=file.stem,file=str(file),view0_file=str(root/row['view0_file']),
                file_sha256=row['file_sha256'],view0_sha256=row['view0_sha256'],
                base_id=row['base_id'],split=row['split'],mode='fingertip',
                rich=dict(kind='npz',path=str(root/row['label_file']),sha256=row['label_sha256'])))
    absent=[]
    for part in ('train','val'):
        got={x['base_id'] for x in records if x['split']==part}
        missing=set(split[part])-got
        assert got<=set(split[part]) and missing<=failed, 'Tip base is missing without actual failure evidence'
        absent.extend(sorted(missing))
    old=read_json(DATA/'index.json');manifest=read_json(DATA/'freeze_manifest.json')
    hashes_path=DATA/'file_hashes.jsonl'
    assert sha(hashes_path)==manifest['file_hashes_sha256']
    with hashes_path.open() as f:hashes={x['pair_id']:x['sha256'] for x in map(json.loads,f)}
    database=sqlite3.connect((DATA/'labels.sqlite').as_uri()+'?mode=ro',uri=True)
    try:cached=dict(database.execute('select pair_id,source_sha from labels'))
    finally:database.close()
    assert len(cached)==len(hashes) and cached==hashes, 'Existing grasp cache rows differ from frozen source hashes'
    assert old['train_bases']==split['train'] and old['heldout_bases']==split['val']
    for old_key,part in [('train','train'),('heldout','val')]:
        for value in old[old_key]:
            file=Path(value);pid,_,view=file.stem.rpartition('_view')
            assert view.isdigit();view0=old['view0'][pid]
            records.append(dict(pair_id=file.stem,file=str(file),view0_file=view0,
                file_sha256=hashes[file.stem],view0_sha256=hashes[Path(view0).stem],
                base_id=old['base_of'][str(file)],split=part,mode='grasp',rich=rich_source(profile)))
    for p in [DATA/'index.json',hashes_path,ROOT/'BASE_SPLITS.json',ROOT/'TIP_MANIFESTS.json',
              ROOT/'gripper.json',ROOT/'SOURCE_GENERATOR_CONFIG.json',ROOT/'DERIVATION.json',
              ROOT/'GENERATION_COMPLETE.json',ROOT/'CPU_RESOURCE_CONTRACT.json']:
        sources[str(p)]=sha(p)
    assert probed>0 and all(usable.values()), 'New PGI tip labels lack usable rich supervision'
    contract=ROOT/'TIP_INPUT_CONTRACT.json'
    write_json(contract,dict(passed=True,representative_rows=probed,known_label_counts=usable,
               query12=query.tolist(),model_evaluation_run=False),exclusive=True)
    sources[str(contract)]=sha(contract)
    for p in sorted((ROOT/'generation').glob('*.py'))+sorted((ROOT/'labels').glob('*.py')):
        sources[str(p)]=sha(p)
    index=dict(schema='paradigm_aligned_training_index_v1',mode='unified',scope='full',
        augmentation='frozen_make_example_online_once',records=records,sources=sources,pgi_label_profile=profile,
        train_bases=split['train'],val_bases=split['val'])
    validate_index(index);verify_pgi_profile(index)
    write_json(ROOT/'TRAIN_INDEX.json',index,exclusive=True)
    counts={mode:{part:sum(r['mode']==mode and r['split']==part for r in records)
                  for part in ('train','val')} for mode in ('grasp','fingertip')}
    assert counts['grasp']==dict(train=182736,val=18900)
    write_json(ROOT/'ROW_ACCOUNTING.json',dict(counts=counts,train_bases=310,heldout_bases=32,
        tip_absent_with_actual_generator_failure=absent,index_sha256=sha(ROOT/'TRAIN_INDEX.json'),
        existing_grasp_data_regenerated=False,existing_grasp_labels_regenerated=False),exclusive=True)
    print(json.dumps(counts),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--profile-only',action='store_true');args=parser.parse_args()
    if args.profile_only:check_profile()
    else:build_index()


if __name__=='__main__':main()

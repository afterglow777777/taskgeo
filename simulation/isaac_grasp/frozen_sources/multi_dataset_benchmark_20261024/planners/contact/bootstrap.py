"""Bounded official CGN compatibility build in isolated Python3.10/TF2.15.1.
Phases are explicit; no GPU smoke is run by install/patch/compile.
Original source and weights remain untouched. Kernels/math are not rewritten.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', required=True, choices=['install', 'patch', 'compile', 'verify'])
    p.add_argument('--python-base', required=True)
    p.add_argument('--venv', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--compat-source', required=True)
    p.add_argument('--cuda-root', required=True)
    p.add_argument('--state-dir', required=True)
    a = p.parse_args()
    source, compat, env, cuda, state = map(Path, (a.source,a.compat_source,a.venv,a.cuda_root,a.state_dir))
    state.mkdir(parents=True, exist_ok=True)
    started = time.time()
    python = env / 'bin/python'
    status = dict(phase=a.phase, started_unix=started, complete=False, error=None)
    def update(**fields):
        status.update(fields, heartbeat_unix=time.time(), phase_elapsed_s=time.time()-started)
        tmp = state/'contact_setup_status.tmp'
        tmp.write_text(json.dumps(status, indent=2, default=str))
        os.replace(tmp,state/'contact_setup_status.json')
    def run(argv, cwd=None, extra_env=None):
        argv=list(map(str,argv))
        command_started = time.time()
        update(command=argv, command_elapsed_s=0)
        log = state/(a.phase+'.log')
        child_env = dict(os.environ, PYTHONUNBUFFERED='1')
        if extra_env: child_env.update(extra_env)
        with log.open('a') as f:
            child = subprocess.Popen(argv, cwd=cwd, env=child_env, stdout=f, stderr=subprocess.STDOUT)
            while child.poll() is None:
                update(command_elapsed_s=time.time()-command_started, log_path=str(log), log_bytes=log.stat().st_size)
                time.sleep(2)
        if child.returncode:
            raise RuntimeError('Command failed rc='+str(child.returncode)+'; see '+str(log))
    update()
    try:
        if a.phase == 'install':
            version = subprocess.check_output([a.python_base,'-c','import sys; print("%d.%d"%sys.version_info[:2])'], text=True).strip()
            if version != '3.10': raise ValueError('Explicit Python3.10 required, got '+version)
            if not python.exists(): run([a.python_base,'-m','venv',env])
            run([python,'-m','pip','install','tensorflow==2.15.1','nvidia-cudnn-cu12==8.9.7.29','numpy==1.26.4',
                 'scipy==1.11.4','PyYAML==6.0.2','opencv-python-headless==4.10.0.84',
                 'Pillow==10.4.0','trimesh==3.23.5','pyrender==0.1.45','pyglet==1.5.27',
                 'scikit-learn==1.3.2','tqdm==4.66.5'])
            freeze = subprocess.check_output([python,'-m','pip','freeze'], text=True)
            (state/'contact_pip_freeze.txt').write_text(freeze)
        elif a.phase == 'patch':
            if compat.resolve() == source.resolve(): raise ValueError('Never patch pristine upstream source')
            if compat.exists(): raise FileExistsError('Compatibility copy exists; inspect rather than reapply blindly')
            shutil.copytree(source,compat,ignore=shutil.ignore_patterns('.git','checkpoints','__pycache__','*.so','*.o'))
            patches = []
            for file in sorted((compat/'pointnet2/tf_ops').rglob('*.cpp')):
                before = file.read_text()
                after = before.replace('Status::OK()', 'tensorflow::OkStatus()')
                if after != before:
                    old_hash = digest(file)
                    file.write_text(after)
                    patches.append(dict(path=str(file.relative_to(compat)), before_sha256=old_hash,
                                after_sha256=digest(file), operation='Status::OK() -> tensorflow::OkStatus()',
                                occurrences=before.count('Status::OK()')))
            yaml = compat/'contact_graspnet/config_utils.py'
            before = yaml.read_text()
            if 'yaml.load(f)' not in before: raise ValueError('Unexpected original YAML loader')
            old_hash = digest(yaml)
            yaml.write_text(before.replace('yaml.load(f)','yaml.safe_load(f)'))
            patches.append(dict(path=str(yaml.relative_to(compat)), before_sha256=old_hash,
                                after_sha256=digest(yaml), operation='PyYAML6 explicit safe loader'))
            # CUDA kernels are bit-for-bit unchanged in the isolated compatibility copy.
            kernels = []
            for file in (compat/'pointnet2/tf_ops').rglob('*.cu'):
                orig = source/file.relative_to(compat)
                assert digest(orig) == digest(file)
                kernels.append(dict(path=str(file.relative_to(compat)), sha256=digest(file)))
            (state/'contact_compat_patch_manifest.json').write_text(json.dumps(dict(
                patches=patches, unchanged_cuda_kernels=kernels, compiler_standard='C++17',
                policy='API/ABI compatibility only; no arithmetic or model changes'),indent=2))
        elif a.phase == 'compile':
            nvcc = cuda/'bin/nvcc'
            if not nvcc.is_file(): raise FileNotFoundError(nvcc)
            compiler_version = subprocess.check_output([nvcc,'--version'],text=True)
            runtime_build = json.loads(subprocess.check_output([python,'-c',
                'import tensorflow as t,json; print(json.dumps(dict(tensorflow=t.__version__,build=t.sysconfig.get_build_info())))'],
                text=True).splitlines()[-1])
            toolchain = dict(nvcc_path=str(nvcc), nvcc_version_output=compiler_version,
                            tensorflow_runtime=runtime_build,
                            mixed_cuda_toolchain='installed nvcc12.8 custom ops with TF2.15.1; actual model startup determines compatibility',
                            gpu_ops_verified=False)
            (state/'contact_toolchain_manifest.json').write_text(json.dumps(toolchain,indent=2))
            update(toolchain=toolchain)
            flags = json.loads(subprocess.check_output([python,'-c','import tensorflow as t,json; print(json.dumps([t.sysconfig.get_compile_flags(),t.sysconfig.get_link_flags()]))'],text=True).splitlines()[-1])
            cf, lf = flags
            # ABI macro supplied by TF; kernels compiled for Ada and forward PTX.
            for name in ['sampling','grouping']:
                folder = compat/'pointnet2/tf_ops'/name
                stem = 'tf_'+name
                run([nvcc,'-std=c++17','-c','-o',stem+'_g.cu.o',stem+'_g.cu',
                     '-I'+str(cuda/'include'),*cf,'-DGOOGLE_CUDA=1','-x','cu','-Xcompiler','-fPIC',
                     '-gencode=arch=compute_120,code=sm_120','-gencode=arch=compute_120,code=compute_120'],cwd=folder)
                run(['g++','-std=c++17','-shared','-o',stem+'_so.so',stem+'.cpp',stem+'_g.cu.o',
                     '-I'+str(cuda/'include'),*cf,'-fPIC','-lcudart',*lf,'-L'+str(cuda/'lib64'),
                     '-Wl,-rpath,'+str(cuda/'lib64')],cwd=folder)
            folder = compat/'pointnet2/tf_ops/3d_interpolation'
            run(['g++','-std=c++17','tf_interpolate.cpp','-o','tf_interpolate_so.so','-shared','-fPIC',*cf,*lf,'-O2'],cwd=folder)
            (state/'contact_ops_manifest.json').write_text(json.dumps([dict(path=str(f),sha256=digest(f)) for f in compat.rglob('*.so')],indent=2))
        elif a.phase == 'verify':
            verify = '''import sys, numpy as np
sys.path[:0]=['pointnet2/tf_ops/sampling','pointnet2/tf_ops/grouping','pointnet2/tf_ops/3d_interpolation']
import tensorflow.compat.v1 as tf
tf.disable_eager_execution()
import tf_sampling,tf_grouping,tf_interpolate
gpus=tf.config.list_physical_devices('GPU')
assert gpus, 'GPU not visible; no CPU fallback certification'
with tf.device('/GPU:0'):
 p=tf.constant(np.random.RandomState(0).rand(1,64,3).astype('float32'))
 idx=tf_sampling.farthest_point_sample(16,p)
 q=tf_sampling.gather_point(p,idx)
 ids,counts=tf_grouping.query_ball_point(.5,8,p,q)
 grouped=tf_grouping.group_point(p,ids)
cfg=tf.ConfigProto(allow_soft_placement=False); cfg.gpu_options.allow_growth=True
with tf.Session(config=cfg) as s:
 values=s.run([idx,q,grouped])
 assert values[0].shape==(1,16) and np.isfinite(values[2]).all()
print('CGN_CUSTOM_OP_GPU_OK',tf.__version__,gpus)
'''
            run([python,'-c',verify],cwd=compat)
            toolchain_file=state/'contact_toolchain_manifest.json'
            if toolchain_file.exists():
                toolchain=json.loads(toolchain_file.read_text())
                toolchain['gpu_ops_verified']=True
                toolchain['gpu_ops_verified_unix']=time.time()
                toolchain['native_checkpoint_smoke_verified']=False
                toolchain_file.write_text(json.dumps(toolchain,indent=2))
        update(complete=True)
    except Exception as exc:
        update(error=repr(exc),complete=False)
        raise


if __name__ == '__main__': main()

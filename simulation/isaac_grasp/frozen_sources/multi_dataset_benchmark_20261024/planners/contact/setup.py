"""Install and compile the isolated native Contact-GraspNet compatibility build."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(f'{_ARTIFACT_ROOT}/benchmark_object_sets_20261024/models/contact_graspnet')
SCRIPT = Path(__file__).with_name('bootstrap.py')


def main():
    state = R / 'setup'
    state.mkdir(exist_ok=True)
    env = dict(os.environ, TF_FORCE_GPU_ALLOW_GROWTH='true', OMP_NUM_THREADS='2',
               TF_NUM_INTRAOP_THREADS='2', TF_NUM_INTEROP_THREADS='2')
    command = [sys.executable, str(SCRIPT), '--python-base', '/usr/local/bin/python',
               '--venv', str(R / 'env'), '--source', str(R / 'source'),
               '--compat-source', str(R / 'compat_source'), '--cuda-root', '/usr/local/cuda',
               '--state-dir', str(state)]
    result = {'scope': 'dependency_install_and_native_custom_op_build', 'phases': []}
    target = state / 'BUILD_RECEIPT.json'
    for phase in ('install', 'patch', 'compile'):
        if phase == 'patch' and (R / 'compat_source').exists():
            if not (state / 'contact_compat_patch_manifest.json').exists():
                raise RuntimeError('partial compatibility copy needs inspection')
            continue
        libs = list((R / 'env/lib/python3.10/site-packages/nvidia').glob('*/lib'))
        libs += list(Path(f'{_ARTIFACT_ROOT}/env_isaaclab/lib/python3.11/site-packages/nvidia').glob('*/lib'))
        libs += [Path('/usr/local/cuda/lib64')]
        env['LD_LIBRARY_PATH'] = ':'.join(map(str, libs))
        code = subprocess.call(command + ['--phase', phase], env=env)
        result['phases'].append({'phase': phase, 'exit_code': code})
        result['status'] = 'running' if code == 0 else 'failed'
        target.write_text(json.dumps(result, indent=2) + '\n')
        if code:
            return code
    result['status'] = 'compiled_pending_native_model_startup'
    target.write_text(json.dumps(result, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

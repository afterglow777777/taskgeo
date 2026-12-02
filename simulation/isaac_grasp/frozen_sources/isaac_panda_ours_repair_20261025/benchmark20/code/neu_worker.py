"""Add the existing audited Neu adapter to the local RPC registry only."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import sys
sys.path.insert(0, f'{_ARTIFACT_ROOT}/multi_dataset_benchmark_20261024/planners')
import contract
contract.METHODS += ('neugraspnet',)
import native_worker
native_worker.SUPPORTED += ('neugraspnet',)
if __name__ == '__main__':
    native_worker.main()

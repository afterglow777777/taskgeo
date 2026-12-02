"""Private, pinned camera-only replacement. Packed keeps its original dex noise."""
import hashlib
import inspect
from pathlib import Path

RUNNER_SHA = 'a1e6f3ed4e89fa0b3fe0612393f3222e2ae6dcaaeb34715bf7b44d661faa1972'
OLD = '''    if sim.sideview:
        origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, sim.size / 3])
        theta, phi = np.pi / 3, -np.pi / 2
    else:
        origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, 0])
        theta, phi = np.pi / 6, 0
'''
NEW = '''    origin = Transform(Rotation.identity(), np.r_[sim.size / 2, sim.size / 2, 0])
    theta, phi = np.pi / 6, 0
'''

def install(runner):
    path = Path(runner.__file__)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != RUNNER_SHA:
        raise RuntimeError('Frozen runner source drift')
    source = inspect.getsource(runner.acquire_observation)
    if source.count(OLD) != 1:
        raise RuntimeError('Expected exactly the frozen camera branch')
    replaced = source.replace(OLD, NEW)
    original_main = runner.main.__code__
    exec(compile(replaced, str(path), 'exec'), runner.__dict__)
    if runner.main.__code__ is not original_main:
        raise RuntimeError('Frozen main changed')
    return dict(original_runner_sha256=actual,
                original_observation_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                private_observation_source_sha256=hashlib.sha256(replaced.encode()).hexdigest(),
                camera_wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                replacement='camera origin and theta/phi branch only',
                noise_branch_changed=False, physics_changed=False, main_changed=False)

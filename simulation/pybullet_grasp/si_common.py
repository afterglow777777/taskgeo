"""Shared constants for the PyBullet SI deployment (2026-10-24).

Pure stdlib + numpy; imported by the physics shard worker, the GPU services, the controller,
status and collect.  Frozen upstream files are only ever *read* and SHA-checked here.
"""
import hashlib
import json
import os
import sys
from multiprocessing.connection import Client
from pathlib import Path

SI = Path(__file__).resolve().parent
BASE = Path(os.environ.get("TASKGEO_PYBULLET_RUNTIME", SI / "runtime")).resolve()
EVAL = Path(os.environ.get("TASKGEO_PYBULLET_EVAL", BASE / "eval")).resolve()
SIM_ROOT = Path(os.environ.get("TASKGEO_PYBULLET_SIM", BASE / "neugraspnet")).resolve()
CURVE = BASE / 'taskgeo_push_press_physics_20261008_01a101bd/grasp_results_curve_20261011'
MAIN = BASE / 'taskgeo_r_mainline_20261005_01a101bd'
VGN_REF = BASE / 'frozen_physics_20260930/formal/vgn'
VIEW30_REF = CURVE / 'view30_v1/runs/overnight001/inputs001'
RUNS = SI / 'runs'
REFS = SI / 'references'
SIMROOTS = SI / 'simroots'

SIM_PY = sys.executable
MAIN_PY = os.environ.get("TASKGEO_PYBULLET_MAIN_PYTHON", sys.executable)
GIGA_PY = os.environ.get("TASKGEO_PYBULLET_GIGA_PYTHON", sys.executable)
TAKEOVER = EVAL / 'evaluation_takeover_20261023'
MODELS = EVAL / 'benchmark_object_sets_20261024/models'

# Frozen sources, verified byte-for-byte before use (never edited).
PINS = {
    'runner': (SI / 'runner.py',
               'b638dd61b9cba4f0944520c67cdb70b66af2bc056bdbaf148215dfb5fd2224d7'),
    'ipc': (MAIN / 'formal/ipc_protocol.py',
            'c6e40608a3eeb71f7e35f427afa98bcdc69408f92446620071f0df70b0018e14'),
    'physics_identity': (BASE / 'taskgeo_rich_contact_full_20261004_01a101bd/external_runtime_identity.json',
                         'f4e84d4de21f0163d483fd272f4e9c430ff9d933e8585e88d2047698b31abda6'),
    'frozen_R_constructor': (MAIN / 'ablations/scratch_adapter.py',
                             '53d7a07d42edf59e5d941b643ea8c8cc6484ae7b4ef94097b4fad6fea1ca755b'),
    'camera30': (SI / 'camera30/camera.py',
                 'faa2abc82a745399f39fc16ce62a7857bd7433187cb98af8ae5432b241f34bf2'),
    'unified_common': (CURVE / 'unified_r30c_v1/common.py',
                       '11fd9f0bac15ed6a65b153b8c8c0095ce64dd4bec4df23411a71bf92eca8aadf'),
    'unified_service': (CURVE / 'unified_r30c_v1/service.py',
                        '122ea20c4798f73a4adc3661a68b769ad86e2575ed8a263178ad07cf70b7bb32'),
    'unified_physwrap': (CURVE / 'unified_r30c_v1/physwrap.py',
                         '4f14a5f5a3d62577b2afbc4384abe88044fd77eeef9bf338574043a55abc6f31'),
    'vgn_server': (BASE / 'frozen_physics_20260930/vgn_server.py',
                   '8681725cb26317fc6ec5867cddab296691a5d11dc2cc951f38ce91e7209d60d2'),
    'graspnet_server': (BASE / 'frozen_physics_20260930/graspnet_server.py',
                        '0860180edf9a5247e1e68be4f15af040539003da232c06e9f071a8a21d315c48'),
    'cgn_native': (BASE / 'contact_egad_eval_20261001/native.py',
                   '69828786328c484fae29af021fcf027a1529959ed5313c6f55f484be09878a93'),
    'cgn_frames': (BASE / 'contact_egad_eval_20261001/frames.py',
                   '41db3b0dbf193af23409c9d2389fdf07b12c5340c4e4f394809f7e70412930b4'),
    'graspgen_server_old': (BASE / 'giga/graspgen/graspgen_server.py',
                            'f73f9c1cd2a0ebbac9ea615d9832928d5a460acbd57fbf1e19eb0f7f588525fb'),
    'graspgen_convention_old': (BASE / 'giga/graspgen/gripper_convention.py',
                                'ccbad84827477d6b1716c94b79f0448fe343852b12b928ea2c50629df4a467cc'),
    'neu_detection': (SIM_ROOT / 'src/experiments/detection_implicit.py',
                      'adbb8a4301e8b2e12156d1e6bd3c0ef02cff26a3f29ebcf38386dfb3b1a3e6d4'),
}

OURS_CHECKPOINT = SI.parents[1] / "models/sim_grasp/final.pt"
OURS_ARCHIVED_SHA = 'bf32e48eb5de06c3ce663f44b6007e31ec841bf27e7366d318d0e98114ee690c'
OURS_INFERENCE_COPY_SHA = 'bfcbc425835080081db327a067a41f9326a2347100e719ecf966364fad83089e'
OURS_APPROVED_SHA = {OURS_ARCHIVED_SHA, OURS_INFERENCE_COPY_SHA}
VGN_CHECKPOINT = BASE / 'giga/GIGA/data/models/vgn_conv.pth'
VGN_SHA = 'ba3391d0805e9c9b178cd18106866313cee808ff2b654f689663e92a814cec4b'
NEU_CHECKPOINT = SIM_ROOT / 'data/networks/neugraspnet_pile_efficient.pt'
NEU_SHA = '284362866bddd1bd0ff36b118db45d4e52cd3ef0684a9f36163f69f7db54ada2'
NEU_KWARGS = {
    "model_path": str(NEU_CHECKPOINT),
    "model_type": "neu_grasp_pn_deeper_efficient", "best": False,
    "qual_th": 0.5, "force_detection": False, "seen_pc_only": False,
    "out_th": 0.1, "resolution": 64, "visualize": False,
    "max_grasp_queries_at_once": 40}

AUTHKEY = os.environ.get("TASKGEO_PYBULLET_SI_AUTH", "").encode()
FIRST_FIELDS = ('round_seed', 'initial_scene_hash', 'initial_objects', 'depth_sha256',
                'camera_extrinsic', 'camera_intrinsic', 'depth_views', 'depth_shape')

# Cells.  'layout' selects the EquiGIGA checkpoint exactly as in the main table
# (packed dex for packed scenes, pile dex for pile/EGAD scenes).
CELLS = {
    'packed60': dict(scene='packed', object_set='packed/test', sim_cwd=str(SIM_ROOT), camera30=False,
                     layout='packed', ref='vgn_packed', pool='giga_packed_test', initial_total=348),
    'egad30': dict(scene='egad', object_set='egad', sim_cwd=str(SIM_ROOT), camera30=False,
                   layout='pile', ref='vgn_egad', pool='egad_eval49', initial_total=489),
    'packed30': dict(scene='packed', object_set='packed/test', sim_cwd=str(SIM_ROOT), camera30=True,
                     layout='packed', ref='view30', pool='giga_packed_test', initial_total=348),
    'gso_pile30': dict(scene='egad', object_set='egad', sim_cwd=str(SIMROOTS / 'gso'), camera30=False,
                       layout='pile', ref='null', pool='gso'),
    'gso_packed60': dict(scene='packed', object_set='packed/test', sim_cwd=str(SIMROOTS / 'gso'), camera30=False,
                         layout='packed', ref='null', pool='gso'),
    'gnu_pile30': dict(scene='egad', object_set='egad', sim_cwd=str(SIMROOTS / 'graspnet_unseen'), camera30=False,
                       layout='pile', ref='null', pool='graspnet_unseen'),
    'gnu_packed60': dict(scene='packed', object_set='packed/test', sim_cwd=str(SIMROOTS / 'graspnet_unseen'),
                         camera30=False, layout='packed', ref='null', pool='graspnet_unseen'),
}
OLD_CELLS = ('packed60', 'egad30', 'packed30')
NEW_CELLS = ('gso_pile30', 'gso_packed60', 'gnu_pile30', 'gnu_packed60')

# Runner method slot: the frozen runner only distinguishes vgn (needs grid40),
# neugraspnet (in-process detector constructor) and remote point planners.  Remote
# baselines that the frozen runner does not name use the 'ours' remote slot exactly as
# the main-table view30/EquiGIGA wrappers did; the real method is in si_manifest.json.
METHODS = {
    'ours': dict(slot='ours', transport='ours_ipc'),
    'vgn': dict(slot='vgn', transport='vgn_legacy'),
    'neugraspnet': dict(slot='neugraspnet', transport='neu_proxy'),
    'graspnet': dict(slot='graspnet', transport='si'),
    'graspgen_fixed': dict(slot='graspgen', transport='si'),
    'contact_graspnet': dict(slot='ours', transport='si'),
    'contact_graspnet_sorted': dict(slot='ours', transport='si'),
    'equigiga': dict(slot='ours', transport='si'),
    'economicgrasp': dict(slot='ours', transport='si'),
    'icgnet': dict(slot='ours', transport='si'),
    'null_reference': dict(slot='ours', transport='null'),
}
OLD_CELL_METHODS = ('graspgen_fixed', 'economicgrasp', 'icgnet')
# 2026-10-24 diagnosis variants, run on all seven cells.
DIAG_METHODS = ('contact_graspnet_sorted',)
NEW_CELL_METHODS = ('ours', 'vgn', 'graspgen_fixed', 'contact_graspnet', 'graspnet', 'equigiga',
                    'economicgrasp', 'icgnet', 'neugraspnet')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_pin(name):
    path, expected = PINS[name]
    need(sha(path) == expected, 'Frozen source differs: %s (%s)' % (name, path))
    return str(path), expected


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(str(tmp), str(path))


def append_jsonl(path, value):
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, allow_nan=False) + '\n')
        f.flush()


def jsonl(path, allow_tail=True):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        need(allow_tail, 'Unterminated JSONL: %s' % path)
        data = data[:data.rfind(b'\n') + 1]
    return [json.loads(x) for x in data.splitlines() if x.strip()]


def round_seed(r, seed=0):
    import numpy as np
    return int(np.random.SeedSequence([seed, r]).generate_state(1)[0])


def call_seed(r, attempt, seed=0):
    import numpy as np
    return int(np.random.SeedSequence([seed, r, attempt, 99]).generate_state(1)[0])


def seed_map(rounds=100):
    result = {}
    for r in range(rounds):
        for attempt in range(64):
            s = call_seed(r, attempt)
            need(s not in result and s != 2147483000, 'Call-seed identity collision')
            result[s] = (r, attempt)
    result[2147483000] = (0, 0)
    return result


def rpc_call(port, message, authkey=AUTHKEY, timeout_note=''):
    conn = Client(('127.0.0.1', port), authkey=authkey)
    try:
        conn.send(message)
        answer = conn.recv()
    finally:
        conn.close()
    need(isinstance(answer, dict), 'RPC non-dict answer')
    need('error' not in answer and answer.get('ok') is True, 'RPC error from port %s: %s' % (port, answer.get('error')))
    return answer


def shard_dir(cell, method, start, end):
    return RUNS / cell / method / 'shards' / ('r%03d_%03d' % (start, end))


# ---------------------------------------------------------------------------------------------------
# 2026-10-24 (evening) extension, additive: every dataset at three camera polar angles (0/30/60 deg
# from vertical; the user calls 0 deg "90") and two more adapter variants.  Existing cells, methods
# and references above are unchanged.
# Camera: camera_polar_v1/camera.py, a versioned camera-only override of the frozen runner's
# acquire_observation in the manner of view30_v1/camera.py (theta > 0: frozen camera_on_sphere;
# theta = 0: its theta->0+ limit at the cell azimuth, see that file).  Each view cell keeps its base
# protocol's layout, noise, radius 0.6 m, look-at and azimuth and changes only the polar angle.
PINS['camera_polar_v1'] = (SI / 'camera_polar_v1/camera.py', '1f99ca03cd8f7d78eae0417027e3579b838ff17325b867ef454e013e6cd6560a')


def _view(base_cell, base, polar):
    spec = {k: v for k, v in CELLS[base_cell].items() if k not in ('ref', 'initial_total')}
    spec.update(camera30=False, ref='null', camera=dict(version='camera_polar_v1', base=base, polar_deg=polar))
    return spec


VIEW_CELLS_SPEC = {
    'packed00': _view('packed60', 'packed', 0),          # GIGA packed; packed30 stays the 30-deg packed cell
    'egad00': _view('egad30', 'top', 0),
    'egad60': _view('egad30', 'top', 60),
    'gso_pile00': _view('gso_pile30', 'top', 0),
    'gso_pile60': _view('gso_pile30', 'top', 60),
    'gnu_pile00': _view('gnu_pile30', 'top', 0),
    'gnu_pile60': _view('gnu_pile30', 'top', 60),
    'gso_packed00': _view('gso_packed60', 'packed', 0),
    'gso_packed30': _view('gso_packed60', 'packed', 30),
    'gnu_packed00': _view('gnu_packed60', 'packed', 0),
    'gnu_packed30': _view('gnu_packed60', 'packed', 30),
}
CELLS.update(VIEW_CELLS_SPEC)
VIEW_CELLS = tuple(VIEW_CELLS_SPEC)
NULL_REF_CELLS = NEW_CELLS + VIEW_CELLS

# graspgen_orig: the main-table GraspGen adapter (pinned graspgen_server_old + graspgen_convention_old)
# served unchanged over the frozen runner's own 'graspgen' remote slot and authkey.
# economicgrasp_cf: EconomicGrasp with the main-table GraspNet adapter's post-processing.
METHODS['graspgen_orig'] = dict(slot='graspgen', transport='graspgen_legacy')
METHODS['economicgrasp_cf'] = dict(slot='ours', transport='si')
VIEW_CELL_METHODS = ('ours', 'vgn', 'neugraspnet', 'equigiga', 'graspnet', 'contact_graspnet',
                     'contact_graspnet_sorted', 'graspgen_orig', 'graspgen_fixed', 'economicgrasp',
                     'economicgrasp_cf', 'icgnet')
EXTRA_COMBOS = tuple((c, 'graspgen_orig') for c in NEW_CELLS) + \
    tuple((c, 'economicgrasp_cf') for c in OLD_CELLS + NEW_CELLS)


def all_combos():
    combos = []
    for cell in OLD_CELLS:
        combos += [(cell, m) for m in OLD_CELL_METHODS]
    for cell in NEW_CELLS:
        combos += [(cell, m) for m in NEW_CELL_METHODS]
    for cell in OLD_CELLS + NEW_CELLS:
        combos += [(cell, m) for m in DIAG_METHODS]
    combos += list(EXTRA_COMBOS)
    for cell in VIEW_CELLS:
        combos += [(cell, m) for m in VIEW_CELL_METHODS]
    combos += list(CHECK_COMBOS)
    for cell in INPUT_DIAG_CELLS:
        combos += [(cell, m) for m in INPUT_DIAG_METHODS]
    combos += [c for c in globals().get('DEPTHPC_EXT_COMBOS', ())]
    combos += [c for c in globals().get('OURS_V2_COMBOS', ())]
    return combos


# Reproduction check, not a table row: graspgen_orig on packed60 vs the main-table GraspGen packed run
# (frozen_physics_20260930/formal/graspgen/packed/summary.json: 158 / 283, GSR 0.558).  The main table's
# per-round GraspGen records are not on this server, so this replaces the per-round candidate check.
CHECK_COMBOS = (('packed60', 'graspgen_orig'),)


# ---------------------------------------------------------------------------------------------------
# 2026-10-24 night, additive: input / approach-cone diagnosis variants (new rows; nothing replaced).
#  *_depthpc : the planner's `pts` are replaced by the dense back-projection of the same noisy depth image
#              the runner integrated (same intrinsics/extrinsic), cropped only to x, y in [0, 0.3],
#              z in [0.04, 0.3] (table kept, no downsampling); ours keeps its native table removal
#              (z >= sim.lower z = table + 5 mm).  graspgen_fixed also uses it as its collision scene.
#  *_cone60  : from the method's complete native ranked list, the first candidate with
#              arccos(-a_z) <= 60 deg (a = approach = R[:, 2], VGN convention) is executed; none -> no output.
#              Applied in siwrap for every method identically; ours uses the full-list service 'ours_list'.
INPUT_DIAG_CELLS = ('egad30', 'packed60', 'gso_pile30', 'gnu_packed60')
DEPTHPC_BASES = ('ours', 'graspnet', 'economicgrasp', 'contact_graspnet', 'graspgen_fixed', 'icgnet')
CONE_BASES = ('ours', 'vgn', 'neugraspnet', 'equigiga', 'graspnet', 'contact_graspnet', 'graspgen_orig',
              'economicgrasp', 'icgnet')
CONE_DEG = 60.0
DEPTHPC_XY = (0.0, 0.3)
DEPTHPC_Z = (0.04, 0.3)


def _diag_variant(base, depthpc, cone):
    spec = dict(METHODS[base])
    spec.update(base=base, depthpc=bool(depthpc), cone=CONE_DEG if cone else None,
                service='ours_list' if (base == 'ours' and cone) else base)
    return spec


INPUT_DIAG_METHODS = []
for _b in DEPTHPC_BASES:
    METHODS[_b + '_depthpc'] = _diag_variant(_b, True, False)
    INPUT_DIAG_METHODS.append(_b + '_depthpc')
for _b in CONE_BASES:
    METHODS[_b + '_cone60'] = _diag_variant(_b, False, True)
    INPUT_DIAG_METHODS.append(_b + '_cone60')
for _b in DEPTHPC_BASES:
    METHODS[_b + '_depthpc_cone60'] = _diag_variant(_b, True, True)
    INPUT_DIAG_METHODS.append(_b + '_depthpc_cone60')
INPUT_DIAG_METHODS = tuple(INPUT_DIAG_METHODS)


def service_of(method):
    return METHODS[method].get('service', method)


def base_of(method):
    return METHODS[method].get('base', method)


# 2026-10-24 night (2): native-input reporting -- the six *_depthpc variants (no cone), implementation
# unchanged, on every remaining cell; queued after all other shards (controller), own smoke gates
# control/gates/ext_depthpc_<method>.ok (1 round on packed30 and egad00).
DEPTHPC_EXT_CELLS = ('packed30', 'gso_packed60', 'gnu_pile30') + VIEW_CELLS
DEPTHPC_EXT_METHODS = tuple(b + '_depthpc' for b in DEPTHPC_BASES)
DEPTHPC_EXT_COMBOS = tuple((c, m) for c in DEPTHPC_EXT_CELLS for m in DEPTHPC_EXT_METHODS)


# 2026-10-24 night (3), additive:
#  * graspgen_fixed_depthpc(+_cone60) run on their own service 'graspgen_fixed_dense' (clusters > 8192 points
#    randomly downsampled before GraspGen's native preprocessing; resource-only, see the service docstring);
#  * icgnet_depthpc(+_cone60) run on 'icgnet_v2' (invalid native rotations dropped; completed v1 rows kept);
#  * ours_depthpc_v2(+_cone60): ours' table removal by RANSAC plane segmentation instead of the fixed z cut
#    (dex depth-scale noise lifts the whole table above table + 5 mm); queued after all gated work.
for _m in ('graspgen_fixed_depthpc', 'graspgen_fixed_depthpc_cone60'):
    METHODS[_m]['service'] = 'graspgen_fixed_dense'
for _m in ('icgnet_depthpc', 'icgnet_depthpc_cone60'):
    METHODS[_m]['service'] = 'icgnet_v2'
OURS_TABLE_PLANE = dict(distance_threshold=0.005, ransac_n=3, num_iterations=1000, seed=0, max_normal_angle_deg=10.0,
                        keep_above_plane_m=0.005)
METHODS['ours_depthpc_v2'] = dict(_diag_variant('ours', True, False), depthpc_table='plane_v2')
METHODS['ours_depthpc_v2_cone60'] = dict(_diag_variant('ours', True, True), depthpc_table='plane_v2')
OURS_V2_METHODS = ('ours_depthpc_v2', 'ours_depthpc_v2_cone60')
OURS_V2_COMBOS = tuple((c, 'ours_depthpc_v2') for c in INPUT_DIAG_CELLS + DEPTHPC_EXT_CELLS) + \
    tuple((c, 'ours_depthpc_v2_cone60') for c in INPUT_DIAG_CELLS)


# 2026-10-24 night (4): ICG-Net adapter v2 (strict 1e-3 orthonormality filter) withdrawn; icgnet_depthpc(+cone60)
# use v3 = v1 (scipy Rotation.from_matrix projection) + drop of non-projectable matrices (non-finite or det <= 1e-6).
for _m in ('icgnet_depthpc', 'icgnet_depthpc_cone60'):
    METHODS[_m]['service'] = 'icgnet_v3'

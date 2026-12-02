"""PyBullet SI shard worker (SIM venv, CPU only).

Runs the byte-pinned frozen physics runner (frozen_physics_20260930/runner.py, sha a1e6f3ed...)
unchanged: same main body, seeds, scene generation, observation, executor, stop rule and
warm-up.  Only these module-level bindings are replaced, as in the main-table wrappers
(unified_r30c_v1/physwrap.py, view30_v1/worker_unified.py, equigiga_common_v1/worker.py):

  * runner.RemotePlanner -> authenticated transport to this method's GPU/CPU service,
    with a first-frame check against the cell reference *before* inference;
  * runner.append_json   -> first-frame check of every attempt-0 trial row before it is written;
  * runner.read_jsonl    -> round-range sharding: rounds outside [start, end) are presented to
    the runner as already completed (in memory only; never written).  Rounds are independent
    in the frozen runner (per-round SeedSequence seeds, full world reset), and a shard is
    exactly the frozen runner's own resume path (warm-up, then the first unfinished round);
  * (neugraspnet only) the in-process NeuGraspImplicit constructor -> proxy to a CUDA service
    running the same detector code/weights/kwargs, with the caller's exact NumPy/Python RNG
    state forwarded;
  * read-only taps that copy (never modify) the depth image (neugraspnet) or the uncropped
    TSDF-120 cloud (graspgen_fixed collision scene, see services/graspgen_fixed_v1.py).
packed30 additionally installs the frozen view30_v1/camera.py camera branch (sha-pinned).
"""
import argparse
import importlib
import importlib.util
import json
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import si_common as C  # noqa: E402
from si_common import need  # noqa: E402

WARMUP_SEED = 2147483000


def load_private(name, modname):
    path, _ = C.check_pin(name)
    spec = importlib.util.spec_from_file_location(modname, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_physics(sim_cwd):
    C.check_pin('physics_identity')
    identity = C.read_json(C.PINS['physics_identity'][0])['identity']
    verified = {}
    cwd = Path(sim_cwd).resolve()
    for name, expected in identity['files_sha256'].items():
        if name.startswith(('src/simulation/', 'src/utils/', 'data/urdfs/panda/', 'data/urdfs/setup/')):
            roots = [C.SIM_ROOT]
            if cwd != C.SIM_ROOT.resolve() and name.startswith('data/'):
                roots.append(cwd)          # the copy actually loaded from the new cell's cwd
            for root in roots:
                path = root / name
                need(C.sha(path) == expected, 'Frozen physical dependency differs: %s' % path)
                verified[str(path)] = expected
    for name in ('numpy', 'open3d', 'pybullet'):
        module = importlib.import_module(name)
        expected = identity['packages'][name]['module_sha256']
        need(C.sha(module.__file__) == expected, 'Frozen physical package module differs: ' + name)
        verified[str(module.__file__)] = expected
    return verified


def vgn_reference(scene, initial_total):
    path = C.VGN_REF / scene
    rounds = C.jsonl(path / 'rounds.jsonl', allow_tail=False)
    trials = C.jsonl(path / 'trials.jsonl', allow_tail=False)
    first = {t['round']: t for t in trials if t.get('attempt') == 0}
    need(len(rounds) == 100 and set(first) == set(range(100)), 'Complete VGN seed0 100-round reference required')
    need(all(r.get('seed') == 0 for r in rounds + trials), 'Foreign reference seed')
    manifest = C.read_json(path / 'manifest.json')
    need(manifest.get('method') == 'vgn' and manifest.get('scene') == scene, 'Reference must be legacy VGN of this scene')
    need(manifest.get('runner_sha256') == C.PINS['runner'][1], 'VGN reference uses a different physical runner')
    need(sum(r['initial_objects'] for r in rounds) == initial_total, 'Unexpected initial object total')
    ref = {r: {k: first[r][k] for k in C.FIRST_FIELDS if k in first[r]} for r in range(100)}
    for r in range(100):
        need(ref[r].get('depth_sha256') and ref[r].get('initial_scene_hash'), 'Reference is missing scene/depth evidence')
    return ref, {str(path / n): C.sha(path / n) for n in ('manifest.json', 'rounds.jsonl', 'trials.jsonl')}


def load_reference(cell):
    spec = C.CELLS[cell]
    if spec['ref'] == 'vgn_packed':
        return vgn_reference('packed', 348)
    if spec['ref'] == 'vgn_egad':
        return vgn_reference('egad', 489)
    if spec['ref'] == 'view30':
        legacy, shas = vgn_reference('packed', 348)
        m = C.read_json(C.VIEW30_REF / 'manifest.json')
        need(m.get('schema') == 'view30_onlyobserve_reference.v1' and m.get('rounds') == 100 and m.get('seed') == 0
             and m.get('noise') == 'dex' and m.get('model_called') is False and m.get('actions_executed') == 0,
             'Invalid view30 reference provenance')
        need(m.get('first_frames_sha256') == C.sha(C.VIEW30_REF / 'first_frames.jsonl'), 'view30 reference bytes drift')
        need(m.get('camera', {}).get('original_runner_sha256') == C.PINS['runner'][1]
             and m.get('camera', {}).get('camera_wrapper_sha256') == C.PINS['camera30'][1], 'view30 camera source drift')
        rows = {x['round']: x for x in C.jsonl(C.VIEW30_REF / 'first_frames.jsonl', allow_tail=False)}
        need(set(rows) == set(range(100)), 'view30 reference incomplete')
        ref = {}
        for r in range(100):
            x = rows[r]
            need(x.get('seed') == 0 and x.get('call_seed') == C.call_seed(r, 0), 'view30 reference seed mismatch')
            need(x['initial_scene_hash'] == legacy[r]['initial_scene_hash'] and
                 x['initial_objects'] == legacy[r]['initial_objects'], 'view30 legacy scene mismatch')
            ref[r] = {k: x[k] for k in C.FIRST_FIELDS if k in x}
            for k in ('round_seed', 'initial_scene_hash', 'initial_objects'):
                ref[r][k] = legacy[r][k]
        shas.update({str(C.VIEW30_REF / n): C.sha(C.VIEW30_REF / n) for n in ('manifest.json', 'first_frames.jsonl')})
        return ref, shas
    path = C.REFS / cell
    m = C.read_json(path / 'manifest.json')
    need(m.get('schema') == 'pybullet_si_null_reference.v1' and m.get('cell') == cell, 'Wrong null reference')
    need(m.get('first_frames_sha256') == C.sha(path / 'first_frames.jsonl'), 'Null reference bytes drift')
    om = C.SIMROOTS / spec['pool'] / 'OBJECT_MANIFEST.json'
    need(m.get('object_manifest_sha256') == C.sha(om), 'Object pool changed after the reference was written')
    rows = {x['round']: x for x in C.jsonl(path / 'first_frames.jsonl', allow_tail=False)}
    need(set(rows) == set(range(100)), 'Null reference incomplete')
    ref = {r: {k: rows[r][k] for k in C.FIRST_FIELDS if k in rows[r]} for r in range(100)}
    for r in range(100):
        need(ref[r]['round_seed'] == C.round_seed(r), 'Null reference round seed mismatch')
    return ref, {str(path / n): C.sha(path / n) for n in ('manifest.json', 'first_frames.jsonl')}


def proper(R):
    R = np.asarray(R, dtype=float)
    return (R.shape == (3, 3) and np.isfinite(R).all() and np.allclose(R.T @ R, np.eye(3), atol=1e-4)
            and abs(np.linalg.det(R) - 1) < 1e-4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cell', choices=sorted(C.CELLS), required=True)
    p.add_argument('--method', choices=sorted(C.METHODS), required=True)
    p.add_argument('--round-start', type=int, required=True)
    p.add_argument('--round-end', type=int, required=True)
    p.add_argument('--port', type=int, default=0)
    p.add_argument('--identity-sha256', default='')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    need(0 <= a.round_start < a.round_end <= 100, 'Invalid round range')
    cell, method = C.CELLS[a.cell], C.METHODS[a.method]
    base = method.get('base', a.method)              # diagnosis variants run their base method's service
    use_depthpc = bool(method.get('depthpc'))
    cone_deg = method.get('cone')
    need(method['transport'] in ('neu_proxy', 'null') or a.port, 'Remote method requires --port')
    out = a.out.resolve()
    need(C.RUNS.resolve() in out.parents or C.REFS.resolve() in out.parents, 'Output must be under runs/ or references/')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    sources = {n: C.check_pin(n)[1] for n in ('runner', 'ipc', 'physics_identity')}
    if cell['camera30']:
        sources['camera30'] = C.check_pin('camera30')[1]
    if cell.get('camera'):
        sources['camera_polar_v1'] = C.check_pin('camera_polar_v1')[1]
    mapping = C.seed_map(100)
    ipc = load_private('ipc', '_si_private_ipc')
    reference, reference_sha = (None, {}) if a.method == 'null_reference' else load_reference(a.cell)
    runner = load_private('runner', '_si_private_runner')
    frozen_main = runner.main.__code__.co_code
    camera = None
    if cell['camera30']:
        cam = load_private('camera30', '_si_private_camera30')
        camera = cam.install(runner)
    if cell.get('camera'):
        cs = cell['camera']
        need(not cell['camera30'] and cs.get('version') == 'camera_polar_v1', 'Unexpected camera spec')
        need((cs['base'] == 'packed') == (cell['scene'] != 'egad'), 'Camera base must match the frozen sideview branch')
        campv = load_private('camera_polar_v1', '_si_private_camera_polar_v1')
        camera = campv.install(runner, cs['base'], cs['polar_deg'])

    os.chdir(cell['sim_cwd'])
    sys.path.insert(0, str(C.SIM_ROOT.parent))
    physical = check_physics(cell['sim_cwd'])
    import torch
    torch.set_num_threads(int(os.environ.get('SI_TORCH_THREADS', '1')))
    torch.set_num_interop_threads(1)
    import tqdm
    tqdm.tqdm.monitor_interval = 0

    capture = {}
    taps = []
    if base == 'neugraspnet' or use_depthpc:
        misc = importlib.import_module('neugraspnet.src.utils.misc')
        original_noise = misc.apply_noise

        def apply_noise_tap(*args, **kwargs):
            value = original_noise(*args, **kwargs)
            capture['depth'] = value
            return value
        misc.apply_noise = apply_noise_tap
        taps.append('read-only depth copy after apply_noise (%s)' % (
            'neugraspnet stub camera' if base == 'neugraspnet' else 'depthpc: dense depth back-projection'))
    if base == 'graspgen_fixed' and not use_depthpc:
        perception = importlib.import_module('neugraspnet.src.utils.perception')
        original_cloud = perception.TSDFVolume.get_cloud

        def get_cloud_tap(self, *args, **kwargs):
            value = original_cloud(self, *args, **kwargs)
            if self.resolution == 120:
                capture['cloud120'] = np.array(value.points, dtype=np.float64, copy=True)
            return value
        perception.TSDFVolume.get_cloud = get_cloud_tap
        taps.append('read-only copy of the uncropped TSDF-120 cloud (graspgen_fixed collision scene)')

    state = dict(prechecked=set(), calls=0)
    worker_id = '%s_%s_r%03d_%03d' % (a.cell, a.method, a.round_start, a.round_end)

    def index(seed):
        need(seed in mapping, 'Call seed outside frozen mapping; never invent indices')
        if seed == WARMUP_SEED:
            return None, None
        r, k = mapping[seed]
        need(a.round_start <= r < a.round_end, 'Call seed outside this shard')
        return r, k

    def precheck(sim, seed, observation=None, depth_sha=None):
        r, k = index(seed)
        if r is None or k != 0 or reference is None:
            return r, k
        actual = dict(round_seed=C.round_seed(r), initial_scene_hash=runner.digest(runner.scene_snapshot(sim)),
                      initial_objects=sim.num_objects)
        if observation is not None:
            actual.update({f: observation[f] for f in C.FIRST_FIELDS if f in observation})
        if depth_sha is not None:
            actual['depth_sha256'] = depth_sha
        for f in C.FIRST_FIELDS:
            if f in actual and f in reference[r]:
                need(actual[f] == reference[r][f], 'First-frame reference mismatch before inference: round %d field %s' % (r, f))
        state['prechecked'].add(r)
        return r, k

    def rid_for(seed, r, k):
        return dict(experiment='pybullet_si_20261024', worker=worker_id + ('_warmup' if r is None else ''),
                    method='R', seed=0, round=0 if r is None else r, attempt=0 if k is None else k, call_seed=int(seed))

    original_transport = runner.RemotePlanner
    service_meta = {}

    def depth_points(sim, observation):
        """Dense back-projection of the observed (noisy) depth image, same intrinsics/extrinsic, world frame."""
        import hashlib
        depth = capture.pop('depth')
        need(hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest() == observation['depth_sha256'],
             'depth tap differs from the observed depth')
        d = np.asarray(depth, dtype=np.float64)
        K = np.asarray(observation['camera_intrinsic'], dtype=np.float64)
        E = np.asarray(observation['camera_extrinsic'], dtype=np.float64)          # world -> camera
        vv, uu = np.indices(d.shape)
        ok = np.isfinite(d) & (d > 0)
        z = d[ok]
        cam = np.stack([(uu[ok] - K[0, 2]) * z / K[0, 0], (vv[ok] - K[1, 2]) * z / K[1, 1], z], axis=1)
        world = (cam - E[:3, 3]) @ E[:3, :3]                                         # R^T (p - t)
        plane_v2 = method.get('depthpc_table') == 'plane_v2'
        zmin = float(sim.lower[2]) if (base == 'ours' and not plane_v2) else C.DEPTHPC_Z[0]   # ours v1: fixed z cut
        keep = ((world[:, 0] >= C.DEPTHPC_XY[0]) & (world[:, 0] <= C.DEPTHPC_XY[1]) &
                (world[:, 1] >= C.DEPTHPC_XY[0]) & (world[:, 1] <= C.DEPTHPC_XY[1]) &
                (world[:, 2] >= zmin) & (world[:, 2] <= C.DEPTHPC_Z[1]))
        pts = np.ascontiguousarray(world[keep])
        plane_info = None
        if plane_v2:
            pts, plane_info = remove_table_plane(sim, pts)
        info = dict(n_points=int(len(pts)), points_sha256=hashlib.sha256(pts.tobytes()).hexdigest(), z_min=zmin,
                    n_below_table_plus_5mm=int((pts[:, 2] < float(sim.lower[2])).sum()) if len(pts) else 0,
                    n_tsdf_points=None)
        if plane_info is not None:
            info['table_plane'] = plane_info
        return pts, info

    def remove_table_plane(sim, pts):
        """ours_depthpc_v2: RANSAC table plane (Open3D segment_plane, fixed seed); keep points > 5 mm above it."""
        import open3d as o3d
        P = C.OURS_TABLE_PLANE
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(pts)
        o3d.utility.random.seed(P['seed'])
        model, inliers = cloud.segment_plane(distance_threshold=P['distance_threshold'], ransac_n=P['ransac_n'],
                                             num_iterations=P['num_iterations'])
        abcd = np.asarray(model, dtype=np.float64)
        norm = np.linalg.norm(abcd[:3])
        if norm > 0 and abcd[2] < 0:
            abcd = -abcd
        angle = float(np.degrees(np.arccos(np.clip(abcd[2] / norm, -1, 1)))) if norm > 0 else 180.0
        if norm > 0 and angle < P['max_normal_angle_deg'] and len(inliers) > 0:
            abcd = abcd / norm
            signed = pts @ abcd[:3] + abcd[3]
            kept = np.ascontiguousarray(pts[signed > P['keep_above_plane_m']])
            zc = -(abcd[0] * 0.15 + abcd[1] * 0.15 + abcd[3]) / abcd[2]
            zplane = -(abcd[0] * kept[:, 0] + abcd[1] * kept[:, 1] + abcd[3]) / abcd[2] if len(kept) else np.zeros(0)
            return kept, dict(fit='plane', plane=abcd.tolist(), normal_angle_deg=angle, n_inliers=len(inliers),
                              plane_height_at_center_m=float(zc), n_points_after=int(len(kept)),
                              n_below_plane_plus_5mm=int((kept[:, 2] < zplane + 0.005).sum()) if len(kept) else 0)
        kept = np.ascontiguousarray(pts[pts[:, 2] >= float(sim.lower[2])])
        return kept, dict(fit='fallback_fixed_z', plane=abcd.tolist(), normal_angle_deg=angle, n_inliers=len(inliers),
                          plane_height_at_center_m=None, n_points_after=int(len(kept)), n_below_plane_plus_5mm=None)

    def cone_filter(grasps, rot):
        angles = []
        for g in grasps:
            ax = np.asarray(rot(g), dtype=float)[:, 2]
            angles.append(float(np.degrees(np.arccos(np.clip(-ax[2], -1.0, 1.0)))))
        feasible = [i for i, x in enumerate(angles) if x <= cone_deg]
        pick = feasible[0] if feasible else None
        info = dict(cone_deg=cone_deg, n_total=len(grasps), n_cone_feasible=len(feasible), pick_index=pick,
                    n_cone_rejected_before_pick=pick if pick is not None else len(grasps),
                    n_cone_rejected_total=len(grasps) - len(feasible),
                    pick_angle_deg=angles[pick] if pick is not None else None,
                    first_angle_deg=angles[0] if angles else None)
        return feasible, info

    def dict_rot(g):
        return g['R']

    if method['transport'] == 'ours_ipc':
        class Transport:
            def __init__(self, port, authkey=None, needs_grid40=False):
                need(port == a.port and not needs_grid40, 'Unexpected legacy remote constructor')
                self.remote = ipc.RemotePlanner(port, a.identity_sha256)
                self.metadata = self.remote.metadata
                ident = self.metadata['identity']
                self.checkpoint_sha = ident.get('checkpoint_sha256')
                need(self.checkpoint_sha in C.OURS_APPROVED_SHA and
                     str(ident.get('model_identity', {}).get('training_kind')).startswith('unified_grasp_push_press_'),
                     'Unified service/model identity differs')
                service_meta.update(identity_sha256=a.identity_sha256, checkpoint_sha256=self.checkpoint_sha)
                need(bool(cone_deg) == (ident.get('si_list_mode') == 'full_ranked_minus_native_veto'),
                     'cone variants need the full-list ours service; others the normal one')

            def plan(self, sim, tsdf, grid40, pc, seed, observation):
                r, k = precheck(sim, seed, observation)
                rid = rid_for(seed, r, k)
                extra = {}
                pts = np.asarray(pc.points)
                if use_depthpc:
                    pts, extra['depthpc'] = depth_points(sim, observation)
                    extra['depthpc']['n_tsdf_points'] = len(pc.points)
                answer = self.remote.plan('R', pts, sim.size, observation['camera_extrinsic'], rid)
                grasps = answer['grasps']
                if cone_deg:
                    extra['first_candidate'] = grasps[0] if grasps else None
                    feasible, extra['cone'] = cone_filter(grasps, dict_rot)
                    extra['native_list_diag'] = {kk: answer['diagnostics'].get(kk) for kk in ('n_full_ranked', 'n_native_veto_rejected')}
                    grasps = [grasps[i] for i in feasible]
                runner_append(out / 'ipc_binding.jsonl', dict(request_id=rid, server_identity_sha256=a.identity_sha256,
                    checkpoint_sha256=self.checkpoint_sha, request_payload_sha256=answer['request_payload_sha256'],
                    native_plan_s=answer['t_plan'], n_grasps=len(answer['grasps']), **extra))
                return grasps, float(answer['t_plan'])
        runner.RemotePlanner = Transport
    elif method['transport'] == 'vgn_legacy':
        class Transport(original_transport):
            def __init__(self, port, authkey=None, needs_grid40=False):
                need(port == a.port and needs_grid40, 'VGN requires the frozen grid40 constructor')
                super().__init__(port, authkey or runner.AUTHKEY, needs_grid40)
                meta = self.metadata
                need(meta.get('checkpoint') == str(C.VGN_CHECKPOINT) and meta.get('config') ==
                     {'best': True, 'force_detection': True, 'qual_th': 0.9, 'out_th': 0.1}, 'VGN server config differs')
                service_meta.update(checkpoint=meta.get('checkpoint'), config=meta.get('config'))

            def plan(self, sim, tsdf, grid40, pc, seed, observation):
                r, k = precheck(sim, seed, observation)
                grasps, t = super().plan(sim, tsdf, grid40, pc, seed, observation)
                extra = {}
                if cone_deg:
                    feasible, extra['cone'] = cone_filter(grasps, dict_rot)
                    grasps = [grasps[i] for i in feasible]
                runner_append(out / 'ipc_binding.jsonl', dict(request_id=rid_for(seed, r, k), n_grasps=len(grasps), t_plan=t,
                                                              **extra))
                return grasps, t
        runner.RemotePlanner = Transport
    elif method['transport'] == 'si':
        class Transport:
            def __init__(self, port, authkey=None, needs_grid40=False):
                need(port == a.port and not needs_grid40, 'Unexpected constructor')
                self.metadata = C.rpc_call(a.port, dict(cmd='ping'))
                need(self.metadata.get('identity_sha256') == a.identity_sha256 and
                     C.digest(self.metadata['identity']) == a.identity_sha256 and
                     self.metadata['identity'].get('method') == base, 'Service identity mismatch')
                ident = self.metadata['identity']
                if base == 'graspgen_fixed':
                    need(bool(ident.get('cluster_downsample')) == use_depthpc,
                         'graspgen_fixed depthpc variants (and only they) use the dense service')
                if base == 'icgnet':
                    need((ident.get('adapter_version') == 'icgnet_v3_degenerate_filter') == use_depthpc,
                         'icgnet depthpc variants (and only they) use the v3 adapter')
                service_meta.update(identity_sha256=a.identity_sha256)

            def plan(self, sim, tsdf, grid40, pc, seed, observation):
                r, k = precheck(sim, seed, observation)
                rid = rid_for(seed, r, k)
                extra = {}
                pts = np.asarray(pc.points, dtype=np.float64)
                if use_depthpc:
                    pts, extra['depthpc'] = depth_points(sim, observation)
                    extra['depthpc']['n_tsdf_points'] = len(pc.points)
                payload = dict(cmd='plan', method=base, request_id=rid, seed=int(seed), layout=cell['layout'],
                               pts=pts, size=float(sim.size),
                               camera_extrinsic=observation['camera_extrinsic'],
                               camera_intrinsic=observation['camera_intrinsic'],
                               depth_sha256=observation['depth_sha256'])
                if base == 'equigiga':
                    payload['grid40'] = np.asarray(grid40.get_grid(), dtype=np.float32)
                if base == 'graspgen_fixed' and use_depthpc:
                    payload['cloud120_uncropped'] = pts          # collision scene: the whole depth cloud, table included
                elif base == 'graspgen_fixed':
                    need('cloud120' in capture, 'uncropped TSDF-120 tap missing')
                    payload['cloud120_uncropped'] = capture.pop('cloud120')
                t0 = time.perf_counter()
                answer = C.rpc_call(a.port, payload)
                rtt = time.perf_counter() - t0
                need(answer.get('request_id') == rid and answer.get('identity_sha256') == a.identity_sha256,
                     'Per-call identity mismatch')
                grasps = answer['grasps']
                for g in grasps:
                    need(set(g) == {'R', 't', 'width', 'score'} and proper(g['R']) and
                         np.isfinite(np.asarray(g['t'], dtype=float)).all() and len(g['t']) == 3 and
                         0 <= float(g['width']) <= 0.08 + 1e-6 and np.isfinite(float(g['score'])),
                         'Malformed grasp from service (no clipping or repair here)')
                n_native = len(grasps)
                if cone_deg:
                    feasible, extra['cone'] = cone_filter(grasps, dict_rot)
                    grasps = [grasps[i] for i in feasible]
                runner_append(out / 'ipc_binding.jsonl', dict(request_id=rid, server_identity_sha256=a.identity_sha256,
                    n_grasps=n_native, service_t_plan=answer['t_plan'], rpc_roundtrip_s=rtt,
                    diagnostics=answer.get('diagnostics', {}), **extra))
                return grasps, float(answer['t_plan'])
        runner.RemotePlanner = Transport
    elif method['transport'] == 'graspgen_legacy':
        # Main-table GraspGen path: the frozen runner's own RemotePlanner ('graspgen' slot, its authkey)
        # talking to the pinned old graspgen_server.py; only the first-frame precheck is added.
        class Transport(original_transport):
            def __init__(self, port, authkey=None, needs_grid40=False):
                need(port == a.port and not needs_grid40 and authkey == os.environ.get("TASKGEO_PYBULLET_GRASPGEN_AUTH", "").encode(),
                     'Unexpected GraspGen legacy constructor')
                super().__init__(port, authkey, needs_grid40)
                need(self.metadata.get('ok') is True, 'GraspGen legacy ping failed')
                service_meta.update(server='graspgen_server_old', server_sha256=C.PINS['graspgen_server_old'][1],
                                    convention_sha256=C.PINS['graspgen_convention_old'][1])

            def plan(self, sim, tsdf, grid40, pc, seed, observation):
                r, k = precheck(sim, seed, observation)
                t0 = time.perf_counter()
                grasps, t = super().plan(sim, tsdf, grid40, pc, seed, observation)
                extra = {}
                n_native = len(grasps)
                first = grasps[0] if grasps else None
                if cone_deg:
                    feasible, extra['cone'] = cone_filter(grasps, dict_rot)
                    grasps = [grasps[i] for i in feasible]
                runner_append(out / 'ipc_binding.jsonl', dict(request_id=rid_for(seed, r, k), n_grasps=n_native,
                              t_plan=t, rpc_roundtrip_s=time.perf_counter() - t0,
                              first_grasp=first, **extra))
                return grasps, t
        runner.RemotePlanner = Transport
    elif method['transport'] == 'null':
        class Transport:
            def __init__(self, port, authkey=None, needs_grid40=False):
                self.metadata = dict(ok=True, method='null_reference',
                                     note='returns no grasp; records the frozen first frame of every round')

            def plan(self, sim, tsdf, grid40, pc, seed, observation):
                index(seed)
                return [], 0.0
        runner.RemotePlanner = Transport
    elif method['transport'] == 'neu_proxy':
        need(C.sha(C.NEU_CHECKPOINT) == C.NEU_SHA, 'Neu checkpoint drift')
        from neugraspnet.src.utils.grasp import Grasp
        from neugraspnet.src.utils.transform import Rotation, Transform

        class NeuProxy:
            def __init__(self, **kwargs):
                need(kwargs == C.NEU_KWARGS, 'Neu constructor differs from frozen baseline')
                self.metadata = C.rpc_call(a.port, dict(cmd='ping'))
                need(self.metadata.get('identity_sha256') == a.identity_sha256 and
                     C.digest(self.metadata['identity']) == a.identity_sha256 and
                     self.metadata['identity'].get('method') == 'neugraspnet' and
                     self.metadata['identity'].get('kwargs') == C.NEU_KWARGS, 'Neu service identity mismatch')
                service_meta.update(identity_sha256=a.identity_sha256)

            def __call__(self, state_ns, scene_mesh=None, sim=None, seed=None, **unused):
                need(not unused and scene_mesh is None, 'Unexpected Neu call arguments')
                depth = capture.pop('depth')
                import hashlib
                depth_sha = hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest()
                r, k = precheck(sim, seed, depth_sha=depth_sha)
                rid = rid_for(seed, r, k)
                tsdf = state_ns.tsdf
                payload = dict(cmd='plan', method='neugraspnet', request_id=rid, seed=int(seed),
                               tsdf_grid=np.asarray(tsdf.get_grid(), dtype=np.float32), tsdf_size=float(tsdf.size),
                               tsdf_voxel_size=float(tsdf.voxel_size), tsdf_resolution=int(tsdf.resolution),
                               pts=np.asarray(state_ns.pc.points, dtype=np.float64),
                               depth=np.asarray(depth), np_random_state=np.random.get_state(),
                               py_random_state=random.getstate())
                t0 = time.perf_counter()
                answer = C.rpc_call(a.port, payload)
                rtt = time.perf_counter() - t0
                need(answer.get('request_id') == rid and answer.get('identity_sha256') == a.identity_sha256,
                     'Per-call identity mismatch')
                grasps, scores = [], []
                for g in answer['grasps']:
                    grasps.append(Grasp(Transform(Rotation.from_quat(np.asarray(g['quat'], dtype=float)),
                                                  np.asarray(g['t'], dtype=float)), float(g['width'])))
                    scores.append(float(g['score']))
                extra = {}
                n_native = len(grasps)
                if cone_deg:
                    feasible, extra['cone'] = cone_filter(grasps, lambda gg: gg.pose.rotation.as_matrix())
                    grasps, scores = [grasps[i] for i in feasible], [scores[i] for i in feasible]
                runner_append(out / 'ipc_binding.jsonl', dict(request_id=rid, server_identity_sha256=a.identity_sha256,
                    n_grasps=n_native, service_t_plan=answer['t_plan'], rpc_roundtrip_s=rtt,
                    depth_sha256=depth_sha, diagnostics=answer.get('diagnostics', {}), **extra))
                return grasps, scores, answer.get('unseen', []), float(answer['native_s'])
        di = types.ModuleType('neugraspnet.src.experiments.detection_implicit')
        di.NeuGraspImplicit = NeuProxy
        importlib.import_module('neugraspnet.src.experiments')
        sys.modules['neugraspnet.src.experiments.detection_implicit'] = di
    else:
        raise RuntimeError('unknown transport')

    runner_append = runner.append_json
    original_read = runner.read_jsonl

    def append(path, row):
        if Path(path).name == 'trials.jsonl' and row.get('attempt') == 0:
            r = row['round']
            need(a.round_start <= r < a.round_end, 'Trial outside shard')
            if reference is not None:
                for f in C.FIRST_FIELDS:
                    if f in reference[r]:
                        need(row.get(f) == reference[r][f], 'First-frame reference mismatch: round %d field %s' % (r, f))
        return runner_append(path, row)

    def read_jsonl(path):
        rows = original_read(path)
        if Path(path).name == 'rounds.jsonl' and Path(path).parent.resolve() == out:
            have = {(x['seed'], x['round']) for x in rows}
            rows = rows + [dict(seed=0, round=i, initial_objects=0, si_outside_shard_placeholder=True)
                           for i in range(a.round_start) if (0, i) not in have]
        return rows

    runner.append_json = append
    runner.read_jsonl = read_jsonl

    si_manifest = dict(schema='pybullet_si_shard.v1', cell=a.cell, method=a.method, cell_spec=cell,
                       runner_method_slot=method['slot'], transport=method['transport'],
                       round_start=a.round_start, round_end=a.round_end, seed=0, objects_requested=5,
                       service_port=a.port, service_identity_sha256=a.identity_sha256 or None,
                       frozen_sources_sha256=sources, physical_sources_sha256=physical,
                       reference_sha256=reference_sha, camera30=camera, taps=taps,
                       variant=dict(base=base, depthpc=use_depthpc, cone_deg=cone_deg,
                                    depthpc_table=method.get('depthpc_table'), service=method.get('service'),
                                    depthpc_crop=dict(xy=C.DEPTHPC_XY, z=C.DEPTHPC_Z, ours_z_min='sim.lower[2]'))
                       if (use_depthpc or cone_deg) else None,
                       wrapper_sha256={n: C.sha(HERE / n) for n in ('siwrap.py', 'si_common.py')},
                       python=sys.version, executable=sys.executable,
                       omp_threads=os.environ.get('OMP_NUM_THREADS'), torch_threads=torch.get_num_threads(),
                       replaced_bindings=['RemotePlanner transport', 'append_json first-frame validation',
                                          'read_jsonl round-range placeholders (memory only)'] +
                                         (['NeuGraspImplicit constructor proxy'] if base == 'neugraspnet' else []) +
                                         (['pts -> dense depth back-projection (depthpc)'] if use_depthpc else []) +
                                         (['selection: first candidate within the %g deg approach cone' % cone_deg] if cone_deg else []) +
                                         (['view30 camera branch'] if camera and cell['camera30'] else []) +
                                         (['camera_polar_v1 camera branch'] if cell.get('camera') else []))
    mpath = out / 'si_manifest.json'
    if mpath.exists():
        old = C.read_json(mpath)
        for key in ('cell', 'method', 'round_start', 'round_end', 'frozen_sources_sha256', 'reference_sha256',
                    'physical_sources_sha256', 'runner_method_slot'):
            need(old.get(key) == si_manifest.get(key), 'Shard manifest changed on resume: ' + key)
        C.append_jsonl(out / 'si_manifest_resumes.jsonl', dict(time=time.time(), service_port=a.port,
                       service_identity_sha256=a.identity_sha256, wrapper_sha256=si_manifest['wrapper_sha256']))
    else:
        C.write_json(mpath, si_manifest)

    sys.argv = [str(C.PINS['runner'][0]), '--method', method['slot'], '--scene', cell['scene'],
                '--object-set', cell['object_set'], '--seeds', '0', '--rounds', str(a.round_end),
                '--objects', '5', '--out', str(out)]
    if method['slot'] != 'neugraspnet':
        sys.argv += ['--port', str(a.port or 1)]
    need(runner.main.__code__.co_code == frozen_main, 'Frozen main body was modified')
    try:
        runner.main()
        rounds = [x for x in C.jsonl(out / 'rounds.jsonl', allow_tail=False)]
        trials = [x for x in C.jsonl(out / 'trials.jsonl', allow_tail=False)]
        got = sorted(x['round'] for x in rounds)
        need(got == list(range(a.round_start, a.round_end)), 'Shard rounds incomplete or duplicated: %s' % got)
        first = {t['round']: t for t in trials if t['attempt'] == 0}
        need(set(first) == set(got), 'Missing attempt-0 rows')
        if reference is not None:
            for r, row in first.items():
                for f in C.FIRST_FIELDS:
                    if f in reference[r]:
                        need(row.get(f) == reference[r][f], 'Post-run first-frame mismatch: round %d field %s' % (r, f))
        for path, expected in reference_sha.items():
            need(C.sha(path) == expected, 'Reference changed during run: ' + path)
        executed = [t for t in trials if t['executed']]
        succ = sum(bool(t['success']) for t in executed)
        C.write_json(out / 'summary.json', runner.summarize(trials, rounds))
        C.write_json(out / 'shard_complete.json', dict(status='complete', cell=a.cell, method=a.method,
            rounds=got, first_frame_matched_rounds=len(first) if reference is not None else 0,
            reference_kind=cell['ref'] if reference is not None else 'none (this run writes the reference)',
            trials=len(trials), executed=len(executed), successes=succ, wall_s=time.time() - started,
            service=service_meta, original_main_changed=False))
    except BaseException as exc:
        C.write_json(out / 'shard_failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                                                       time=time.time()))
        raise


if __name__ == '__main__':
    main()

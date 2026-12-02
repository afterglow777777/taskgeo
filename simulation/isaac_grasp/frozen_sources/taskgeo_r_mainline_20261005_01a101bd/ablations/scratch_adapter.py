"""Honest final-epoch scratch models with frozen R/G downstream methods.

Importing this module performs no Torch import or checkpoint load. Factories
require a separately recorded checkpoint SHA256 and real CUDA. No v1 identity
is rewritten, and no old constructor or checkpoint loader is intercepted.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent / 'taskgeo_rich_contact_full_20261004_01a101bd'
ACCEL = ROOT / 'inference_acceleration_20261005'
RECOMMENDED_SHA256 = '08a30721ea0c1e6fa34bab8e2e0dd124e68ff955b614599cb49b03dcf3c49125'
DATA_CURVE_MANIFEST_SHA256 = '755434b7b47103b873726b56f522a31fddfd40fc2a0f2eac2b9f76c64fd71f83'
COUNTS = (2, 4, 8, 16, 48, 128, 310)
MARGIN_SCALES = [0.4, 1.0, 0.002, 1.0, 0.01]
_LOCK = threading.RLock()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_scratch(saved, arm, config):
    """Pure schema check; rejects v1, partial training, and lost provenance."""
    if arm not in ('R', 'G') or saved.get('arm') != arm:
        raise ValueError('Scratch arm differs')
    if (saved.get('epoch') != 60 or saved.get('step') != 75000 or
            saved.get('selection_use') is not False or saved.get('config') != config):
        raise ValueError('Scratch requires its real final epoch60/step75000 config')
    if (config.get('arm') != arm or config.get('bases') not in COUNTS or
            (arm == 'G' and config['bases'] not in (2, 4, 8)) or
            config.get('epochs') != 60 or config.get('total_steps') != 75000 or
            config.get('steps_per_epoch') != 1250 or config.get('batch_size') != 32 or
            config.get('seed') != 0 or config.get('selection_rule') != 'final_epoch' or
            config.get('selection_use') is not False or
            config.get('evaluation_policy') != 'train_only_external_physical'):
        raise ValueError('Scratch training contract differs')
    weights = {k: 1.0 for k in ('keep', 'obs_off', 'surf', 'q_off', 'normal', 'contact', 'candidate')}
    if (config.get('loss_weights') != weights or config.get('margin_scales') != MARGIN_SCALES or
            config.get('rich_plan', {}).get('margin_scales') != MARGIN_SCALES):
        raise ValueError('Frozen rich supervision/scales differ')
    identity = saved.get('identity')
    if not isinstance(identity, dict) or identity != config.get('identity'):
        raise ValueError('Scratch checkpoint/config identities differ')
    if not all(k in identity for k in ('trainer_sha256', 'data_curve_manifest_sha256',
                                     'label_cache_sha256', 'base_prefix')):
        raise ValueError('Scratch training identity missing')
    history = saved.get('history', [])
    if (len(history) != 60 or [h.get('epoch') for h in history] != list(range(1, 61)) or
            [h.get('step') for h in history] != [1250 * i for i in range(1, 61)]):
        raise ValueError('Scratch successful-update history incomplete')
    bases = config.get('base_ids', [])
    if (len(bases) != config['bases'] or len(set(bases)) != len(bases) or
            config.get('split_bases') != {'train': bases, 'val': [], 'test': []}):
        raise ValueError('Scratch data split differs')
    return dict(arm=arm, bases=config['bases'], epoch=60, successful_optimizer_steps=75000,
                training_kind='scratch', supervision='rich' if arm == 'R' else 'geometry',
                training_identity=identity, historical_budget_confound=False)


def verify_scratch_sources(config):
    """Recheck every recorded absolute source/data path, not only a label."""
    identity = config['identity']
    paths = {key: value for key, value in identity.items() if Path(key).is_absolute()}
    if not paths:
        raise ValueError('No real source/data file identities')
    for path, expected in paths.items():
        if not Path(path).is_file() or sha256(path) != expected:
            raise RuntimeError('Training source/data identity changed: ' + path)
    if sha256(HERE.parent / 'training/train_scratch.py') != identity['trainer_sha256']:
        raise RuntimeError('Scratch trainer differs from checkpoint provenance')
    sources = [ROOT / name for name in ('rich_model.py', 'rich_losses.py', 'rich_dataset.py', 'rich_labels.py')]
    sources += [ROOT / 'backend/repo/models' / name for name in
                ('taskgeo.py', 'taskgeo_data.py', 'train_taskgeo.py', 'train_select.py')]
    for path in sources:
        if identity.get(str(path)) != sha256(path):
            raise RuntimeError('Runtime frozen model/label source differs: ' + str(path))
    manifests = [Path(p) for p, value in paths.items()
                 if value == identity['data_curve_manifest_sha256']]
    if len(manifests) != 1:
        raise ValueError('Frozen data-curve manifest cannot be identified uniquely')
    if identity['data_curve_manifest_sha256'] != DATA_CURVE_MANIFEST_SHA256:
        raise ValueError('Scratch manifest differs from delivered fixed data-curve manifest')
    manifest = read_json(manifests[0])
    # The trainer selects the permutation prefix and stores its sorted IDs.
    if (manifest['base_order_sha256'] != identity['base_prefix'] or
            config['base_ids'] != sorted(manifest['base_order'][:config['bases']])):
        raise ValueError('Scratch bases are not the frozen data-curve prefix')


def load_switches(model_batch, overrides):
    """Execution recommendation belongs to v1; it is not scratch provenance."""
    path = ACCEL / 'RECOMMENDED_CONFIG.json'
    if sha256(path) != RECOMMENDED_SHA256:
        raise RuntimeError('Frozen GPU execution recommendation drifted')
    recommended = read_json(path)
    keys = ('scene_gpu', 'post_gpu', 'infer_gpu', 'denoise_gpu', 'windows_gpu',
            'candidates_gpu', 'veto_gpu', 'spacing_gpu', 'visibility_gpu',
            'completion_gpu', 'occlusion_gpu', 'wide_knn')
    switches = recommended.get('switches', {})
    if (recommended.get('schema') != 'taskgeo_r_gpu_execution_config_v1' or
            recommended.get('checkpoint_sha256') !=
            'd5811833cd6e07fa246d4713998e7ebf7c0155f312b78d30c1d6dc6e2799269d' or
            model_batch != 64 or recommended.get('model_batch') != 64 or
            set(switches) != set(keys) | {'candidate_pose_chunk'} or
            any(switches[k] is not True for k in keys) or switches['candidate_pose_chunk'] != 1024):
        raise ValueError('GPU recommendation schema/identity differs')
    if set(overrides) - set(switches):
        raise ValueError('Unknown GPU switch')
    result = dict(switches, **overrides)
    if any(type(result[k]) is not bool for k in keys):
        raise ValueError('GPU switches must be boolean')
    if type(result['candidate_pose_chunk']) is not int or result['candidate_pose_chunk'] < 1:
        raise ValueError('candidate_pose_chunk must be positive integer')
    return result


def _runtime():
    for folder in (ROOT, ROOT / 'backend', ROOT / 'backend/repo', ACCEL):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Scratch physical adapter requires real CUDA; no CPU fallback')
    return torch


def _planner_class():
    from accelerated_planner import AcceleratedPlanner
    from rich_planner import ConnectedPlanner
    import compact_patch_planner as cpp
    from graspnet_bench.direct_scorer import DirectPadSupportScorer
    from models.taskgeo import TaskGeoPredictor

    class ScratchPlanner(AcceleratedPlanner):
        def __init__(self, model, config, checkpoint, identity, switches, device):
            # Explicit construction, because old R __init__ is deliberately
            # epoch24-only. Keep scorer calibration separate from model cfg.
            self.arm = identity['arm']
            self.method = 'compact_patch'
            self.completion = True
            self.budget = 64
            self.model_batch = 64
            self.pregrasp_veto = True
            self.compaction = False
            self.checkpoint = str(checkpoint)
            sc = cpp.TaskGeoPadSupportScorer.__new__(cpp.TaskGeoPadSupportScorer)
            DirectPadSupportScorer.__init__(sc, config_path=cpp.CONFIG_PATH,
                                           criterion='official', visibility='demote')
            sc.predictor = TaskGeoPredictor(model, config, device)
            sc.n_queries, sc.keep_thresh, sc.surf_thresh = 2048, 0.7, 0.8
            sc.chunk_size, sc.score_workers = 128, 1
            sc.virtual_evidence, sc.use_completed = False, False
            sc.window, sc.search = 'train', 'none'
            self.scorer, self.gripper = sc, cpp.PANDA_GRIPPER
            self.switches, self.device, self.model_identity = switches, device, identity

        def _analyse(self, grasps, full_scene_points, visibility_points, times):
            if self.arm == 'R':
                return AcceleratedPlanner._analyse(self, grasps, full_scene_points, visibility_points, times)
            return _analyse_geometry(self, grasps, full_scene_points, visibility_points, times)

        def _final(self, rows, variant):
            if self.arm == 'R':
                return AcceleratedPlanner._final(self, rows, variant)
            # GPU patch_batch is rich-only. G keeps its original prob_patch
            # formula and original completion construction on CPU.
            results = ConnectedPlanner._final(self, rows, variant)
            if variant == self.method:
                self.primary_scores = results
            return results

        def plan_from_points(self, pts_world, size=0.3, camera_extrinsic=None):
            with _LOCK:
                output = AcceleratedPlanner.plan_from_points(
                    self, pts_world, size=size, camera_extrinsic=camera_extrinsic)
            output[3].update(model_identity=self.model_identity,
                             recommended_config_sha256=RECOMMENDED_SHA256,
                             downstream=self.arm, query_origin_shift_m=[0., 0., 0.],
                             patch_backend='rich_gpu_or_guarded_cpu' if self.arm == 'R' else 'original_G_cpu',
                             completion_backend='recommended_R' if self.arm == 'R' else 'original_G_cpu')
            return output
    return ScratchPlanner


def _analyse_geometry(self, grasps, full_scene_points, visibility_points, times):
    """The accelerated analysis order, with original G's absent rich heads."""
    import time
    import numpy as np
    from scipy.spatial import cKDTree
    import compact_patch_planner as cpp
    from rich_planner import infer_rich_items, contacts_from_predictions
    from raw_scene_evidence import drop_in_score_one_task, score_scene_batch
    sc, opt = self.scorer, self.switches
    sign = cpp.generator_frame_sign(sc.cfg)
    full = np.asarray(full_scene_points, float).reshape(-1, 3)
    tree = cKDTree(full)
    if opt['windows_gpu']:
        from gpu_windows import window_batch
        windows = window_batch(full, tree, grasps, sc.cfg, sc.spec, device=self.device)
    else:
        windows = [cpp.train_window(full, tree, g, sc.cfg, sc.spec) for g in grasps]
    raw_list, sweep_list, view_dirs, items, indexes = [], [], [], [], []
    for i, (g, (model_in, jaw)) in enumerate(zip(grasps, windows)):
        vd = cpp.view_dir_in_grasp_frame(g) if sc.use_view_dir else None
        vd = vd if vd is not None else np.zeros(3)
        view_dirs.append(vd)
        raw = model_in * sign
        raw_list.append(raw if len(raw) >= 12 else None)
        sweep_list.append(cpp.evidence(cpp.official_region(raw, g.width, g.depth),
                                      sc.denoise and not opt['denoise_gpu']))
        if len(raw) >= 12:
            items.append(dict(points_grasp=model_in, query12=cpp.build_query12(g, sc.cfg, jaw),
                              view_dir_grasp=vd * sign))
            indexes.append(i)
    if opt['denoise_gpu'] and sc.denoise:
        from gpu_denoise import denoise_batch
        eligible = [i for i, points in enumerate(sweep_list) if len(points) >= 12]
        denoised = denoise_batch([sweep_list[i] for i in eligible], device=self.device)
        for i, points in zip(eligible, denoised):
            sweep_list[i] = points
        self.denoise_stats = dict(denoise_batch.last_stats)
    times['window_s'] = time.perf_counter() - times['_t']
    t = time.perf_counter()
    predictions = {}
    if items:
        outs = []
        for start in range(0, len(items), sc.chunk_size):
            part = items[start:start + sc.chunk_size]
            if opt['infer_gpu']:
                from gpu_inference import infer_gpu_items
                values = infer_gpu_items(sc.predictor.model, sc.predictor.cfg, part, self.device,
                                         n_queries=sc.n_queries, keep_thresh=sc.keep_thresh,
                                         surf_thresh=sc.surf_thresh, max_batch=self.model_batch,
                                         gpu_visibility=opt['visibility_gpu'],
                                         knn_batch=16 if opt['wide_knn'] else None)
            else:
                values = infer_rich_items(sc.predictor.model, sc.predictor.cfg, part, self.device,
                                         n_queries=sc.n_queries, keep_thresh=sc.keep_thresh,
                                         surf_thresh=sc.surf_thresh, max_batch=self.model_batch)
            outs.extend(values)
        predictions = dict(zip(indexes, outs))
    times['taskgeo_s'] = time.perf_counter() - t
    t = time.perf_counter()
    if opt['occlusion_gpu']:
        from gpu_windows import occlusion_batch
        occs = occlusion_batch(grasps, visibility_points, self.device)
    else:
        vis_tree, vis_ranges = cpp.build_visibility_index(visibility_points)
        occs = [cpp.occluded_fraction(g, vis_tree, vis_ranges) for g in grasps]
    rows, args_list, row_ids = [], [], []
    for i, g in enumerate(grasps):
        points = raw_list[i]
        if points is None:
            rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'insufficient_unique_observations'})})
            continue
        pred = predictions[i]
        p = np.asarray(pred['keep_prob'], float)
        corrected = np.asarray(pred['observed_points'], float) * sign
        selected = p >= sc.keep_thresh
        geometry = cpp.evidence(corrected[selected], denoise=False)
        if len(geometry) < 12:
            rows.append({'invalid': cpp.ScoreResult(0., False, {'reason': 'taskgeo_too_few_points'})})
            continue
        args = (geometry, sweep_list[i], g.width, view_dirs[i], sc.spec, sc.crit,
                sc.virtual_evidence, 'official', g.depth)
        rows.append(dict(raw=points, corrected=corrected[selected], keep_prob=p[selected],
                         contact_weight=None, pred=pred, occ=occs[i]))
        row_ids.append(i)
        args_list.append(args)
    if opt['scene_gpu']:
        results = score_scene_batch(args_list, device=self.device,
                                    spacing_device='cuda' if opt['spacing_gpu'] else 'cpu')
    else:
        results = [drop_in_score_one_task(args) for args in args_list]
    for i, result in zip(row_ids, results):
        rows[i]['res'] = result
    if opt['post_gpu']:
        from gpu_postprocess import contacts_batch
        contacts_batch(rows, sign, keep_thresh=sc.keep_thresh, device=self.device)
    else:
        for row in rows:
            if 'invalid' in row:
                continue
            pred = row['pred']
            row['res'] = contacts_from_predictions(row['res'], row['raw'],
                np.asarray(pred['observed_points'], float) * sign, pred['keep_prob'],
                None, None, keep_thresh=sc.keep_thresh)
    times['analytic_s'] = time.perf_counter() - t
    self.last_rows, self.analysis_grasps, self.scene_args = rows, list(grasps), args_list
    self.window_counts = dict(n_visible_window_points=sum(len(p) for p in raw_list if p is not None),
        n_kept_visible_window_points=sum(len(row['corrected']) for row in rows if 'invalid' not in row))
    return rows, {}


def _construct(checkpoint, saved, config, identity, model_batch, gpu_switches):
    torch = _runtime()
    from rich_model import RichTaskGeoNet
    from models.taskgeo import TaskGeoNet
    spec = config['model']
    kwargs = dict(k=spec['k'], edge_dims=tuple(spec['edge_dims']), q_k=spec['q_k'],
                  q_feat=spec['q_feat'], local_geo=spec['local_geo'])
    model = (RichTaskGeoNet(**kwargs, margin_scales=config['rich_plan']['margin_scales'])
             if identity['arm'] == 'R' else TaskGeoNet(**kwargs))
    if any(not bool(torch.isfinite(tensor).all()) for tensor in saved['state_dict'].values()):
        raise FloatingPointError('Checkpoint contains nonfinite parameters/buffers')
    model.load_state_dict(saved['state_dict'], strict=True)
    switches = load_switches(model_batch, gpu_switches)
    identity.update(checkpoint=str(Path(checkpoint).resolve()), checkpoint_sha256=sha256(checkpoint),
                    config_sha256=identity['config_sha256'], adapter_sha256=sha256(__file__),
                    downstream_source_sha256={str(p): sha256(p) for p in
                        [ROOT / 'rich_planner.py', ROOT / 'rich_inference.py', ROOT / 'rich_contact.py',
                         ROOT / 'backend/compact_patch_planner.py', ROOT / 'backend/prob_patch.py',
                         ROOT / 'backend/panda_contact.py', ROOT / 'backend/panda_config/franka_panda.json',
                         ROOT / 'backend/repo/graspnet_bench/direct_scorer.py',
                         ROOT / 'backend/repo/graspnet_bench/taskgeo_scorer.py', Path(__file__)] +
                        sorted(ACCEL.glob('*.py'))})
    device = torch.device('cuda')
    return _planner_class()(model.to(device).eval(), config, checkpoint, identity, switches, device)


def _load_checked(checkpoint, expected_sha256, config_path):
    checkpoint = Path(checkpoint)
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or
            sha256(checkpoint) != expected_sha256):
        raise RuntimeError('Checkpoint differs from separately locked SHA256')
    config_path = Path(config_path) if config_path is not None else checkpoint.parent / 'config.json'
    config = read_json(config_path)
    torch = _runtime()
    saved = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
    if saved.get('config') != config:
        raise ValueError('External config differs from checkpoint config')
    return saved, config, sha256(config_path)


def create_scratch_planner(arm, checkpoint, *, expected_sha256, config_path=None,
                           model_batch=64, **gpu_switches):
    saved, config, config_sha = _load_checked(checkpoint, expected_sha256, config_path)
    identity = validate_scratch(saved, arm, config)
    verify_scratch_sources(config)
    identity['config_sha256'] = config_sha
    return _construct(checkpoint, saved, config, identity, model_batch, gpu_switches)


def create_reused_geometry_planner(checkpoint, *, expected_sha256, expected_bases,
                                   data_curve_manifest, config_path=None, model_batch=64,
                                   **gpu_switches):
    """Old G curve/E60 identity stays old, including its unequal budget."""
    if expected_bases not in (16, 48, 128, 310):
        raise ValueError('Only the four preregistered historical G models are reused')
    saved, config, config_sha = _load_checked(checkpoint, expected_sha256, config_path)
    if sha256(data_curve_manifest) != DATA_CURVE_MANIFEST_SHA256:
        raise RuntimeError('Historical data-curve manifest drifted')
    manifest = read_json(data_curve_manifest)
    for name, expected in manifest['source_identity'].items():
        if sha256(Path(manifest['source_root']) / name) != expected:
            raise RuntimeError('Historical geometry data source drifted: ' + name)
    entry = next(e for e in manifest['base_counts'] if e['bases'] == expected_bases)
    if (saved.get('epoch') != 60 or config.get('selection_rule') != 'final_epoch' or
            config.get('split', {}).get('train_bases') != expected_bases or
            set(config['split_bases']['train']) != set(manifest['base_order'][:expected_bases])):
        raise ValueError('Historical G final epoch/subset identity differs')
    checkpoint = Path(checkpoint)
    if expected_bases != 310:
        curve_root = Path(data_curve_manifest).parent
        source = curve_root / 'evaluate.py'
        spec = importlib.util.spec_from_file_location('_scratch_old_curve_identity', source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        training_record = module.training_identity(checkpoint, expected_bases, curve_root)
        training_record['identity_validator_sha256'] = sha256(source)
    else:
        # E60 is the original final-epoch train-all continuation, not scratch.
        summary = read_json(checkpoint.parent / 'summary.json')
        history = read_json(checkpoint.parent / 'history.json')
        if (config.get('args', {}).get('train_all') is not True or
                summary.get('epochs_run') != 60 or summary.get('selection_rule') != 'final_epoch' or
                [h['epoch'] for h in history] != list(range(1, 61))):
            raise ValueError('Historical E60 completion evidence differs')
        continuation = config.get('continuation', {})
        source = Path(continuation['source_checkpoint'])
        if (config['args'].get('start_epoch') != 30 or
                continuation.get('source_sha256') != sha256(source) or
                summary.get('source_checkpoint_sha256') != sha256(source)):
            raise ValueError('Historical E60 own-epoch30 continuation identity differs')
        training_record = dict(summary=summary, history_sha256=sha256(checkpoint.parent / 'history.json'))
    identity = dict(arm='G', bases=expected_bases, epoch=60, training_kind='historical_geometry_reuse',
                    config_sha256=config_sha, supervision='geometry',
                    nominal_optimizer_steps=entry['expected_total_steps_60'],
                    successful_optimizer_steps=None, historical_amp_skips='unverified',
                    historical_budget_confound=entry['expected_total_steps_60'] != 75000,
                    data_curve_manifest_sha256=sha256(data_curve_manifest), training_record=training_record)
    return _construct(checkpoint, saved, config, identity, model_batch, gpu_switches)

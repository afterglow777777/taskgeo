"""Prepare a gripper-specific workspace from the packaged November training sources.

The builder applies exact-count source patches and records current digests in the
generated workspace. The upstream source receipt preserves the hashes from before
the release's English documentation and diagnostics edits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tarfile
import time
from pathlib import Path

from .config import REFERENCE_RECIPE, TrainConfig
from .patches import GPU_HOOK, patch_generator, rep
from . import tip_fast
from .spec import (GENERATOR_BLEND_CAP_MM, GripperSpec, derive_gripper_json, gripper_json_bytes, margin_scales,
                   numeric_diff)

PKG = Path(__file__).resolve().parent
TEMPLATES = PKG / "templates"
DEFAULT_SOURCE = PKG.parent / "source"
PGI_GRASP, PGI_MERGED = "pgi14080_real_grasp_20261015", "merged_pgi14080_20261018"
PLAN_OLD = ("taskgeo_push_press_physics_20261008_01a101bd/paradigm_aligned_20261014/runs/"
            "S7_unified_r60c_plan/TRAIN_PLAN.json")
PKG_VERSION = "taskgeo_train 2026-11-08"
# Settings that change neither data nor model bits: not listed as user changes of the recipe.
SPEED_ONLY = {"num_workers", "min_free_gb", "retries", "tip_fast"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes().decode("utf-8-sig"))


def save(p, v):
    Path(p).write_bytes((json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def lit3(x):
    """0.09 -> '.090', 0.005 -> '.005' (style of the frozen asserts); other values exact."""
    t = "%.3f" % x
    return t[1:] if float(t) == x and t.startswith("0.") else repr(x)


def litg(x):
    """0.09 -> '.09', 0.07 -> '.07'."""
    t = repr(float(x))
    return t[1:] if t.startswith("0.") else t


def layout(ws, tag):
    ws = Path(ws)
    return ws / ("%s_grasp" % tag), ws / ("%s_merged" % tag)


def _extract(source, dest):
    source = Path(source)
    if source.is_dir():
        shutil.copytree(source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        return
    dest.mkdir(parents=True)
    with tarfile.open(source) as t:
        for m in t.getmembers():
            if m.issym() or m.islnk() or m.name.startswith(("/", "..")) or "/../" in m.name:
                raise ValueError("unsafe member in source archive: " + m.name)
        t.extractall(dest)
    for p in list(dest.rglob("__pycache__")):
        shutil.rmtree(p)
    for p in dest.rglob("*.pyc"):
        p.unlink()


def build_workspace(spec: GripperSpec, cfg: TrainConfig = None, out_dir=None, source=None, gripper_json=None,
                    verbose=True):
    """Create the workspace directory `out_dir` (must not exist).

    source: the pristine PGI source bundle (.tgz or directory); default source/.
    gripper_json: optional hand-written gripper.json; it is used byte for byte after a field-by-field
                  check against derive_gripper_json(spec). Without it the derived file is written.
    """
    cfg = cfg or TrainConfig()
    warnings = spec.validate()
    cfg.validate()
    tag = spec.id
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError("%s exists; choose a new directory (nothing is deleted)" % out)
    tmp = out.with_name(out.name + ".building")
    if tmp.exists():
        raise FileExistsError("%s exists from an interrupted build; move it aside first" % tmp)
    derived = derive_gripper_json(spec, diversity=cfg.diversity_patch)
    if gripper_json is not None:
        geo_bytes = Path(gripper_json).read_bytes()
        diff = numeric_diff(derived, json.loads(geo_bytes.decode("utf-8-sig")))
        if diff:
            raise ValueError("gripper_json differs from the spec:\n  " + "\n  ".join(diff))
    else:
        geo_bytes = gripper_json_bytes(derived)
    src = Path(source or DEFAULT_SOURCE)
    try:
        _extract(src, tmp)
        _build(spec, cfg, tmp, tag, src, gripper_json, geo_bytes, warnings, verbose)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)  # only the half-built copy made by this call
        raise
    os.replace(tmp, out)
    return out


def _build(spec, cfg, tmp, tag, src, gripper_json, geo_bytes, warnings, verbose):
    (tmp / PGI_GRASP).rename(tmp / ("%s_grasp" % tag))
    (tmp / PGI_MERGED).rename(tmp / ("%s_merged" % tag))
    GR, ME = layout(tmp, tag)
    defaults = TrainConfig()

    # generator: friction follows the gripper; diversity patch v1 if requested
    for g in (GR / "generator", ME / "reference_snapshot/generator"):
        patch_generator(g, diversity=cfg.diversity_patch)

    for p in (GR / "gripper.json", ME / "gripper.json"):
        p.write_bytes(geo_bytes)
    geo = load(GR / "gripper.json")
    GEO = sha(GR / "gripper.json")
    label_version = "rich-contact-labels-v3-%s-v1" % tag
    max_gap_m, min_gap_m = spec.max_gap_mm / 1000, spec.min_gap_mm / 1000

    # grasp label source
    rep(GR / "training/source/rich_labels.py", 'LABEL_VERSION = "rich-contact-labels-v3-PGI14080-design-v1"',
        'LABEL_VERSION = "%s"' % label_version)
    src_dir = GR / "training/source"
    files = ("rich_labels.py", "backend/repo/models/taskgeo_data.py", "backend/repo/models/taskgeo.py",
             "backend/repo/graspnet_bench/taskgeo_scorer.py")
    mapping = {r: sha(src_dir / r) for r in files}
    LABEL = hashlib.sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                      allow_nan=False).encode()).hexdigest()

    # grasp orchestration helpers
    P = GR / "ops/pipeline.py"
    if cfg.diversity_patch:
        rep(P, "'--drop-failed-interventions','--allow-rejections']",
            "'--drop-failed-interventions','--allow-rejections','--legacy-mix-prob','%s']" % cfg.legacy_mix_prob)
    rep(P, "('blend-mm',1.5*s)", "('blend-mm',min(1.5*s,%s))" % GENERATOR_BLEND_CAP_MM)
    rep(P, "np.isclose(q[2],.070)", "np.isclose(q[2],%s)" % lit3(max_gap_m))
    if spec.min_gap_mm != 5.0:
        rep(P, "np.isclose(q[1],.005)", "np.isclose(q[1],%s)" % lit3(min_gap_m))
    if cfg.variants != defaults.variants:
        rep(P, "'--variants','2'", "'--variants','%d'" % cfg.variants)
    gs = GR / "ops/grasp_stage.py"
    shutil.copyfile(TEMPLATES / "grasp_stage.py", gs)
    if tag != "gripper_cheap":
        rep(gs, '"""Grasp data for gripper_cheap:', '"""Grasp data for %s:' % tag)
        rep(gs, "ME = R.parent / 'gripper_cheap_merged'", "ME = R.parent / '%s_merged'" % tag)
    if (cfg.train_bases, cfg.heldout_bases, cfg.bound) != (310, 32, 768):
        rep(gs, "TRAIN, VAL, BOUND = 310, 32, 768",
            "TRAIN, VAL, BOUND = %d, %d, %d" % (cfg.train_bases, cfg.heldout_bases, cfg.bound))
        rep(gs, "'Need 310 train plus 32 heldout bases'",
            "'Need %d train plus %d heldout bases'" % (cfg.train_bases, cfg.heldout_bases))

    # fingertip stage: friction, closed jaw and approach follow the gripper
    rep(ME / "generation/geometry.py", "MU = .4\n", 'MU = float(load_config()["physics"]["friction_coefficient"])\n')
    rep(ME / "generation/tip.py", 'spec=old_gp["spec"], pregrasp_dist_m=APPROACH_M)',
        'spec=old_gp["spec"], pregrasp_dist_m=APPROACH_M, mu=MU)')
    if cfg.tip_fast:
        tip_fast.patch_file(ME / "generation/tip.py")
    if spec.min_gap_mm != 5.0:
        rep(ME / "generation/pgi_geometry.py", "JAW_M = .005\n", "JAW_M = %r\n" % min_gap_m)
    if spec.approach_distance_mm != 50.0:
        a = spec.approach_distance_mm / 1000
        rep(ME / "generation/pgi_geometry.py", "APPROACH_M = .05\n", "APPROACH_M = %r\n" % a)
        rep(ME / "generation/tip.py", "APPROACH_M = .05\n", "APPROACH_M = %r\n" % a)

    # training contract
    C = ME / "training/contract.py"
    rep(C, "MARGIN_SCALES = [0.4, 1.0, 0.00175, 1.0, 0.00875]", "MARGIN_SCALES = %s" % json.dumps(geo["margin_scales"]))
    rep(C, "BATCH_CANDIDATES = (256, 192, 160, 128)", "BATCH_CANDIDATES = (%d,)" % cfg.batch_size)
    rep(C, "num_workers=8, seed=20261004", "num_workers=%d, seed=%d" % (cfg.num_workers, cfg.seed))
    if cfg.epochs != 30:
        rep(C, "epochs=30, start_epoch=0", "epochs=%d, start_epoch=0" % cfg.epochs)
    if (cfg.warmup_epochs, cfg.min_lr_ratio) != (1.0, 0.01):
        rep(C, "warmup_epochs=1.0, min_lr_ratio=0.01",
            "warmup_epochs=%r, min_lr_ratio=%r" % (float(cfg.warmup_epochs), float(cfg.min_lr_ratio)))
    if cfg.lr_rule == "fixed":
        rep(C, "    lr = 1e-3 * _RICH60_COSINE_AT_11 * 2 ** .5 * (batch / 128) ** .5\n",
            "    lr = %r  # user-set peak LR (taskgeo_train lr_rule='fixed')\n" % cfg.lr)
    DS = ME / "training/dataset.py"
    rep(DS, 'PGI_PROFILE = "PGI14080_design_v1"', 'PGI_PROFILE = "%s_v1"' % tag)
    rep(DS, 'PGI_LABEL_SHA = "14301146fc8bba30e97612bf769e4ab35e14829b2cd764093de2e834f7c17067"',
        'PGI_LABEL_SHA = "%s"' % LABEL)
    rep(DS, 'PGI_GEOMETRY_SHA = "3258b2d7f65d05270421fb02320ce7396374d44b463e3f9f05acba74d5fd196d"',
        'PGI_GEOMETRY_SHA = "%s"' % GEO)
    rep(DS, 'PGI_LABEL_VERSION = "rich-contact-labels-v3-PGI14080-design-v1"',
        'PGI_LABEL_VERSION = "%s"' % label_version)

    # input index
    I = ME / "ops/prepare_inputs.py"
    rep(I, "PGI=ROOT.parent/'pgi14080_real_grasp_20261015'", "PGI=ROOT.parent/'%s_grasp'" % tag)
    rep(I, "    assert counts['grasp']==dict(train=182736,val=18900)\n",
        "    assert min(counts['grasp'].values())>0 and min(counts['fingertip'].values())>0\n")
    rep(I, "existing_grasp_data_regenerated=False,existing_grasp_labels_regenerated=False",
        "grasp_data_regenerated=True,grasp_labels_regenerated=True")

    # training driver
    ref = load(TEMPLATES / "S7_unified_r60c_TRAIN_PLAN.json")["recipes"]["rich60c"]
    assert all(ref[k] == v for k, v in REFERENCE_RECIPE.items()), "reference plan changed"
    TO = ME / "ops/train_only.py"
    rep(TO, "config['scale_rules']['norm_scale_per_max_gap']*.07",
        "config['scale_rules']['norm_scale_per_max_gap']*%s" % litg(max_gap_m))
    rep(TO, "old=read_json(ROOT.parent/'%s')" % PLAN_OLD,
        "old=read_json(ROOT/'reference_snapshot/S7_unified_r60c_TRAIN_PLAN.json')")
    rep(TO, "config=read_json(ROOT/'E60_CONFIG.json');refconfig=read_json(old['e60_config'])",
        "config=read_json(ROOT/'E60_CONFIG.json');refconfig=read_json(ROOT/'reference_snapshot/E60_CONFIG.json')")
    rep(TO, "baseline_plan_path=str(ROOT.parent/\n        '%s')," % PLAN_OLD,
        "baseline_plan_path=str(ROOT/'reference_snapshot/S7_unified_r60c_TRAIN_PLAN.json'),")
    rep(TO, "baseline_plan_sha256=sha(ROOT.parent/'%s')," % PLAN_OLD,
        "baseline_plan_sha256=sha(ROOT/'reference_snapshot/S7_unified_r60c_TRAIN_PLAN.json'),")
    same = dict(num_workers=cfg.num_workers == ref["num_workers"], seed=cfg.seed == ref["seed"],
                warmup_epochs=cfg.warmup_epochs == ref["warmup_epochs"],
                min_lr_ratio=cfg.min_lr_ratio == ref["min_lr_ratio"])
    changes = []
    if not same["num_workers"]:
        changes.append("%d loader workers for speed; per-sample seeds and epoch order do not depend on worker count"
                       % cfg.num_workers)
    changes.append("%s geometry and data" % tag)
    if cfg.diversity_patch:
        changes.append("generator diversity patch v1")
    for k, v in sorted(cfg.changes_from_default().items()):
        if k not in SPEED_ONLY:
            changes.append("taskgeo_train: %s=%r (formal run %r)" % (k, v["value"], v["default"]))
    rep(TO, "user_changes=['PGI geometry and data',", "user_changes=[%s," % ",".join(repr(c) for c in changes))
    keys = [k for k in ("num_workers", "seed", "warmup_epochs", "min_lr_ratio") if same[k]]
    rep(TO, "for key in ('num_workers','seed','warmup_epochs','min_lr_ratio'):",
        "for key in (%s):" % "".join("'%s'," % k for k in keys).rstrip(",") if len(keys) != 1
        else "for key in ('%s',):" % keys[0])
    unchanged = [n for n, k in (("sampling_noise", None), ("scale_rules", None), ("workers", "num_workers"),
                                ("seed", "seed"), ("warmup1", "warmup_epochs"),
                                ("cosine_floor1percent", "min_lr_ratio"), ("full_epochs", None)) if k is None or same[k]]
    rep(TO, "'sampling_noise','scale_rules','workers','seed','warmup1','cosine_floor1percent','full_epochs']",
        ",".join("'%s'" % n for n in unchanged) + "]")
    if cfg.epochs != 30:
        E = cfg.epochs
        rep(TO, "new['epochs']==30", "new['epochs']==%d" % E)
        rep(TO, "checkpoint['epoch']==30", "checkpoint['epoch']==%d" % E)
        rep(TO, "len(checkpoint['history'])==30 and checkpoint['scheduler']['last_epoch']==30*steps",
            "len(checkpoint['history'])==%d and checkpoint['scheduler']['last_epoch']==%d*steps" % (E, E))
        rep(TO, "epoch=30,rows_per_epoch=rows,total_updates=steps*30", "epoch=%d,rows_per_epoch=rows,total_updates=steps*%d"
            % (E, E))
        rep(TO, "'first30 epochs'", "'first%d epochs'" % E)
    if cfg.lr_rule == "fixed":
        rep(TO, "    assert new['backbone_lr']==ref['backbone_lr']*(new['batch_size']/ref['batch_size'])**.5\n",
            "    assert new['backbone_lr']==%r  # user-set peak LR\n" % cfg.lr)
        rep(TO, "'same square-root LR scaling'", "'user-set peak LR %r'" % cfg.lr)
    s = TO.read_bytes().decode()
    s = s.replace(PGI_MERGED, "%s_merged" % tag)
    scope = ("same recipe as PGI first30" if cfg.changes_from_default().keys() <= SPEED_ONLY
             else "PGI recipe with the taskgeo_train changes listed in user_changes")
    s = s.replace("User requested PGI merged large-batch/LR first30", "User requested %s merged, %s" % (tag, scope))
    TO.write_bytes(s.encode())
    G = ME / "ops/generate_full_cpu.py"
    rep(G, "log=(ROOT/'generation_logs'/f'{bases[rank]}.log').open('xb')",
        "log=(ROOT/'generation_logs'/f'{bases[rank]}.log').open('ab')")
    rep(G, "    env=dict(os.environ,**THREADS)\n    for args in [\n",
        "    env=dict(os.environ,**THREADS)\n    marker=out/f'dataset_manifest_shard{rank:03d}.json'\n    for args in [\n")
    rep(G, "        subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,env=env,check=True,stdin=subprocess.DEVNULL)\n",
        "        if args[1]=='generation.generate' and marker.exists():continue  # Interrupted during labels; generation is done.\n"
        "        subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,env=env,check=True,stdin=subprocess.DEVNULL)\n")
    BP = ME / "ops/batch_probe.py"
    if (cfg.seed, cfg.epochs) != (20261004, 30):
        rep(BP, "parameters['seed'] == 20261004 and parameters['epochs'] == 30",
            "parameters['seed'] == %d and parameters['epochs'] == %d" % (cfg.seed, cfg.epochs))

    # GPU field: same formulas, verified array-identical on real bases; delete solid_growth.py.gpu to turn off
    if cfg.gpu_field:
        for g in (GR / "generator", ME / "reference_snapshot/generator"):
            shutil.copyfile(TEMPLATES / "gpu_field.py", g / "gpu_field.py")
            (g / "solid_growth.py.gpu").touch()
            (g / "solid_growth.py").write_bytes((g / "solid_growth.py").read_bytes() + GPU_HOOK)

    # configs and locks
    mu = float(spec.friction_coefficient)
    sc = load(ME / "SOURCE_GENERATOR_CONFIG.json")
    sc["config"]["gripper"] = geo["gripper"]
    sc["config"]["physics"]["friction_coefficient"] = mu
    sc["config"]["physics"]["normal_force_per_finger_N"] = float(spec.normal_force_per_finger_N)
    allowed = ["config.gripper", "config.physics.friction_coefficient", "config.physics.normal_force_per_finger_N"]
    if cfg.diversity_patch:
        sc["args"]["legacy_mix_prob"] = cfg.legacy_mix_prob
        allowed.append("args.legacy_mix_prob")
    if cfg.variants != defaults.variants:
        sc["args"]["variants"] = cfg.variants
        allowed.append("args.variants")
    pp = sc["label_contract"]["pad_support_params"]
    pp["mu"] = mu
    pp["cone_half_angle_deg"] = math.degrees(math.atan(mu))
    save(ME / "SOURCE_GENERATOR_CONFIG.json", sc)

    e = load(ME / "E60_CONFIG.json")
    e["norm_scale"] = e["scale_rules"]["norm_scale_per_max_gap"] * max_gap_m
    e["norm_scale_source"] = "same auto rule: norm_scale_per_max_gap x %s max_gap" % tag
    e["gripper"] = geo["gripper"]
    e["geometry_sha256"] = GEO
    e["margin_scales"] = geo["margin_scales"]
    e["geometry_status"] = geo["geometry_status"]
    save(ME / "E60_CONFIG.json", e)

    r = load(ME / "reference_snapshot/GENERATOR_REFERENCE.json")
    for f in r["files"]:
        r["files"][f] = sha(ME / "reference_snapshot/generator" / f)
    r["patched_for"] = "%s %s" % (tag, "diversity patch v1" if cfg.diversity_patch else "friction follows gripper")
    save(ME / "reference_snapshot/GENERATOR_REFERENCE.json", r)

    l = load(ME / "SOURCE_LOCK.json")
    generator_prefix = "gen_lite/panda/repo/"
    for k in l["sources"]:
        if k.endswith("/SOURCE_GENERATOR_CONFIG.json"):
            l["sources"][k] = sha(ME / "SOURCE_GENERATOR_CONFIG.json")
        elif k.startswith(generator_prefix):
            l["sources"][k] = sha(GR / "generator" / k[len(generator_prefix):])
        elif k.startswith("taskgeo_rich_contact_full_20261004_01a101bd/") and k.endswith(".py"):
            packaged = tmp / k
            if packaged.is_file():
                l["sources"][k] = sha(packaged)
    save(ME / "SOURCE_LOCK.json", l)

    d = load(ME / "DERIVATION.json")
    policy = ("cold rich all heads; same batch/LR first30 as PGI; no evaluation" if scope.startswith("same")
              else "cold rich all heads; batch %d, peak LR %r, %d epochs; no evaluation"
              % (cfg.batch_size, cfg.lr, cfg.epochs))
    d.update(geometry_sha256=GEO, settings_derived_sha256=sha(ME / "SOURCE_GENERATOR_CONFIG.json"),
             allowed_generation_changes=allowed, training_policy=policy)
    save(ME / "DERIVATION.json", d)
    (ME / "BASE_SPLITS.json").unlink(missing_ok=True)
    shutil.copyfile(TEMPLATES / "S7_unified_r60c_TRAIN_PLAN.json", ME / "reference_snapshot/S7_unified_r60c_TRAIN_PLAN.json")
    shutil.copyfile(TEMPLATES / "env_setup.sh", tmp / "env_setup.sh")

    record = dict(
        package=PKG_VERSION, created=time.strftime("%F %T"), tag=tag, grasp_dir=GR.name, merged_dir=ME.name,
        spec=spec.to_json(), config=cfg.to_json(), config_changes_from_default=cfg.changes_from_default(),
        source=dict(path=str(src), sha256=sha(src) if src.is_file() else None),
        gripper_json=dict(adopted_from=str(gripper_json) if gripper_json else None, sha256=GEO),
        derived=dict(generator_scale=spec.max_gap_mm / 80, blend_mm=min(1.5 * spec.max_gap_mm / 80, 1.5),
                     norm_scale=e["norm_scale"], margin_scales=margin_scales(spec), peak_lr=cfg.lr,
                     label_version=label_version, label_sha256=LABEL, bound=cfg.bound,
                     disk_need_gb=round(cfg.disk_need_gb(), 2)),
        warnings=warnings)
    save(tmp / "WORKSPACE.json", record)
    if verbose:
        print(json.dumps(dict(workspace=str(tmp.with_name(tmp.name[:-len(".building")])), geometry=GEO, label=LABEL,
                              norm=e["norm_scale"], scales=e["margin_scales"], lr=cfg.lr, warnings=warnings),
                         ensure_ascii=False, indent=1))

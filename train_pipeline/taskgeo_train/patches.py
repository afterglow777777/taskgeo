"""Controlled text replacements. Each one must match exactly `count` times, otherwise the build stops.

GENERATOR_* reproduce gripper_cheap_20261107/apply_generator_patches.py, split into the part that
makes friction follow the gripper (always applied) and the diversity patch v1 (switchable).
"""
from __future__ import annotations

from pathlib import Path


def rep(path, old, new, count=1):
    path = Path(path)
    s = path.read_bytes().decode("utf-8")
    n = s.count(old)
    if n != count:
        raise AssertionError("%s: expected %d match(es), found %d: %r" % (path, count, n, old[:90]))
    path.write_bytes(s.replace(old, new).encode("utf-8"))


GENERATOR_DIVERSITY = [
    # 1. a sixth contact family with a rounded contact face; the five old ones are unchanged
    ('contact_core.py', 'FAMILIES = ("flat", "slope", "thin_edge", "groove", "asymmetric")',
     'FAMILIES = ("flat", "slope", "thin_edge", "groove", "asymmetric", "curved")'),
    ('contact_core.py', '''    contact.update(A=A, B=B, C=C, e1=e1, e2=e2)''',
     '''    elif family == "curved":
        # Rounded contact face: log-uniform e1 fills the 2.5-6 range the other
        # families skip (superquadric pole curvature, not a flat pad patch).
        e1 = float(np.exp(rng.uniform(np.log(2.5), np.log(6.0))))
    contact.update(A=A, B=B, C=C, e1=e1, e2=e2)'''),
    # 2. opt-in lobe/fin growth mixed into the topology sweeps
    ('solid_growth.py', '''    subtract_prob: float = .15
''', '''    subtract_prob: float = .15
    #: per-step probability of a solid lobe or flat fin instead of a tube sweep.
    #: 0 keeps the original topology-only law and its RNG stream.
    legacy_mix_prob: float = 0.0
'''),
    ('solid_growth.py', '''        cfg=self.config
        fell_back=False
        forced_mode=mode is not None
''', '''        cfg=self.config
        if mode is None and cfg.legacy_mix_prob>0 and self.rng.random()<cfg.legacy_mix_prob:
            try:
                return self.step(mode=str(self.rng.choice(('lobe','fin'),p=(2/3,1/3))),
                                 max_attempts=min(max_attempts or cfg.attempts_per_step,48))
            except RuntimeError:
                pass  # No certified placement: take the ordinary topology step.
        fell_back=False
        forced_mode=mode is not None
'''),
    # 3-4. seed thickness and complexity mix; defaults keep the old behaviour
    ('inverse_pipeline.py', "np.log(.9375*g['pad_width_mm']/1000))))",
     "np.log(float(cfg['sampling'].get('seed_b_max_pad_width_ratio',.9375))*g['pad_width_mm']/1000))))"),
    ('inverse_pipeline.py', "            requested_bin=('low','medium','high')[(bi*args.variants+vi)%3]",
     "            bin_cycle=tuple(cfg['sampling'].get('step_bin_cycle',('low','medium','high')))\n"
     "            requested_bin=bin_cycle[(bi*args.variants+vi)%len(bin_cycle)]"),
    ('inverse_pipeline.py', "body_requested_bin=('low','medium','high')[(bi+vi+nk)%3]",
     "body_requested_bin=bin_cycle[(bi+vi+nk)%len(bin_cycle)]"),
    ('inverse_pipeline.py', "    ap.add_argument('--attempts-per-step',type=int,default=defaults.attempts_per_step)\n",
     "    ap.add_argument('--attempts-per-step',type=int,default=defaults.attempts_per_step)\n"
     "    ap.add_argument('--legacy-mix-prob',type=float,default=defaults.legacy_mix_prob)\n"),
]

GENERATOR_MU = [
    # 5. friction of the gripper reaches the grasp parameters; yaw proposals keep straddling the cone
    ('inverse_pipeline.py', "    gp['pregrasp_dist_m']=spec.approach_distance_m\n    # Opt-in E20",
     "    gp['pregrasp_dist_m']=spec.approach_distance_m\n    gp['mu']=float(cfg['physics']['friction_coefficient'])\n    # Opt-in E20"),
    ('inverse_pipeline.py', "    proposals = [('yaw', a) for a in (-15, -10, -5, 5, 10, 15, -30, -25, -20, 20, 25, 30)]",
     "    yaw_scale = float(np.arctan(gp.get('mu', .4)) / np.arctan(.4))  # keep straddling the cone\n"
     "    proposals = [('yaw', a * yaw_scale) for a in (-15, -10, -5, 5, 10, 15, -30, -25, -20, 20, 25, 30)]"),
]


def patch_generator(gdir, diversity=True):
    for name, old, new in GENERATOR_DIVERSITY if diversity else []:
        rep(Path(gdir) / name, old, new)
    for name, old, new in GENERATOR_MU:
        rep(Path(gdir) / name, old, new)


# Appended to solid_growth.py when the GPU field is on; delete solid_growth.py.gpu to turn it off.
GPU_HOOK = (b"\n\nimport os as _os\nif _os.path.exists(__file__ + '.gpu'):\n    import gpu_field as _gpu_field\n"
            b"    _gpu_field.install(Solid)\n")

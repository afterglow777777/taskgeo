"""RGI-conditioned inverse solids -> connected growth -> observed training pairs.

Usage: python growth_sampler.py --num 12 --variants 2 --steps 12 --out out_csg
The original surface-concatenation generator is no longer the CLI default.
"""
import argparse
from dataclasses import asdict, replace as dc_replace
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import grasp_metrics as gm
import rgi14_spec as rs
import window_pair as wp
from solid_growth import (COMPLEXITY_SCORE_BINS,
                          Solid, Grower, GrowthConfig, GrowthStyle, primitive,
                          field_value, sample_surface, write_ply)


def _superquadric_label(e1,e2,round_max=2.8,box_min=6.0):
    """Coarse, human-readable bucket for a continuous (e1,e2) draw.

    This is only for the manifest/gallery string field; no diversity is lost
    by also emitting it, because the real continuous parameters (axes, e1,
    e2) already live in the returned Solid's own primitive dict and flow
    into the manifest via ``solid.as_dict()`` regardless of this label.
    """
    round1,round2=e1<=round_max,e2<=round_max
    box1,box2=e1>=box_min,e2>=box_min
    if round1 and round2: return 'ellipsoidal'
    if box1 and box2: return 'boxy'
    if box1 and round2: return 'cylindrical'  # flat-ish x profile, round cross-section
    if round1 and box2: return 'prism'        # round x profile, square-ish cross-section
    return 'rounded'                          # the (large) continuum in between


def _seed_template_once(cfg, rng, index):
    """Analytic seed and nominated antipodal contacts; no grasp search needed.

    The seed is a single superquadric
        |x/A|^e1 + (|y/B|^e2 + |z/C|^e2)^(e1/e2) == 1
    instead of a fixed choice among box/cylinder/ellipsoid. Fixing A=jaw/2
    makes the two certificate-critical properties hold for *every* draw of
    B, C, e1, e2, not just three hand-picked ones:
      - the x-poles (+-A,0,0) are exactly on the surface, because the y/z
        term is 0 there for any e2>0, so F==|+-A/A|^e1==1 identically;
      - the field is an even function of y and z, so the finite-difference
        gradient at those poles has an exactly-zero y/z component and the
        surface normal comes out exactly +-x, regardless of B, C, e1, e2.
    So instead of jumping between 3 fixed shapes, the geometry now varies
    continuously: e1, e2 in [1.6,12] sweep round (~2) to boxy (~12) cross
    sections, and B, C set the lateral/approach size independently of A.
    """
    core,_=rs.envelopes_from_config(cfg,cfg['sampling'].get('task','pinch'))
    # Leave room for attached structures while covering the permitted gap range.
    jaw=core.sample_width(rng,index=index)
    A=jaw/2
    # B (pad-width direction) and C (pad-depth/approach direction) are drawn
    # log-uniform, independent of jaw. Ranges bracket the pad footprint from
    # configs/rgi14.json (pad_width_mm=8 -> E_core half_y=4mm, pad_depth_mm=12
    # -> E_core half_z=6mm; see rgi14_spec.envelopes_from_config) with a
    # >=2.5x span each, so seeds land both narrower and wider than the pad on
    # both axes -- objects bigger than the pad are physically fine, this just
    # keeps the first pass inside the range the old hard-coded template
    # already lived in (box used 3.5/8mm, ellipsoid 6/10mm, cylinder r=9mm)
    # while making it continuous instead of 3 fixed points.
    # Growability is DERIVED from the finger sweep, not guessed. At the
    # nominated grasp the closure slab occupies |x| >= jaw/2, |y| <= fw/2,
    # |z| <= pad_depth/2 -- i.e. it starts exactly at the seed surface. So
    # growth can only attach where the seed already reaches PAST that slab in
    # y or in z, and the attachment node itself must additionally clear it by
    # ~ (branch radius + margin). Measured stall rate with a flat 2.8mm floor:
    # 30% for jaw 3.5-5mm, 10% for 5-7mm, 0% above 7mm -- small-jaw seeds were
    # silently aborting and dropping out of the dataset.
    # The condition is DISJUNCTIVE (reach past the slab in y OR in z), which
    # keeps narrow-but-deep and wide-but-shallow seeds alive; forcing both
    # would collapse the lateral diversity we just bought.
    g=cfg['gripper']
    branch_min=cfg.get('growth',{}).get('branch_thickness_mm',
                                      GrowthConfig().branch_thickness_mm)[0]
    r_g=(g.get('protection_margin_mm',0.4)/1000.0 + branch_min/2000.0)
    b_need=g['pad_width_mm']/2000.0+r_g          # reach past the slab in y
    c_need=g['pad_depth_mm']/2000.0+r_g          # or past it in z
    # Ratios preserve the original RGI-14 range and scale with the selected
    # gripper's 20 mm height / 40 mm finger span for GraspNet generation.
    B=float(np.exp(rng.uniform(np.log(.35*g['pad_width_mm']/1000),
                               np.log(.9375*g['pad_width_mm']/1000))))
    C=float(np.exp(rng.uniform(np.log(.4*g['pad_depth_mm']/1000),
                               np.log((13/12)*g['pad_depth_mm']/1000))))
    if g.get('collision_geometry') in rs.GRASPNET_PROFILES:
        # The evaluator's back bar spans the full opening at z=-30..-20 mm.
        # Keep the nominated seed wholly in front of it; the generic RGI
        # depth range would put every positive seed through that bar.
        C=min(C, 0.85*g['pad_depth_mm']/2000.0)
    if g.get('collision_geometry') in rs.GRASPNET_PROFILES and B<b_need:
        # The back bar forbids extending the seed toward negative z to make
        # room for growth, so the lateral direction must provide that room.
        B=float(b_need*rng.uniform(1.02,1.35))
    elif B<b_need and C<c_need:
        # Neither axis escapes the slab: lift whichever is proportionally
        # closer, so the correction is minimal and does not always pick y.
        if B/b_need>=C/c_need:
            B=float(b_need*rng.uniform(1.02,1.35))
        else:
            C=float(c_need*rng.uniform(1.02,1.35))
    # e1 (x-profile / blend exponent) and e2 (y-z cross-section roundness)
    # are each drawn log-uniform over [1.6,12]. A *linear* uniform draw over
    # the same interval spends ~85% of its mass above e=6 (boxy), because
    # "round" is squeezed into the short [1.6,2.5] sliver at the bottom of a
    # 10.4-wide linear range; sampling in log space instead gives the round
    # (<2.5), intermediate (2.5-6) and boxy (>6) regimes comparable log-width
    # (0.45, 0.88, 0.69 natural-log units), so all three are well represented
    # rather than the draw collapsing back onto "mostly boxy".
    e1=float(np.exp(rng.uniform(np.log(1.6),np.log(12.0))))
    e2=float(np.exp(rng.uniform(np.log(1.6),np.log(12.0))))
    contact=None
    warp={}
    if cfg['sampling'].get('contact_core_v1', False):
        from contact_core import sample_contact_core
        contact=sample_contact_core(rng,index,A,B,C,e1,e2,g)
        B,C,e1,e2=(contact[k] for k in ('B','C','e1','e2'))
        warp={'shear_y':contact['shear_y'],
              'shear_asym_y':contact['shear_asym_y']}
    p=primitive('superquadric',[0,0,0],axes=[A,B,C],e1=e1,e2=e2,**warp)
    # Rear body, offset along -z ("behind the fingers"). The old hard-coded box
    # seed carried exactly this via center=[0,0,-0.004]; centring the new
    # superquadric at the origin silently dropped it, and that is what broke
    # growth at small jaw: the closure slab starts at |x| >= jaw/2 with
    # |y| <= fw/2 and |z| <= pad_depth/2, so a centred seed offers no
    # attachment surface outside the slab once jaw is small. Measured: 30%
    # stall for jaw 3.5-5mm, and only 2/40 index=0 seeds could grow at all
    # (sample_width is stratified, so index=0 ALWAYS lands in the smallest
    # jaw stratum -- which is why every test fixture hit the worst case).
    #
    # The contacts must stay exactly on the main body, so the rear body is a
    # SEPARATE unioned primitive rather than an offset of the main one:
    # offsetting the superquadric centre would move (+-A,0,0) off its own
    # surface and fail the certificate. It is placed to overlap the lower half
    # (connectivity) and kept clear of the contact plane so it cannot alter the
    # contact normals.
    dz=float(rng.uniform(0.55,0.95))*C
    if g.get('collision_geometry') in rs.GRASPNET_PROFILES:
        # The growable rear lobe must also be on the object's +z side of the
        # static back bar. Its x extent remains clear of the contact poles.
        dz=-dz
    rb=float(rng.uniform(0.85,1.45))*max(B,b_need)
    rc=float(rng.uniform(0.55,0.95))*C
    # The rear body must stay well clear of the contact plane in x. Solid.blend
    # (polynomial smin, 0.6mm by default) bulges the union outward near a seam,
    # and with a rear x half-extent equal to A the seam runs straight through
    # (+-A,0,0): the rear field there is (F^(1/re1)-1)*min(axes) with
    # F = (A/ra)^re1+(dz/rc)^re1. If that field is below the blend radius,
    # smin drags the contact INSIDE the solid --
    # certificate 'contact_buried', which aborted the whole run.
    # Shrinking the rear x extent makes |A/A_rear|^e1 >> 1 at the contact, so
    # the rear field there stays far above the blend radius and the contact
    # remains exactly on the main body's surface.
    re1=float(rng.uniform(1.8,6.0)); re2=float(rng.uniform(1.8,6.0))
    ra=A*float(rng.uniform(0.55,0.80))
    # Guarantee the contacts, do not hope for them. For smin(a=0,b,k), the
    # main body's zero level is preserved exactly iff the rear field b >= k.
    # Keep an additional certificate-tolerance guard rather than accepting a
    # small negative blended value: negative still means "buried", and the
    # certificate may become stricter independently of this construction.
    blend=float(cfg.get('growth',{}).get('blend_mm',GrowthConfig().blend_mm))/1000.0
    contacts=np.array([[-A,0.,0.],[A,0.,0.]])
    required_clearance=blend+1e-7
    for _ in range(64):
        rear=primitive('superquadric',[0,0,-dz],axes=[ra,rb,rc],e1=re1,e2=re2)
        if float(np.min(field_value(rear,contacts)))>=required_clearance:
            break
        ra*=0.85
    else:
        raise ValueError('Cannot keep rear seed clear of the smooth-union contact seam; '
                         'reduce blend_mm or increase the minimum jaw width')
    # A groove is part of the task core, sampled before growth. It never
    # reaches the nominated pole; the exact field/pad certificates still decide.
    core_cuts=[]
    if contact is not None and contact['family'] in ('groove','asymmetric'):
        off=contact['groove_offset_m']; width=contact['groove_width_m']
        sides=(-1,1) if contact['family']=='groove' else (1,)
        for side in sides:
            core_cuts.append(primitive('box',[side*A,off,0],
                half=[.0015,width/2,max(.003,.60*C)]))
    probe=Solid([p,rear],negative=core_cuts,blend=blend)
    if not np.array_equal(probe.value(contacts),np.zeros(2)):
        raise RuntimeError('Rear-seed contact-clearance construction lost the exact poles')
    solid=Solid([p,rear],negative=core_cuts)
    # Root must be a genuine interior point and is derived from the actual
    # geometry (not a hard-coded offset): halfway down the -z half-extent is
    # strictly inside for any e1>=1.6 (F(0,0,-0.5C)=0.5^e1<1), and biasing it
    # toward -z keeps it away from the jaw opening, matching the old seed's
    # "behind the fingers" placement. Asserted rather than assumed, since
    # this is what the grower attaches the first structure to.
    root=np.array([0.,0.,-dz])
    root_value=float(solid.value(root[None,:])[0])
    assert root_value<0, f'seed root must be interior, got value={root_value}'
    kind=('contact_'+contact['family'] if contact is not None
          else _superquadric_label(e1,e2))
    gp={'R':np.eye(3),'tcp':np.zeros(3),'p1':np.array([-A,0,0]),
        'p2':np.array([A,0,0]),'jaw_width_m':jaw,'approach_ok':True}
    spec=rs.spec_from_config(cfg); gp['spec']=spec
    gp['pregrasp_dist_m']=spec.approach_distance_m
    # Opt-in E20 families are applied only after the legacy seed is complete.
    # In their absence neither geometry nor RNG consumption changes.
    if 'seed_family_weights' in cfg['sampling']:
        from nextgen_diversity import (NoCertifiedFeatureSite, choose_family,
                                       diverse_seed)
        family=choose_family(cfg['sampling'],rng)
        size_mm=float(cfg['sampling'].get('seed_feature_size_mm',1.0))
        clear_mm=float(cfg['sampling'].get('seed_clearance_mm',
                                           g['protection_margin_mm']))
        if size_mm<=0 or clear_mm<0:
            raise ValueError('seed_feature_size_mm must be positive and seed_clearance_mm nonnegative')
        old_kind=kind
        try:
            solid=diverse_seed(solid,root,gm.protection_for_grasp(gp,spec),family,
                               rng,size_mm/1000,clear_mm/1000)
            kind=family
        except NoCertifiedFeatureSite as exc:
            # Explicitly record the rare geometry fallback in the manifest;
            # a missing certified site must never relax protection silently.
            kind=f'fallback_{family}_to_{old_kind}'
            print(f'SEED-FAMILY-FALLBACK base={index} {exc}',flush=True)
    return solid,gp,root,kind


def seed_template(cfg, rng, index):
    """Sample the P3 contact core first, accepting only an exact pad-valid pair."""
    if not cfg['sampling'].get('contact_core_v1', False):
        return _seed_template_once(cfg,rng,index)
    rejected=[]
    for attempt in range(8):
        seed,gp,root,kind=_seed_template_once(cfg,rng,index)
        crit=rs.criteria_from_config(cfg)
        cell,step=exact_pad_resolution(gp['spec'],crit)
        seed_vertices,_,_=seed.mesh(.00045)
        detail=gm.pad_certificate_from_field(seed.value,gp,gp['spec'],crit,
                                             sweep_points=seed_vertices,
                                             cell_m=cell,step_m=step)
        if detail['state']=='valid':
            if rejected:
                print(f'P3-CORE base={index} accepted={kind} attempt={attempt+1} rejected={rejected}',flush=True)
            return seed,gp,root,kind
        rejected.append({'family':kind,'reasons':detail['reasons']})
    raise ValueError(f'P3 contact core lacks an exact feasible pair after 8 attempts: {rejected}')


def query_vector(gp,cfg):
    g,p=cfg['gripper'],cfg['physics']
    return np.array([gp['jaw_width_m'],g['min_gap_mm']/1000,g['max_gap_mm']/1000,
        g['pad_width_mm']/1000,g['pad_depth_mm']/1000,g['finger_thickness_mm']/1000,
        g['finger_length_mm']/1000,g['approach_distance_mm']/1000,g['pad_width_mm']/4000,
        p['friction_coefficient'],p['normal_force_per_finger_N'],
        float(cfg['sampling'].get('task','pinch')=='clamp')],np.float32)


def _field_lower_bound_factor(p):
    """kappa with field(p, x) >= kappa * dist(x, p) outside p (conservative).

    Exact distance fields (capsule, box, cylinder) have kappa=1. The ellipsoid
    and superquadric fields are (lambda-1)*min(axes) with lambda a 1-homogeneous
    gauge, which gives kappa = min(axes)/max-radius; tubes get half their
    radius ratio because their section tapers. Unknown kinds -> 0 (never culled).
    """
    kind=p.get('kind')
    if kind in ('capsule','box','cylinder'): return 1.0
    if kind=='ellipsoid':
        a=np.asarray(p['axes'],float); return float(a.min()/a.max())
    if kind=='superquadric':
        if p.get('shear_y',0.0) or p.get('shear_asym_y',0.0):
            return 0.0  # no conservative distance bound proved for the warped core
        a=np.asarray(p['axes'],float); return float(a.min()/np.linalg.norm(a))
    if kind=='tube':
        r=np.r_[p['r0'],p['r1']].astype(float); return float(.5*r.min()/r.max())
    return 0.0


def _pad_column_solid(solid,gp,spec):
    """The same solid restricted to primitives that can change material in the
    pad columns (|x| <= max_open/2+finger_thickness, |y| <= finger_width/2,
    |z| <= pad_depth/2 in the grasp frame).

    A primitive is dropped only if its AABB is farther from the columns' world
    AABB than (2*blend + noise_amp)/kappa, i.e. its field is >= 2*blend there
    (see _field_lower_bound_factor). A primitive with field >= blend cannot
    change the sign of the smooth union or of the smooth subtraction; the extra
    blend absorbs the (micrometre-level) second-order seam shift. This only
    makes the pad height-map march affordable for 100+ primitive bodies; it
    does not change the certificate beyond ~1e-5 m (checked in the tests).
    Returns (restricted_solid, grasp-frame material boxes (n,2,3) or None).
    """
    R=np.asarray(gp['R'],float); tcp=np.asarray(gp['tcp'],float)
    x0=spec.max_open_m/2+spec.finger_thickness_m
    hy,hz=spec.finger_width_m/2,spec.pad_depth_m/2
    corners=np.array([[sx*x0,sy*hy,sz*hz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])
    W=tcp+corners@R.T; lo,hi=W.min(0),W.max(0)
    k=float(solid.blend or 0.0); noisy=float(solid.noise_scale or 0.0)>0
    from solid_growth import bounds as _prim_bounds

    def keep(p):
        kap=_field_lower_bound_factor(p)
        if kap<=0: return True
        blo,bhi=(np.asarray(b,float) for b in _prim_bounds(p))
        gap=float(np.linalg.norm(np.maximum(np.maximum(lo-bhi,blo-hi),0.0)))
        amp=float(p.get('noise') or 0.0) if noisy else 0.0
        return gap<=(2*k+amp)/kap+1e-4
    out=solid.clone()
    out.positive=[p for p in solid.positive if keep(p)]
    out.negative=[p for p in solid.negative if keep(p)]
    # Grasp-frame boxes that contain all material of the kept union: the smooth
    # union bulges at most blend/4 and noise shifts a field by <= amp, so the
    # material lies inside each AABB dilated by (blend/4+amp)/kappa. Used only
    # to shorten the height-map rays (gm.pad_heightmap_from_field).
    boxes=None
    if out.positive and all(_field_lower_bound_factor(p)>0 for p in out.positive):
        boxes=[]
        for p in out.positive:
            blo,bhi=(np.asarray(b,float) for b in _prim_bounds(p))
            amp=float(p.get('noise') or 0.0) if noisy else 0.0
            d=(k/4+amp)/_field_lower_bound_factor(p)+1e-5
            corner=np.array([[a,b,c] for a in (blo[0],bhi[0]) for b in (blo[1],bhi[1])
                             for c in (blo[2],bhi[2])])
            lc=(corner-tcp)@R
            boxes.append([lc.min(0)-d,lc.max(0)+d])
        boxes=np.asarray(boxes)
    return out,boxes


def exact_pad_resolution(spec,crit):
    """(cell_m, step_m) of the exact-field pad height map, scaled with the gripper.

    RGI-14 keeps the historical 0.5 mm / 0.1 mm exactly (both max() pick them)."""
    return (max(crit.pad_cell_m,spec.finger_width_m/20.0),
            max(1e-4,spec.max_open_m/200.0))


def solid_certificate(solid,seed,gp,cfg,stats,points):
    """Separate geometric, quasi-static and observation statements.

    Load/COM use voxel quadrature at the exported pitch; not physical ground truth.
    Fingers use sampled mesh evidence; safe additions also carry the independent
    whole-volume certificate.

    Contact model (``geometric_state``, which becomes ``query_state``): PAD
    SUPPORT on the exact CSG field -- `gm.pad_certificate_from_field`, the same
    `gm.pad_support_evaluate` criterion that `window_pair.geometry_verdict(...,
    contact_model='pad')` applies to point clouds. The earlier POINT-contact
    statement (field ~0 exactly at p1/p2, normal tilt there, nominated sweep) is
    kept as ``point_state`` / ``point_reasons`` for reference only. Pure
    function of the geometry: consumes no RNG.
    """
    spec=gp['spec']; jaw=gp['jaw_width_m']; point_reasons=[]
    crit=rs.criteria_from_config(cfg)
    if not spec.min_open_m<=jaw<=spec.max_open_m: point_reasons.append('jaw_out_of_range')
    x_hat=np.asarray(gp['R'],float)[:,0]
    for key,sign in (('p1',-1.0),('p2',1.0)):
        value=float(solid.value(gp[key][None,:])[0])
        if abs(value)>1e-7: point_reasons.append('contact_removed' if value>0 else 'contact_buried')
        # Direction matters as much as presence: a contact whose local surface
        # no longer faces the finger along the closing axis cannot transmit the
        # intended load, even though the point still lies on the surface.
        nrm=field_normal(solid,gp[key])
        if nrm is not None and float(nrm@x_hat)*sign < np.cos(np.deg2rad(crit.antipodal_max_deg)):
            point_reasons.append('contact_normal_tilted')
    if gm._finger_collision(points,gp['tcp'],gp['R'][:,0],gp['R'][:,2],jaw,spec)[0]:
        point_reasons.append('sweep_blocked')
    point_state='invalid' if point_reasons else 'valid'
    col,boxes=_pad_column_solid(solid,gp,spec)
    # 高度图格子与光线步进随夹爪缩放。原先是绝对的 0.5 mm / 0.1 mm：在 GraspNet 夹爪
    # （指垫 20x40 mm、开口 100 mm）上光线数约 8 倍、步数约 5 倍，一张证书 43 s，占生成
    # 84% 的时间（2026-09-26 cProfile）。RGI-14（指垫 8 mm、开口 17 mm）下两个 max 都取
    # 原值，标签逐字节不变。步进须远小于生成器最小特征厚度（鳍厚下限 2.5 mm），否则可能
    # 一步跨过薄结构；命中后仍二分到 ~1e-9 m，所以高度精度不受步进影响。
    cell_m,step_m=exact_pad_resolution(spec,crit)
    pad=gm.pad_certificate_from_field(col.value,gp,spec,crit,sweep_points=points,
                                      material_boxes=boxes,cell_m=cell_m,step_m=step_m)
    reasons=list(pad['reasons'])
    p=cfg['physics']; mass=(stats['volume_m3']*p['density_kg_m3']
        if p['mass_mode']=='uniform_density' else p['total_mass_kg'])
    com=np.asarray(stats['com_m']); f=mass*np.asarray(p['gravity_m_s2'])+p['external_force_N']
    tau=np.cross(com-gp['tcp'],f)+p['external_torque_about_com_Nm']
    seedp=seed.positive[0]
    if seedp['kind']=='ellipsoid':
        a,b,c=seedp['axes']; k1,k2=a/b**2,a/c**2
        radius,_,_=gm.hertz_contact(k1,k2,crit.grip_force_N,crit.E_star(),crit.pad_radius_m)
        torsion=3*np.pi/16*crit.mu*radius
    else:
        radius=min(.0025,crit.pad_radius_m)
        torsion=2/3*crit.mu*radius  # stated uniform circular pressure proxy
    if cfg['sampling'].get('contact_core_v1', False):
        n1=np.asarray(pad['sides']['-1']['normal'] or -x_hat,float)
        n2=np.asarray(pad['sides']['1']['normal'] or x_hat,float)
    else:
        n1=-x_hat; n2=x_hat
    w1=gm.cone_wrench_vertices(n1,gp['p1'],crit.mu,p['friction_cone_sides'],torsion)
    w2=gm.cone_wrench_vertices(n2,gp['p2'],crit.mu,p['friction_cone_sides'],torsion)
    W=(w1[:,None,:]+w2[None,:,:]).reshape(-1,6)
    L=max(jaw,.005); W[:,3:]/=L
    ext=np.r_[f/crit.grip_force_N,tau/(crit.grip_force_N*L)]*p['load_safety_factor']
    margin,load_ok=gm.external_wrench_margin(W,ext)
    geometric=pad['state']   # exact field, both faces "observed": valid/invalid only
    return {'geometric_state':geometric,'reasons':reasons,
        'contact_model':pad['model'],
        'pad_state':pad['state'],'pad_reasons':list(pad['reasons']),'pad_detail':pad,
        'point_state':point_state,'point_reasons':point_reasons,
        'load_state':('unknown' if reasons else ('valid' if load_ok else 'invalid')),
        'load_factor':margin,'mass_kg':mass,'com_m':com.tolist(),
        'load_model':'discretized_soft_finger_6d_LP_voxel_COM',
        'contact_radius_m':radius,'scope':'nominated_action_not_global_graspability',
        'real_execution_success':'unverified'}


NEGATIVE_KINDS=['carve_contact','bump_contact','groove_contact','tilt_contact',
                'bridge_gap','widen_pad','block_approach']


def field_normal(solid,x,eps=3e-4):
    """Outward surface normal from the implicit field gradient."""
    x=np.asarray(x,float); g=np.empty(3)
    for a in range(3):
        d=np.zeros(3); d[a]=eps
        g[a]=solid.value((x+d)[None,:])[0]-solid.value((x-d)[None,:])[0]
    n=float(np.linalg.norm(g))
    return g/n if n>1e-12 else None


def _back_surface_anchor(solid,gp,max_distance_m=.06):
    """Find a rear surface point for matched, action-preserving controls."""
    origin=np.asarray(gp['tcp'],float); direction=-np.asarray(gp['R'],float)[:,2]
    if float(solid.value(origin[None,:])[0])>=0:
        origin=.5*(np.asarray(gp['p1'],float)+np.asarray(gp['p2'],float))
    lo=0.; flo=float(solid.value(origin[None,:])[0])
    hi=5e-4
    while hi<=max_distance_m and float(solid.value((origin+hi*direction)[None,:])[0])<=0:
        hi*=1.7
    if hi>max_distance_m:
        raise ValueError('Could not locate rear surface for valid intervention control')
    for _ in range(32):
        mid=.5*(lo+hi)
        if float(solid.value((origin+mid*direction)[None,:])[0])<=0: lo=mid
        else: hi=mid
    return origin+.5*(lo+hi)*direction


def _surface_hit(solid,origin,direction,max_distance_m):
    """First surface crossing from `origin` along `direction`, or None."""
    lo=None; step=max_distance_m/64.0
    t=step
    while t<=max_distance_m:
        if float(solid.value((origin+t*direction)[None,:])[0])>0: lo=t; break
        t+=step
    if lo is None: return None
    hi=lo; lo=max(lo-step,0.0)
    for _ in range(40):
        mid=.5*(lo+hi)
        if float(solid.value((origin+mid*direction)[None,:])[0])<=0: lo=mid
        else: hi=mid
    return origin+.5*(lo+hi)*direction


def _control_anchor_candidates(solid,gp,n_dirs=28,max_distance_m=.08):
    """Ranked rear surface points for matched, action-preserving controls.

    A single deterministic rear point is not enough: a slot cut there can still
    cross the protected swept volume or disconnect the body, and then every
    redraw fails the same way. Callers iterate these candidates instead.
    """
    tcp=np.asarray(gp['tcp'],float)
    R=np.asarray(gp['R'],float); z_hat=R[:,2]
    spec=gp.get('spec')
    envelope=gm.protection_for_grasp(gp,spec) if spec is not None else None
    contact_sep=min(np.linalg.norm(tcp-np.asarray(gp['p1'],float)),
                    np.linalg.norm(tcp-np.asarray(gp['p2'],float)))
    graspnet_static = spec is not None and spec.collision_geometry in rs.GRASPNET_PROFILES
    min_away=(min(1.6*contact_sep, 0.6*spec.finger_width_m)
              if graspnet_static else 1.6*contact_sep)
    dirs=[]
    dirs.append(np.asarray(z_hat if graspnet_static else -z_hat,float).copy())
    if graspnet_static:
        dirs.extend([R[:,1].copy(),-R[:,1].copy()])
    prng=np.random.default_rng(0)
    while len(dirs)<n_dirs:
        d=prng.normal(size=3); d/=np.linalg.norm(d)
        if not graspnet_static and float(d@z_hat)>-0.10:  # RGI rear hemisphere
            d=d-2.0*float(d@z_hat)*z_hat
            nd=np.linalg.norm(d)
            if nd<1e-9: continue
            d=d/nd
        dirs.append(d)
    out=[]
    for d in dirs:
        p=_surface_hit(solid,tcp,d,max_distance_m)
        if p is None: continue
        away=float(np.linalg.norm(p-tcp))
        if away<min_away: continue
        if envelope is not None:
            local=(p-tcp)@R
            if bool(envelope.mask(local[None,:])[0]): continue
        out.append((away,p))
    out.sort(key=lambda t:-t[0])
    return [p for _,p in out]


def damage(solid,gp,mode='carve_contact',rng=None,placement='nominated',anchor_solid=None,
           radius_m=None,anchor=None,outward_fraction=0.0):
    """One negative intervention on the nominated grasp.

    Removing material from the contact face and adding material to it both
    destroy a grasp, so the family covers both signs and several targets:
      carve_contact   cut the contact patch away        -> contact_removed
      bump_contact    bury the contact patch            -> contact_buried
      groove_contact  slot cut across the contact       -> contact_removed
      tilt_contact    tilted plate on the contact       -> contact_buried + normal tilted
      bridge_gap      strut between both contacts       -> contact_buried
      widen_pad       widen the patch past the pad      -> contact_buried
      block_approach  strut from the contact into the approach corridor
                                                        -> sweep_blocked

    Every primitive is anchored at a contact point, so the result stays a single
    connected solid and can be meshed. Whether the grasp is actually destroyed is
    decided by `solid_certificate`, never assumed here.

    ``placement='valid_control'`` applies the same operator family and sampled
    scale at a rear surface, outside the nominated action corridor.  Pass the
    analytic seed as ``anchor_solid`` when ``solid`` also contains growth, so
    the intervention remains connected after causal stripping.  It is a
    matched control against operator-artifact leakage; its validity is still
    checked by ``solid_certificate`` rather than assumed.

    Returns (solid, params). `params['add']` / `params['sub']` hold the causal
    primitives, so the dual-track ground truth (base + invention only, with the
    irrelevant safe growth stripped) can be rebuilt exactly.
    """
    if rng is None: rng=np.random.default_rng(0)
    if mode=='carve': mode='carve_contact'
    result=solid.clone()
    R=np.asarray(gp['R'],float)
    x_hat,z_hat=R[:,0],R[:,2]
    y_hat=np.cross(z_hat,x_hat)
    p1=np.asarray(gp['p1'],float); p2=np.asarray(gp['p2'],float)
    jaw=gp['jaw_width_m']
    spec=gp['spec']
    r_base=max(spec.finger_width_m/4.0,0.0012)
    r=float(r_base*rng.uniform(0.9,2.0) if radius_m is None else radius_m)
    if r<=0: raise ValueError('radius_m must be positive')
    if placement not in ('nominated','valid_control'):
        raise ValueError("placement must be 'nominated' or 'valid_control'")
    if not 0.0<=outward_fraction<1.0:
        raise ValueError('outward_fraction must be in [0, 1)')
    side=p1 if rng.random()<0.5 else p2
    if placement=='valid_control':
        side=(np.asarray(anchor,float) if anchor is not None
              else _back_surface_anchor(anchor_solid or solid,gp))
    outward=(field_normal(anchor_solid or solid,side) if placement=='valid_control'
             and outward_fraction else None)
    shifted_side=(side+outward*outward_fraction*r if outward is not None else side)
    side_name=('control_rear' if placement=='valid_control'
               else ('p1' if side is p1 else 'p2'))
    params={'mode':mode,'radius_m':r,'radius_mm':round(r*1000,2),'side':side_name,
            'placement':placement,
            'intervention_role':('query_breaking' if placement=='nominated'
                                 else 'matched_valid_location_control'),
            'anchor_m':np.asarray(side,float).tolist(),
            'outward_fraction':float(outward_fraction),'add':[],'sub':[]}

    if mode=='carve_contact':
        center=side-z_hat*.65*r if placement=='valid_control' else side
        prim=primitive('ellipsoid',center,axes=[r,r,r])
        result.negative.append(prim); params['sub'].append(prim)
    elif mode=='bump_contact':
        prim=primitive('ellipsoid',shifted_side,axes=[r,r,r])
        result.positive.append(prim); params['add'].append(prim)
    elif mode=='groove_contact':
        Rl=np.column_stack([x_hat,y_hat,z_hat])
        half=[r*0.4,r*rng.uniform(1.2,2.2),r*rng.uniform(0.8,1.6)]
        center=side-z_hat*.75*half[2] if placement=='valid_control' else side
        prim=primitive('box',center,half=half,R=Rl)
        result.negative.append(prim); params['sub'].append(prim)
    elif mode=='tilt_contact':
        tilt=np.deg2rad(rng.uniform(20.,55.))
        axis=y_hat if rng.random()<0.5 else np.cross(x_hat,y_hat)
        K=np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
        Rw=np.eye(3)+np.sin(tilt)*K+(1-np.cos(tilt))*(K@K)
        Rl=np.column_stack([x_hat,y_hat,z_hat])@Rw
        prim=primitive('box',shifted_side+x_hat*r*0.2,
                       half=[r*0.6,r*rng.uniform(1.0,2.0),r*rng.uniform(0.8,1.6)],R=Rl)
        result.positive.append(prim); params['add'].append(prim)
    elif mode=='bridge_gap':
        if placement=='valid_control':
            a=side-y_hat*jaw*.35; b=side+y_hat*jaw*.35
        else:
            a,b=p1,p2
        prim=primitive('capsule',a=a,b=b,r=r*float(rng.uniform(0.3,0.6)))
        result.positive.append(prim); params['add'].append(prim)
    elif mode=='widen_pad':
        prim=primitive('capsule',a=side-y_hat*r*rng.uniform(1.2,2.0),
                       b=side+y_hat*r*rng.uniform(1.2,2.0),r=r*float(rng.uniform(0.4,0.7)))
        result.positive.append(prim); params['add'].append(prim)
    else:  # block_approach: attached strut reaching into the approach corridor
        # graspnet_eval_tip: the gripper is on the -z side and its fingers span
        # pad_depth/2 + finger_length there; every other profile keeps the
        # original +z corridor (unchanged geometry and RNG use).
        tip_profile=spec.collision_geometry=='graspnet_eval_tip'
        sgn=-1.0 if tip_profile else 1.0
        reach=(spec.pad_depth_m/2+spec.finger_length_m) if tip_profile else spec.finger_length_m
        if placement=='valid_control':
            tip=side-sgn*z_hat*float(rng.uniform(0.5,1.1))*reach
        else:
            tip=np.asarray(gp['tcp'],float)+sgn*z_hat*float(rng.uniform(0.5,1.1))*reach
        prim=primitive('capsule',a=side,b=tip,r=r*float(rng.uniform(0.3,0.55)))
        result.positive.append(prim); params['add'].append(prim)
    return result,params


def causal_solid(seed,params):
    """Dual-track ground truth solid: base + this intervention only.

    The full variant carries all the grasp-irrelevant growth; the causal solid
    strips it, so the label describes exactly the intervention that mattered.
    """
    out=seed.clone()
    out.positive=out.positive+list(params['add'])
    out.negative=out.negative+list(params['sub'])
    return out


def _vertex_normals(vertices,faces):
    """Area-weighted vertex normals for bounded alternative-grasp search."""
    V=np.asarray(vertices,float); F=np.asarray(faces,int)
    N=np.zeros_like(V)
    tri=V[F]
    fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for k in range(3): np.add.at(N,F[:,k],fn)
    length=np.linalg.norm(N,axis=1)
    good=length>1e-12
    N[good]/=length[good,None]
    return N


def _same_query(candidate,nominated,tol_m=.002):
    a,b=np.asarray(candidate['p1']),np.asarray(candidate['p2'])
    p,q=np.asarray(nominated['p1']),np.asarray(nominated['p2'])
    return min(np.linalg.norm(a-p)+np.linalg.norm(b-q),
               np.linalg.norm(a-q)+np.linalg.norm(b-p)) <= 2*tol_m


def _json_query(gp):
    """Minimal executable query; no label, role or intervention provenance."""
    return {'tcp_m':np.asarray(gp['tcp'],float).tolist(),
        'R':np.asarray(gp['R'],float).tolist(),
        'p1_m':np.asarray(gp['p1'],float).tolist(),
        'p2_m':np.asarray(gp['p2'],float).tolist(),
        'jaw_width_m':float(gp['jaw_width_m']),
        'pregrasp_dist_m':float(gp.get('pregrasp_dist_m',gp['spec'].approach_distance_m))}


def bounded_alternative_grasp_search(vertices,faces,nominated_gp,cfg,stats,
                                      n_search=384,max_pairs=96):
    """Search for B independently after nominated query A has been damaged.

    ``not_found`` means only that no B survived this finite candidate search.
    It is deliberately never promoted to global ungraspability.  Exceptions are
    ``unknown`` and remain visible in the certificate.
    """
    limit={'surface_vertices':int(len(vertices)),'n_search_limit':int(n_search),
           'max_pairs_limit':int(max_pairs),'n_approach_directions':16}
    base={'scope':'bounded_alternative_query_search_not_global_graspability',
          'global_graspability':'unknown','limits':limit}
    if len(vertices)<4 or len(faces)<1:
        return {'state':'unknown','query_B':None,'certificate':dict(base,error='empty_mesh')}
    try:
        V=np.asarray(vertices,float); N=_vertex_normals(V,faces)
        crit=rs.criteria_from_config(cfg); spec=nominated_gp['spec']
        com=np.asarray(stats['com_m'],float)
        char_len=float(np.linalg.norm(V-com,axis=1).max())
        result=gm.feasible_grasps(V,N,crit,com=com,n_search=min(n_search,len(V)),
                                  max_pairs=max_pairs,with_gws=True,char_len=char_len)
        tested=0
        for pair in result['feasible']:
            if tested>=max_pairs: break
            tested+=1
            gp=gm.solve_grasp(V,N,pair,com=com,spec=spec,n_approach=16)
            if gp is None or _same_query(gp,nominated_gp): continue
            cert=dict(base,state='found',pair_pool=int(result['pair_pool']),
                      feasible_pairs=int(len(result['feasible'])),
                      executable_pairs_tested=int(tested),
                      evidence='full_pair_criteria_plus_collision_free_approach')
            return {'state':'found','query_B':_json_query(gp),'certificate':cert}
        cert=dict(base,state='not_found',pair_pool=int(result['pair_pool']),
                  feasible_pairs=int(len(result['feasible'])),
                  executable_pairs_tested=int(tested),
                  interpretation='no_alternative_in_bounded_search')
        return {'state':'not_found','query_B':None,'certificate':cert}
    except Exception as exc:
        return {'state':'unknown','query_B':None,
                'certificate':dict(base,state='unknown',error=f'{type(exc).__name__}: {exc}')}


def complexity_metadata(events,stats,seed_volume_m3,solid,growth_metrics=None,
                        requested_bin=None):
    """Observed complexity and proposal acceptance fields for later balancing."""
    events=list(events or [])
    attempts=sum(max(1,int(e.get('attempts',1))) for e in events)
    accepted=len(events); rejected=max(0,attempts-accepted)
    modes=[str(e.get('mode','unknown')) for e in events]
    counts={m:modes.count(m) for m in sorted(set(modes))}
    extent=np.maximum(np.asarray(stats.get('extent_m',[0,0,0]),float),1e-12)
    aspect=float(extent.max()/extent.min())
    euler=int(stats.get('euler_characteristic',2))
    genus=max(0.,(2.-euler)/2.)
    volume_ratio=float(stats['volume_m3']/max(float(seed_volume_m3),1e-15))
    # A transparent balancing proxy, not a physical or semantic quality score.
    geometric_score=float(accepted+2*genus+np.log1p(aspect)+np.log1p(max(0.,volume_ratio-1)))
    graph=dict(growth_metrics or {})
    score=float(graph.get('complexity_score',geometric_score))
    # Keep one realised-bin definition across Grower, manifest and audits.
    # Recomputing with different thresholds here would make the same object
    # simultaneously low/medium/high depending on which field a consumer reads.
    level=str(graph.get('actual_complexity_bin',
                        'low' if score<COMPLEXITY_SCORE_BINS[0]
                        else ('medium' if score<COMPLEXITY_SCORE_BINS[1] else 'high')))
    requested_bin=(requested_bin if requested_bin is not None else
                   graph.get('requested_complexity_bin'))
    return {'accepted_steps':accepted,'proposal_attempts':attempts,
        'rejected_proposals':rejected,
        'proposal_acceptance_rate':float(accepted/max(attempts,1)),
        'mode_counts':counts,'primitive_count':int(len(solid.positive)+len(solid.negative)),
        'subtractive_primitive_count':int(len(solid.negative)),
        'euler_characteristic':euler,'estimated_genus':genus,
        'extent_aspect_ratio':aspect,'volume_ratio_to_seed':volume_ratio,
        'complexity_score':score,'geometric_complexity_score':geometric_score,
        'requested_complexity_bin':requested_bin,
        'realized_complexity_bin':level,'complexity_bin':level,
        'growth_graph_metrics':graph,
        'score_scope':'distribution_balancing_proxy_not_task_difficulty'}


def visible_indices(P,view,pixels=96):
    """Orthographic surface-sample z buffer, not a calibrated RGB-D renderer."""
    z=np.asarray(view,float); z/=np.linalg.norm(z)
    u=np.cross(z,[0,0,1.])
    if np.linalg.norm(u)<1e-6: u=np.cross(z,[0,1.,0])
    u/=np.linalg.norm(u); v=np.cross(z,u)
    uv=P @ np.column_stack([u,v]); depth=P@z
    span=np.maximum(np.ptp(uv,axis=0),1e-8)
    ij=np.minimum(((uv-uv.min(0))/span*(pixels-1)).astype(int),pixels-1)
    key=ij[:,0]*pixels+ij[:,1]
    order=np.lexsort((-depth,key)); _,first=np.unique(key[order],return_index=True)
    return order[first]


def stratified_sample(P,roles,n,rng):
    """Preserve rare contact/blocker observations without changing fixed counts."""
    if not len(P): return np.empty((0,3)),np.empty(0,np.int16)
    reserved=[]
    for r in range(4):
        ix=np.flatnonzero(roles==r)
        if len(ix): reserved.extend(rng.choice(ix,min(len(ix),max(1,n//16)),replace=False))
    reserved=np.array(reserved,dtype=int)
    remaining=np.setdiff1d(np.arange(len(P)),reserved)
    count=n-len(reserved)
    if not len(remaining): remaining=np.arange(len(P))
    idx=np.r_[reserved,rng.choice(remaining,count,replace=len(remaining)<count)]
    rng.shuffle(idx)
    return P[idx],roles[idx]


def uniform_aligned_sample(P,roles,n,rng):
    """Sample observed input geometry without consulting supervision labels.

    ``roles`` is indexed only after the geometry-only draw so it remains aligned
    for selection supervision/auditing.  Using roles to choose input points would
    encode the answer in point density and could not be reproduced at deployment.
    """
    if not len(P): return np.empty((0,3)),np.empty(0,np.int16)
    idx=rng.choice(len(P),n,replace=len(P)<n)
    return P[idx],roles[idx]


def perturbed_queries(gp, count, seed):
    """Deterministic action perturbations; no draw from the geometry RNG."""
    if count < 0:
        raise ValueError('query_count must be nonnegative')
    if not count:
        return []
    spec = gp['spec']
    jaw = float(gp['jaw_width_m'])
    # The first six queries cover all requested yaw magnitudes; subsequent
    # queries cover tilt, translation and opening changes.
    # yaw reaches past the pad friction cone (atan(0.4) = 21.8 deg) so the
    # relabelled queries straddle the decision boundary (P2)
    proposals = [('yaw', a) for a in (-15, -10, -5, 5, 10, 15, -30, -25, -20, 20, 25, 30)]
    proposals += [('tilt', a) for a in (-5, 5, -10, 10)]
    proposals += [('shift_x', a) for a in (-.005, .005)]
    proposals += [('shift_y', a) for a in (-.005, .005)]
    proposals += [('shift_z', a) for a in (-.005, .005)]
    proposals += [('jaw', a) for a in (-.005, .005)]
    proposals = [x for x in proposals if x[0] != 'jaw' or
                 spec.min_open_m <= jaw + x[1] <= spec.max_open_m]
    if not proposals:
        return []
    offset = int(seed) % len(proposals)
    result = []
    for i in range(count):
        kind, amount = proposals[(offset+i) % len(proposals)]
        q = dict(gp)
        R = np.asarray(gp['R'], float)
        tcp = np.asarray(gp['tcp'], float).copy()
        if kind == 'yaw':
            R = R @ Rotation.from_euler('z', amount, degrees=True).as_matrix()
        elif kind == 'tilt':
            R = R @ Rotation.from_euler('y', amount, degrees=True).as_matrix()
        elif kind.startswith('shift_'):
            tcp += R[:, 'xyz'.index(kind[-1])] * amount
        else:
            jaw += amount
        q['R'], q['tcp'], q['jaw_width_m'] = R, tcp, jaw
        q['p1'] = tcp - R[:, 0] * jaw / 2
        q['p2'] = tcp + R[:, 0] * jaw / 2
        result.append((kind, amount, q))
        jaw = float(gp['jaw_width_m'])
    return result


def continuous_margins(certificate, points, gp, crit):
    """P2 continuous labels of one query on the exact geometry (view-independent).

    mu_star     smallest friction coefficient the pad normals need: tan of the
                larger support-normal angle to the closing axis (nan if a side
                has no support normal);
    m_mu        crit.mu - mu_star (> 0: inside the friction cone);
    m_support   min side support area / required area - 1 (> 0: enough support);
    m_clearance smallest distance (m) from a surface point to the finger
                envelope boxes, with the same contact-plane exemption as
                grasp_metrics._finger_collision (0 = a point is inside).
    """
    spec = gp['spec']
    pad = certificate.get('pad_detail') or {}
    sides = pad.get('sides', {})
    angles = [sides.get(k, {}).get('normal_angle_deg') for k in ('-1', '1')]
    areas = [float(sides.get(k, {}).get('area_m2', 0.0)) for k in ('-1', '1')]
    mu_star = (float(np.tan(np.radians(max(angles)))) if all(a is not None for a in angles)
               else float('nan'))
    area_min = float(pad.get('area_min_m2', crit.area_min_m2))
    R = np.asarray(gp['R'], float)
    L = (np.asarray(points, float) - np.asarray(gp['tcp'], float)) @ R
    jaw = float(gp['jaw_width_m'])
    tol = spec.closure_sweep_tol_m
    clearance = np.inf
    for box in gm.protection_for_grasp(gp, spec).boxes:
        if box.name.startswith('closure') and not spec.check_closure_sweep:
            continue
        Q = L
        if box.name.startswith('closure') or box.name.startswith('finger'):
            Q = L[np.abs(L[:, 0]) > jaw / 2 + tol]
        if not len(Q):
            continue
        lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
        d = np.linalg.norm(np.maximum(np.maximum(lo - Q, Q - hi), 0.0), axis=1)
        clearance = min(clearance, float(d.min()))
    return {'mu_star': mu_star, 'm_mu': float(crit.mu - mu_star),
            'm_support': float(min(areas) / area_min - 1.0) if area_min > 0 else float('nan'),
            'm_clearance': float(clearance) if np.isfinite(clearance) else float('nan'),
            'normal_angle_deg': [None if a is None else float(a) for a in angles],
            'support_area_m2': areas}


def save_pairs(out,pid,bid,points,gp,cfg,certificate,rng,views,n_input,n_target,
               gt_world=None,gt_mode='base_only',semantics=None,complexity=None,
               query_count=0,solid=None,seed_solid=None,stats=None,
               continuous_labels=False):
    """Write one pair per view.

    `gt_world` is the optional dual-track ground truth cloud: the base geometry
    for positives, or base + the single causal intervention for negatives, with
    the grasp-irrelevant growth stripped. It is windowed and transformed exactly
    like the observed input, so the two clouds stay in one frame.
    """
    semantics=dict(semantics or {})
    query_state=semantics.get('query_state',certificate.get('geometric_state','unknown'))
    alternative=semantics.get('alternative',{'state':'unknown','query_B':None,
        'certificate':{'scope':'not_searched','global_graspability':'unknown'}})
    core,_=rs.envelopes_from_config(cfg,cfg['sampling'].get('task','pinch'))
    protect=gm.protection_for_grasp(gp,gp['spec'])
    wcfg=wp.WindowConfig(contact_radius_m=gp['spec'].finger_width_m/4)
    wcfg.n_input=n_input; wcfg.n_target=n_target
    crit=rs.criteria_from_config(cfg)
    margins=continuous_margins(certificate,points,gp,crit) if continuous_labels else None
    rows=[]
    # Full geometry is an explicit baseline; partial views never inherit full labels.
    for vi in range(views+1):
        view=np.zeros(3) if vi==0 else rng.normal(size=3)
        if vi: view/=np.linalg.norm(view)
        visible=points if vi==0 else points[visible_indices(points,view)]
        window_points = ((visible-np.asarray(gp['tcp'])) @ np.asarray(gp['R'])
                         if semantics.get('perturbation') is not None else visible)
        local=visible[protect.window_box(wcfg.window_scale).mask(window_points)]
        if len(local)<12: continue
        roles,_=wp.classify_roles(local,gp,core,protect,wcfg,gp['spec'])
        keep=roles!=wp.ROLE_GROWTH
        # Empty targets are meaningful, but fixed-size geometry training cannot
        # represent them. Save a metadata-only unknown record, never fabricate zeros.
        if not keep.any():
            rows.append({'pair_id':f'{pid}_view{vi}','base_id':bid,'status':'skipped_empty_target'})
            continue
        inp,ir=uniform_aligned_sample(local,roles,n_input,rng)
        # Target is selected from observed input, so no invisible blocker is invented.
        take=ir!=wp.ROLE_GROWTH
        # keep.any() 是在下采样之前查的。窗口点数多于 n_input 时要均匀下采样,
        # 保留点极少时可能一个都不剩 -> target_points 成了 (0,3), 训练时 stack
        # 直接崩溃 (scale 首跑实测, 16.7 万对中出现)。同样按空 target 处理。
        if not take.any():
            rows.append({'pair_id':f'{pid}_view{vi}','base_id':bid,'status':'skipped_empty_target_after_sampling'})
            continue
        tgt,tr=stratified_sample(inp[take],ir[take],n_target,rng)
        gt_pts=None
        if gt_world is not None and len(gt_world):
            vis_gt=gt_world if vi==0 else gt_world[visible_indices(gt_world,view)]
            gt_window_points = ((vis_gt-np.asarray(gp['tcp'])) @ np.asarray(gp['R'])
                                if semantics.get('perturbation') is not None else vis_gt)
            gt_local=vis_gt[protect.window_box(wcfg.window_scale).mask(gt_window_points)]
            if len(gt_local)>=12:
                gt_pts,_=wp._resample(gt_local,n_target,rng)
        if gt_world is not None and gt_pts is None:
            rows.append({'pair_id':f'{pid}_view{vi}','base_id':bid,
                'status':'skipped_insufficient_gt_points','query_state':query_state,
                'alternative_grasp_state':alternative['state'],
                'global_graspability':'unknown'})
            continue
        # Observation verdict on the same pad-support criterion as the label
        # (view0 = complete surface sample; partial views pass their camera).
        state,reason=wp.geometry_verdict(local,gp,gp['spec'],radius=wcfg.contact_radius_m,
                                         contact_model='pad',view_dir=view,crit=crit)
        # The former point-patch verdict, kept for reference only.
        patch_state,patch_reason=wp.geometry_verdict(local,gp,gp['spec'],
                                                     radius=wcfg.contact_radius_m)
        # Absence of obstacle evidence in a partial view cannot certify a clear path.
        if vi and state=='valid': state,reason='unknown','unobserved_swept_volume'
        if vi and patch_state=='valid': patch_state,patch_reason='unknown','unobserved_swept_volume'
        R=Rotation.random(random_state=rng).as_matrix()
        t=rng.uniform(-.05,.05,3)
        T=np.eye(4); T[:3,:3]=R; T[:3,3]=t
        pair_id=f'{pid}_view{vi}'
        # Extra queries use their own local grasp frame; the seed path remains
        # byte-for-byte unchanged when the switch is off.
        if semantics.get('perturbation') is not None:
            frame = np.asarray(gp['R'], float)
            origin = np.asarray(gp['tcp'], float)
            inp = (inp-origin) @ frame
            tgt = (tgt-origin) @ frame
            if gt_pts is not None:
                gt_pts = (gt_pts-origin) @ frame
        view_q=(view @ np.asarray(gp['R'], float)
                if semantics.get('perturbation') is not None else view)
        payload=dict(input_points=(inp@R.T+t).astype(np.float32),
            input_roles=ir.astype(np.int16),
            target_points=(tgt@R.T+t).astype(np.float32),target_roles=tr.astype(np.int16),
            T_world_from_grasp=T,query=query_vector(gp,cfg),
            view_direction=(view_q@R.T).astype(np.float32),schema_version=np.array(3),
            query_state=np.array(query_state),
            alternative_grasp_state=np.array(alternative['state']))
        if alternative.get('query_B') is not None:
            qb=alternative['query_B']; qv=query_vector(gp,cfg).copy()
            qv[0]=float(qb['jaw_width_m']); payload['query_B']=qv
            TB=np.eye(4); RB=np.asarray(qb['R'],float); tcpB=np.asarray(qb['tcp_m'],float)
            TB[:3,:3]=R@RB; TB[:3,3]=tcpB@R.T+t
            payload['T_world_from_query_B']=TB
        if gt_pts is not None:
            payload['gt_points']=(gt_pts@R.T+t).astype(np.float32)
            payload['gt_role']=np.array(gt_mode)
        if margins is not None:
            for key in ('mu_star', 'm_mu', 'm_support', 'm_clearance'):
                payload[key] = np.float32(margins[key])
        np.savez_compressed(out/'pairs'/f'{pair_id}.npz',**payload)
        rows.append({'pair_id':pair_id,'base_id':bid,'reference_certificate':certificate,
            'query_state':query_state,
            'alternative_grasp_state':alternative['state'],
            'alternative_grasp_certificate':alternative.get('certificate'),
            'query_B':alternative.get('query_B'),
            'global_graspability':'unknown',
            'label_model':certificate.get('contact_model','point_contact_v0'),
            'point_query_state':certificate.get('point_state'),
            'observation_state':state,'observation_reason':reason,
            'observation_state_patch':patch_state,'observation_reason_patch':patch_reason,
            'observation_mode':'full_surface' if vi==0 else 'orthographic_sample_zbuffer',
            'reduction_ratio':float(keep.mean()),'n_unique_input':len(np.unique(inp,axis=0)),
            'gt_mode':gt_mode if gt_pts is not None else None,
            'intervention_role':semantics.get('intervention_role'),
            'paired_example_id':semantics.get('paired_example_id'),
            'complexity':complexity,
            'contract':'query_relative_geometry_with_bounded_alternative_search_v3',
            **({'margins': margins} if margins is not None else {})})
    if query_count:
        if solid is None or seed_solid is None or stats is None:
            raise ValueError('extra queries require solid, seed_solid and stats')
        # The original view stream is exhausted first. Perturbations have a
        # separate deterministic stream and cannot alter old sample bytes.
        h = hashlib.sha256(pid.encode()).digest()
        qseed = int.from_bytes(h[:8], 'little')
        for qi, (kind, amount, qgp) in enumerate(perturbed_queries(gp, query_count, qseed), 1):
            cert = solid_certificate(solid, seed_solid, qgp, cfg, stats, points)
            qrng = np.random.default_rng(np.random.SeedSequence([qseed, qi]))
            qsem = {'query_state': cert['geometric_state'],
                    'perturbation': {'kind': kind, 'amount': amount,
                                     'source_id': pid, 'query_index': qi}}
            qprotect = gm.protection_for_grasp(qgp, qgp['spec'])
            qcore, _ = rs.envelopes_from_config(cfg, cfg['sampling'].get('task', 'pinch'))
            qwcfg = wp.WindowConfig(contact_radius_m=qgp['spec'].finger_width_m/4)
            qroles, _ = wp.classify_roles(points, qgp, qcore, qprotect, qwcfg,
                                          qgp['spec'])
            qgt = points[qroles != wp.ROLE_GROWTH]
            extra = save_pairs(out, f'{pid}_q{qi}', bid, points, qgp, cfg, cert,
                               qrng, views, n_input, n_target, gt_world=qgt,
                               gt_mode='query_relevant_full_geometry',
                               semantics=qsem, complexity=complexity,
                               continuous_labels=continuous_labels)
            for row in extra:
                row['perturbation'] = qsem['perturbation']
            rows.extend(extra)
    return rows


def sample_step_count(rng,lam,kmax,dist='uniform',complexity_bin=None):
    """Per-variant growth steps in [1, kmax]. 'uniform': every step count
    equally likely (simple and complex objects both well represented).
    'poisson': biased toward few interventions (Poisson(lam)+1 clipped)."""
    if kmax<1: return 0
    lo,hi=1,kmax
    if complexity_bin is not None:
        if complexity_bin not in ('low','medium','high'):
            raise ValueError('complexity_bin must be low, medium or high')
        chunks=np.array_split(np.arange(1,kmax+1),3)
        chunk=chunks[('low','medium','high').index(complexity_bin)]
        if not len(chunk):
            # kmax=1/2: collapse the unavailable level to the nearest endpoint.
            anchor={'low':1,'medium':int(np.ceil(kmax/2)),'high':kmax}[complexity_bin]
            chunk=np.array([max(1,anchor)])
        lo,hi=int(chunk[0]),int(chunk[-1])
    if dist=='poisson':
        return int(np.clip(rng.poisson(lam)+1,lo,hi))
    return int(rng.integers(lo,hi+1))


def build_grower(seed,protect,rng,root,args,cfg,growth,complexity_bin=None):
    """Grower carrying per-variant jittered hierarchy hyper-parameters."""
    vg=dc_replace(growth,
        step_scale_range=(float(np.clip(growth.step_scale_range[0]*rng.uniform(.75,1.25),.05,1.0)),
                          growth.step_scale_range[1]),
        early_stop_extent_factor=float(growth.early_stop_extent_factor*rng.uniform(.8,1.05)))
    style=GrowthStyle.sample(rng,vg,complexity_bin=complexity_bin)
    g=Grower(seed,protect,rng,root,extent=args.extent_mm/1000,
             margin=cfg['gripper']['protection_margin_mm']/1000,config=vg,style=style,
             feature_weights=cfg.get('growth',{}).get('feature_weights'),
             unrelated_clearance_m=(None if 'unrelated_clearance_mm' not in cfg.get('growth',{})
                                    else cfg['growth']['unrelated_clearance_mm']/1000))
    return g,vg


def run(args):
    cfg=rs.load_config(args.config)
    # Generated mass grows with the actual solid; do not reuse a fixed old mass.
    cfg['physics']['mass_mode']='uniform_density'
    cfg['sampling']['task']=args.task
    if args.contact_core_v1:
        cfg['sampling']['contact_core_v1']=True
    e20_growth=cfg.get('growth',{})
    growth=GrowthConfig(**{k:getattr(args,k) for k in GrowthConfig.__dataclass_fields__}).validate()
    if min(growth.branch_thickness_mm[0],growth.fin_thickness_mm[0]) < 2*args.pitch_mm:
        raise ValueError('Minimum thickness must span at least two grid cells; reduce --pitch-mm')
    if growth.min_feature_diameter_mm < 3*args.pitch_mm:
        raise ValueError('min_feature_diameter_mm must span at least three grid cells; '
                         'increase it or reduce --pitch-mm')
    margin_m=cfg['gripper']['protection_margin_mm']/1000
    if growth.blend_mm/1000/4 > margin_m:
        raise ValueError('blend fillet (blend_mm/4) exceeds the protection margin; reduce --blend-mm')
    cfg['growth']=asdict(growth)
    for key in ('feature_weights','unrelated_clearance_mm'):
        if key in e20_growth:
            cfg['growth'][key]=e20_growth[key]
    out=Path(args.out)
    n_shards=max(1,int(getattr(args,'shards',1)))
    my_shard=int(getattr(args,'shard',0))
    if n_shards<=1:
        if out.exists() and any(out.iterdir()):
            raise ValueError(f'Output is not empty: {out}. Use a new directory to avoid stale data.')
    else:
        # Parallel shards deliberately SHARE one output tree, so "directory is
        # non-empty" cannot be the staleness test any more -- it would just mean
        # a sibling shard started first. Guard per shard instead: refuse only if
        # THIS shard's own index already exists, which is the actual stale-data
        # case. npz filenames are unique per object, so shards cannot collide.
        mine=out/f'pairs_shard{my_shard:03d}.json'
        if mine.exists():
            raise ValueError(f'Shard {my_shard} already has results at {mine}. '
                             'Use a new directory to avoid stale data.')
    for name in ['pairs','meshes','solids','causal_solids']: (out/name).mkdir(parents=True,exist_ok=True)
    _crit=rs.criteria_from_config(cfg)
    settings={'schema_version':3,'args':vars(args),'config':cfg,
        'label_contract':{'query_state':'valid_invalid_unknown_for_nominated_action',
            'alternative_grasp_state':'found_not_found_unknown_from_bounded_search',
            'global_graspability':'always_unknown_without_complete_search',
            # query_state = pad-support model on the exact solid; the old
            # point-contact statement is kept per record as point_query_state.
            'contact_model':'pad_support_v1',
            'pad_support_params':{'contact_tolerance_m':_crit.contact_tolerance_m,
                'area_min_m2':_crit.area_min_m2,'mu':_crit.mu,
                'cone_half_angle_deg':float(np.degrees(np.arctan(_crit.mu))),
                'exact_cell_m':_crit.pad_cell_m,
                'exact_resolution_rule':'cell=max(pad_cell_m, finger_width/20), '
                                        'step=max(0.1 mm, max_open/200)',
                'point_cell_rule':f'max({_crit.pad_cell_m}, '
                                  f'{_crit.pad_cell_spacing_factor} x median NN spacing)'},
            # Acceptance of redraws is unchanged (point model: a nominated
            # intervention must reach the contact, a control must leave it
            # untouched) so geometry/RNG streams are identical to before; the
            # pad label is recorded honestly and never used to reject a draw.
            'acceptance':'point_model_placement_check_only'}}
    # 多个分片会同时写这个文件：先写各自的临时文件再原子替换，否则内容会交错拼接成
    # 非法 JSON（scale 首跑实测：analytic_eval 读取时报 "Extra data"）。
    _tmp=out/f'config_used.json.tmp{os.getpid()}'
    _tmp.write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(_tmp,out/'config_used.json')
    records=[]; objects=[]; failures=[]; control_failures=[]; intervention_failures=[]
    # Stride slicing, not contiguous blocks: seed jaw width is STRATIFIED on the
    # base index (index%strata picks the stratum), so a contiguous split would
    # hand shard 0 only the smallest jaws and shard N-1 only the largest. Every
    # shard must see the full size range or the per-shard statistics -- and the
    # per-shard stall rate, which is strongly jaw-dependent -- diverge.
    shard=int(getattr(args,'shard',0)); shards=max(1,int(getattr(args,'shards',1)))
    # --base-start: 追加数据时从新编号开始，避免和已生成的 base 重复。
    # 每个 base 的随机种子只由 (seed, base 编号) 决定，所以编号不重叠就是新物体；
    # jaw 宽度按 base 编号分层，起点偏移不影响各分片的分层覆盖。
    b0=int(getattr(args,'base_start',0) or 0)
    all_bases=list(range(b0,b0+args.num))
    base_indices=all_bases[shard::shards] if shards>1 else all_bases
    if not base_indices:
        # More shards than bases: this process has nothing to do. Exit WITHOUT
        # writing an index file -- an empty pairs_shardNNN.json is not a result,
        # and merge_shards would otherwise count it as a real shard (observed:
        # --num 3 --shards 222 produced 150 empty index files).
        print(f'shard {shard}/{shards}: no bases assigned, nothing to do',flush=True)
        return {'schema_version':3,'n_pairs':0,'n_objects':0,'distinct_bases':0,
                'failures':[],'control_failures':[],'skipped_empty_shard':True}
    # meshes/ solids/ causal_solids/ 只供目视与审计, 训练只读 pairs/。实测 scale 档
    # (2000 base x 6 变体, KMAX=24) 这三类共 49G, pairs 只有 2.2G, 50G 盘在生成
    # 途中写满。--artifact-bases K 让每个分片只给前 K 个 base 写这些文件
    # (负样本的 causal GT 仍照常计算并进 pairs, 只是不落盘)。-1 = 全写。
    art_k=int(getattr(args,'artifact_bases',-1)); keep_by_base={}
    for b_ord,bi in enumerate(base_indices):
        bid=f'base_{bi:05d}'
        keep_art=(art_k<0) or (b_ord<art_k); keep_by_base[bid]=keep_art
        seed_rng=np.random.default_rng(np.random.SeedSequence([args.seed,bi,0]))
        try:
            seed,gp,root,kind=seed_template(cfg,seed_rng,bi)
        except (ValueError,RuntimeError) as exc:
            # LITE: a base whose contact core has no feasible pair used to kill the
            # whole shard (and every later base in it). Skip just this base.
            if not args.allow_rejections: raise
            failures.append({'base_id':bid,'variant':-1,'step':0,'error':f'seed_template: {exc}'})
            print(f'REJECTED {bid}/seed: {str(exc)[:200]}',flush=True)
            continue
        protect=gm.protection_for_grasp(gp,gp['spec'])
        # Dual-track ground truth for every variant of this base: the base
        # geometry alone, i.e. the complex object reduced to what actually
        # matters for the nominated grasp.
        sv,sf,seed_stats=seed.mesh(args.pitch_mm/1000)
        seed_gt=sample_surface(sv,sf,args.surface_points,seed_rng)
        for vi in range(args.variants):
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,bi,vi+1]))
            # Per-variant complexity: Poisson step count, plus jittered hierarchy
            # hyper-parameters so variants differ in both extent and texture.
            requested_bin=('low','medium','high')[(bi*args.variants+vi)%3]
            K=sample_step_count(rng,args.step_lambda,args.steps,args.step_dist,
                                complexity_bin=requested_bin)
            grower,vgrowth=build_grower(seed,protect,rng,root,args,cfg,growth,
                                        complexity_bin=requested_bin)
            checkpoints=sorted(set([0,min(4,K),min(8,K),K])) if args.gallery else [K]
            prev_events=-1
            for steps in checkpoints:
                try:
                    grower.grow(steps-len(grower.events))
                    # Exporting more checkpoints/views must not change the growth RNG.
                    rng=np.random.default_rng(np.random.SeedSequence([args.seed,bi,vi+1,steps,101]))
                    actual=len(grower.events)
                    if actual==prev_events: continue  # early-stopped: skip duplicate export
                    prev_events=actual
                    solid=grower.solid
                    pid=f'{bid}_v{vi}_K{actual}'
                    vertices,faces,stats=solid.mesh(args.pitch_mm/1000)
                    P=sample_surface(vertices,faces,args.surface_points,rng)
                    cert=solid_certificate(solid,seed,gp,cfg,stats,P)
                    # Acceptance is the unchanged point-model check (growth must
                    # leave the nominated contacts/sweep untouched), so rejected
                    # variants and every RNG stream match the pre-pad generator.
                    # The label is the pad-support state, recorded as is.
                    if cert['point_state']!='valid':
                        raise ValueError(f'Positive reference failed: {cert["point_reasons"]}')
                    pos_state=cert['geometric_state']
                    if keep_art:
                        write_ply(out/'meshes'/f'{pid}.ply',vertices,faces)
                        np.savez_compressed(out/'solids'/f'{pid}.npz',vertices=vertices,faces=faces,points=P)
                    complexity=complexity_metadata(grower.events,stats,seed_stats['volume_m3'],solid,
                        growth_metrics=grower.complexity_metrics(),requested_bin=requested_bin)
                    obj={'id':pid,'base_id':bid,'kind':kind,'steps':actual,'k_target':K,
                        'stopped_early':grower.stopped_early,'stats':stats,
                        'growth_effective':{'step_scale_range':[round(vgrowth.step_scale_range[0],4),
                                round(vgrowth.step_scale_range[1],4)],
                            'early_stop_extent_factor':round(vgrowth.early_stop_extent_factor,4),
                            'style':grower.style.as_dict()},
                        'certificate':cert,'query_state':pos_state,
                        'point_query_state':cert['point_state'],
                        'alternative_grasp_state':'unknown','global_graspability':'unknown',
                        'complexity':complexity,
                        'csg':solid.as_dict(),'events':copy_events(grower.events)}
                    objects.append(obj)
                    records.extend(save_pairs(out,pid,bid,P,gp,cfg,cert,rng,args.views,
                                              args.input_points,args.target_points,
                                              gt_world=seed_gt,gt_mode='base_only',
                                              semantics={'query_state':pos_state},
                                              complexity=complexity,query_count=args.query_count,continuous_labels=args.continuous_labels,
                                              solid=solid,seed_solid=seed,stats=stats))
                    print(f'{pid}: steps={steps}, primitives={len(solid.positive)}, '
                          f'volume={stats["volume_m3"]*1e9:.1f} mm3, connected/watertight'
                          + ('' if pos_state=='valid' else f' | PAD {pos_state} {cert["reasons"]}'),
                          flush=True)
                    if steps==checkpoints[-1] and args.negatives:
                        for nk,mode in enumerate(NEGATIVE_KINDS):
                            # The damage is drawn from its own stream so that
                            # adding/removing a kind cannot shift the others.
                            drng=np.random.default_rng(np.random.SeedSequence(
                                [args.seed,bi,vi+1,steps,202,nk]))
                            # Outer body: by default every negative regrows its
                            # own random structure, so the negatives are not all
                            # the same object (paired mode keeps one body for a
                            # controlled single-variable comparison).
                            body,body_id,body_steps=solid,pid,actual
                            body_events=grower.events
                            body_metrics=grower.complexity_metrics(); body_requested_bin=requested_bin
                            neg_growth=args.neg_growth
                            if args.neg_growth=='independent':
                                try:
                                    body_requested_bin=('low','medium','high')[(bi+vi+nk)%3]
                                    K_neg=sample_step_count(drng,args.step_lambda,args.steps,
                                        args.step_dist,complexity_bin=body_requested_bin)
                                    ng,_=build_grower(seed,protect,drng,root,args,cfg,growth,
                                                      complexity_bin=body_requested_bin)
                                    ng.grow(K_neg)
                                    body=ng.solid; body_steps=len(ng.events); body_events=ng.events
                                    body_metrics=ng.complexity_metrics()
                                    body_id=f'{bid}_v{vi}_N{nk}_K{body_steps}'
                                except (ValueError,RuntimeError):
                                    # This draw stalled; keep the paired body and
                                    # record the fallback instead of failing.
                                    neg_growth='paired_fallback'
                            # Redraw only when the draw does not mesh or does not
                            # reach the nominated contact (point-model check,
                            # unchanged, so the accepted draw is the same as
                            # before). The label is the pad-support state and is
                            # NOT used for acceptance: a slot the pad bridges is
                            # kept and labelled valid instead of being redrawn
                            # larger until it breaks the grasp.
                            broken=None; params=None; bc=None; bv=bf=bs=None; bp=None
                            causal_v=causal_f=None
                            for _ in range(args.max_intervention_draws):
                                cand,kp=damage(body,gp,mode,drng)
                                try:
                                    cv,cf,cs=cand.mesh(args.pitch_mm/1000)
                                except ValueError:
                                    continue   # isolated fragment / grid budget: redraw
                                cp=sample_surface(cv,cf,args.surface_points,drng)
                                cc=solid_certificate(cand,seed,gp,cfg,cs,cp)
                                if cc['point_state']=='invalid':
                                    try:
                                        causal_v,causal_f,_=causal_solid(seed,kp).mesh(args.pitch_mm/1000)
                                    except ValueError:
                                        continue
                                    broken,params,bc,bv,bf,bs,bp=cand,kp,cc,cv,cf,cs,cp
                                    break
                            if broken is None:
                                if args.drop_failed_interventions:
                                    intervention_failures.append({'base_id':bid,'variant':vi,
                                        'mode':mode,'draws':args.max_intervention_draws})
                                    print(f'INTERVENTION-DROPPED {body_id}_{mode} after '
                                          f'{args.max_intervention_draws} draws',flush=True)
                                    continue
                                raise ValueError(f'Negative intervention {mode} did not reach the '
                                                 f'nominated contact in {args.max_intervention_draws} random draws')
                            neg_state=bc['geometric_state']
                            nid=f'{body_id}_{mode}'
                            alternative=bounded_alternative_grasp_search(
                                bv,bf,gp,cfg,bs,n_search=args.alt_search_points,
                                max_pairs=args.alt_search_pairs)
                            neg_complexity=complexity_metadata(body_events,bs,
                                seed_stats['volume_m3'],broken,growth_metrics=body_metrics,
                                requested_bin=body_requested_bin)
                            if keep_art: write_ply(out/'meshes'/f'{nid}.ply',bv,bf)
                            # Dual-track GT: base plus THIS intervention only, so
                            # the label isolates the action that broke the grasp
                            # instead of inheriting all the irrelevant growth.
                            gv,gf=causal_v,causal_f
                            causal_gt=sample_surface(gv,gf,args.surface_points,rng)
                            # solids/ is ALWAYS the full exported body, matching
                            # meshes/ and manifest stats. Keep the causal reduction
                            # separately; pair files still carry gt_points.
                            if keep_art: np.savez_compressed(out/'solids'/f'{nid}.npz',
                                                vertices=bv,faces=bf,points=bp)
                            if keep_art: np.savez_compressed(out/'causal_solids'/f'{nid}.npz',
                                                vertices=gv,faces=gf,points=causal_gt)
                            objects.append({'id':nid,'base_id':bid,'steps':body_steps,
                                'stats':bs,'certificate':bc,'csg':broken.as_dict(),
                                'intervention':mode,'intervention_params':params,
                                'intervention_role':'query_breaking',
                                'query_state':neg_state,
                                'point_query_state':bc['point_state'],
                                'alternative_grasp_state':alternative['state'],
                                'alternative_grasp_certificate':alternative['certificate'],
                                'query_B':alternative['query_B'],
                                'global_graspability':'unknown','complexity':neg_complexity,
                                'neg_growth':neg_growth,'body_id':body_id})
                            records.extend(save_pairs(out,nid,bid,bp,gp,cfg,bc,rng,args.views,
                                                      args.input_points,args.target_points,
                                                      gt_world=causal_gt,
                                                      gt_mode='base_plus_intervention',
                                                      semantics={'query_state':neg_state,
                                                        'alternative':alternative,
                                                        'intervention_role':'query_breaking'},
                                                      complexity=neg_complexity,
                                                      query_count=args.query_count,continuous_labels=args.continuous_labels,solid=broken,
                                                      seed_solid=seed,stats=bs))
                            if args.negative_controls:
                                control=None; cparams=None; ccert=None; cv=cf=cstats=cp=None
                                anchors=_control_anchor_candidates(seed,gp)
                                tries=0
                                control_rejects={'full_mesh':0,'point_changed':0,
                                                 'pad_invalid':0,'causal_mesh':0}
                                for anchor in (anchors or [None]):
                                    if args.max_control_tries and tries>=args.max_control_tries: break
                                    offsets=(0.0,0.4,0.7) if mode in ('bump_contact','tilt_contact') else (0.0,)
                                    for offset in offsets:
                                        if args.max_control_tries and tries>=args.max_control_tries: break
                                        tries+=1
                                        ccand,ckp=damage(body,gp,mode,drng,placement='valid_control',
                                            anchor_solid=seed,radius_m=params['radius_m'],
                                            anchor=anchor,outward_fraction=offset)
                                        try:
                                            tv,tf,ts=ccand.mesh(args.pitch_mm/1000)
                                        except ValueError:
                                            control_rejects['full_mesh']+=1
                                            continue
                                        tp=sample_surface(tv,tf,args.surface_points,drng)
                                        tc=solid_certificate(ccand,seed,gp,cfg,ts,tp)
                                        # Placement check (unchanged): the rear
                                        # control must leave the nominated contact
                                        # untouched. Its label is the pad state.
                                        if tc['point_state']=='valid' and tc['geometric_state']=='valid':
                                            try:
                                                cgv,cgf,_=causal_solid(seed,ckp).mesh(args.pitch_mm/1000)
                                            except ValueError:
                                                control_rejects['causal_mesh']+=1
                                                continue
                                            control,cparams,ccert,cv,cf,cstats,cp=ccand,ckp,tc,tv,tf,ts,tp
                                            break
                                        if tc['point_state']!='valid':
                                            control_rejects['point_changed']+=1
                                        else:
                                            control_rejects['pad_invalid']+=1
                                    if control is not None: break
                                if control is None:
                                    # For some mode/shape pairs no action-preserving
                                    # control exists (the cut meets the protected
                                    # volume wherever it is anchored). Record it and
                                    # keep the valid negative, instead of discarding
                                    # the whole variant and aborting the run.
                                    control_failures.append({'base_id':bid,'variant':vi,'mode':mode,
                                                             'tries':tries,'reasons':control_rejects})
                                    print(f'CONTROL-UNCERTIFIED {body_id}_{mode} after {tries} tries: {control_rejects}',
                                          flush=True)
                            if control is not None:
                                cid=f'{body_id}_{mode}_valid_control'
                                if keep_art: write_ply(out/'meshes'/f'{cid}.ply',cv,cf)
                                control_gt=sample_surface(cgv,cgf,args.surface_points,rng)
                                if keep_art: np.savez_compressed(out/'solids'/f'{cid}.npz',
                                                    vertices=cv,faces=cf,points=cp)
                                if keep_art: np.savez_compressed(out/'causal_solids'/f'{cid}.npz',
                                                    vertices=cgv,faces=cgf,points=control_gt)
                                control_complexity=complexity_metadata(
                                    body_events,cstats,seed_stats['volume_m3'],control,
                                    growth_metrics=body_metrics,requested_bin=body_requested_bin)
                                objects.append({'id':cid,'base_id':bid,'steps':body_steps,
                                    'stats':cstats,'certificate':ccert,'csg':control.as_dict(),
                                    'intervention':mode,'intervention_params':cparams,
                                    'intervention_role':'matched_valid_location_control',
                                    'query_state':ccert['geometric_state'],
                                    'point_query_state':ccert['point_state'],
                                    'alternative_grasp_state':'unknown',
                                    'global_graspability':'unknown',
                                    'paired_example_id':nid,'complexity':control_complexity,
                                    'neg_growth':neg_growth,'body_id':body_id})
                                records.extend(save_pairs(out,cid,bid,cp,gp,cfg,ccert,rng,args.views,
                                    args.input_points,args.target_points,gt_world=control_gt,
                                    gt_mode='base_plus_intervention',
                                    semantics={'query_state':ccert['geometric_state'],
                                      'intervention_role':'matched_valid_location_control',
                                      'paired_example_id':nid},complexity=control_complexity,
                                    query_count=args.query_count,continuous_labels=args.continuous_labels,solid=control,
                                    seed_solid=seed,stats=cstats))
                            print(f'{nid}: pad={neg_state} {bc["reasons"]} '
                                  f'point={bc["point_reasons"]} ({params["radius_mm"]} mm) '
                                  f'body={neg_growth}'
                                  + ('' if control is None or ccert['geometric_state']=='valid'
                                     else f' | control pad={ccert["geometric_state"]} {ccert["reasons"]}'),
                                  flush=True)
                except (ValueError,RuntimeError) as exc:
                    failures.append({'base_id':bid,'variant':vi,'step':steps,'error':str(exc)})
                    print(f'REJECTED {bid}/{vi}/{steps}: {exc}',flush=True)
                    break
    actual=[r for r in records if 'status' not in r]
    # 标记每个对象有没有落盘的 mesh/solid, validate 与可视化据此跳过缺省文件
    for o in objects: o['artifacts']=bool(keep_by_base.get(o['base_id'],True))
    complexities=[o['complexity'] for o in objects if o.get('complexity')]
    # Count each grown body once; its negative/control interventions share the
    # same proposal history and must not inflate the acceptance rate.
    body_complexities={}
    for o in objects:
        if o.get('complexity'):
            body_complexities.setdefault(o.get('body_id',o['id']),o['complexity'])
    proposal_attempts=sum(c['proposal_attempts'] for c in body_complexities.values())
    accepted_steps=sum(c['accepted_steps'] for c in body_complexities.values())
    example_bins={b:sum(c['complexity_bin']==b for c in complexities)
                  for b in ('low','medium','high')}
    body_values=list(body_complexities.values())
    bins={b:sum(c['complexity_bin']==b for c in body_values) for b in ('low','medium','high')}
    requested_bins={b:sum(c.get('requested_complexity_bin')==b for c in body_values)
                    for b in ('low','medium','high')}
    # Label audit: how the pad-support label relates to the old point-contact one.
    transitions={}
    for o in objects:
        key=o.get('intervention','none')+':'+o.get('intervention_role','positive')
        t=f"{o.get('point_query_state')}->{o.get('query_state')}"
        transitions.setdefault(key,{})
        transitions[key][t]=transitions[key].get(t,0)+1
    summary={'schema_version':3,'n_pairs':len(actual),'n_objects':len(objects),
        'contact_model':'pad_support_v1','label_transitions_point_to_pad':transitions,
        'distinct_bases':len({r['base_id'] for r in actual}),'failures':failures,
        # Matched controls that no anchor could certify valid: recorded, not fatal.
        'control_failures':control_failures,
        'intervention_failures':intervention_failures,
        'proposal_statistics':{'proposal_attempts':proposal_attempts,
            'accepted_steps':accepted_steps,
            'acceptance_rate':float(accepted_steps/max(proposal_attempts,1))},
        'complexity_bins':{'grown_bodies':{'requested':requested_bins,'realized':bins},
                           'exported_examples_realized':example_bins},
        'label_semantics':{'not_found':'no_alternative_in_bounded_search',
            'global_graspability':'unknown'},
        'configuration_sha256':hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        'gripper_scale':cfg['gripper']['name'],
        'certificate_scope':'finite_resolution_geometry_and_stated_load_model'}
    # Parallel shards share one output tree (npz filenames are unique), but each
    # writes its OWN index file; a single pairs.json would be overwritten by
    # whichever process finishes last, silently losing most of the dataset.
    sfx='' if shards<=1 else f'_shard{shard:03d}'
    (out/f'pairs{sfx}.json').write_text(json.dumps({'summary':summary,'records':records},ensure_ascii=False,indent=2),encoding='utf-8')
    (out/f'manifest{sfx}.json').write_text(json.dumps({'summary':summary,'objects':objects},ensure_ascii=False,indent=2),encoding='utf-8')
    if args.gallery and objects:
        render_gallery(out,objects)
    if not actual or (failures and not args.allow_rejections):
        raise RuntimeError(f'Generation incomplete: {len(failures)} rejected cases; inspect manifest.json')
    return summary


def copy_events(events):
    return [dict(e) for e in events]


def render_gallery(out,objects):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    positives=[o for o in objects if 'intervention' not in o and o.get('artifacts',True)]
    groups=list(dict.fromkeys(o['base_id'] for o in positives))[:4]
    chosen=[o for bid in groups for o in positives if o['base_id']==bid and '_v0_' in o['id']]
    if not chosen: return
    # Each base can export a different number of checkpoints (step counts are
    # sampled per variant), so the grid must fit the widest row and the actual
    # panel count -- taking the first group's width can overflow the grid.
    ncol=max(sum(o['base_id']==bid for o in chosen) for bid in groups)
    nrow=int(np.ceil(len(chosen)/max(ncol,1)))
    fig=plt.figure(figsize=(ncol*3.6,nrow*3.6))
    for i,o in enumerate(chosen):
        z=np.load(out/'solids'/f'{o["id"]}.npz'); v=z['vertices']*1000; f=z['faces']
        ax=fig.add_subplot(nrow,ncol,i+1,projection='3d')
        triangles=v[f]; centers=triangles.mean(1)
        colors=np.tile([.12,.62,.65,1.],(len(f),1))
        colors[centers[:,2]>-6]=[.95,.60,.22,1.]
        ax.add_collection3d(Poly3DCollection(triangles,facecolors=colors,linewidth=0))
        peers=[p for p in chosen if p['base_id']==o['base_id']]
        final=np.load(out/'solids'/f'{peers[-1]["id"]}.npz')['vertices']*1000
        span=max(np.ptp(final,axis=0).max(),22); center=(final.max(0)+final.min(0))/2
        for setter,c in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center): setter(c-span*.53,c+span*.53)
        ax.set_box_aspect([1,1,1]); ax.view_init(elev=20,azim=-55)
        ax.set_title(f'{o["kind"]} | {o["steps"]} accepted steps\n{len(o["csg"]["positive"])} primitives / {o["stats"]["volume_m3"]*1e9:.0f} mm3',fontsize=9)
        ax.set_axis_off()
    fig.suptitle('Connected CSG growth - orange: seed/contact end; teal: grown solid',fontsize=13)
    fig.tight_layout(); fig.savefig(out/'growth_gallery.png',dpi=150); plt.close(fig)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default=None); ap.add_argument('--out',default='out_csg')
    ap.add_argument('--num',type=int,default=12); ap.add_argument('--variants',type=int,default=2)
    ap.add_argument('--shard',type=int,default=0,help='this process handles bases [shard::shards]')
    ap.add_argument('--shards',type=int,default=1,
                    help='total shards; generation is CPU single-threaded, so on a '
                         'many-core box run one process per shard')
    ap.add_argument('--steps','--kmax',type=int,default=12)
    ap.add_argument('--seed',type=int,default=0); ap.add_argument('--views',type=int,default=2)
    ap.add_argument('--query-count',type=int,default=0,help='extra relabelled queries per geometry; default off')
    ap.add_argument('--contact-core-v1',action='store_true',
                    help='P3 opt-in: sample varied feasible contact cores before growth')
    ap.add_argument('--continuous-labels',action='store_true',
                    help='P2: store mu_star / m_mu / m_support / m_clearance per pair; default off')
    ap.add_argument('--pitch-mm',type=float,default=.45); ap.add_argument('--extent-mm',type=float,default=40)
    ap.add_argument('--surface-points',type=int,default=20000)
    ap.add_argument('--input-points',type=int,default=2048); ap.add_argument('--target-points',type=int,default=512)
    ap.add_argument('--task',choices=['pinch','clamp'],default='pinch')
    ap.add_argument('--base-start',type=int,default=0,
                    help='base 编号起点；追加数据时设为大于已有最大编号的值')
    ap.add_argument('--artifact-bases',type=int,default=-1,
                    help='每个分片只给前 K 个 base 写 meshes/solids/causal_solids; -1=全写')
    ap.add_argument('--gallery',action='store_true'); ap.add_argument('--negatives',action='store_true')
    ap.add_argument('--max-control-tries',type=int,default=0,
                    help='LITE: cap on damage/mesh/certify tries when searching a matched '
                         'valid-location control; 0 = unlimited (production behaviour). '
                         'When the cap is hit the control is dropped and recorded in '
                         'control_failures; the negative itself is kept.')
    ap.add_argument('--max-intervention-draws',type=int,default=6,
                    help='cap on random draws when placing a query-breaking intervention '
                         '(default 6 = production behaviour)')
    ap.add_argument('--drop-failed-interventions',action='store_true',
                    help='LITE: when a negative intervention does not reach the nominated '
                         'contact within --max-intervention-draws, drop only that negative '
                         '(recorded in intervention_failures) instead of rejecting the whole '
                         'variant; the positive and the other negatives are kept')
    ap.add_argument('--allow-rejections',action='store_true',
                    help='Keep successful samples when some proposals fail; '
                         'the dataset validator still enforces the failure-rate gate')
    defaults=GrowthConfig()
    for key in ('branch_thickness_mm','branch_length_mm','fin_thickness_mm',
                'loop_radius_mm','hook_angle_deg','lobe_scale'):
        ap.add_argument('--'+key.replace('_','-'),nargs=2,type=float,default=getattr(defaults,key),
                        metavar=('MIN','MAX'))
    ap.add_argument('--mode-weights',nargs=6,type=float,default=defaults.mode_weights,
                    metavar=('BRANCH','HOOK','FORK','LOOP','FIN','LOBE'))
    ap.add_argument('--direction-bias',nargs=3,type=float,default=defaults.direction_bias)
    ap.add_argument('--tip-probability',type=float,default=defaults.tip_probability)
    ap.add_argument('--attempts-per-step',type=int,default=defaults.attempts_per_step)
    ap.add_argument('--neg-growth',choices=['independent','paired'],default='independent',
                    help='independent: every negative regrows its own random body '
                         '(more diverse); paired: all negatives share the positive body '
                         'for a controlled single-variable comparison')
    ap.set_defaults(negative_controls=True)
    ap.add_argument('--no-negative-controls',dest='negative_controls',action='store_false',
                    help='disable matched valid-location controls for negative operators')
    ap.add_argument('--alt-search-points',type=int,default=384,
                    help='bounded mesh-vertex budget for independent alternative-grasp search')
    ap.add_argument('--alt-search-pairs',type=int,default=96,
                    help='bounded full-criteria candidate budget for alternative-grasp search')
    ap.add_argument('--step-dist',choices=['uniform','poisson'],default='uniform',
                    help='per-variant step-count distribution; uniform gives simple and '
                         'complex objects in equal proportion')
    ap.add_argument('--step-lambda',type=float,default=1.8,
                    help='Poisson mean, only used with --step-dist poisson')
    ap.add_argument('--step-scale-range',nargs=2,type=float,
                    default=GrowthConfig.step_scale_range,metavar=('MIN','MAX'),
                    help='per-step independent random size multiplier range')
    for key,meta in (('scale_decay_gamma','G'),('normal_align_prob','P'),
                     ('subtract_prob','P'),('early_stop_extent_factor','X'),
                     ('min_feature_diameter_mm','MM'),('blend_mm','MM'),
                     ('path_jitter','F'),('noise_amp_mm','MM'),('noise_scale_mm','MM')):
        ap.add_argument('--'+key.replace('_','-'),type=float,
                        default=getattr(defaults,key),metavar=meta)
    args=ap.parse_args(argv)
    if args.step_lambda<0:
        ap.error('--step-lambda must be >= 0')
    if (args.num<1 or args.variants<1 or args.steps<0 or args.pitch_mm<=0 or args.views<0 or args.query_count<0
            or args.alt_search_points<4 or args.alt_search_pairs<1
            or args.max_intervention_draws<1 or args.max_control_tries<0):
        ap.error('Invalid sizes or resolution')
    run(args)
    return 0


if __name__=='__main__':
    raise SystemExit(main())

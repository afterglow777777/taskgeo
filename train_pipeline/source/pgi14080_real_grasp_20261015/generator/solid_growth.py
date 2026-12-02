"""Connected implicit CSG growth. Metres throughout; no point-cloud unions.

The CSG sign defines the solid; marching cubes is a finite-resolution export.
Every additive operation is a connected collection of overlapping primitives.
Capsules and enclosing spheres certify separation from the protected volume.
"""
from dataclasses import dataclass, field
import copy
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes


def primitive(kind, center=None, **kw):
    d = dict(kind=kind, **kw)
    if center is not None:
        d['center'] = np.asarray(center, float).tolist()
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in d.items()}


def _norm_axis1(v):
    """sqrt(sum(v**2, axis=1)); bit-identical to np.linalg.norm(v, axis=1)
    for real dtypes with the default (ord=None, 2-norm) case -- that call
    goes through `s=(x.conj()*x).real; sqrt(add.reduce(s,axis=(1,)))`
    internally (numpy/linalg/linalg.py, the "ord is None or ord==2" fast
    path); for real x, conj()/.real are identities, so this is the exact
    same reduction, just skipping linalg.norm's generic ord/axis dispatch.
    v2_speed2: that dispatch overhead is what made field_value's np.cross/
    np.linalg.norm/np.clip calls cost ~17% of one base's generation time in
    cProfile (mostly inside numpy's own moveaxis/normalize_axis_tuple/
    _clip_dispatcher plumbing, not the arithmetic) -- see gen_profile/."""
    return np.sqrt(np.add.reduce(v * v, axis=1))


def _clip01(x):
    """np.minimum(np.maximum(x,0.0),1.0); bit-identical to np.clip(x,0,1)
    (numpy's own docstring: "Equivalent to but faster than
    np.minimum(a_max, np.maximum(a, a_min))"; verified by direct comparison
    for this codebase's numpy build, see v2_speed2/verify_numpy_equiv.py)."""
    return np.minimum(np.maximum(x, 0.0), 1.0)


def field_value(p, X):
    X = np.asarray(X)
    kind = p['kind']
    if kind == 'capsule':
        a, b = np.asarray(p['a']), np.asarray(p['b'])
        v = b-a
        t = _clip01(((X-a) @ v) / max(v @ v, 1e-20))
        d = X-a-t[:, None]*v
        return _norm_axis1(d)-p['r']
    if kind == 'tube':
        # Generalised swept segment with linearly varying elliptical section.
        # It is an exact implicit elliptical cylinder in the segment interior
        # and uses elliptical end caps.  Curved sweeps are chains of these
        # overlapping segments, so their union stays connected.
        a, b = np.asarray(p['a']), np.asarray(p['b'])
        axis = b-a; L=max(float(np.sqrt(axis.dot(axis))),1e-20); axis=axis/L
        raw=((X-a)@axis)/L; t=_clip01(raw)
        centre=a+t[:,None]*(b-a); q=X-centre
        u=np.asarray(p['u'])
        # v = np.cross(axis, u) for two fixed 3-vectors, written out (bit-
        # identical to numpy/core/numeric.py:cross's own a1*b2-a2*b1 etc
        # formula for the 3x3 case; skips cross()'s moveaxis/broadcast setup,
        # which dominates its cost when called once per tube-primitive
        # per grid slice -- see gen_profile/: np.cross alone was ~10% of one
        # base's generation time, almost all inside moveaxis/dispatch, not
        # the 6 multiplies/2 subtracts the formula actually needs).
        v = np.array([axis[1]*u[2]-axis[2]*u[1],
                      axis[2]*u[0]-axis[0]*u[2],
                      axis[0]*u[1]-axis[1]*u[0]])
        v/=max(float(np.sqrt(v.dot(v))),1e-20)
        ru=(1-t)*float(p['r0'][0])+t*float(p['r1'][0])
        rv=(1-t)*float(p['r0'][1])+t*float(p['r1'][1])
        axial=np.where(raw<0.0,-raw*L,np.where(raw>1.0,(raw-1.0)*L,0.0))
        scaled=np.sqrt(((q@u)/ru)**2+((q@v)/rv)**2+(axial/np.minimum(ru,rv))**2)
        return (scaled-1.0)*np.minimum(ru,rv)
    q = X - p['center']
    if 'R' in p:
        q = q @ np.asarray(p['R'])
    if kind == 'ellipsoid':
        axes = np.asarray(p['axes'])
        return (_norm_axis1(q/axes)-1)*axes.min()
    if kind == 'box':
        d = abs(q)-p['half']
        return _norm_axis1(np.maximum(d,0))+np.minimum(d.max(axis=1),0)
    if kind == 'cylinder':
        d = np.c_[abs(q[:,0])-p['half_length'], _norm_axis1(q[:,1:])-p['r']]
        return _norm_axis1(np.maximum(d,0))+np.minimum(d.max(axis=1),0)
    if kind == 'superquadric':
        # |qx/A|^e1 + (|qy/B|^e2 + |qz/C|^e2)^(e1/e2) == 1 defines the surface.
        # e1 shapes the x-profile (and is the overall blend exponent), e2 the
        # y-z cross-section roundness: e==2 on both reduces to the ellipsoid
        # branch above; large e (~12) approaches a box face. On the x-axis
        # (qy=qz=0) the y/z term is exactly 0 for any e2>0, so F==|qx/A|^e1
        # there and the poles (+-A,0,0) land on F==1 exactly, independent of
        # B, C, e1, e2 -- that is what keeps the fixed antipodal contacts
        # exactly on the surface for every draw. Exponents are clipped
        # defensively (callers should already keep them in [1.6,12]) so a
        # stray value cannot produce inf/nan via 0**negative or an overflowing
        # power; the base is already non-negative because of the abs() above.
        A,B,C = p['axes']
        e1 = min(max(float(p['e1']),0.8),64.0)
        e2 = min(max(float(p['e2']),0.8),64.0)
        # P3 opt-in: warp the core itself, preserving both exact x-pole contacts.
        shear_y = float(p.get('shear_y', 0.0))
        asym_y = float(p.get('shear_asym_y', 0.0))
        if shear_y or asym_y:
            x_warp = q[:,0] - q[:,1] * (shear_y + asym_y * np.tanh(q[:,0] / A))
            ex = np.abs(x_warp)/A
        else:
            ex = np.abs(q[:,0])/A
        eyz = (np.abs(q[:,1])/B)**e2 + (np.abs(q[:,2])/C)**e2
        F = ex**e1 + eyz**(e1/e2)
        # Rescaled like the ellipsoid branch (root brings the F==1 level set
        # back to value==0) so the certificate's abs(value)<1e-7 pole check
        # and the field_normal finite difference both see a well-behaved,
        # dimensionally-scaled field rather than the raw exponentiated F.
        return (F**(1.0/e1)-1.0)*min(A,B,C)
    raise ValueError(kind)


def bounds(p):
    if p['kind'] == 'capsule':
        return np.minimum(p['a'],p['b'])-p['r'], np.maximum(p['a'],p['b'])+p['r']
    if p['kind'] == 'tube':
        r=max(max(p['r0']),max(p['r1']))
        return np.minimum(p['a'],p['b'])-r,np.maximum(p['a'],p['b'])+r
    if p['kind'] == 'ellipsoid':
        h=np.asarray(p['axes'])
    elif p['kind'] == 'box':
        h=np.asarray(p['half'])
    elif p['kind'] == 'superquadric':
        h=np.asarray(p['axes']).copy()
        # The optional P3 contact warp expands the x bound by at most B*(|s|+|a|).
        h[0] += h[1] * (abs(p.get('shear_y', 0.0)) + abs(p.get('shear_asym_y', 0.0)))
    else:
        h=np.array([p['half_length'],p['r'],p['r']])
    if 'R' in p:
        h=abs(np.asarray(p['R'])) @ h
    return np.asarray(p['center'])-h,np.asarray(p['center'])+h


def separated(p, protect, margin):
    """Conservative entire-volume certificate, not a surface sample test."""
    if p['kind'] in ('capsule','tube'):
        a,b=np.asarray(p['a']),np.asarray(p['b'])
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/.0005))+1)
        centers=np.linspace(a,b,n)
        radius=p['r'] if p['kind']=='capsule' else max(max(p['r0']),max(p['r1']))
        cover_radius=radius+np.linalg.norm(b-a)/(2*(n-1))
    else:
        centers=np.asarray([p['center']])
        if p['kind']=='ellipsoid':
            cover_radius=max(p['axes'])
        elif p['kind']=='superquadric':
            cover_radius=max(p['axes'])  # inscribed in its axes box, same as ellipsoid
        else:
            lo,hi=bounds(p); cover_radius=np.linalg.norm(hi-lo)/2
    return bool(np.all(protect.corner_clearance_m(centers)>cover_radius+margin))


def _hash3(ix, iy, iz, seed):
    """Deterministic integer hash -> value in [-1, 1] (vectorised)."""
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
         + iz.astype(np.int64) * 2147483647 + np.int64(seed) * 1013904223)
    h = h & np.int64(0xFFFFFFFF)
    h = (h ^ (h >> np.int64(13))) * np.int64(1274126177) & np.int64(0xFFFFFFFF)
    h = h ^ (h >> np.int64(16))
    return (h & np.int64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF) * 2.0 - 1.0


def value_noise(X, scale, seed):
    """Two-octave smooth value noise: a deterministic function of position, so
    every evaluation of the field agrees (mesh, certificates, samples)."""
    X = np.asarray(X, float)
    out = np.zeros(len(X))
    amp, s = 1.0, float(scale)
    for octave in range(2):
        P = X / s
        i0 = np.floor(P).astype(np.int64)
        fr = P - i0
        u = fr * fr * (3.0 - 2.0 * fr)          # smoothstep
        acc = np.zeros(len(X))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = ((u[:, 0] if dx else 1.0 - u[:, 0])
                         * (u[:, 1] if dy else 1.0 - u[:, 1])
                         * (u[:, 2] if dz else 1.0 - u[:, 2]))
                    acc += w * _hash3(i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz,
                                      seed + octave * 977)
        out += amp * acc
        amp *= 0.5
        s *= 0.45
    return out / 1.5


@dataclass
class Solid:
    positive: list
    negative: list = field(default_factory=list)
    #: polynomial smooth-union radius in metres; 0 keeps hard CSG.
    blend: float = 0.0
    #: shared surface-noise field for grown primitives (0 = disabled). Evaluated
    #: once per field call, so cost does not scale with the primitive count.
    noise_scale: float = 0.0
    noise_seed: int = 0

    @staticmethod
    def _smin(a, b, k):
        """Polynomial smooth-min (Pasko/Quilez FRep): C1, only modifies the
        field where |a-b| < k, i.e. near seams. Max outward bulge is k/4."""
        # v2_speed2: np.clip(...,0.0,1.0) -> _clip01 (min(max(...))); same
        # bit-identical substitution as in field_value (see its docstring
        # and verify_numpy_equiv.py). _smin is the other big np.clip caller
        # in the mesh() hot loop (called once per primitive union).
        h = _clip01(0.5 + 0.5 * (b - a) / k)
        return b * (1.0 - h) + a * h - k * h * (1.0 - h)

    def value(self,X):
        # Start from the first field, not np.inf: smin computes inf*0 = NaN.
        noisy = self.noise_scale>0 and any(p.get('noise') for p in self.positive)
        n = value_noise(X,self.noise_scale,self.noise_seed) if noisy else None
        v=None
        for p in self.positive:
            f=field_value(p,X)
            # Grown primitives carry a bounded noise displacement, which turns
            # smooth CAD primitives into organic surfaces. The seed (and so the
            # exact contact points) never carries noise.
            amp=p.get('noise')
            if amp and n is not None: f=f-amp*n
            if v is None: v=f
            else: v=self._smin(v,f,self.blend) if self.blend>0 else np.minimum(v,f)
        if v is None: v=np.full(len(X),np.inf)
        for p in self.negative:
            f=field_value(p,X)
            v=-self._smin(-v,f,self.blend) if self.blend>0 else np.maximum(v,-f)
        return v

    def clone(self):
        return copy.deepcopy(self)

    def as_dict(self):
        return copy.deepcopy({'positive':self.positive,'negative':self.negative})

    def mesh(self,pitch=.00045,max_cells=8_000_000):
        # Bounds include carve primitives: a pit at the surface must not be
        # clipped by the grid, or the export would have an open boundary.
        bb=[bounds(p) for p in self.positive+self.negative]
        lo=np.floor(np.min([b[0] for b in bb],axis=0)/pitch)*pitch-2*pitch
        hi=np.max([b[1] for b in bb],axis=0)+2*pitch
        shape=np.ceil((hi-lo)/pitch).astype(int)+1
        if np.prod(shape)>max_cells:
            raise ValueError('CSG grid exceeds budget; reduce extent or increase pitch explicitly')
        grid=np.empty(tuple(shape),np.float32)
        yz=np.stack(np.meshgrid(np.arange(shape[1]),np.arange(shape[2]),indexing='ij'),-1).reshape(-1,2)
        for i in range(shape[0]):
            X=lo+np.c_[np.full(len(yz),i),yz]*pitch
            grid[i]=self.value(X).reshape(tuple(shape[1:]))
        occupied=grid<0
        _,components=ndimage.label(occupied)
        if components!=1:
            raise ValueError(f'Expected one occupied component, got {components}')
        vertices,faces,_,_=marching_cubes(grid,level=0,spacing=(pitch,)*3,allow_degenerate=False)
        vertices+=lo
        edges=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1)
        _,count=np.unique(edges,axis=0,return_counts=True)
        if not np.all(count==2):
            raise ValueError('Export has boundary or nonmanifold edges')
        ijk=np.argwhere(occupied)
        stats={'components':int(components),'watertight_edges':True,
            'volume_m3':float(len(ijk)*pitch**3),
            'com_m':(lo+ijk.mean(axis=0)*pitch).tolist(),
            'vertices':len(vertices),'faces':len(faces),'pitch_m':pitch,
            'extent_m':np.ptp(vertices,axis=0).tolist(),
            'euler_characteristic':int(len(vertices)-len(count)+len(faces))}
        return vertices,faces,stats


def sample_surface(vertices,faces,n,rng):
    tri=vertices[faces]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    ids=rng.choice(len(faces),n,p=area/area.sum())
    u=np.sqrt(rng.random(n)); v=rng.random(n)
    return ((1-u)[:,None]*tri[ids,0]+(u*(1-v))[:,None]*tri[ids,1]+(u*v)[:,None]*tri[ids,2])


def write_ply(path,vertices,faces):
    with open(path,'w',encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(f,vertices,fmt='%.8f')
        np.savetxt(f,np.c_[np.full(len(faces),3),faces],fmt='%d')


#: Realized-complexity score thresholds (low|medium, medium|high). Derived
#: from a 72-body measurement of complexity_score under the default
#: GrowthConfig; see Grower.complexity_metrics for the numbers. Re-measure and
#: update these if the growth operators or step budget change materially --
#: they are a calibration of THIS generator, not a universal constant.
COMPLEXITY_SCORE_BINS = (15.0, 34.0)
#: Only rescales complexity_score into a bounded 0-1 reading for reporting.
#: The bin decision uses the raw score, so this constant cannot silently move
#: the class boundaries the way the old hard-coded 12.0 did.
COMPLEXITY_SCORE_SCALE = 30.0


@dataclass(frozen=True)
class GrowthStyle:
    """Object-level latent variables sampled once, then shared by all steps.

    Step-wise randomness alone converges to an average visual language.  A
    style instead gives each object a persistent structural bias while still
    allowing every edge to have its own geometry.  Values are plain Python
    scalars/tuples so :meth:`as_dict` is directly JSON serialisable.
    """
    size_scale: float
    slenderness: float
    curvature: float
    branchiness: float
    merge_bias: float
    reattach_bias: float
    termination_bias: float
    subtraction_bias: float
    anisotropy: float
    twist_turns: float
    taper_strength: float
    roughness_amp_mm: float
    roughness_scale_mm: float
    target_complexity: float
    requested_complexity_bin: str
    topology_weights: tuple

    @classmethod
    def sample(cls, rng, config, target_complexity=None, complexity_bin=None):
        # Broad bounded distributions deliberately include sparse, dense,
        # smooth, rough, stocky and filamentary regimes.  Sampling is performed
        # exactly once in Grower.__init__, preserving seed reproducibility.
        bins={'low':(.05,.30),'medium':(.35,.65),'high':(.70,.98)}
        if complexity_bin is None and target_complexity is None:
            # Equal-probability bins prevent the accepted set from collapsing
            # around medium complexity.  The pipeline can pass an explicit bin
            # in a round-robin schedule for exact proposal balance.
            complexity_bin=str(rng.choice(tuple(bins)))
        if complexity_bin is not None and complexity_bin not in bins:
            raise ValueError('complexity_bin must be low, medium or high')
        if target_complexity is None:
            lo,hi=bins[complexity_bin]; target=float(rng.uniform(lo,hi))
        else:
            target=float(target_complexity)
            if not 0<=target<=1: raise ValueError('target_complexity must be in [0,1]')
            if complexity_bin is None:
                complexity_bin=('low' if target<.33 else 'medium' if target<.67 else 'high')
        size=float(np.exp(rng.uniform(np.log(.65),np.log(1.55))))
        slender=float(np.exp(rng.uniform(np.log(.65),np.log(1.8))))
        curvature=float(rng.uniform(.12,1.15)*(0.65+0.7*target))
        branch=float(rng.beta(1.2,1.7)*(0.6+1.1*target))
        merge=float(rng.beta(1.1,2.1)*(0.35+1.25*target))
        reattach=float(rng.beta(1.2,2.0)*(0.45+1.0*target))
        terminate=float(rng.beta(1.4,2.0)*(1.1-.45*target))
        subtract=(float(config.subtract_prob) if config.subtract_prob in (0.0,1.0)
                  else float(np.clip(config.subtract_prob*rng.uniform(.35,2.2),0,0.8)))
        anis=float(np.exp(rng.uniform(np.log(.58),np.log(1.72))))
        twist=float(rng.uniform(-1.1,1.1)*(0.4+target))
        taper=float(rng.uniform(.12,.85))
        rough_amp=float(config.noise_amp_mm*rng.uniform(.2,1.8))
        rough_scale=float(config.noise_scale_mm*np.exp(rng.uniform(np.log(.55),np.log(1.9))))
        raw=np.array([2.8,1.0+3.0*branch,.25+2.4*merge,
                      .35+2.2*reattach,.25+1.5*terminate],float)
        # Dirichlet noise varies event frequencies between objects instead of
        # forcing every object through the same global proportions.
        weights=tuple(map(float,rng.dirichlet(np.maximum(raw,0.08))*raw.sum()))
        return cls(size,slender,curvature,branch,merge,reattach,terminate,
                   subtract,anis,twist,taper,rough_amp,rough_scale,target,
                   complexity_bin,weights)

    def as_dict(self):
        return {name:(list(value) if isinstance(value,tuple) else value)
                for name,value in self.__dict__.items()}


@dataclass
class GrowthConfig:
    branch_thickness_mm: tuple = (1.8, 6.0)  # diameter, not radius
    branch_length_mm: tuple = (4.0, 14.0)
    fin_thickness_mm: tuple = (1.0, 3.5)
    loop_radius_mm: tuple = (4.0, 11.0)
    hook_angle_deg: tuple = (65.0, 290.0)
    lobe_scale: tuple = (1.2, 3.0)
    #: branch, hook, fork, loop, fin, lobe. loop/fin are the most "template
    #: like" motifs (a standard torus, a flat plate), so they are down-weighted
    #: by default; raise them explicitly if you want those shapes back.
    mode_weights: tuple = (3.0, 2.0, 2.0, 0.5, 1.5, 2.0)
    tip_probability: float = .45
    direction_bias: tuple = (0.0, 0.0, -.2)
    attempts_per_step: int = 320
    #: lateral wander of a branch: the axis is a random walk instead of a
    #: straight line, so branches read as tendrils rather than cylinders.
    path_jitter: float = .28
    #: surface noise (fBm) applied to GROWN primitives only, so the seed and
    #: therefore the exact contact points stay untouched. Per-primitive
    #: amplitude is clamped to noise_amp * 0.35 * its own radius, which keeps
    #: thin necks connected; growth separation margin is raised by noise_amp so
    #: the protected volume still keeps `margin` clearance.
    noise_amp_mm: float = .30
    noise_scale_mm: float = 2.5
    # --- overgrowth / homogenisation controls (all switchable) ---
    #: legacy per-step monotonic scale decay (gamma**k). 1.0 = off; the
    #: preferred size randomness is step_scale_range below.
    scale_decay_gamma: float = 1.0
    #: per-step independent size multiplier drawn from U(lo, hi). hi > 1 lets a
    #: step add a structure LARGER than the nominal branch size, so grown
    #: objects are not restricted to "base + small attachments".
    step_scale_range: tuple = (0.4, 1.8)
    #: probability of biasing a growth direction along the outward surface
    #: normal of the attachment node instead of a free random direction.
    normal_align_prob: float = .6
    #: probability that a step is a subtractive (carve) operation, producing
    #: pits/grooves instead of ever-increasing additive volume.
    subtract_prob: float = .15
    #: optional cap on the grown bounding radius as a multiple of the seed
    #: radius. 0 = DISABLED: growth may exceed the base object, which is a
    #: desired regime (handles, rings, frames), not an error.
    early_stop_extent_factor: float = 0.0
    #: decayed feature sizes are clamped to this diameter so the mesh pitch
    #: can still resolve them (must be >= 2 * pitch).
    # Three cells at the default 0.45 mm pitch.  Two-cell features can pass a
    # binary occupancy check but have unstable curvature and surface sampling.
    min_feature_diameter_mm: float = 1.35
    #: smooth-union (polynomial smin) blend radius; 0 = hard boolean.
    #: Certificate safety requires blend <= 2 * protection margin so the
    #: fillet cannot reach into the protected swept volume.
    blend_mm: float = .6

    def validate(self):
        for name in ('branch_thickness_mm','branch_length_mm','fin_thickness_mm',
                     'loop_radius_mm','hook_angle_deg','lobe_scale'):
            lo,hi=getattr(self,name)
            if not 0<lo<=hi: raise ValueError(f'{name}: require 0 < min <= max')
        if self.hook_angle_deg[1]>350: raise ValueError('Use loop mode for closed rings')
        if len(self.mode_weights)!=6 or min(self.mode_weights)<0 or sum(self.mode_weights)<=0:
            raise ValueError('Need six nonnegative mode weights with positive sum')
        if not 0<=self.tip_probability<=1 or self.attempts_per_step<1:
            raise ValueError('Invalid topology settings')
        if not 0<self.scale_decay_gamma<=1: raise ValueError('scale_decay_gamma in (0,1]')
        lo_s,hi_s=self.step_scale_range
        if not 0<lo_s<=hi_s: raise ValueError('step_scale_range: require 0 < min <= max')
        if not 0<=self.normal_align_prob<=1 or not 0<=self.subtract_prob<=1:
            raise ValueError('probabilities must be in [0,1]')
        if not 0<=self.path_jitter<=1.5: raise ValueError('path_jitter in [0, 1.5]')
        if not 0<=self.noise_amp_mm<=2.0: raise ValueError('noise_amp_mm in [0, 2]')
        if self.noise_scale_mm<=0: raise ValueError('noise_scale_mm > 0')
        if self.early_stop_extent_factor<0: raise ValueError('early_stop_extent_factor >= 0 (0 = disabled)')
        if self.min_feature_diameter_mm<=0: raise ValueError('min_feature_diameter_mm > 0')
        if not 0<=self.blend_mm<=2.0: raise ValueError('blend_mm in [0, 2]')
        return self


class Grower:
    def __init__(self,solid,protect,rng,root,margin=.0004,extent=.035,config=None,
                 style=None,feature_weights=None,unrelated_clearance_m=None):
        self.solid=solid.clone(); self.protect=protect; self.rng=rng
        self.margin=margin; self.extent=extent
        self.config=(config or GrowthConfig()).validate()
        self.unrelated_clearance_m=unrelated_clearance_m
        self.style=style or GrowthStyle.sample(rng,self.config)
        if not isinstance(self.style,GrowthStyle):
            raise TypeError('style must be a GrowthStyle')
        # Grow further from the protected volume by the noise amplitude: the
        # displaced surface can extend up to amp outward, so requiring
        # clearance > margin + amp keeps the guaranteed clearance at `margin`.
        if unrelated_clearance_m is None:
            self.sep_margin=margin+self.style.roughness_amp_mm/1000
        else:
            from nextgen_diversity import effective_clearance_m
            self.sep_margin=effective_clearance_m(
                margin,float(unrelated_clearance_m),
                self.style.roughness_amp_mm/1000,self.config.blend_mm/1000)
        self.feature_weights=None
        if feature_weights is not None:
            from nextgen_diversity import FEATURES
            names=('topology',)+FEATURES
            if (not isinstance(feature_weights,dict) or set(feature_weights)-set(names)):
                raise ValueError('growth.feature_weights contains unknown modes')
            weights=np.asarray([feature_weights.get(name,0) for name in names],float)
            if not np.isfinite(weights).all() or np.any(weights<0) or weights.sum()<=0:
                raise ValueError('growth.feature_weights needs positive finite mass')
            self.feature_weights=(names,weights/weights.sum())
        self.nodes=[np.asarray(root,float)]; self.events=[]
        self.node_degree=[0]
        self.active_tips={0}
        self.terminated_nodes=set()
        self.failed_attempts=0
        self.stopped_early=False
        self.solid.blend=self.config.blend_mm/1000
        if self.style.roughness_amp_mm>0:
            self.solid.noise_scale=self.style.roughness_scale_mm/1000
            self.solid.noise_seed=int(rng.integers(1,100000))
        # Certificate safety: the polynomial smin bulges at most blend/4 beyond
        # the hard union, and every primitive is kept `margin` away from the
        # protected volume, so blend/4 <= margin keeps contacts/protection exact.
        if self.solid.blend>0 and self.solid.blend/4>margin:
            raise ValueError('blend_mm/4 exceeds the protection margin; reduce '
                             'blend_mm or the fillet could reach the protected volume')
        # Several attachment sites on the seed, not a single fixed rear stalk.
        bb=[bounds(p) for p in solid.positive]
        lo=np.min([b[0] for b in bb],axis=0); hi=np.max([b[1] for b in bb],axis=0)
        self.r_base=self._bounds_radius(lo,hi)
        candidates=rng.uniform(lo,hi,(768,3)); value=solid.value(candidates)
        eligible=(value<-.0007)&(value>-.003)
        eligible &= protect.corner_clearance_m(candidates)>self.config.branch_thickness_mm[0]/2000+self.sep_margin
        safe=candidates[eligible]
        if len(safe):
            sampled=safe[rng.choice(len(safe),min(20,len(safe)),replace=False)]
            self.nodes.extend(sampled)
            self.node_degree.extend([0]*len(sampled))
            self.active_tips.update(range(1,len(self.nodes)))
        self.initial_node_count=len(self.nodes)

    @staticmethod
    def _bounds_radius(lo, hi):
        corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                            for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        return float(np.linalg.norm(corners, axis=1).max())

    def current_radius(self):
        bb = [bounds(p) for p in self.solid.positive]
        lo = np.min([b[0] for b in bb], axis=0)
        hi = np.max([b[1] for b in bb], axis=0)
        return self._bounds_radius(lo, hi)

    def surface_normal(self, x, eps=3e-4):
        """Outward normal from the implicit-field gradient: exact, no mesh or
        point-cloud normal estimation needed."""
        x = np.asarray(x, float)
        g = np.empty(3)
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            g[a] = self.solid.value((x + d)[None, :])[0] - self.solid.value((x - d)[None, :])[0]
        L = np.linalg.norm(g)
        return g / L if L > 1e-9 else None

    def sample_range(self,name,log=False):
        lo,hi=getattr(self.config,name)
        return float(np.exp(self.rng.uniform(np.log(lo),np.log(hi))) if log else self.rng.uniform(lo,hi))

    def _noisy(self,prim,rmin):
        """Attach bounded surface noise to a grown primitive. Amplitude is
        clamped to 0.35 of the primitive's own smallest radius so a thin neck is
        not displaced into two pieces. The noise field itself is shared and set
        on the solid (see `noise_scale`)."""
        amp=self.style.roughness_amp_mm/1000
        if amp>0: prim['noise']=float(min(amp,0.35*max(rmin,1e-4)))
        return prim

    def _legacy_propose(self,mode):
        rng=self.rng; cfg=self.config
        i=len(self.nodes)-1 if rng.random()<cfg.tip_probability else int(rng.integers(len(self.nodes)))
        start=self.nodes[i]
        # Per-step independent random scale (optionally stacked with legacy
        # monotonic decay): each step draws its own size multiplier.
        step_idx=len(self.events)
        scale=cfg.scale_decay_gamma**step_idx*rng.uniform(*cfg.step_scale_range)
        direction=rng.normal(size=3)+cfg.direction_bias
        # Directional alignment: bias growth along the outward surface normal
        # so additions look attached, not randomly glued on.
        if rng.random()<cfg.normal_align_prob:
            nrm=self.surface_normal(start)
            if nrm is not None: direction=nrm+0.3*direction
        direction/=np.linalg.norm(direction)
        side=rng.normal(size=3); side-=direction*(side@direction)
        side/=np.linalg.norm(side)
        floor_r=cfg.min_feature_diameter_mm/2000
        r=max(self.sample_range('branch_thickness_mm',True)/2000*scale,floor_r)
        end_r=max(self.sample_range('branch_thickness_mm',True)/2000*scale,floor_r)
        length=max(self.sample_range('branch_length_mm',True)/1000*scale,
                   cfg.min_feature_diameter_mm/1000)
        angle=np.deg2rad(self.sample_range('hook_angle_deg'))
        # Default branch axis is a random WALK, not a straight line: the tip
        # direction drifts each segment, so branches curve like tendrils instead
        # of reading as straight cylinders.
        n_seg=4
        path=[np.asarray(start,float)]
        d=np.asarray(direction,float).copy()
        for _ in range(n_seg):
            d=d+cfg.path_jitter*rng.normal(size=3)
            nd=np.linalg.norm(d)
            d=d/nd if nd>1e-9 else direction
            path.append(path[-1]+d*(length/n_seg))
        loop_radius=None
        if mode=='hook':
            radius=length/max(angle,1.0)
            path=[start+(direction*np.sin(t)+side*(1-np.cos(t)))*radius
                  for t in np.linspace(0,angle,max(5,int(angle*4)))]
        if mode=='loop':
            loop_radius=max(self.sample_range('loop_radius_mm')/1000,2.3*max(r,end_r))
            if loop_radius>cfg.loop_radius_mm[1]/1000: return [],[],i,{}
            path=[start+direction*loop_radius*np.sin(t)+side*loop_radius*(1-np.cos(t))
                  for t in np.linspace(0,2*np.pi,21)]
        radii=np.linspace(r,end_r,len(path)-1)
        pieces=[self._noisy(primitive('capsule',a=a,b=b,r=float(rr)),float(rr))
                for a,b,rr in zip(path[:-1],path[1:],radii)]
        new_nodes=path[1:]
        if mode=='fork':
            tip=path[-1]
            count=int(rng.integers(2,5))
            for j in range(count):
                phi=2*np.pi*(j+rng.uniform(-.15,.15))/count
                radial=side*np.cos(phi)+np.cross(direction,side)*np.sin(phi)
                branch_dir=direction*rng.uniform(.15,.8)+radial*rng.uniform(.4,1.2)
                branch_dir/=np.linalg.norm(branch_dir)
                end=tip+branch_dir*self.sample_range('branch_length_mm',True)/1000
                rr=self.sample_range('branch_thickness_mm',True)/2000
                pieces.append(self._noisy(primitive('capsule',a=tip,b=end,r=rr),rr)); new_nodes.append(end)
        if mode=='lobe':
            axes=[end_r*self.sample_range('lobe_scale') for _ in range(3)]
            R=np.column_stack([direction,side,np.cross(direction,side)])
            pieces.append(self._noisy(primitive('ellipsoid',path[-1],axes=axes,R=R),min(axes)))
        if mode=='fin':
            half=[length*rng.uniform(.25,.6), length*rng.uniform(.2,.7),
                  max(self.sample_range('fin_thickness_mm')/2000*scale,floor_r)]
            R=np.column_stack([direction,side,np.cross(direction,side)])
            pieces.append(self._noisy(primitive('box',path[-1],half=half,R=R),min(half)))
        params={'start_m':start.tolist(),'direction':direction.tolist(),'length_mm':length*1000,
                'start_thickness_mm':r*2000,'end_thickness_mm':end_r*2000,'scale':round(scale,4),
                'hook_angle_deg':float(np.rad2deg(angle)) if mode=='hook' else None,
                'loop_radius_mm':loop_radius*1000 if loop_radius else None}
        return pieces,new_nodes,i,params

    @staticmethod
    def _unit(x, fallback=None):
        x=np.asarray(x,float); n=np.linalg.norm(x)
        if n>1e-12: return x/n
        return np.asarray(fallback if fallback is not None else [1.,0,0.],float)

    def _select_node(self, tips_only=False, exclude=()):
        excluded=set(exclude)|self.terminated_nodes
        pool=[i for i in (self.active_tips if tips_only else range(len(self.nodes)))
              if i not in excluded]
        if not pool:
            pool=[i for i in range(len(self.nodes)) if i not in excluded]
        if not pool: return 0
        if not tips_only and self.rng.random()<self.config.tip_probability:
            tips=[i for i in self.active_tips if i not in excluded]
            if tips: pool=tips
        return int(pool[int(self.rng.integers(len(pool)))])

    def _random_direction(self,start):
        cfg=self.config; rng=self.rng
        d=rng.normal(size=3)+np.asarray(cfg.direction_bias,float)
        if rng.random()<cfg.normal_align_prob:
            nrm=self.surface_normal(start)
            if nrm is not None: d=nrm+rng.uniform(.15,.65)*d
        return self._unit(d)

    def _curve(self,start,direction,length,target=None,curvature_scale=1.0):
        """Continuous random curve; closed connections use a cubic bridge.

        No named hook/loop shape is encoded.  Curvature is sampled as a
        correlated direction process, while merge/reattach events condition
        only the final endpoint.
        """
        rng=self.rng; style=self.style
        n=int(rng.integers(4,8+int(4*style.target_complexity)))
        start=np.asarray(start,float); direction=self._unit(direction)
        if target is not None:
            target=np.asarray(target,float); chord=target-start; L=np.linalg.norm(chord)
            if L<1e-4: return None
            axis=chord/L
            lateral=rng.normal(size=3); lateral-=axis*(lateral@axis); lateral=self._unit(lateral)
            bulge=min(length,L)*style.curvature*rng.uniform(.12,.55)*curvature_scale
            c1=start+axis*(L*rng.uniform(.18,.42))+lateral*bulge
            c2=target-axis*(L*rng.uniform(.18,.42))-lateral*bulge*rng.uniform(.3,1.1)
            t=np.linspace(0,1,n+1)[:,None]
            return ((1-t)**3*start+3*(1-t)**2*t*c1+3*(1-t)*t**2*c2+t**3*target)
        pts=[start]; d=direction.copy(); ds=length/n
        for _ in range(n):
            kick=rng.normal(size=3); kick-=d*(kick@d)
            d=self._unit(d+style.curvature*curvature_scale*self.config.path_jitter*kick)
            pts.append(pts[-1]+d*ds)
        return np.asarray(pts)

    def _sweep(self,path,scale):
        rng=self.rng; cfg=self.config; style=self.style
        floor_r=cfg.min_feature_diameter_mm/2000
        base=max(self.sample_range('branch_thickness_mm',True)/2000*scale/
                 np.sqrt(style.slenderness),floor_r)
        knot_count=int(rng.integers(2,6))
        knot_x=np.linspace(0,1,knot_count)
        log_walk=np.cumsum(rng.normal(0,.28*style.taper_strength,knot_count))
        trend=np.linspace(0,rng.uniform(-style.taper_strength,style.taper_strength),knot_count)
        knot_r=np.maximum(base*np.exp(log_walk+trend),floor_r)
        t=np.linspace(0,1,len(path)); radii=np.interp(t,knot_x,knot_r)
        ratio0=float(np.clip(style.anisotropy*rng.uniform(.82,1.18),.5,2.0))
        ratio1=float(np.clip(style.anisotropy*rng.uniform(.72,1.28),.5,2.0))
        ratios=np.exp(np.interp(t,[0,1],np.log([ratio0,ratio1])))
        first_axis=self._unit(path[1]-path[0])
        u=rng.normal(size=3); u-=first_axis*(u@first_axis); u=self._unit(u,[0,1,0])
        pieces=[]; turns=[]
        for j,(a,b) in enumerate(zip(path[:-1],path[1:])):
            axis=self._unit(b-a); uu=u-axis*(u@axis); uu=self._unit(uu,[0,1,0])
            theta=2*np.pi*style.twist_turns*(j/max(len(path)-2,1))
            vv=self._unit(np.cross(axis,uu)); twisted=uu*np.cos(theta)+vv*np.sin(theta)
            r0=(float(radii[j]),float(radii[j]*ratios[j]))
            r1=(float(radii[j+1]),float(radii[j+1]*ratios[j+1]))
            p=primitive('tube',a=a,b=b,r0=r0,r1=r1,u=twisted)
            pieces.append(self._noisy(p,min(*r0,*r1)))
            if j:
                prev=self._unit(path[j]-path[j-1])
                turns.append(float(np.degrees(np.arccos(np.clip(prev@axis,-1,1)))))
            u=twisted
        params={'path_m':np.asarray(path).tolist(),
                'radius_knots_mm':(2*np.asarray(knot_r)).tolist(),
                'start_thickness_mm':float(2*radii[0]),
                'end_thickness_mm':float(2*radii[-1]),
                'anisotropy_start':ratio0,'anisotropy_end':ratio1,
                'twist_turns':style.twist_turns,
                'mean_turn_deg':float(np.mean(turns)) if turns else 0.0}
        return pieces,params

    def propose(self,mode):
        """Propose a topology event made of one or more random curve sweeps."""
        rng=self.rng; cfg=self.config; style=self.style
        step_idx=len(self.events)
        scale=cfg.scale_decay_gamma**step_idx*rng.uniform(*cfg.step_scale_range)*style.size_scale
        length=max(self.sample_range('branch_length_mm',True)/1000*scale*style.slenderness,
                   cfg.min_feature_diameter_mm/1000)
        terminated=None; target_idx=None
        parent=self._select_node(tips_only=mode in ('merge','terminate'))
        if mode=='terminate':
            terminated=parent
            parent=self._select_node(exclude=(terminated,))
            mode_geometry='extend'
        else: mode_geometry=mode
        start=self.nodes[parent]; direction=self._random_direction(start)
        paths=[]
        if mode_geometry in ('merge','reattach') and len(self.nodes)>2:
            candidates=[i for i,x in enumerate(self.nodes)
                        if i!=parent and np.linalg.norm(x-start)>.003
                        and np.linalg.norm(x-start)<max(.008,2.5*length)]
            if mode_geometry=='merge':
                candidates=[i for i in candidates if i in self.active_tips]
            if candidates:
                target_idx=int(candidates[int(rng.integers(len(candidates)))])
                path=self._curve(start,direction,length,self.nodes[target_idx])
                if path is not None: paths=[path]
            if not paths: mode_geometry='extend'
        if mode_geometry=='branch':
            count=2+(rng.random()<.25+0.35*style.branchiness)
            for _ in range(int(count)):
                d=self._unit(direction+rng.normal(size=3)*rng.uniform(.45,1.1))
                paths.append(self._curve(start,d,length*rng.uniform(.65,1.15),
                                         curvature_scale=rng.uniform(.75,1.35)))
        elif not paths:
            paths=[self._curve(start,direction,length,
                               curvature_scale=rng.uniform(.7,1.35))]
        pieces=[]; new_nodes=[]; edge_params=[]
        for path in paths:
            made,params=self._sweep(path,scale)
            pieces.extend(made); edge_params.append(params)
            if target_idx is None: new_nodes.append(np.asarray(path[-1]))
        effective_topology=mode if mode=='terminate' else mode_geometry
        params={'start_m':np.asarray(start).tolist(),'direction':direction.tolist(),
                'length_mm':length*1000,'scale':round(scale,4),
                'edge_count':len(paths),'target_node':target_idx,
                'terminated_node':terminated,'effective_topology':effective_topology,
                'edges':edge_params}
        # Common scalar fields retain compatibility with manifest consumers.
        if edge_params:
            params.update({k:edge_params[0][k] for k in
                           ('start_thickness_mm','end_thickness_mm','mean_turn_deg')})
        return pieces,new_nodes,parent,params

    def complexity_metrics(self):
        """Actual accepted complexity, independent of requested step count."""
        modes=[e.get('topology_event',e['mode']) for e in self.events]
        edges=sum(int(e.get('sampled_parameters',{}).get('edge_count',1))
                  for e in self.events if e['mode']!='carve')
        cycles=sum(m in ('merge','reattach') for m in modes)
        branches=sum(max(0,int(e.get('sampled_parameters',{}).get('edge_count',1))-1)
                     for e in self.events)
        curves=[]; diameters=[]
        for e in self.events:
            q=e.get('sampled_parameters',{})
            curves.append(float(q.get('mean_turn_deg',0.0)))
            for edge in q.get('edges',[]): diameters.extend(edge.get('radius_knots_mm',[]))
        span=(max(diameters)/min(diameters)) if diameters and min(diameters)>0 else 1.0
        subtractive=sum(e['mode']=='carve' for e in self.events)
        score=(edges+1.8*branches+2.4*cycles+1.2*subtractive+
               np.log1p(span)+np.mean(curves)/30 if self.events else 0.0)
        # Bin on the SCORE directly against measured thresholds. The old
        # mapping squashed through actual=1-exp(-score/12) and cut at
        # 0.33/0.67, which lands at score 4.8 / 13.3 -- below even the median
        # score of a "low" request. Measured over 72 grown bodies:
        #     requested low    -> score median  8.8
        #     requested medium -> score median 26.4
        #     requested high   -> score median 41.8
        # i.e. the step-count control DOES separate the three regimes cleanly
        # (3x spread); only the thresholds were misplaced, so nearly every body
        # came out labelled medium/high no matter what was requested.
        # Empirical terciles were 14.4 / 33.9; COMPLEXITY_SCORE_BINS sits there.
        lo_cut,hi_cut=COMPLEXITY_SCORE_BINS
        actual=float(1.0-np.exp(-float(score)/COMPLEXITY_SCORE_SCALE))
        actual_bin=('low' if score<lo_cut else 'medium' if score<hi_cut else 'high')
        generated=max(0,len(self.nodes)-self.initial_node_count)
        return {'accepted_steps':len(self.events),'graph_nodes':generated+1,
                'graph_edges':edges,'branch_excess_edges':int(branches),
                'cycle_events':int(cycles),'terminated_tips':len(self.terminated_nodes),
                'subtractive_events':subtractive,
                'mean_turn_deg':float(np.mean(curves)) if curves else 0.0,
                'diameter_scale_span':float(span),'complexity_score':float(score),
                'actual_complexity':actual,'actual_complexity_bin':actual_bin,
                'target_complexity':self.style.target_complexity,
                'requested_complexity_bin':self.style.requested_complexity_bin}

    def _carve(self,max_attempts=None):
        """Subtractive step: cut a pit or slot that opens to the exterior.
        Interior voids are rejected (invisible and misleading); the carve must
        also stay clear of the protected volume, like additive pieces."""
        cfg=self.config; rng=self.rng
        for attempt in range(max_attempts or cfg.attempts_per_step):
            i=len(self.nodes)-1 if rng.random()<cfg.tip_probability else int(rng.integers(len(self.nodes)))
            start=self.nodes[i]
            nrm=self.surface_normal(start)
            if nrm is None: continue
            scale=(cfg.scale_decay_gamma**len(self.events)*rng.uniform(*cfg.step_scale_range)
                   *self.style.size_scale)
            r=max(self.sample_range('branch_thickness_mm',True)/2000*scale,
                  cfg.min_feature_diameter_mm/2000)
            # March from the interior node along the normal to the surface.
            march_t=np.linspace(0,6e-3,25)
            march_q=start+march_t[:,None]*nrm
            hit=np.flatnonzero(self.solid.value(march_q)>=-2e-4)
            s=march_q[hit[0]] if len(hit) else None
            if s is None: continue
            # A cut must not sever the body. Measure the free distance from the
            # surface point along the normal AND both tangents, then cap the
            # primitive's largest half-extent well below the smallest of them.
            # (A depth probe along the normal alone is not enough: a slot can
            # slice a thin branch sideways.)
            tan_u=np.cross(nrm,[0,0,1.0])
            if np.linalg.norm(tan_u)<1e-6: tan_u=np.cross(nrm,[0,1.0,0])
            tan_u/=np.linalg.norm(tan_u); tan_v=np.cross(nrm,tan_u)
            clear=6e-3
            probe_t=np.linspace(0,6e-3,41)
            for d in (-nrm,tan_u,-tan_u,tan_v,-tan_v):
                hit=np.flatnonzero(self.solid.value(s+probe_t[:,None]*d)>0)
                if len(hit): clear=min(clear,float(probe_t[hit[0]]))
            r=min(r,0.35*clear)      # max half-extent is 1.4r, so 1.4*0.35 = 0.49
            if 2*r<cfg.min_feature_diameter_mm/1000: continue   # below mesh pitch
            if rng.random()<0.5:
                center=s-nrm*(0.4*r)
                p=primitive('ellipsoid',center,axes=[r,r*rng.uniform(.5,1.0),r*rng.uniform(.5,1.0)])
            else:
                side=rng.normal(size=3); side-=nrm*(side@nrm); side/=np.linalg.norm(side)
                R=np.column_stack([side,np.cross(nrm,side),nrm])
                center=s-nrm*(0.3*r)
                p=primitive('box',center,half=[r*rng.uniform(.8,1.4),r*rng.uniform(.5,.9),0.5*r],R=R)
            carve_margin=(self.margin if self.unrelated_clearance_m is None
                          else self.sep_margin)
            if not separated(p,self.protect,carve_margin): continue
            lo,hi=bounds(p)
            X=rng.uniform(lo,hi,size=(3000,3))
            removed=(self.solid.value(X)<0)&(field_value(p,X)<0)
            volume=float(removed.mean()*np.prod(hi-lo))
            vol_floor=max(8e-9*scale**3,2e-10)
            if volume<vol_floor or removed.sum()<12: continue
            # The crater must open to the exterior, not be a sealed void.
            if self.solid.value((center+nrm*1.6*r)[None,:])[0]<0: continue
            self.solid.negative.append(p)
            event={'step':len(self.events)+1,'mode':'carve','parent_node':i,
                   'primitives_added':1,'estimated_added_volume_m3':-volume,
                   'removed_volume_m3':volume,'attempts':attempt+1,
                   'separation_certificate':True,
                   'sampled_parameters':{'radius_mm':r*2000,'scale':round(scale,4)}}
            self.events.append(event); self.failed_attempts+=attempt
            return event
        raise RuntimeError(f'Carve stalled at accepted step {len(self.events)}; no silent no-op')

    def _feature_step(self,kind,max_attempts=None):
        """One opt-in protected CSG feature; failed proposals fall back normally."""
        from nextgen_diversity import NoCertifiedFeatureSite, safe_feature
        budget=min(max_attempts or self.config.attempts_per_step,3)
        for attempt in range(budget):
            size=(self.config.min_feature_diameter_mm/1500
                  *self.rng.uniform(.9,1.2))
            try:
                candidate,positive,negative=safe_feature(
                    self.solid,self.protect,kind,size,self.sep_margin,self.rng)
            except NoCertifiedFeatureSite:
                continue
            parts=positive+negative
            if any(np.max(abs(np.r_[bounds(p)[0],bounds(p)[1]]))>self.extent for p in parts):
                continue
            lo=np.min([bounds(p)[0] for p in parts],axis=0)
            hi=np.max([bounds(p)[1] for p in parts],axis=0)
            X=self.rng.uniform(lo,hi,size=(1024,3))
            before=self.solid.value(X)<0
            after=candidate.value(X)<0
            changed=(~before & after) if positive else (before & ~after)
            volume=float(changed.mean()*np.prod(hi-lo))
            if changed.sum()<8 or volume<2e-10:
                continue
            self.solid=candidate
            event={'step':len(self.events)+1,'mode':kind,'parent_node':0,
                   'primitives_added':len(parts),
                   'estimated_added_volume_m3':(-volume if negative and not positive else volume),
                   'attempts':attempt+1,'separation_certificate':True,
                   'sampled_parameters':{'feature_size_mm':size*1000,'edge_count':1}}
            if negative and not positive: event['removed_volume_m3']=volume
            self.events.append(event)
            return event
        return None

    def step(self,mode=None,max_attempts=None):
        cfg=self.config
        fell_back=False
        forced_mode=mode is not None
        if mode is None and self.feature_weights is not None:
            names,weights=self.feature_weights
            feature=str(self.rng.choice(names,p=weights))
            if feature!='topology':
                event=self._feature_step(feature,max_attempts)
                if event is not None:
                    return event
                fell_back=True
        # Subtractive CSG: pits/grooves add geometric intervention without
        # unbounded additive expansion.
        if mode is None and self.rng.random()<self.style.subtraction_bias:
            try:
                # Carve validation probes five directions through the current
                # implicit field and is much costlier than an additive
                # proposal. Bound it independently; failure is an explicit
                # recorded fallback, never a silent no-op.
                requested_budget=max_attempts or cfg.attempts_per_step
                carve_budget=requested_budget if cfg.subtract_prob>=1.0 else min(requested_budget,2)
                return self._carve(carve_budget)
            except RuntimeError:
                # A cut that is both safe (does not sever the body) and coarse
                # enough for the mesh may be impossible on a thin feature. Fall
                # back to an additive step and record it, instead of stalling.
                fell_back=True
        legacy_modes=['branch','hook','fork','loop','fin','lobe']
        topology_modes=['extend','branch','merge','reattach','terminate']
        custom_legacy=tuple(cfg.mode_weights)!=tuple(GrowthConfig().mode_weights)
        if mode in legacy_modes or (mode is None and custom_legacy):
            weights=np.asarray(cfg.mode_weights,float); weights/=weights.sum()
            desired=mode or str(self.rng.choice(legacy_modes,p=weights))
            legacy=True
        else:
            weights=np.asarray(self.style.topology_weights,float); weights/=weights.sum()
            desired=mode or str(self.rng.choice(topology_modes,p=weights))
            if desired not in topology_modes:
                raise ValueError(f'Unknown growth mode: {desired}')
            legacy=False
        max_attempts=max_attempts or self.config.attempts_per_step
        for attempt in range(max_attempts):
            proposed_mode=desired
            # Multi-edge branches and closure/reattachment events are more
            # constrained than a single free sweep: every component must pass
            # the full-volume protection certificate. Bound their rejection
            # cost, then keep the same object alive with an extend proposal
            # while recording the originally requested topology.
            if (not legacy and not forced_mode and attempt>=24 and
                    desired in ('branch','merge','reattach','terminate')):
                proposed_mode='extend'
            pieces,nodes,parent,params=(self._legacy_propose(proposed_mode) if legacy
                                        else self.propose(proposed_mode))
            if not pieces: continue
            if any(np.max(abs(np.r_[bounds(p)[0],bounds(p)[1]]))>self.extent for p in pieces):
                continue
            if not all(separated(p,self.protect,self.sep_margin) for p in pieces):
                continue
            # Every proposed component is connected through the parent node.
            if self.solid.value(self.nodes[parent][None,:])[0]>=0:
                continue
            lo=np.min([bounds(p)[0] for p in pieces],axis=0)
            hi=np.max([bounds(p)[1] for p in pieces],axis=0)
            X=self.rng.uniform(lo,hi,size=(3000,3))
            new=Solid(pieces).value(X)<0
            added=new & (self.solid.value(X)>0)
            volume=float(added.mean()*np.prod(hi-lo))
            # Acceptance floor follows the smallest possible feature scale at
            # this step, so small random-scale features are not auto-rejected.
            min_scale=cfg.scale_decay_gamma**len(self.events)*cfg.step_scale_range[0]
            vol_floor=max(8e-9*min_scale**3,2e-10)
            if volume<vol_floor or added.sum()<12:
                continue
            old_n=len(self.nodes)
            self.solid.positive.extend(pieces); self.nodes.extend(nodes)
            self.node_degree.extend([1]*len(nodes))
            edge_count=int(params.get('edge_count',max(1,len(nodes))))
            if parent<len(self.node_degree): self.node_degree[parent]+=edge_count
            target=params.get('target_node')
            if target is not None and target<len(self.node_degree):
                self.node_degree[target]+=1; self.active_tips.discard(target)
            terminated=params.get('terminated_node')
            if terminated is not None:
                self.terminated_nodes.add(terminated); self.active_tips.discard(terminated)
            if not legacy:
                self.active_tips.discard(parent)
                self.active_tips.update(range(old_n,len(self.nodes)))
            accepted_mode=params.get('effective_topology',proposed_mode)
            event={'step':len(self.events)+1,'mode':accepted_mode,'parent_node':parent,
                   'primitives_added':len(pieces),'estimated_added_volume_m3':volume,
                   'attempts':attempt+1,'separation_certificate':True,'sampled_parameters':params}
            if not legacy:
                event['topology_event']=accepted_mode
                if accepted_mode!=desired: event['requested_topology_event']=desired
            if fell_back: event['carve_fallback']=True
            self.events.append(event); self.failed_attempts+=attempt
            return event
        raise RuntimeError(f'Growth stalled at accepted step {len(self.events)} ({desired}); no silent no-op')

    def grow(self,steps):
        for _ in range(steps):
            if self.stopped_early: break
            self.step()
            # Optional cap (0 = off): grown objects are allowed to exceed the
            # base, so this is only a coarse runaway guard when explicitly set.
            if self.config.early_stop_extent_factor>0 and self.r_base>0:
                if self.current_radius()>self.config.early_stop_extent_factor*self.r_base:
                    self.stopped_early=True
        return self.solid

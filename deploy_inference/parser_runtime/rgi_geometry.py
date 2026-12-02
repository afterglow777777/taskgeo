"""One rectangular RGI proxy shared by labels, candidate scoring and execution.

Planner frame: x closes; y spans the pad; +z approaches from palm to object.
Origin is pad centre. Finger body z=[-18,+6] mm for the reference geometry.
This module requires only NumPy and never loads a neural checkpoint.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np

CONFIG_PATH = Path(os.environ.get('RGI14_GEOMETRY_CONFIG', Path(__file__).with_name('gripper.json'))).resolve()
CONFIG = json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
G = CONFIG['gripper']
for _key in ('min_gap_mm','max_gap_mm','pad_width_mm','pad_depth_mm',
             'finger_thickness_mm','finger_length_mm','approach_distance_mm'):
    if _key not in G or not np.isfinite(float(G[_key])) or float(G[_key]) < 0:
        raise ValueError('Invalid gripper geometry: '+_key)
if not 0 <= G['min_gap_mm'] < G['max_gap_mm']:
    raise ValueError('Gripper aperture interval is invalid')
for _key in ('max_gap_mm','pad_width_mm','pad_depth_mm','finger_thickness_mm','finger_length_mm'):
    if G[_key] <= 0:
        raise ValueError('Gripper dimension must be positive: '+_key)
MIN_GAP = G['min_gap_mm'] / 1000
MAX_GAP = G['max_gap_mm'] / 1000
PAD_WIDTH = G['pad_width_mm'] / 1000
PAD_DEPTH = G['pad_depth_mm'] / 1000
FINGER_THICKNESS = G['finger_thickness_mm'] / 1000
FINGER_LENGTH = G['finger_length_mm'] / 1000
APPROACH = G['approach_distance_mm'] / 1000
SCALE = MAX_GAP / 0.08
defaults = {
    'width_margin_m':.015*SCALE,
    'min_width_m':max(MIN_GAP,.01*SCALE),
    'voxel_m':.004*SCALE, 'seed_voxel_m':.01*SCALE,
    'depths_m':[.01*SCALE,.02*SCALE], 'n_points':300,'n_angles':6,
    'max_candidates':256,'budget':64,'evidence_voxel_m':.002*SCALE,
    'object_point_margin_m':.008*SCALE,
    'pregrasp_veto_depth_m':.002*SCALE,'pregrasp_veto_points':3}
CONFIG['planner'] = dict(defaults,**CONFIG.get('planner',{}))
CONFIG.setdefault('margin_scales',[.4,1.,.002*SCALE,1.,.01*SCALE])
CONTACT_RADIUS = 0.012 * SCALE
CAPTURE_DEFAULT = 0.002 * SCALE
CAPTURE_MIN = 0.001 * SCALE
CAPTURE_MAX = 0.004 * SCALE
MARGIN_SCALES = np.asarray(CONFIG['margin_scales'], dtype=float)
Z_LO, Z_HI = np.asarray(CONFIG.get('finger_z_bounds_m', [-FINGER_LENGTH,PAD_DEPTH/2]), dtype=float)
if not np.isfinite([Z_LO,Z_HI]).all() or not Z_LO < Z_HI:
    raise ValueError('finger_z_bounds_m must have finite increasing bounds')
PHYSICAL_FINGER_LENGTH = Z_HI - Z_LO
for _lo,_hi in CONFIG.get('body_boxes_m',[]):
    _lo,_hi=np.asarray(_lo,float),np.asarray(_hi,float)
    if _lo.shape!=(3,) or _hi.shape!=(3,) or not np.isfinite([_lo,_hi]).all() or not np.all(_hi>_lo):
        raise ValueError('body_boxes_m must contain finite increasing xyz AABBs')


def geometry_sha256():
    return hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()


def pad_masks(points):
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    inside = (np.abs(p[:, 1]) <= PAD_WIDTH / 2) & (np.abs(p[:, 2]) <= PAD_DEPTH / 2)
    return inside.copy(), inside.copy()


def query12(width):
    return np.asarray([width, MIN_GAP, MAX_GAP, PAD_WIDTH, PAD_DEPTH,
        FINGER_THICKNESS, FINGER_LENGTH, APPROACH, PAD_WIDTH / 4,
        CONFIG['physics']['friction_coefficient'],
        CONFIG['physics']['normal_force_per_finger_N'], 0.], dtype=np.float32)


def finger_boxes(width, *, include_palm=False):
    """AABBs in planner local frame; palm is explicitly an assumed backbar."""
    half = width / 2
    loz, hiz = Z_LO, Z_HI
    boxes = [(np.array([-half-FINGER_THICKNESS, -PAD_WIDTH/2, loz]),
              np.array([-half, PAD_WIDTH/2, hiz])),
             (np.array([half, -PAD_WIDTH/2, loz]),
              np.array([half+FINGER_THICKNESS, PAD_WIDTH/2, hiz]))]
    if include_palm:
        for lo,hi in CONFIG.get('body_boxes_m', []):
            boxes.append((np.asarray(lo,dtype=float),np.asarray(hi,dtype=float)))
    return boxes


def collision_info(local_points, width, *, pregrasp=False):
    """Observed proxy intrusion only; occluded volumes remain unknown."""
    p = np.asarray(local_points, dtype=float).reshape(-1, 3).copy()
    if pregrasp:
        p[:, 2] += APPROACH
    count = 0
    tol = CONFIG['planner']['pregrasp_veto_depth_m'] if pregrasp else 1e-6
    for lo, hi in finger_boxes(MAX_GAP if pregrasp else width, include_palm=True):
        count += int(np.all((p > lo + tol) & (p < hi - tol), axis=1).sum())
    inner = ((np.abs(p[:, 0]) < width / 2) &
             (np.abs(p[:, 1]) < PAD_WIDTH / 2) & (np.abs(p[:, 2]) < PAD_DEPTH / 2))
    reject = count >= CONFIG['planner']['pregrasp_veto_points'] if pregrasp else count > 0
    return {'collision': bool(reject), 'intrusion_points': count,
            'empty': bool(inner.sum() < 10), 'inner_count': int(inner.sum())}


def collision_region(local_points, width):
    """Full observed hand reach plus the frozen region's scaled normal margin."""
    P=np.asarray(local_points,float).reshape(-1,3)
    boxes=finger_boxes(width,include_palm=True)
    lo=np.min([b[0] for b in boxes],axis=0)
    hi=np.max([b[1] for b in boxes],axis=0)
    margin=.005*SCALE
    hi[2]=max(hi[2],.01*SCALE)
    return P[np.all((P>=lo-margin)&(P<=hi+margin),axis=1)]


def check_checkpoint_geometry(cfg):
    """Reject a Panda or another RGI geometry accidentally supplied to this package."""
    g = cfg.get('gripper', {})
    if 'gripper' in g:
        g = g['gripper']
    for key in ('min_gap_mm','max_gap_mm','pad_width_mm','pad_depth_mm',
                'finger_thickness_mm','finger_length_mm','approach_distance_mm'):
        if key not in g or not np.isclose(float(g[key]), float(G[key]), atol=1e-8, rtol=0):
            raise ValueError('Checkpoint gripper geometry differs or is absent: '+key)
    scales = np.asarray(cfg.get('margin_scales', cfg.get('rich_plan', {}).get('margin_scales', [])))
    if scales.shape != (5,) or not np.allclose(scales, MARGIN_SCALES, rtol=1e-7, atol=1e-10):
        raise ValueError('Checkpoint margin scales differ from RGI score scales')
    expected=cfg.get('geometry_sha256')
    if expected is not None and expected != geometry_sha256():
        raise ValueError('Checkpoint geometry SHA256 differs')

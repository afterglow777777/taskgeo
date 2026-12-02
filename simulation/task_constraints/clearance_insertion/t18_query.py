"""Detached T18 generic constraints on one frozen candidate cache.

No network, candidate generator, stable score or original qualification is
modified. The separate Bullet client only sets poses and asks for distances;
it never steps dynamics. Dispatch is on geometry/primitive/constraint type,
never on any of the three display-task identifiers.
"""
from copy import deepcopy
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation, Slerp

from task_params import apply, invert, rotate_about, sample_keyframes, transform, translate
from qualification import finalize_qualification
from general_settling import evaluate_goal as _base_goal, predict_settle
from t18_tasks import lock_capacity_demand


def validate(theta):
    if theta is None or theta == {}:
        return {}
    value = deepcopy(theta)
    if value.get('schema') != 'general.theta.v1' or value.get('frame') != 'world':
        raise ValueError('Explicit common theta schema and world frame required')
    if not value.get('segments'):
        raise ValueError('Nonempty primitive sequence required')
    for segment in value['segments']:
        kind = segment['kind']
        if kind in ('free', 'contact_stop'):
            if not segment.get('deltas'):
                raise ValueError('Motion deltas required')
            for delta in segment['deltas']:
                transform(delta)
        elif kind == 'retreat':
            if not np.isfinite(segment['distance_m']) or segment['distance_m'] <= 0:
                raise ValueError('Positive retreat distance required')
        elif kind not in ('open', 'load_until_slip'):
            raise ValueError('Unsupported primitive type')
    for constraint in value.get('constraints', []):
        if constraint['type'] not in ('capacity', 'halfspace_free', 'relative_rotation'):
            raise ValueError('Unsupported declared constraint type')
    if value.get('goal'):
        transform(value['goal']['pose'])
    return value


def evaluate_declared_goal(actual_pose_world, vertices_world, goal, object0_world,
                           support_contact=True):
    """Shared held/settled pose acceptance, including a true radial region.

    Full orientation uses SO(3) geodesic angle, rather than independently
    accepting three 15 degree components. Region membership uses actual
    supplied vertices with zero geometric tolerance in both query/execution.
    """
    base = deepcopy(goal or {})
    full_angle = base.pop('orientation_tolerance_rad', None)
    cylinder = base.pop('region_cylinder', None)
    result = _base_goal(actual_pose_world, vertices_world, base, object0_world,
                        frame='world', support_contact=support_contact)
    if full_angle is not None:
        error = float(Rotation.from_matrix(transform(actual_pose_world)[:3, :3]
                                          @ transform(base['pose'])[:3, :3].T).magnitude())
        ok = error < float(full_angle)
        result['orientation'] = {'error_rad': error, 'tolerance_rad': float(full_angle),
                                 'success': ok, 'definition': 'SO(3) geodesic angle'}
        result['success'] = bool(result['success'] and ok)
    if cylinder is not None:
        local = apply(invert(cylinder['pose']), np.asarray(vertices_world, float))
        axes = cylinder.get('axes', [0, 1])
        radius = float(cylinder['radius_m'])
        radial = np.linalg.norm(local[:, axes], axis=1)
        ok = bool(len(local) and np.all(radial <= radius))
        result['cylinder_region'] = {'inside': ok, 'radius_m': radius,
            'maximum_radius_m': float(radial.max()) if len(radial) else None,
            'geometry_tolerance_m': 0., 'vertex_count': len(local)}
        result['success'] = bool(result['success'] and ok)
    return result


class ExactGeometry:
    """Native hand/table plus execution-identical declared static geometry."""
    def __init__(self, constants, geometries):
        from bullet_geometry import BulletGeometry
        self.native = BulletGeometry(constants['table_z_m'], constants['collision_tolerance_m'])
        self.p = self.native.p
        self.hand, self.table = self.native.hand, self.native.table
        self.constants = constants
        self.geometries = deepcopy(geometries)
        self.environment = {}
        self.metadata_rows = []
        for descriptor in self.geometries:
            name, kind = descriptor['name'], descriptor['type']
            if name == 'table' or name in self.environment:
                raise ValueError('Environment names must be unique and distinct from native table')
            pose = transform(descriptor.get('pose', np.eye(4)))
            position = pose[:3, 3].copy()
            quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()
            if kind == 'box':
                low, high = np.asarray(descriptor['min'], float), np.asarray(descriptor['max'], float)
                if low.shape != (3,) or not np.all(high > low):
                    raise ValueError('Positive exact box bounds required')
                shape = self.p.createCollisionShape(self.p.GEOM_BOX, halfExtents=(high-low)/2)
                position = apply(pose, (low+high)/2)
            elif kind == 'plane':
                normal = np.asarray(descriptor['normal'], float)
                normal /= np.linalg.norm(normal)
                shape = self.p.createCollisionShape(self.p.GEOM_PLANE, planeNormal=normal)
                position = np.asarray(descriptor['point'], float)
                quaternion = np.array([0., 0., 0., 1.])
            elif kind == 'cylinder':
                shape = self.p.createCollisionShape(self.p.GEOM_CYLINDER,
                    radius=float(descriptor['radius_m']), height=float(descriptor['height_m']))
            elif kind == 'triangle_mesh':
                vertices = np.asarray(descriptor['vertices_local'], float)
                triangles = np.asarray(descriptor['triangles'], int)
                if vertices.ndim != 2 or vertices.shape[1] != 3 or triangles.ndim != 2 or triangles.shape[1] != 3:
                    raise ValueError('Triangle mesh requires Nx3 vertices and Mx3 indices')
                shape = self.p.createCollisionShape(self.p.GEOM_MESH, vertices=vertices.tolist(),
                    indices=triangles.reshape(-1).tolist(), flags=self.p.GEOM_FORCE_CONCAVE_TRIMESH)
            else:
                raise ValueError('Unsupported exact geometry type: '+kind)
            if shape < 0:
                raise ValueError('Bullet rejected declared shape: '+name)
            uid = self.p.createMultiBody(baseMass=0., baseCollisionShapeIndex=shape,
                basePosition=position.tolist(), baseOrientation=quaternion.tolist())
            if 'collision_margin_m' in descriptor:
                self.p.changeDynamics(uid, -1, collisionMargin=float(descriptor['collision_margin_m']))
            margin = float(self.p.getDynamicsInfo(uid, -1)[11])
            if 'collision_margin_m' in descriptor and margin != float(descriptor['collision_margin_m']):
                raise ValueError('Exact environment margin differs: '+name)
            self.environment[name] = uid
            shape_data = self.p.getCollisionShapeData(uid, -1)
            self.metadata_rows.append({'name': name, 'type': kind, 'actual_margin_m': margin,
                'shape_types': [int(item[2]) for item in shape_data],
                'shape_dimensions': [list(item[3]) for item in shape_data],
                'local_positions': [list(item[5]) for item in shape_data],
                'local_quaternions': [list(item[6]) for item in shape_data]})
        self.native.environment = self.environment
        self.object_proxy = None
        self.object_center0 = None

    def close(self):
        self.native.close()

    def metadata(self):
        return {'native_shapes': self.native.metadata(), 'declared_shapes': self.metadata_rows,
                'physics_steps': 0, 'object_proxy_margin_m': 0.,
                'collision_contract': 'native Bullet hand/table; exact execution environment descriptors; estimated convex target hull'}

    def set_object(self, points):
        if self.object_proxy is not None:
            self.p.removeBody(self.object_proxy)
        from general_hull import prepare_hull
        hull = prepare_hull(points)
        vertices = hull['vertices']
        if hull['dimension'] != 3:
            raise ValueError('T18 requires a full-dimensional estimated object hull')
        self.object_center0 = vertices.mean(axis=0)
        shape = self.p.createCollisionShape(self.p.GEOM_MESH,
            vertices=(vertices-self.object_center0).tolist())
        self.object_proxy = self.p.createMultiBody(baseMass=0., baseCollisionShapeIndex=shape,
            basePosition=self.object_center0.tolist())
        self.p.changeDynamics(self.object_proxy, -1, collisionMargin=0.)

    def set_object_delta(self, delta):
        delta = transform(delta)
        self.p.resetBasePositionAndOrientation(self.object_proxy,
            apply(delta, self.object_center0).tolist(), Rotation.from_matrix(delta[:3, :3]).as_quat().tolist())

    def gap(self, first, second, link=-1):
        """Safe AABB separation shortcut; otherwise native closest-point sign."""
        alo, ahi = np.asarray(self.p.getAABB(first, link), float)
        blo, bhi = np.asarray(self.p.getAABB(second, -1), float)
        separated = float(np.maximum(blo-ahi, alo-bhi).max())
        if separated > 0:
            return separated
        radius = float(self.constants['max_sweep_radius_m'])
        closest = self.p.getClosestPoints(first, second, radius, linkIndexA=link)
        if not closest:
            # A bounded search normally always returns a mesh triangle. Fail
            # rather than treating an unsupported concave query as free space.
            raise ValueError('Missing Bullet closest points for overlapping exact AABBs')
        return min(float(point[8]) for point in closest)

    def hand_gaps(self, name):
        from bullet_geometry import PARTS
        uid = self.table if name == 'table' else self.environment[name]
        return {part: self.gap(self.hand, uid, link) for link, part in PARTS.items()}

    def object_gap(self, name, delta):
        self.set_object_delta(delta)
        uid = self.table if name == 'table' else self.environment[name]
        return self.gap(self.object_proxy, uid)


def predict_native_stop(candidate, observed, completion, context, constants, oracle):
    """R1 exact hand/environment probe, retaining the original point-cloud band."""
    target = transform(candidate['T_world_grasp'])
    pre = target[:3, 3]-target[:3, 2]*float(constants['native_pregrasp_retreat_m'])
    diff = target[:3, 3]-pre
    count = int(np.linalg.norm(diff)/float(constants['native_eef_step_m']))
    if count < 1:
        raise ValueError('Native approach has no samples')
    band = float(constants['collision_tolerance_m'])
    groups = [('observed', np.asarray(observed, float)), ('completion', np.asarray(completion, float)),
              ('environment_points_world', np.asarray(context.get('environment_points_world', []), float).reshape(-1, 3))]
    steps, pre_gap = [], None
    names = ['table']+list(oracle.environment)
    for index in range(count+1):
        pose = target.copy()
        pose[:3, 3] = pre+diff*(index/count)
        oracle.native.set_hand(pose, .08)
        all_gaps, hits = [], []
        for name in names:
            for part, gap in oracle.hand_gaps(name).items():
                item = (gap, part, name)
                all_gaps.append(item)
                if gap <= 0:
                    hits.append(item)
            if name == 'table':
                table_gap = min(oracle.hand_gaps(name).values())
        if index == 0:
            pre_gap = table_gap
        for source, points in groups:
            if not len(points):
                continue
            for part, gaps in oracle.native.hand_point_gaps(points, band).items():
                gap = float(gaps.min())
                all_gaps.append((gap, part, source))
                if gap <= band:
                    hits.append((gap, part, source))
        gap, trigger, source = min(hits if hits else all_gaps)
        steps.append({'step': index, 'T_world_tcp': pose.tolist(), 'gap_m': gap,
                      'trigger': trigger, 'source': source, 'table_gap_m': table_gap,
                      'remaining_m': float(np.linalg.norm(target[:3, 3]-pose[:3, 3]))})
        if hits:
            break
    return {'T_world_stop': pose.tolist(), 'steps': steps, 'step': index,
            'remaining_m': steps[-1]['remaining_m'], 'trigger': trigger if hits else None,
            'source': source if hits else None, 'gap_m': gap,
            'pregrasp_blocked': bool(hits and index == 0), 'pregrasp_table_gap_m': pre_gap,
            'pregrasp_has_table_penetration': pre_gap < 0,
            'start_unreachable': pre_gap < -band, 'collision_shape_contract': oracle.metadata()}


def _interpolate(first, second, fraction):
    result = np.eye(4)
    result[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(np.stack(
        [first[:3, :3], second[:3, :3]])))(fraction).as_matrix()
    result[:3, 3] = (1-fraction)*first[:3, 3]+fraction*second[:3, 3]
    return result


def motion_query(grasp0, width, theta, context, constants, oracle, stop):
    """Native/closed/open/retreat paths with R9 exact contact windows."""
    from general_hull import prepare_hull, signed_hull_point_gaps
    grasp0 = transform(grasp0)
    objects = np.asarray(context['object_points_world'], float)
    candidate_hull = prepare_hull(objects)
    scene = np.asarray(context.get('environment_points_world', []), float).reshape(-1, 3)
    band, step, angle = (float(constants[k]) for k in
                         ('collision_tolerance_m', 'translation_step_m', 'angle_step_rad'))
    radius = float(constants['max_sweep_radius_m'])
    epsilon = float(constants['object_table_landing_numeric_epsilon_m'])
    descriptions = {g['name']: g for g in theta['environment']}
    reasons, components, reason_keys = [], {}, {}
    sample_index = 0
    hand_liftoff = None
    object_left_support = {'table': False, **{n: False for n, g in descriptions.items() if g.get('supports_object')}}
    active, hand_delta, hand = np.eye(4), np.eye(4), grasp0.copy()
    closed, settling, goal_result = True, None, None
    segments, sampled = [], []
    oracle.set_object(objects)

    def record(gap, actor, geometry, phase, forbidden=False):
        key = phase+'/'+actor+'/'+geometry
        current = components.get(key)
        if current is None or gap < current['clearance_m']:
            components[key] = {'clearance_m': float(gap), 'sample': sample_index,
                               'forbidden_contact': bool(forbidden)}
        if forbidden:
            reject_key = actor+'/'+geometry+'/'+phase
            if reject_key not in reason_keys:
                reason_keys[reject_key] = len(reasons)
                reasons.append({'reason': 'exact_environment_contact' if geometry != 'observed_environment'
                                else 'observed_environment_penetration', 'actor': actor,
                                'geometry': geometry, 'phase': phase,
                                'sample': sample_index, 'clearance_m': float(gap), 'count': 1})
            else:
                row = reasons[reason_keys[reject_key]]
                row['count'] += 1
                row['clearance_m'] = min(row['clearance_m'], float(gap))

    def hand_check(pose, opening, phase, native=False):
        nonlocal hand_liftoff
        oracle.native.set_hand(pose, opening)
        for name in ['table']+list(descriptions):
            if name != 'table' and 'hand' not in descriptions[name].get('applies_to', ['hand', 'object']):
                continue
            gaps = oracle.hand_gaps(name)
            if name == 'table' and not native and hand_liftoff is None and min(gaps.values()) > 0:
                hand_liftoff = sample_index
            for part, gap in gaps.items():
                forbidden = name != 'table' or (not native and hand_liftoff is not None)
                record(gap, 'hand/'+part, name, phase, forbidden and gap <= 0)
        if len(scene):
            parts = oracle.native.hand_point_gaps(scene, band)
            deep = sum(np.count_nonzero(v < -band) for v in parts.values())
            finite = np.concatenate([v[np.isfinite(v)] for v in parts.values()])
            if len(finite):
                record(float(finite.min()), 'hand', 'observed_environment', phase,
                       deep >= constants['collision_min_points'])

    def object_check(delta, phase, contact_stop=False, support_allowed=False):
        for name in ['table']+list(descriptions):
            if name != 'table' and 'object' not in descriptions[name].get('applies_to', ['hand', 'object']):
                continue
            gap = oracle.object_gap(name, delta)
            support = name in object_left_support
            if support and gap > epsilon:
                object_left_support[name] = True
            allowed = support and (support_allowed or not object_left_support[name]
                                   or (contact_stop and name == 'table'))
            threshold = -epsilon if contact_stop and name == 'table' else 0.
            record(gap, 'object', name, phase, not allowed and gap <= threshold)
        if len(scene):
            values = signed_hull_point_gaps(candidate_hull, delta, scene)
            record(float(values.min()), 'object', 'observed_environment', phase,
                   np.count_nonzero(values < -band) >= constants['collision_min_points'])

    def contact_event(delta):
        oracle.native.set_hand(delta @ grasp0, width)
        events = []
        for name in ['table']+list(descriptions):
            descriptor = descriptions.get(name, {'applies_to': ['hand', 'object']})
            if 'hand' in descriptor.get('applies_to', ['hand', 'object']):
                events.extend({'actor': 'hand', 'geometry': part+'/'+name, 'gap_m': gap,
                               'threshold_m': 0.} for part, gap in oracle.hand_gaps(name).items())
            if 'object' in descriptor.get('applies_to', ['hand', 'object']):
                events.append({'actor': 'object', 'geometry': name,
                    'gap_m': oracle.object_gap(name, delta), 'threshold_m': epsilon if name == 'table' else 0.})
        return min(events, key=lambda row: row['gap_m']-row['threshold_m'])

    for sample in stop['steps']:
        hand_check(sample['T_world_tcp'], .08, 'native_approach', native=True)
        sample_index += 1
    for opening in np.linspace(.08, 0., int(math.ceil(.08/band))+1)[1:]:
        hand_check(grasp0, float(opening), 'native_closure', native=True)
        sample_index += 1
    if stop['start_unreachable']:
        reasons.append({'reason': 'pregrasp_table_unreachable', 'clearance_m': stop['pregrasp_table_gap_m']})
    for index, segment in enumerate(theta['segments']):
        kind = segment['kind']
        detail = {'segment_index': index, 'kind': kind, 'deltas_world': []}
        if kind in ('free', 'contact_stop'):
            path = sample_keyframes([hand_delta]+[transform(d) for d in segment['deltas']], step, angle, radius)
            previous = hand_delta.copy()
            for delta in path:
                collision = None
                if kind == 'contact_stop' and closed:
                    event = contact_event(delta)
                    if event['gap_m'] <= event['threshold_m']:
                        initial = contact_event(previous)
                        fraction = 0. if initial['gap_m'] <= initial['threshold_m'] else float(brentq(
                            lambda f: (lambda e: e['gap_m']-e['threshold_m'])(
                                contact_event(_interpolate(previous, delta, f))), 0., 1.))
                        delta = _interpolate(previous, delta, fraction)
                        collision = contact_event(delta)
                        detail['predicted_stop'] = {'delta_world': delta.tolist(),
                            'T_world_tcp': (delta @ grasp0).tolist(), 'contact': collision,
                            'command_fraction': fraction}
                        if collision['actor'] == 'hand':
                            reasons.append({'reason': 'hand_placement_stop', 'contact': collision})
                hand = delta @ grasp0
                hand_check(hand, width if closed else .08, kind)
                if closed:
                    object_check(delta, kind, contact_stop=(kind == 'contact_stop'),
                                 support_allowed=bool(segment.get('allow_support_contact', False)))
                    active = delta
                hand_delta = delta
                sampled.append(delta.tolist())
                detail['deltas_world'].append(delta.tolist())
                sample_index += 1
                previous = delta
                if collision is not None:
                    break
        elif kind == 'open':
            for opening in np.linspace(width, .08, max(1, int(math.ceil((.08-width)/band)))+1)[1:]:
                hand_check(hand, float(opening), 'open')
                sample_index += 1
            closed = False
        elif kind == 'retreat':
            origin = hand.copy()
            for distance in np.linspace(0., segment['distance_m'], int(math.ceil(segment['distance_m']/step))+1):
                hand = origin.copy()
                hand[:3, 3] -= distance*origin[:3, 2]
                hand_check(hand, .08 if not closed else width, 'retreat')
                sample_index += 1
            hand_delta = hand @ invert(grasp0)
        elif kind == 'load_until_slip':
            hand_check(hand, width if closed else .08, 'load_hold')
            sample_index += 1
        detail['active_delta_world'] = active.tolist()
        segments.append(detail)
    if hand_liftoff is None and theta.get('native_lift', True):
        reasons.append({'reason': 'no_hand_table_liftoff'})
    if theta.get('goal'):
        goal = theta['goal']
        if not closed and goal.get('support_plane'):
            settling = predict_settle(context['common_points_world'], context['com_world'], active,
                                      goal['support_plane'])
            if not settling['stable']:
                reasons.append({'reason': 'settling_failed', 'status': settling['status']})
            else:
                start = active.copy()
                landed = translate(settling['landing_translation_world_m']) @ start
                path = sample_keyframes([start, landed], step, angle, radius)
                current = landed
                for roll in settling['roll_events']:
                    count = max(1, int(math.ceil(roll['angle_rad']/angle)),
                                int(math.ceil(radius*roll['angle_rad']/step)))
                    path.extend(rotate_about(roll['axis_world'], roll['pivot_world'], a) @ current
                                for a in np.linspace(0., roll['angle_rad'], count+1)[1:])
                    current = path[-1]
                oracle.set_object(context['common_points_world'])
                candidate_hull = prepare_hull(context['common_points_world'])
                for delta in path:
                    # Expected support is allowed only on the declared table;
                    # the annulus or original base remains a real obstacle.
                    object_check(delta, 'settling', contact_stop=True)
                    sample_index += 1
                active = transform(settling['settled_delta_world'])
        actual = active @ transform(context['object_pose0_world'])
        goal_result = evaluate_declared_goal(actual, apply(active, context['common_points_world']),
            goal, context['object_pose0_world'], support_contact=bool(settling and settling['stable']))
        if not goal_result['success']:
            reasons.append({'reason': 'declared_goal_unreachable', 'details': goal_result})
    # Reader-facing wall clearance excludes permitted native table/support
    # contacts. Per-component signed values remain in the explanation log.
    environment_minima = [row['clearance_m'] for key, row in components.items()
                          if key.split('/')[-1] != 'table' and '/hand/' in '/'+key]
    return {'feasible': not reasons, 'reasons': reasons, 'component_minima': components,
            'min_clearance_m': min(environment_minima) if environment_minima else None,
            'segments': segments, 'deltas_world': sampled, 'final_delta_world': active.tolist(),
            'settling': settling, 'goal_result': goal_result, 'liftoff_sample': hand_liftoff,
            'sample_count': sample_index, 'predicted_stop': stop,
            'collision_shape_contract': oracle.metadata(), 'physics_steps': 0}


def _capacity(geometry, constraint, context, constants):
    from general_load import solve_capacity, combined_friction
    dynamics = context['object_dynamics']
    coefficients = combined_friction(
        {'lateral': constants['finger_lateral_friction'], 'spinning': constants['finger_spinning_friction'],
         'rolling': constants['finger_rolling_friction']},
        {'lateral': dynamics['lateral_friction'], 'spinning': dynamics['spinning_friction'],
         'rolling': dynamics['rolling_friction']})
    com = np.asarray(context['com_world'], float)
    gravity = np.r_[[0., 0., -float(context['mass_known_kg'])*constants['gravity_m_s2']], [0., 0., 0.]]
    torque = np.asarray(constraint['torque_direction_world'], float)*float(constraint['reference_torque_Nm'])
    solved = solve_capacity(geometry['points_world'], geometry['normals_world'], geometry['jaw_ids'],
        gravity, np.r_[[0., 0., 0.], torque], constants['F_total_normal_N'], coefficients['mu'],
        coefficients['gamma_s'], coefficients['gamma_r'], com, cone_edges=constants['cone_edges'])
    solved.update(coefficients=coefficients, reference_torque_Nm=constraint['reference_torque_Nm'],
        torque_capacity_Nm=float(solved['rho'])*constraint['reference_torque_Nm'],
        unit_contract='rho is dimensionless; torque_capacity_Nm=rho*reference_torque_Nm',
        gravity_model=constraint.get('gravity_model'))
    return solved


def query_all(cache, arrays, theta, context, constants):
    """Complete original-order explanations; R26 stable feasible order and A fallback."""
    task = validate(theta)
    if not task:
        return {'selected_index': cache['A_index'], 'A_index': cache['A_index'],
                'records': cache['candidates'], 'empty_task_passthrough': True,
                'theta_locked': task, 'physics_steps': 0}
    from candidate_geometry import completed_object_points_world
    from general_contacts import contact_patch
    from general_exposure_contacts import all_contact_patch
    from general_exposure_geometry import query_exposure
    started = time.perf_counter()
    candidates = deepcopy(cache['candidates'])
    qualification = finalize_qualification(candidates, cache['A_index'])
    oracle = ExactGeometry(constants, task['environment'])
    records, queries, rho_by_index = [], {}, {}
    capacities = [c for c in task.get('constraints', []) if c['type'] == 'capacity']
    try:
        for candidate in candidates:
            index = candidate['index']
            row = {'index': index, 'proposal_id': candidate.get('proposal_id'),
                   'original_tier': candidate['tier'], 'original_stable_score': candidate['stable_score'],
                   'original_stable_score_hex': float(candidate['stable_score']).hex(),
                   'original_eligible': candidate['original_eligible'], 'task_feasible': None,
                   'rejection_reasons': [], 'rho': None, 'torque_capacity_Nm': None}
            if not candidate['original_eligible']:
                row['rejection_reasons'].append('original_qualification_failed')
            else:
                completion = completed_object_points_world(np.empty((0, 3)), candidate, arrays)
                objects = np.concatenate([np.asarray(context['observed_object_points_world']), completion])
                stop = predict_native_stop(candidate, context['observed_object_points_world'], completion,
                                           context, constants, oracle)
                patch = contact_patch(candidate, arrays, objects, stop, constants)
                query = motion_query(stop['T_world_stop'], patch['closed_width_m'], task,
                                     {**context, 'object_points_world': objects}, constants, oracle, stop)
                query['contact_geometry'] = patch
                row.update(task_feasible=query['feasible'], rejection_reasons=deepcopy(query['reasons']),
                           motion_feasible=query['feasible'], predicted_stop=stop,
                           min_clearance_m=query['min_clearance_m'], contact_patch=patch['diagnostics'],
                           goal_result=query['goal_result'])
                for constraint in task.get('constraints', []):
                    kind = constraint['type']
                    if kind == 'capacity':
                        solved = _capacity(patch, constraint, context, constants)
                        row.update(rho=solved['rho'], torque_capacity_Nm=solved['torque_capacity_Nm'],
                                   load_details=solved)
                        rho_by_index[index] = solved['rho']
                    elif kind == 'halfspace_free':
                        all_patch = all_contact_patch(candidate, arrays, objects, stop, constants)
                        oracle.native.set_hand(stop['T_world_stop'], all_patch['closed_width_m'])
                        exposed = query_exposure(context['common_points_world'], constraint['point_world'],
                            constraint['normal_world'], oracle.native, all_patch['points_world'], object_margin_m=0.)
                        if not all_patch['diagnostics']['both_jaws_with_patches']:
                            exposed['feasible'] = False
                            exposed['diag']['rejection_reasons'].append('missing_bilateral_contact_patch')
                        row['halfspace_result'] = exposed
                        query['all_contact_geometry'] = all_patch
                        row['task_feasible'] = bool(row['task_feasible'] and exposed['feasible'])
                        row['rejection_reasons'].extend(exposed['diag']['rejection_reasons'])
                queries[index] = query
            records.append(row)
        eligible_indices = [row['index'] for row in records if row['original_eligible']]
        locked = task
        demand_proof = None
        if capacities and eligible_indices:
            locked, demand_proof = lock_capacity_demand(task, rho_by_index, eligible_indices)
            demand = demand_proof['required_multiplier']
            for row in records:
                if row['original_eligible']:
                    row['load_feasible'] = bool(row['rho'] >= demand)
                    row['task_feasible'] = bool(row['task_feasible'] and row['load_feasible'])
                    row['required_multiplier'] = demand
                    row['required_torque_Nm'] = demand_proof['required_torque_Nm']
                    if not row['load_feasible']:
                        row['rejection_reasons'].append('load_capacity_below_requirement')
        ordered = sorted([row for row in records if row['original_eligible']],
                         key=lambda row: -float(row['original_stable_score']))
        if ordered and ordered[0]['index'] != cache['A_index']:
            raise ValueError('Native A changed under the detached qualification')
        feasible = [row for row in ordered if row['task_feasible']]
        for native_rank, row in enumerate(ordered, 1):
            row['original_stable_rank'] = native_rank
        for feasible_rank, row in enumerate(feasible, 1):
            row['task_rank'] = feasible_rank
        selected = feasible[0]['index'] if feasible else cache['A_index']
        return {'selected_index': selected, 'A_index': cache['A_index'],
                'order': [row['index'] for row in feasible], 'fallback': not feasible,
                'infeasible': not feasible, 'records': records, 'queries': queries,
                'theta_locked': locked, 'capacity_demand_lock': demand_proof,
                'physics_steps': 0, **qualification,
                'added_time_s': time.perf_counter()-started,
                'combination': 'native selected tier; declared constraints; original stable order; A fallback',
                'candidate_generation_changed': False, 'geometry_prediction_changed': False,
                'score_changed': False}
    finally:
        oracle.close()

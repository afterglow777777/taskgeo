"""T18 deterministic structured requests; no inference or dynamics calls.

The three display labels occur only in this scene/request constructor. Query
and execution dispatch on primitives, geometry and constraint types. Every
dimensional value is a declared fixture value, an estimated common-hull value,
or an inherited native constant; no physical outcome chooses a parameter.
"""
from copy import deepcopy
import math

import numpy as np
from scipy.spatial.transform import Rotation

from task_params import apply, invert, rotate_about, transform, translate


def annulus_geometry(center_world, inner_radius_m, wall_thickness_m,
                     height_m, constants, name='tall_cylinder'):
    """Closed exact execution mesh with inner polygon apothem == inner radius.

    Polygon resolution derives solely from the existing 1 degree/2 mm sweep
    discretization. Both simulator and static query consume these same vertices
    and triangles. It is never represented by a filled cylinder or an AABB.
    """
    inner, thick, height = map(float, (inner_radius_m, wall_thickness_m, height_m))
    if not np.isfinite([inner, thick, height]).all() or min(inner, thick, height) <= 0:
        raise ValueError('Positive finite annulus dimensions required')
    outer = inner + thick
    sides = max(3, int(math.ceil(2*math.pi/float(constants['angle_step_rad']))),
                int(math.ceil(2*math.pi*outer/float(constants['translation_step_m']))))
    angle = 2*math.pi*np.arange(sides)/sides
    # Circumscribed polygons retain the prescribed minimum opening exactly.
    secant = 1/math.cos(math.pi/sides)
    ring = np.column_stack((np.cos(angle), np.sin(angle)))
    vertices = []
    for z, radius in ((0., outer), (0., inner), (height, outer), (height, inner)):
        vertices.extend(np.column_stack((ring*radius*secant, np.full(sides, z))).tolist())
    triangles = []
    for a in range(sides):
        b = (a+1) % sides
        # Outer wall, inner wall, top rim and underside. Consistent outward
        # winding is also useful to Blender; collision uses the identical mesh.
        quads = [(a, b, 2*sides+b, 2*sides+a),
                 (sides+a, 3*sides+a, 3*sides+b, sides+b),
                 (2*sides+a, 2*sides+b, 3*sides+b, 3*sides+a),
                 (a, sides+a, sides+b, b)]
        for x, y, z, w in quads:
            triangles.extend([[x, y, z], [x, z, w]])
    pose = np.eye(4)
    pose[:3, 3] = np.asarray(center_world, float)
    return {'name': name, 'type': 'triangle_mesh', 'pose': pose.tolist(),
            'vertices_local': vertices, 'triangles': triangles,
            'collision_margin_m': 0., 'applies_to': ['hand', 'object'],
            'inner_radius_m': inner, 'outer_radius_m': outer,
            'wall_thickness_m': thick, 'height_m': height, 'polygon_sides': sides,
            'geometry_source': 'T1 inner diameter/height; inherited wall thickness and sweep resolution',
            'inner_boundary_definition': 'regular polygon apothem equals requested inner radius'}


def _initial_aabb(scene, context):
    supplied = scene.get('initial_object_aabb_world', scene.get('bodyaabb_world'))
    if supplied is None:
        points = np.asarray(context['common_points_world'], float)
        supplied = [points.min(axis=0), points.max(axis=0)]
    value = np.asarray(supplied, float)
    if value.shape != (2, 3) or not np.isfinite(value).all() or not np.all(value[1] > value[0]):
        raise ValueError('Declared initial object AABB required')
    points = np.asarray(context['common_points_world'], float)
    return np.minimum(value[0], points.min(axis=0)), np.maximum(value[1], points.max(axis=0))


def build_tasks(scene, context, constants):
    """Return three requests and scene descriptors, all fixed before execution.

    Required common context is general_sampler.build_context's output. Scene
    supplies base_geometry and optional initial_object_aabb_world,
    joint_pivot_world, upright_axis_world and explicit recipient_pose_world.
    Otherwise positions are derived once by R7's separating support plane.
    Extraction height is max(native 10 cm, tall-wall height), followed by a
    fixed rotation about the estimated COM and a fixed horizontal translation.
    Handover stays closed at the held goal; only insertion opens/retracts.
    """
    points = np.asarray(context['common_points_world'], float)
    com = np.asarray(context['com_world'], float)
    object0 = transform(context['object_pose0_world'])
    axis = np.asarray(scene.get('upright_axis_world', [0., 0., 1.]), float)
    axis /= np.linalg.norm(axis)
    if axis[2] < 0:
        axis = -axis
    height = float(scene.get('estimated_height_m', np.ptp(points @ axis)))
    # The enclosing radial diameter is appropriate for a circular opening;
    # it is an estimated width and is independent of the choice of grasp.
    radial = points-com-np.outer((points-com) @ axis, axis)
    width = float(scene.get('estimated_width_m', 2*np.linalg.norm(radial, axis=1).max()))
    if not np.isfinite([height, width]).all() or min(height, width) <= 0:
        raise ValueError('Positive common estimated dimensions required')
    finger = float(constants['slot_single_finger_thickness_m'])
    safety = float(constants['hand_max_radius_from_tcp_m']+constants['native_pregrasp_retreat_m'])
    table = float(constants['table_z_m'])
    low, high = _initial_aabb(scene, context)
    base = deepcopy(scene.get('base_geometry', scene.get('base_environment')))
    if not isinstance(base, dict):
        raise ValueError('Exact declared base_geometry descriptor required')
    base.setdefault('name', 'shallow_base')
    base['supports_object'] = True
    base.setdefault('applies_to', ['hand', 'object'])
    cylinder_height = 2*height/3
    inner_radius = (width+finger)/2
    thickness = float(constants['slot_wall_thickness_m'])
    shape_at_origin = annulus_geometry([0., 0., 0.], inner_radius, thickness, cylinder_height, constants)
    outer_support_radius = float(np.asarray(shape_at_origin['vertices_local'])[:, 0].max())
    cylinder_center = np.asarray(scene.get('insertion_center_world',
        [high[0]+safety+outer_support_radius, com[1], table]), float)
    cylinder_center[2] = table
    wall = annulus_geometry(cylinder_center, inner_radius, thickness, cylinder_height, constants)
    recipient_radius = finger/2
    recipient_length = height/2
    lift_distance = max(float(constants['lift_m']), cylinder_height)
    # The front endpoint, rather than the cylinder center, satisfies R7.
    recipient_front = np.asarray(scene.get('recipient_front_world',
        [com[0], high[1]+safety+recipient_radius, com[2]+lift_distance]), float)
    recipient_axis = np.array([0., 1., 0.])
    recipient_center = recipient_front+recipient_axis*recipient_length/2
    recipient_pose = np.eye(4)
    recipient_pose[:3, :3] = Rotation.from_euler('x', -math.pi/2).as_matrix()
    recipient_pose[:3, 3] = recipient_center
    recipient = {'name': 'recipient_access', 'type': 'cylinder',
                 'pose': recipient_pose.tolist(), 'radius_m': recipient_radius,
                 'height_m': recipient_length, 'collision_margin_m': 0.,
                 'applies_to': ['hand'], 'role': 'hand_exclusion',
                 'front_point_world': recipient_front.tolist(),
                 'axis_world': recipient_axis.tolist()}
    lever = float(np.linalg.norm(points-com, axis=1).max())
    reference_torque = float(context['mass_known_kg'])*float(constants['gravity_m_s2'])*lever
    if reference_torque <= 0:
        raise ValueError('Positive known-weight/common-radius torque reference required')
    pivot = np.asarray(scene.get('joint_pivot_world', [com[0], com[1], points[:, 2].min()]), float)
    twist_count = max(1, int(math.ceil((math.pi/2)/float(constants['angle_step_rad']))))
    twist_path = [rotate_about([0., 0., 1.], pivot, amount).tolist()
                  for amount in np.linspace(0., math.pi/2, twist_count+1)[1:]]
    twist = {'schema': 'general.theta.v1', 'frame': 'world',
        'segments': [{'kind': 'free', 'deltas': twist_path,
                      'grasp_check': False, 'allow_support_contact': True}],
        'environment': [base, recipient, wall], 'native_lift': False,
        'constraints': [
            {'type': 'capacity', 'torque_direction_world': [0., 0., 1.],
             'point_world': com.tolist(), 'reference_torque_Nm': reference_torque,
             'quantile': .5, 'required_multiplier': None, 'required_torque_Nm': None,
             'gravity_model': 'original soft-finger LP includes full free-object gravity; conservative with supporting revolute joint'},
            {'type': 'relative_rotation', 'axis_world': [0., 0., 1.],
             'pivot_world': pivot.tolist(), 'requested_angle_rad': math.pi/2,
             'min_angle_rad': math.radians(80.), 'max_relative_angle_rad': math.radians(10.),
             'resistance_Nm': None}]}
    lift = translate([0., 0., lift_distance])
    # Rigidly rotate the declared upright axis to +Y without an arbitrary yaw.
    cross = np.cross(axis, recipient_axis)
    cross /= np.linalg.norm(cross)
    angle = math.acos(float(np.clip(axis @ recipient_axis, -1., 1.)))
    horizontal = rotate_about(cross, com+lift[:3, 3], angle) @ lift
    horizontal_count = max(1, int(math.ceil(angle/float(constants['angle_step_rad']))))
    horizontal_path = [(rotate_about(cross, com+lift[:3, 3], amount) @ lift).tolist()
                       for amount in np.linspace(0., angle, horizontal_count+1)[1:]]
    top_distance = float(((points-com) @ axis).max())
    destination_com = recipient_front-recipient_axis*top_distance
    receiver_delta = translate(destination_com-apply(horizontal, com)) @ horizontal
    if 'recipient_pose_world' in scene:
        receiver_delta = transform(scene['recipient_pose_world']) @ invert(object0)
    handover = {'schema': 'general.theta.v1', 'frame': 'world', 'native_lift': True,
        'segments': [
            {'kind': 'free', 'deltas': [lift.tolist()], 'grasp_check': True},
            {'kind': 'free', 'deltas': horizontal_path},
            {'kind': 'free', 'deltas': [receiver_delta.tolist()]}],
        'environment': [base, recipient, wall],
        'goal': {'pose': (receiver_delta @ object0).tolist(),
                 'rotation_axes': [], 'angle_tolerances_rad': [],
                 'translation_axes': [], 'position_tolerances_m': [],
                 'orientation_tolerance_rad': math.radians(15.)},
        'constraints': [{'type': 'halfspace_free', 'attachment': 'object0',
                         'point_world': com.tolist(), 'normal_world': axis.tolist()}]}
    insertion_xy = np.array([cylinder_center[0]-com[0], cylinder_center[1]-com[1], 0.])
    above = translate(insertion_xy) @ lift
    landing = translate([0., 0., table-apply(above, points)[:, 2].min()]) @ above
    continuation = translate([0., 0., -float(constants['lift_m'])]) @ landing
    insertion = {'schema': 'general.theta.v1', 'frame': 'world', 'native_lift': True,
        'segments': [
            {'kind': 'free', 'deltas': [lift.tolist()], 'grasp_check': True},
            {'kind': 'free', 'deltas': [above.tolist()]},
            {'kind': 'contact_stop', 'deltas': [continuation.tolist()]},
            {'kind': 'open'},
            {'kind': 'retreat', 'distance_m': float(constants['native_pregrasp_retreat_m'])}],
        'environment': [base, recipient, wall], 'constraints': [],
        'goal': {'pose': (landing @ object0).tolist(), 'rotation_axes': [0, 1],
                 'angle_tolerances_rad': [math.radians(15.)]*2,
                 'translation_axes': [], 'position_tolerances_m': [],
                 'support_plane': {'point': [0., 0., table], 'normal': [0., 0., 1.]},
                 'region_cylinder': {'pose': translate(cylinder_center).tolist(),
                                     'radius_m': inner_radius, 'axes': [0, 1]}}}
    scene_geometry = {'base_geometry': base, 'recipient_geometry': recipient,
        'cylinder_geometry': wall, 'joint_pivot_world': pivot.tolist(),
        'upright_axis_world': axis.tolist(), 'estimated_height_m': height,
        'estimated_width_m': width, 'insertion_center_world': cylinder_center.tolist(),
        'recipient_front_world': recipient_front.tolist(), 'recipient_goal_com_world': destination_com.tolist(),
        'extraction_lift_m': lift_distance, 'known_torque_reference_Nm': reference_torque,
        'reference_lever_m': lever, 'R7_initial_union_aabb_world': [low.tolist(), high.tolist()],
        'R7_nearest_clearance_m': safety,
        'R7_annulus_actual_outer_support_radius_m': outer_support_radius,
        'query_geometry_source': 'common estimated hull; fixture dimensions separately declared',
        'params_use_physical_outcomes': False}
    return {'tasks': [{'id': 'twist_in_base', 'theta': twist},
                      {'id': 'hand_over', 'theta': handover},
                      {'id': 'insert_tall_cylinder', 'theta': insertion}],
            'scene_geometry': scene_geometry}


def lock_capacity_demand(theta, rho_by_index, eligible_indices):
    """R27 fixed q=.5 over all original eligible predictions, including vetoes."""
    value = deepcopy(theta)
    capacity = [c for c in value.get('constraints', []) if c['type'] == 'capacity']
    if not capacity:
        return value, None
    if len(capacity) != 1 or not eligible_indices:
        raise ValueError('One capacity requirement and a nonempty original tier required')
    constraint = capacity[0]
    values = np.array([rho_by_index[i] for i in eligible_indices], float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('Finite nonnegative predicted capacity required')
    try:
        demand = float(np.quantile(values, constraint['quantile'], method='linear'))
    except TypeError:
        demand = float(np.quantile(values, constraint['quantile'], interpolation='linear'))
    required_torque = demand*float(constraint['reference_torque_Nm'])
    constraint.update(required_multiplier=demand, required_torque_Nm=required_torque)
    for other in value['constraints']:
        if other['type'] == 'relative_rotation':
            other['resistance_Nm'] = required_torque
    proof = {'q': constraint['quantile'], 'quantile_method': 'linear',
             'eligible_indices': list(eligible_indices), 'pool_rho': values.tolist(),
             'required_multiplier': demand, 'reference_torque_Nm': constraint['reference_torque_Nm'],
             'required_torque_Nm': required_torque,
             'pool_torque_capacity_Nm': (values*constraint['reference_torque_Nm']).tolist(),
             'physical_execution_used': False,
             'unit_contract': 'rho dimensionless; torque capacity/r_median in N m = rho times reference_torque_Nm'}
    return value, proof

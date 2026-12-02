"""Specs of the two grippers that have been run: gripper_cheap (2026-11-07) and PGI-140-80 (2026-10-15).

Physical numbers are typed from the drawings; text fields were copied from the hand-written gripper.json
files so that derive_gripper_json reproduces them field by field (tests/test_derive.py).
"""
from .spec import GripperSpec

GRIPPER_CHEAP_TEXT = {'device': 'reBot B601-RS rectangular gripper fingers, improved design',
 'drawing': 'GRP-RS-RECT-01, dated 2026-11-06, schematic, not a machining drawing',
 'design_authorization': 'User supplied drawing and name gripper_cheap on 2026-11-07',
 'geometry_provenance': "Values transcribed from the drawing's core parameter table and verified against the "
                        '1:1 vector views. Stroke, mass, link6 offset and drive come from reBot public data. '
                        'Working opening, pad, finger, approach and friction are design values based on the '
                        'PGI 20x30 pad. Normal force and body outline are assumptions to be measured after '
                        'assembly.',
 'gripper_notes': {'operating_gap_note': "5-90 mm is the drawing's model working opening. stroke_mm=85 is "
                                         'the span of this interval, required by the generator schema. The '
                                         'mechanical total stroke is about 100 mm (50 mm per finger).',
                   'finger_proxy_note': 'Total x envelope 15 mm = 2 mm silicone pad + 13 mm finger body. '
                                        'Planner z [-45,+15] mm is the 60 mm straight finger, origin at the '
                                        'pad centre. finger_length_mm=45 is the generator positive-z '
                                        'endpoint, not the total length. The 4x4 outer tip chamfer and the '
                                        'R1 pad edge are ignored, which is conservative.',
                   'body_proxy_note': 'body_boxes_m are the two outline boxes from the drawing: 170x44x30 '
                                      'rail seat including the moving carriages (z -45..-75) and 80x60x55 '
                                      'motor box (z -75..-130). body_width/length/height are the bounding '
                                      'box of both. The body outline is marked as an assumption on the '
                                      'drawing.'},
 'physics_note': "mu=0.6 and 20 N/side are the drawing's model inputs. The drawing lists mu randomisation "
                 '0.4-0.9 for simulation; certificates use the nominal 0.6. The 20 N normal force is marked '
                 'as an assumption and must be measured after assembly.',
 'extra_sections': {'pad_material': {'name': 'silicone_2mm_on_finger_body',
                                     'note': 'Material name specifies fabrication; analytic certificates '
                                             'retain the frozen nominal elastic-contact model and do not '
                                             'certify silicone force or compliance.'},
                    'printed_pads': {'contact_width_mm': 20.0,
                                     'contact_length_mm': 30.0,
                                     'silicone_thickness_mm': 2.0,
                                     'finger_body_thickness_mm': 13.0,
                                     'total_thickness_per_side_mm': 15.0,
                                     'pad_front_edge_radius_mm': 1.0,
                                     'outer_tip_chamfer_mm': 4.0,
                                     'quantity_each': 2},
                    'deployment_notes': {'gripper_mass_kg': 0.8,
                                         'link6_to_gripper_seat_mm': 166.21,
                                         'gripper_seat_to_pad_centre_mm': 'to be measured',
                                         'drive': 'gear m1 16T with two racks',
                                         'mu_randomisation_range': [0.4, 0.9]}}}

PGI14080_TEXT = {'device': 'DH PGI-140-80 parallel gripper',
 'design_authorization': 'User accepted 20x30 mm contact, 2 mm TPU95A plus 3 mm PETG backing on 2026-10-15',
 'geometry_provenance': 'Official PGI/PGIA installation dimensions plus user-approved flat printed pads. '
                        'Original metal finger lengths and installed aperture need collaborator measurement. '
                        'Finger and body collision boxes are explicit conservative proxies, not factory CAD.',
 'gripper_notes': {'operating_gap_note': '5-70 mm is a conservative training/deployment operating interval, '
                                         'not the manufacturer maximum aperture. stroke_mm=65 is the span of '
                                         'this restricted operating interval required by the original '
                                         'generator schema. The device mechanical_total_stroke_mm remains '
                                         '80. Diagram 2/82 mm measurement surfaces are not fully identified; '
                                         'inward pad stacks consume 10 mm. Calibrate assembled actual gap '
                                         'before hardware execution.',
                   'finger_proxy_note': '15 mm total x envelope assumes 10 mm metal support plus the '
                                        'approved 5 mm pad stack; planner z [-45,+15] mm is a 60 mm '
                                        'supported straight-finger proxy. finger_length_mm=45 is generator '
                                        'positive-z endpoint, not total length. Replace collision envelope '
                                        'with measured metal fingers if it extends outside this proxy.'},
 'physics_note': '40 N/side and mu=0.4 are modeling assumptions. TPU compliance and command-percent-to-force '
                 'calibration are not measured.',
 'extra_sections': {'pad_material': {'name': 'TPU95A_on_PETG_print_design',
                                     'note': 'Material names specify fabrication; analytic certificates '
                                             'retain the frozen nominal elastic-contact model and do not '
                                             'certify printed material force/compliance.'},
                    'printed_pads': {'contact_width_mm': 20.0,
                                     'contact_length_mm': 30.0,
                                     'TPU95A_thickness_mm': 2.0,
                                     'PETG_backing_thickness_mm': 3.0,
                                     'total_thickness_per_side_mm': 5.0,
                                     'backing_edge_chamfer_mm': 0.5,
                                     'mounting': 'Bond backing onto supported existing metal fingers; pad '
                                                 'blanks have no unverified bolt pattern. Physical '
                                                 'attachment must be checked by collaborator.',
                                     'quantity_each': 2}}}

# Drawing GRP-RS-RECT-01 core table, typed separately (same values as gripper_cheap verify_params.py).
GRIPPER_CHEAP_DRAWING = dict(single_finger_stroke=50, total_stroke=100, min_open=5, max_open=90, pad_w=20, pad_d=30,
                             pad_t=2, finger_body=13, finger_total=15, z_lo=-45, z_hi=15, finger_w=20, approach=50,
                             mu=.6, force=20, body_box_sizes=[[170, 44, 30], [80, 60, 55]])


def gripper_cheap(with_text=True):
    return GripperSpec(
        name="gripper_cheap",
        min_gap_mm=5, max_gap_mm=90, mechanical_total_stroke_mm=100,
        pad_width_mm=20, pad_depth_mm=30,
        finger_thickness_mm=15, finger_width_mm=20, finger_length_mm=45,
        body_boxes_mm=[[[-85, -22, -75], [85, 22, -45]],      # rail seat with carriages, 170 x 44 x 30
                       [[-40, -30, -130], [40, 30, -75]]],    # motor box, 80 x 60 x 55
        approach_distance_mm=50,
        friction_coefficient=0.6, normal_force_per_finger_N=20, max_normal_force_per_finger_N=20,
        body_mass_kg=0.8,
        drawing_table=GRIPPER_CHEAP_DRAWING,
        **(GRIPPER_CHEAP_TEXT if with_text else {}))


def pgi14080(with_text=True):
    return GripperSpec(
        name="DH_PGI14080_flat20x30_TPU2_PETG3_design_v1", tag="pgi14080",
        min_gap_mm=5, max_gap_mm=70, mechanical_total_stroke_mm=80,
        pad_width_mm=20, pad_depth_mm=30,
        finger_thickness_mm=15, finger_width_mm=20, finger_length_mm=45,
        body_boxes_mm=[[[-48.5, -31, -131], [48.5, 31, -45]]],
        approach_distance_mm=50,
        friction_coefficient=0.4, normal_force_per_finger_N=40, max_normal_force_per_finger_N=140,
        body_mass_kg=1.0,
        **(PGI14080_TEXT if with_text else {}))

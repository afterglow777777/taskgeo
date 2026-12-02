"""Literal original v2.1 spring recipe plus identity validation, no tuned values."""
import numpy as np

PRESS_PROTOCOL = dict(
    schema="taskgeo_compliant_press_scene_v2", support_top_height_m=.12, tray_size_m=[.30, .30, .012],
    tray_mass_kg=.08, spring_damping_N_s_m=20., spring_max_force_N=100., lower_travel_m=-.06,
    upper_travel_m=0., acquire_duration_s=8., hold_duration_s=.5, feedback_gain_rule="constant_time_constant",
    feedback_gain_reference_m_s_N=.008, feedback_reference_stiffness_N_m=250.,
    maximum_feedback_speed_m_s=.006, maximum_press_stroke_m=.04,
    # Appendix B of VALIDATION_PLAN_V21: damping scales with k like the gain, so c/k and c*gain equal
    # the original demo (k = 250 N/m, c = 20 N s/m) for every object; job_for fills spring_damping_N_s_m.
    damping_rule="scale_with_stiffness", damping_reference_N_s_m=20.,
    upper_travel_rule="joint position 0 is the loaded equilibrium (drive target = (tray + object) g / k), so the upper limit sits at equilibrium",
    stiffness_rule="k = 2 m g / 0.025 m from the physics mass model (density 1000)")


def press_protocol_for(mass):
    """Spring-platform protocol of one object: k = 2mg/0.025 m; v2.1 damping c = 20 k / 250 (appendix B)."""
    p = dict(PRESS_PROTOCOL, source_mass_kg=mass, spring_stiffness_N_m=None if mass is None else 2 * mass * 9.81 / .025)
    if p.get("damping_rule") == "scale_with_stiffness" and p["spring_stiffness_N_m"]:
        p["spring_damping_N_s_m"] = (p["damping_reference_N_s_m"] * p["spring_stiffness_N_m"]
                                     / p["feedback_reference_stiffness_N_m"])
    return p



def validate_job_protocol(job, mass=None):
    expected = dict(physical_mu=.4, jaw_span=.002, approach_m=.05, approach_speed_m_s=.02, hold_s=.5)
    if job.get('task') != 'press' or any(not np.isclose(job[key], value, rtol=0, atol=1e-12) for key, value in expected.items()):
        raise ValueError('Press E must preserve B_press_down/jaw2mm/original timing and friction')
    if not np.allclose(job['declared_direction_world'], [0., 0., -1.], rtol=0, atol=1e-12):
        raise ValueError('Declared press direction must be WORLD down')
    actual = job['press_protocol']
    source_mass = float(actual['source_mass_kg'])
    if not np.isfinite(source_mass) or source_mass <= 0 or (mass is not None and not np.isclose(source_mass, mass, rtol=1e-12, atol=1e-15)):
        raise ValueError('Spring source mass must equal physical geometry mass')
    reference = press_protocol_for(source_mass)
    if set(actual) != set(reference):
        raise ValueError('Frozen press protocol keys changed')
    for key, value in reference.items():
        if isinstance(value, str):
            equal = actual[key] == value
        else:
            equal = np.allclose(actual[key], value, rtol=0, atol=1e-12)
        if not equal:
            raise ValueError('Frozen press protocol changed: '+key)
    return reference

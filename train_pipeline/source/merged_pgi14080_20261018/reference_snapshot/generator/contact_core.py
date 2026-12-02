"""Opt-in contact-first seed parameters for the P3 pilot.

The family is selected before the core primitive is built.  The protected
growth envelope is still provided by the nominated grasp in seed_template.
"""
import numpy as np


FAMILIES = ("flat", "slope", "thin_edge", "groove", "asymmetric")


def sample_contact_core(rng, index, A, B, C, e1, e2, gripper):
    family = FAMILIES[index % len(FAMILIES)]
    contact = {"family": family, "shear_y": 0.0, "shear_asym_y": 0.0}
    if family == "flat":
        e1 = float(rng.uniform(8.0, 12.0))
    elif family == "slope":
        e1 = float(rng.uniform(7.0, 11.0))
        contact["shear_y"] = float(rng.choice((-1, 1)) * rng.uniform(.035, .10))
    elif family == "thin_edge":
        e1 = float(rng.uniform(8.0, 12.0))
        C = min(C, float(rng.uniform(.16, .24) * gripper["pad_depth_mm"] / 1000))
    elif family == "groove":
        e1 = float(rng.uniform(8.0, 12.0))
        contact["groove_offset_m"] = float(rng.uniform(.26, .32) * gripper["pad_width_mm"] / 1000)
        contact["groove_width_m"] = float(rng.uniform(.12, .16) * gripper["pad_width_mm"] / 1000)
    elif family == "asymmetric":
        e1 = float(rng.uniform(7.0, 11.0))
        contact["shear_y"] = float(rng.choice((-1, 1)) * rng.uniform(.025, .045))
        contact["groove_offset_m"] = float(rng.uniform(.26, .32) * gripper["pad_width_mm"] / 1000)
        contact["groove_width_m"] = float(rng.uniform(.12, .16) * gripper["pad_width_mm"] / 1000)
    contact.update(A=A, B=B, C=C, e1=e1, e2=e2)
    return contact


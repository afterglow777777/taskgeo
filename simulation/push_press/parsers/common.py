"""Same local geometry, raw collision and global policy for all three methods."""
import numpy as np
from .contact_patch import contact_patch
from .global_geometry import global_push, global_press
from .ranking import decision

# 2026-10-15 (user): the push/press solver keeps exactly the grasp framework:
# local contact physics + collision + the frozen ranking. Object-level terms
# estimated from the observation (push tip, press CoP/equilibrium) are not part
# of that framework, so they are computed and recorded as diagnostics only.
LOCAL_ONLY = dict(margins={}, known=True, note="framework_local_only_global_is_diagnostic",
                  hard_margin_names=[], is_estimate=False)


def parse_candidate(query, raw_local, normals_local, geometry, raw_stop,
                    global_context, prediction=None):
    local = contact_patch(raw_local, geometry, prediction, normals_local)
    local_contact = local["contact_local"]
    contact = None if local_contact is None else np.asarray(local_contact)@query.rotation.T+query.tcp
    if query.task == "push":
        global_result = global_push(query, contact, global_context)
    elif query.task == "press":
        points = local["load_points_local"]@query.rotation.T+query.tcp
        normals = local["load_normals_local"]@query.rotation.T
        global_result = global_press(query, points, normals, global_context)
    else:
        raise ValueError("mode2 parsers accept push or press only")
    result = decision(local, LOCAL_ONLY, raw_stop, prediction)
    result.update(task=query.task, local=local, global_result=global_result, global_used_in_decision=False,
                  contact_world=None if contact is None else contact,
                  roll_or_yaw_deg=float(query.variant), method_input_mode=2)
    return result

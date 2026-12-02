"""Packaged push solver (2026-10-16, user-approved; separate from the frozen framework).

The frozen grasp ranking orders candidates by local contact quality only, and
toppling was the dominant push failure. A quasi-static push slides without
tipping when mu_s * h <= d_lead (h: contact height above the support, d_lead:
horizontal distance from the COM to the leading support edge along the push;
the same condition admits push tasks in evaluation/declaration.py). For one
object and one declared direction d_lead is fixed, so among the candidates
that pass the framework's local checks the lowest contact is the safest.

Applied identically to truth, TaskGeo and direct; each method uses its own
contact estimate (truth: complete geometry, TaskGeo: its predicted window,
direct: the raw window). It only reorders rankable candidates and never admits
a candidate the framework rejected; equal heights keep the frozen score order.
"""

RULE = "push_solver_lowest_contact_v1"


def contact_height(decision):
    contact = decision.get("contact_world")
    return float("inf") if contact is None else float(contact[2])


def order(rows):
    rankable = [i for i, row in enumerate(rows) if row["decision"]["rankable"]]
    return sorted(rankable, key=lambda i: (contact_height(rows[i]["decision"]), -rows[i]["decision"]["score"], i))

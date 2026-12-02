"""Pure helpers for restoring the frozen planner's qualification and order."""

import math


def index_for_proposal(records, proposal_id):
    """Map a native proposal ID to its local candidate-row index."""
    if proposal_id is None:
        return None
    matches = [record for record in records
               if record.get("proposal_id") == proposal_id]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one candidate for native proposal_id {proposal_id!r}; "
            f"found {len(matches)}"
        )
    return int(matches[0]["index"])


def finalize_qualification(records, A_index):
    """Mark only veto-passing candidates in A's selected final score tier.

    ``records`` must remain in the frozen planner's original candidate-row
    order. Python's stable sort then reproduces its score-descending order and
    proposal-order tie break.
    """
    by_index = {}
    for record in records:
        index = int(record["index"])
        if index in by_index:
            raise ValueError(f"Duplicate candidate index {index}")
        by_index[index] = record

    valid_records = [record for record in records if bool(record.get("valid"))]
    for record in valid_records:
        score = float(record["stable_score"])
        if not math.isfinite(score):
            raise ValueError(f"Candidate {record['index']} has non-finite final score")
        pregrasp = record.get("pregrasp")
        if (not isinstance(pregrasp, dict)
                or not isinstance(pregrasp.get("reject"), bool)):
            raise ValueError(f"Valid candidate {record['index']} lacks a native pregrasp result")
    native_order = [int(record["index"]) for record in sorted(
        valid_records, key=lambda record: -float(record["stable_score"]))]

    expected_A = next((int(record["index"]) for record in sorted(
        valid_records, key=lambda record: -float(record["stable_score"]))
                       if not record["pregrasp"]["reject"]), None)
    if expected_A != (None if A_index is None else int(A_index)):
        raise ValueError(f"A_index {A_index} disagrees with native score/veto walk; expected {expected_A}")

    if A_index is None:
        selected_tier = None
    else:
        selected = by_index.get(int(A_index))
        if selected is None:
            raise ValueError(f"A_index {A_index} is absent from candidate records")
        if not bool(selected.get("valid")):
            raise ValueError(f"A_index {A_index} is not a valid native candidate")
        selected_tier = selected.get("tier")
        if selected_tier is None:
            raise ValueError(f"A_index {A_index} has no final score tier")
        if selected["pregrasp"]["reject"]:
            raise ValueError(f"A_index {A_index} fails its native pregrasp result")

    for record in records:
        pregrasp = record.get("pregrasp")
        pregrasp_passed = (isinstance(pregrasp, dict)
                           and isinstance(pregrasp.get("reject"), bool)
                           and not pregrasp["reject"])
        record["original_eligible"] = bool(
            selected_tier is not None
            and bool(record.get("valid"))
            and record.get("tier") == selected_tier
            and pregrasp_passed
        )

    return {"a_selected_tier": selected_tier, "native_order": native_order}

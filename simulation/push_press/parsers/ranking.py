"""Frozen rich_contact decision structure with explicit known masks."""
import numpy as np

# Exact frozen rich_contact.MARGIN_SCALES and head order.
MARGIN_NAMES = ("mu", "support", "clearance", "load", "width")
MARGIN_SCALES = np.array([.4, 1., .002, 1., .01])
TIP_KNOWN_MASK = np.array([True, True, True, False, False])


def sigmoid_bottleneck(values):
    values = np.asarray(values, float)
    if not len(values):
        return .5, None
    if not np.isfinite(values).all():
        raise ValueError("finite known ranking quantities required")
    bottleneck = float(values.min())
    return float(1. / (1. + np.exp(-np.clip(bottleneck, -20., 20.)))), bottleneck


def learned_margins(prediction):
    known = np.asarray(prediction["margin_known"], bool)
    if known.shape != (5,) or np.any(known[3:]):
        raise ValueError("mode2 needs five heads with load/width unknown")
    raw = prediction["candidate_margin"]
    if raw is None:
        if known.any():
            raise ValueError("missing learned margins cannot have known entries")
        # Frozen inference does not encode a window with <= model.k points.
        # Keep the five entries unknown; never manufacture known zero targets.
        margins = np.full(5, np.nan)
    else:
        margins = np.asarray(raw, float)
        if margins.shape != (5,):
            raise ValueError("mode2 needs five margin entries")
    known = known & TIP_KNOWN_MASK
    if not np.isfinite(margins[known]).all():
        raise ValueError("known learned margins must be finite")
    return margins, known


def learned_factor(prediction=None):
    if prediction is None:
        return 1., None
    margins, known = learned_margins(prediction)
    return sigmoid_bottleneck(np.arcsinh(margins[known] / MARGIN_SCALES[known]))


def decision(local, global_result, raw_stop, prediction=None):
    """Only parser-computed known violations reject; predictions rank only."""
    computed = dict(local["margins"])
    computed.update(global_result["margins"])
    access = raw_stop.get("m_access")
    computed["clearance"] = None if access is None else float(access)
    local_hard=set(local["margins"])|{"clearance"}
    global_hard=set(global_result.get("hard_margin_names",()))
    negatives = [k for k, value in computed.items() if value is not None and float(value) < 0
                 and k in local_hard|global_hard]
    before_negatives=[k for k in negatives if k in local_hard]
    global_soft_negative=[k for k,value in global_result["margins"].items()
                          if value is not None and float(value)<0 and k not in global_hard]
    if raw_stop.get("status") in ("initial_penetration", "nontool_first"):
        negatives.insert(0, "collision")
        before_negatives.insert(0,"collision")
    scales = {"mu": .4, "support": 1., "clearance": .002,
              "tip": .001, "cop": .001, "equilibrium_friction": .1}
    physical_terms = [np.arcsinh(float(v) / scales[k]) for k, v in computed.items()
                      if v is not None and (k != "clearance" or raw_stop.get("other") in ("palm", "table"))]
    physical, pb = sigmoid_bottleneck(physical_terms)
    # One sigmoid bottleneck, exactly the frozen rich_contact score structure.
    # Unknown global evidence contributes asinh(0), hence a .5 factor when
    # other terms are nonnegative; it never becomes a rejection condition.
    global_factor = 1. if global_result.get("known") else .5
    learned, lb = learned_factor(prediction)
    terms=list(physical_terms)
    if prediction is not None:
        margins,known=learned_margins(prediction)
        terms.extend(np.arcsinh(margins[known]/MARGIN_SCALES[known]).tolist())
    if not global_result.get("known"):terms.append(0.)
    gate,bottleneck=sigmoid_bottleneck(terms)
    quality = float(local["geometric_quality"] * gate)
    before_terms=[np.arcsinh(float(v)/scales[k]) for k,v in computed.items()
                  if k in local_hard and v is not None
                  and (k!="clearance" or raw_stop.get("other") in ("palm","table"))]
    if prediction is not None:
        before_terms.extend(np.arcsinh(margins[known]/MARGIN_SCALES[known]).tolist())
    before_gate,_=sigmoid_bottleneck(before_terms)
    before_rankable=not before_negatives and raw_stop.get("s_tool") is not None
    return dict(rejected=bool(negatives), negative_computed=negatives,
                rankable=not negatives and raw_stop.get("s_tool") is not None,
                score=None if negatives or raw_stop.get("s_tool") is None else 3. + quality,
                geometric_quality=float(local["geometric_quality"]), physical_factor=physical,
                global_factor=global_factor, learned_factor=learned,
                margin_gate=gate, normalized_margin_bottleneck=bottleneck,
                computed_margins=computed, unknown=[k for k,v in computed.items() if v is None],
                physical_bottleneck=pb, learned_bottleneck=lb,
                learning_is_hard_gate=False, global_note=global_result.get("note"),
                global_hard_margin_names=sorted(global_hard),global_soft_negative=global_soft_negative,
                global_is_estimate=bool(global_result.get("is_estimate",True)),
                global_unknown=not bool(global_result.get("known")),
                rankable_before_global=before_rankable,
                score_before_global=None if not before_rankable else 3.+float(local["geometric_quality"])*before_gate,
                before_global_scope="analytic_diagnostic_of_same_candidate_not_execution_policy",
                scope="parser_candidate_ranking_not_physical_success")

"""Push parser: local support/friction plus observed tipping, with free yaw."""
from .common import parse_candidate


def parse(query, *args, **kwargs):
    if query.task != "push" or float(query.variant) != 0.:
        raise ValueError("push requires given horizontal direction and roll0")
    return parse_candidate(query, *args, **kwargs)

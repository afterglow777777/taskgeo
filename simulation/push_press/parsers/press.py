"""Press parser: same local front union plus frozen v22.1 equilibrium LP."""
from .common import parse_candidate


def parse(query, *args, **kwargs):
    if query.task != "press" or float(query.variant) not in (0., 90.):
        raise ValueError("press requires world-down with yaw0/90")
    return parse_candidate(query, *args, **kwargs)

"""Pluggable Reducer / Scorer hooks (pipeline stages 4 and 5).

Design note (important): stage-5 scoring is meant to be replaced by
`graspnet_criterion.py` -- a GraspNet-exact analytic scorer another agent is
writing in parallel -- WITHOUT editing this package. Two ways that module
can plug in once it exists (at the repo root, i.e.
`grasp_pipeline_20260921/graspnet_criterion.py`):

  1. Register itself: `graspnet_bench.hooks.SCORER_REGISTRY['graspnet_exact']
     = GraspNetExactScorer` (or call `register_scorer(...)`, below).
  2. No registration needed at all: pass
     `load_scorer("graspnet_criterion:GraspNetExactScorer")` (module:attr
     import spec) to `pipeline.run_pipeline(..., scorer=...)` -- this works
     the moment that file exists on `sys.path`, with zero changes here.

Everything in this file is a thin Protocol + a NOT-OFFICIAL placeholder
implementation so the rest of the pipeline (candidate proposal, framing,
NMS, dump, eval plumbing) can be exercised end-to-end today.
"""
from dataclasses import dataclass, field
import importlib
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class ScoreResult:
    """Return type of a Scorer call."""
    score: float          # higher = better, GraspNet convention (see frames.py)
    valid: bool           # False => grasp should be dropped before NMS/dump
    info: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Reducer(Protocol):
    """reduce(window_points, query) -> points

    `window_points` are the local-window points already cropped and
    expressed in OUR grasp frame (see frames.crop_local_window). `query` is
    a free-form dict the caller may use to pass the candidate Grasp,
    gripper params, etc. Must return an (M,3) array (M can differ from the
    input N -- that's the point of a *reducer*)."""

    def __call__(self, window_points: np.ndarray, query: Optional[dict]) -> np.ndarray:
        ...


@runtime_checkable
class Scorer(Protocol):
    """score(reduced_points, full_scene_points, grasp) -> ScoreResult"""

    def __call__(self, reduced_points: np.ndarray, full_scene_points: np.ndarray,
                 grasp: Any) -> ScoreResult:
        ...


class IdentityReducer:
    """Default reducer: passes the window through unchanged. This is the
    reducer the task spec asks for as the stage-4 default; our trained
    reducer (grasp_reducer.py / reducer_v2.py at the repo root, NOT imported
    here per the "don't edit/depend on existing modules" instruction) can be
    wrapped in the same call signature and passed to the pipeline instead."""

    def __call__(self, window_points: np.ndarray, query: Optional[dict] = None) -> np.ndarray:
        return np.asarray(window_points)


class PlaceholderAntipodalScorer:
    """*** NOT THE OFFICIAL GRASPNET CRITERION. ***

    A deliberately simple geometric placeholder so the pipeline can be
    exercised end-to-end (proposal -> crop -> reduce -> score -> NMS ->
    dump -> official eval) before `graspnet_criterion.py` (GraspNet-exact
    analytic scoring, force-closure/dexnet-style, built by another agent)
    is available. Expect near-random / low AP from this scorer -- that is
    expected and fine; it only exists to validate the plumbing.

    Heuristic: estimate a local normal on each side of the closing axis
    (x in our frame) from points near x=-width/2 and x=+width/2 within the
    cropped window, and score by how anti-parallel the two normals are and
    how well each aligns with the closing axis (a crude two-point
    antipodal/force-closure proxy, NOT a real quasi-static wrench analysis
    and NOT checked against friction cones or an object mesh/SDF like the
    real evaluator).
    """

    def __init__(self, contact_band: float = 0.006, min_points_per_side: int = 3):
        self.contact_band = contact_band
        self.min_points_per_side = min_points_per_side

    def __call__(self, reduced_points: np.ndarray, full_scene_points: np.ndarray,
                 grasp: Any) -> ScoreResult:
        pts = np.asarray(reduced_points).reshape(-1, 3)
        if pts.shape[0] < 2 * self.min_points_per_side:
            return ScoreResult(score=0.0, valid=False,
                                info={"reason": "too few points in window", "n": int(pts.shape[0])})

        half_w = grasp.width / 2.0
        band = self.contact_band
        left = pts[(pts[:, 0] > -half_w - band) & (pts[:, 0] < -half_w + band)]
        right = pts[(pts[:, 0] > half_w - band) & (pts[:, 0] < half_w + band)]
        if left.shape[0] < self.min_points_per_side or right.shape[0] < self.min_points_per_side:
            return ScoreResult(score=0.0, valid=False,
                                info={"reason": "no contact-band points on one/both sides",
                                      "n_left": int(left.shape[0]), "n_right": int(right.shape[0])})

        n_left = _local_normal(left)
        n_right = _local_normal(right)
        if n_left is None or n_right is None:
            return ScoreResult(score=0.0, valid=False, info={"reason": "degenerate normal fit"})

        # Orient each normal to point "inward" (toward the closing axis center).
        if n_left[0] < 0:
            n_left = -n_left
        if n_right[0] > 0:
            n_right = -n_right

        antiparallel = float(-np.dot(n_left, n_right))          # 1.0 = perfectly opposed
        closing_axis = np.array([1.0, 0.0, 0.0])
        align_left = float(abs(np.dot(n_left, closing_axis)))
        align_right = float(abs(np.dot(n_right, closing_axis)))
        raw = 0.5 * max(0.0, antiparallel) + 0.25 * align_left + 0.25 * align_right
        score = float(np.clip(raw, 0.0, 1.0))
        return ScoreResult(score=score, valid=score > 0.0,
                            info={"antiparallel": antiparallel,
                                  "align_left": align_left, "align_right": align_right,
                                  "n_left": int(left.shape[0]), "n_right": int(right.shape[0]),
                                  "NOT_OFFICIAL": True})


def _local_normal(points: np.ndarray):
    """Smallest-eigenvector normal of a small point patch via PCA."""
    if points.shape[0] < 3:
        return None
    centered = points - points.mean(axis=0, keepdims=True)
    cov = centered.T @ centered
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None
    normal = eigvecs[:, 0]  # smallest eigenvalue
    norm = np.linalg.norm(normal)
    if norm < 1e-12:
        return None
    return normal / norm


# ---------------------------------------------------------------------------
# Registries + loader (this is the "pluggable" part)
# ---------------------------------------------------------------------------

REDUCER_REGISTRY: Dict[str, Callable[..., Reducer]] = {
    "identity": IdentityReducer,
}

SCORER_REGISTRY: Dict[str, Callable[..., Scorer]] = {
    "placeholder_antipodal": PlaceholderAntipodalScorer,
}


def register_reducer(name: str, factory: Callable[..., Reducer]) -> None:
    REDUCER_REGISTRY[name] = factory


def register_scorer(name: str, factory: Callable[..., Scorer]) -> None:
    SCORER_REGISTRY[name] = factory


def _load_from_spec(spec: str, registry: Dict[str, Callable[..., Any]], **kwargs):
    """Resolve `spec` either as a registry key, or as an importable
    "module:attr" spec (dropped-in modules like graspnet_criterion.py need
    no registration -- they just need to be importable, e.g. present at the
    repo root alongside this package, or on PYTHONPATH)."""
    if spec in registry:
        factory = registry[spec]
        return factory(**kwargs) if kwargs else factory()
    if ":" in spec:
        module_name, attr = spec.split(":", 1)
        module = importlib.import_module(module_name)
        factory = getattr(module, attr)
        return factory(**kwargs) if kwargs else factory()
    raise KeyError(
        f"unknown spec {spec!r}: not in registry {list(registry)} and not a "
        f"'module:attr' import spec (e.g. 'graspnet_criterion:GraspNetExactScorer')"
    )


def load_reducer(spec: str = "identity", **kwargs) -> Reducer:
    return _load_from_spec(spec, REDUCER_REGISTRY, **kwargs)


def load_scorer(spec: str = "placeholder_antipodal", **kwargs) -> Scorer:
    return _load_from_spec(spec, SCORER_REGISTRY, **kwargs)

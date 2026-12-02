"""Ours candidate-only adapter for the free Panda benchmark runtime.

This adapter keeps the current NativePandaRich60c model and the frozen Demo's
camera-cloud clustering and score-band choice.  It deliberately has no arm,
IK, path-planning, collision-gate, environment, or AppLauncher dependency.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy import ndimage


DEMO_SHA256 = "b984032c4c014f1ca8b85cb703e6ca81c4b3059c9ff4656a441b664266b5a68d"
NATIVE_CHECKPOINT_SHA256 = "bf32e48eb5de06c3ce663f44b6007e31ec841bf27e7366d318d0e98114ee690c"
DEFAULT_SCORE_BAND = 0.15
DEFAULT_MAX_RANK = 60
CURRENT_CLUSTER_REGION = ((0.36, 0.66), (-0.15, 0.15))


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _workspace_root() -> Path:
    # .../<workspace>/free_panda_benchmark_20261024/runtime/free_hand_planner.py
    return Path(__file__).resolve().parents[2]


def _frozen_demo_path() -> Path:
    return (_workspace_root() / "legacy_isaac_reproduction_20261023" /
            "reference/RobotManipulationSuite-main/scripts/taskgeo_grasp_demo.py")


def _load_frozen_cluster_helpers():
    """AST-load only the frozen perception clustering functions, never the app."""
    source_path = _frozen_demo_path()
    if _file_sha256(source_path) != DEMO_SHA256:
        raise RuntimeError("frozen TaskGeo Demo source SHA mismatch")
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    region = None
    find_node = None
    pile_node = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "CLUSTER_REGION"
                for target in node.targets):
            region = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "find_clusters":
            find_node = deepcopy(node)
        if isinstance(node, ast.ClassDef) and node.name == "Demo":
            pile_node = next((deepcopy(item) for item in node.body
                              if isinstance(item, ast.FunctionDef) and
                              item.name == "pile_clusters"), None)
    if region is None or find_node is None or pile_node is None:
        raise RuntimeError("frozen Demo lacks expected cluster helper definitions")

    find_module = ast.fix_missing_locations(ast.Module(body=[find_node], type_ignores=[]))
    find_scope = {"np": np, "ndimage": ndimage, "CLUSTER_REGION": region}
    exec(compile(find_module, str(source_path), "exec"), find_scope)
    helper_class = ast.ClassDef(name="_PileHelper", bases=[], keywords=[],
                                body=[pile_node], decorator_list=[])
    pile_module = ast.fix_missing_locations(ast.Module(body=[helper_class], type_ignores=[]))
    pile_scope = {"np": np, "ndimage": ndimage}
    exec(compile(pile_module, str(source_path), "exec"), pile_scope)
    # The paired runtime overrides the old Demo's wider region before planning.
    # Keep that current benchmark region while reusing the frozen cluster code.
    find_scope["find_clusters"].__globals__["CLUSTER_REGION"] = CURRENT_CLUSTER_REGION
    return find_scope["find_clusters"], pile_scope["_PileHelper"]().pile_clusters


@dataclass(frozen=True)
class Candidate:
    """One candidate plus metadata; to_contract_dict returns exactly RPC fields."""

    root_from_pgi: np.ndarray
    width_m: float
    score: float
    source_rank: int
    cluster_id: int
    proposal_id: int | None
    panda_width_eligible: bool
    native_record: dict[str, Any]

    def to_contract_dict(self) -> dict[str, Any]:
        return {"R": self.root_from_pgi[:3, :3].tolist(),
                "t": self.root_from_pgi[:3, 3].tolist(),
                "width": self.width_m, "score": self.score}

    def metadata_dict(self, candidate_index: int) -> dict[str, Any]:
        return dict(candidate_index=int(candidate_index),
                    root_from_pgi=self.root_from_pgi.tolist(),
                    source_rank=self.source_rank, cluster_id=self.cluster_id,
                    proposal_id=self.proposal_id,
                    panda_width_eligible=self.panda_width_eligible,
                    native_record=self.native_record)


@dataclass
class ProposalBatch:
    # Each candidate has exactly the keys accepted by planners.contract.
    candidates: list[dict[str, Any]]
    candidate_metadata: list[dict[str, Any]]
    recommended_index: int | None
    info: dict[str, Any]

    @property
    def recommended(self) -> dict[str, Any] | None:
        return None if self.recommended_index is None else self.candidates[self.recommended_index]


class OursCandidateSource:
    """Run the current Panda-calibrated NativePandaRich60c proposal path.

    ``model_dir`` must point at the existing NativePandaRich60c service bundle;
    ``device`` is passed to its source-locked loader.  No PGI checkpoint loader
    is used.  ``clutter`` selects the frozen Demo's pile-cluster splitting rule.
    """

    def __init__(self, model_dir: str | Path, device: str,
                 *, table_crop: bool = False, clutter: bool = False,
                 score_band: float = DEFAULT_SCORE_BAND,
                 max_rank: int = DEFAULT_MAX_RANK):
        if not np.isfinite(score_band) or score_band < 0:
            raise ValueError("score_band must be finite and nonnegative")
        if isinstance(max_rank, bool) or not isinstance(max_rank, int) or max_rank < 1:
            raise ValueError("max_rank must be a positive integer")
        self.score_band = float(score_band)
        self.max_rank = int(max_rank)
        self.clutter = bool(clutter)
        self.table_crop = bool(table_crop)
        self.find_clusters, self.pile_clusters = _load_frozen_cluster_helpers()

        root = _workspace_root()
        compat = root / "legacy_isaac_reproduction_20261023" / "compat"
        if not compat.is_dir():
            raise FileNotFoundError(f"source-locked Panda compatibility directory missing: {compat}")
        if str(compat) not in sys.path:
            sys.path.insert(0, str(compat))
        from panda_hand import PandaContactFrame
        from elfin_panda_model import NativePandaModel

        assets = compat / "assets/panda_urdf"
        geometry = PandaContactFrame.from_assets(
            assets / "hand.urdf", assets / "meshes/collision/hand.obj",
            assets / "meshes/collision/finger.obj")
        self.model = NativePandaModel(Path(model_dir), device, geometry,
                                      table_crop=self.table_crop)
        identity = getattr(self.model, "identity", {})
        if identity.get("checkpoint_sha256") != NATIVE_CHECKPOINT_SHA256:
            raise RuntimeError("Ours candidate adapter requires the pinned NativePandaRich60c checkpoint")
        self.identity = dict(
            model_identity=identity,
            model_dir=str(Path(model_dir).resolve()),
            expected_checkpoint_sha256=NATIVE_CHECKPOINT_SHA256,
            demo_source_sha256=DEMO_SHA256,
            score_band=self.score_band,
            max_rank=self.max_rank,
            table_crop=self.table_crop,
            clutter=self.clutter,
            panda_asset_paths=dict(hand_urdf=str((assets / "hand.urdf").resolve()),
                                   collision_hand=str((assets / "meshes/collision/hand.obj").resolve()),
                                   collision_finger=str((assets / "meshes/collision/finger.obj").resolve())),
            panda_asset_sha256=dict(hand_urdf=_file_sha256(assets / "hand.urdf"),
                                    collision_hand=_file_sha256(assets / "meshes/collision/hand.obj"),
                                    collision_finger=_file_sha256(assets / "meshes/collision/finger.obj")),
            cluster_region=CURRENT_CLUSTER_REGION,
            candidate_frame="root_from_pgi; Panda-calibrated contact frame; closing axis +x",
            selection_policy="frozen_demo_score_band_centroid_first_cluster_without_arm_or_ik",
        )

    @staticmethod
    def _observation_fields(observation):
        def field(name):
            if isinstance(observation, dict):
                return observation[name]
            return getattr(observation, name)

        points = np.asarray(field("points_world_m"))
        T_world_camera = np.asarray(field("world_from_camera"), dtype=np.float64)
        rgb = np.asarray(field("rgb_uint8"))
        depth = np.asarray(field("depth_m"))
        K = np.asarray(field("K"), dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 3 or
                points.dtype not in (np.dtype(np.float32), np.dtype(np.float64)) or
                not np.isfinite(points).all() or
                T_world_camera.shape != (4, 4) or not np.isfinite(T_world_camera).all() or
                not np.allclose(T_world_camera[3], [0, 0, 0, 1], atol=1e-8) or
                rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or
                depth.shape != (480, 640) or depth.dtype != np.float32 or
                not np.isfinite(depth).all() or K.shape != (3, 3) or not np.isfinite(K).all()):
            raise ValueError("observation requires validated DEX RGB/depth/K, world points and world_from_camera")
        R = T_world_camera[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6) or abs(np.linalg.det(R) - 1.) > 1e-6:
            raise ValueError("observation camera rotation is not rigid")
        identities = {}
        for name, value in (("rgb_uint8", rgb), ("depth_m", depth), ("K", K),
                            ("points_world_m", points), ("world_from_camera", T_world_camera)):
            array = np.ascontiguousarray(value)
            identities[name] = dict(shape=list(array.shape), dtype=array.dtype.str,
                                    sha256=sha256(array.tobytes()).hexdigest())
        return points, (R.copy(), T_world_camera[:3, 3].copy()), identities

    @staticmethod
    def _seed_receipt(rng_or_seed):
        if rng_or_seed is None:
            return None, "not_supplied"
        if isinstance(rng_or_seed, (int, np.integer)) and not isinstance(rng_or_seed, bool):
            return int(rng_or_seed), "integer_recorded_not_consumed"
        if isinstance(rng_or_seed, np.random.Generator):
            # Do not draw or mutate the shared generator; native Ours does not
            # consume a separate proposal RNG in the frozen observe path.
            return None, "generator_not_consumed"
        raise TypeError("rng_or_seed must be an integer, numpy Generator, or None")

    def propose(self, observation, rng_or_seed=None, table_z=None, *, clutter=None,
                early_stop_for_force=False) -> ProposalBatch:
        """Return all current native rows and the old score-band recommendation.

        ``table_z`` is the paired scene's already-recorded table estimate.  The
        passed RNG/seed is audit metadata only and is never consumed or used to
        alter model inputs.  No IK, arm/path planner, or execution gate is run.
        """
        if table_z is None or not np.isfinite(table_z):
            raise ValueError("finite table_z from the paired runtime is required")
        if type(early_stop_for_force) is not bool:
            raise TypeError("early_stop_for_force must be bool")
        points, camera, observation_identity = self._observation_fields(observation)
        seed_value, seed_policy = self._seed_receipt(rng_or_seed)
        use_pile_clusters = self.clutter if clutter is None else bool(clutter)
        clusters = self.find_clusters(points, float(table_z))
        if use_pile_clusters:
            clusters = self.pile_clusters(clusters, float(table_z))

        candidate_objects: list[Candidate] = []
        cluster_records = []
        recommended = None
        selected_cluster_id = None
        for cluster_id, cluster in enumerate(clusters):
            result, rows, origin, cropped_points, camera_table = self.model.plan(
                points, camera, float(table_z), np.asarray(cluster["centroid"]))
            # Preserve every cached native ranked row for the common aperture
            # filter. The old Demo's recommendation considers only Panda-width
            # eligible rows returned separately as `rows`.
            native_ranked = result.get("ranked_candidates", [])
            raw_by_rank = {int(item["model_rank"]): item for item in native_ranked}
            width_eligible_ranks = {int(row["rank"]) for row in rows}
            cluster_native = []
            for native_record in native_ranked:
                local_T = np.asarray(native_record["T_world_grasp"], dtype=np.float64)
                if local_T.shape != (4, 4) or not np.isfinite(local_T).all():
                    raise RuntimeError("native Ours ranked row has malformed pose")
                root_T = local_T.copy()
                root_T[:3, 3] += np.asarray(origin, dtype=np.float64)
                candidate = Candidate(
                    root_from_pgi=root_T,
                    width_m=float(native_record["width_m"]),
                    score=float(native_record["score"]),
                    source_rank=int(native_record["model_rank"]),
                    cluster_id=cluster_id,
                    proposal_id=(int(native_record["proposal_id"])
                                 if native_record.get("proposal_id") is not None else None),
                    panda_width_eligible=int(native_record["model_rank"]) in width_eligible_ranks,
                    native_record=dict(native_record),
                )
                if not np.isfinite(candidate.width_m) or candidate.width_m <= 0 or not np.isfinite(candidate.score):
                    raise RuntimeError("native Ours candidate has non-finite width or score")
                candidate_objects.append(candidate)
                cluster_native.append(candidate)

            cluster_candidates = []
            for row in rows:
                rank = int(row["rank"])
                native_record = raw_by_rank.get(rank)
                if native_record is None:
                    raise RuntimeError("eligible Ours row lacks its cached native ranked record")
                # Reuse the root pose built from the native row, keeping the
                # exact cached rank/pose mapping checked by NativePandaModel.
                candidate = next(item for item in cluster_native if item.source_rank == rank)
                cluster_candidates.append(candidate)

            # Reproduce the frozen first-cluster / score-band / visible-centroid
            # policy while removing only arm reachability. Every candidate is
            # retained above, including candidates outside the recommendation band.
            cluster_choice = None
            ranked = sorted(cluster_candidates, key=lambda item: item.source_rank)
            if ranked:
                top_score = ranked[0].score
                visible_centroid = np.asarray(cluster["points"])[:, :2].mean(axis=0)
                band_rows = []
                for candidate in ranked[:self.max_rank]:
                    if band_rows and candidate.score < top_score - self.score_band:
                        break
                    distance = float(np.linalg.norm(candidate.root_from_pgi[:2, 3] - visible_centroid))
                    band_rows.append((distance, candidate))
                if band_rows:
                    cluster_choice = min(band_rows, key=lambda item: item[0])[1]
                    if recommended is None:
                        recommended = cluster_choice
                        selected_cluster_id = cluster_id

            diagnostics = result.get("diagnostics", {})
            cluster_records.append(dict(
                cluster_id=cluster_id,
                centroid_root_xy=np.asarray(cluster["centroid"], dtype=float).tolist(),
                visible_centroid_root_xy=np.asarray(cluster["points"])[:, :2].mean(axis=0).tolist(),
                top_m=float(cluster["top"]),
                observed_point_count=int(cluster["n"]),
                input_point_count=int(len(cropped_points)),
                native_candidate_count=len(cluster_native),
                panda_width_eligible_count=len(cluster_candidates),
                native_no_grasp=bool(result.get("no_grasp", False)),
                native_reason=result.get("reason"),
                native_diagnostics=diagnostics,
                recommended_rank=None if cluster_choice is None else cluster_choice.source_rank,
                camera_table=np.asarray(camera_table, dtype=float).tolist(),
            ))
            if early_stop_for_force and any(
                    CURRENT_CLUSTER_REGION[0][0] <= candidate.root_from_pgi[0, 3] <= CURRENT_CLUSTER_REGION[0][1]
                    and CURRENT_CLUSTER_REGION[1][0] <= candidate.root_from_pgi[1, 3] <= CURRENT_CLUSTER_REGION[1][1]
                    for candidate in ranked[:self.max_rank]):
                # In the force executor, a valid Panda-width pose in the XY
                # workspace cannot be rejected by any later common path,
                # tabletop-clearance or convex gate. Later clusters therefore
                # cannot affect which cluster the executor selects.
                break

        candidate_metadata = [candidate.metadata_dict(i)
                              for i, candidate in enumerate(candidate_objects)]
        contract_candidates = [candidate.to_contract_dict() for candidate in candidate_objects]
        recommended_index = None
        if recommended is not None:
            recommended_index = next(i for i, candidate in enumerate(candidate_objects)
                                     if candidate is recommended)
        info = dict(
            source="NativePandaRich60c",
            observation_request_id=(observation.get("request_id") if isinstance(observation, dict)
                                    else getattr(observation, "request_id", None)),
            scene_id=(observation.get("scene_id") if isinstance(observation, dict)
                      else getattr(observation, "scene_id", None)),
            observation_index=(observation.get("observation_index") if isinstance(observation, dict)
                               else getattr(observation, "observation_index", None)),
            proposal_seed=seed_value,
            proposal_rng_policy=seed_policy,
            table_z_m=float(table_z),
            use_pile_clusters=use_pile_clusters,
            observed_point_count=int(len(points)),
            cluster_count=len(clusters),
            candidate_count=len(candidate_objects),
            selected_cluster_id=selected_cluster_id,
            recommended_candidate_index=recommended_index,
            recommended_source_rank=None if recommended is None else recommended.source_rank,
            candidate_metadata=candidate_metadata,
            observation_identity=observation_identity,
            candidate_frame="root_from_pgi; Panda-calibrated contact frame",
            native_model_identity=self.identity,
            clusters=cluster_records,
            arm_ik_invoked=False,
            execution_collision_gate_invoked=False,
        )
        return ProposalBatch(candidates=contract_candidates,
                             candidate_metadata=candidate_metadata,
                             recommended_index=recommended_index, info=info)

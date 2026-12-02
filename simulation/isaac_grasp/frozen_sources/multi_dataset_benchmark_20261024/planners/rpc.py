"""Local authenticated RPC transport for isolated single-method workers.

Use ``multiprocessing.connection`` only on loopback.  A worker gets one model
environment; it receives one common depth/cloud observation and returns
verified Panda contact-patch candidates.  Any remote error is raised by the
client and is never represented as an empty candidate list.
"""

from __future__ import annotations

from multiprocessing.connection import Client, Listener
import time
import traceback
from typing import Any, Callable

import numpy as np

from contract import METHODS, Observation, SCHEMA, json_sha256, validate_candidates


class RemotePlanningError(RuntimeError):
    pass


def _body_sha(message: dict[str, Any], field: str) -> str:
    return json_sha256({k: v for k, v in message.items() if k != field})


def _identity_body(method: str, identity: dict[str, Any]) -> dict[str, Any]:
    body = dict(identity)
    inherited_sha = body.pop("identity_sha256", None)
    if inherited_sha is not None:
        body["native_identity_sha256"] = inherited_sha
    body.update(schema=SCHEMA, ok=True, method=method)
    body["identity_sha256"] = json_sha256(body)
    return body


class PlannerClient:
    """Persistent identity-aware client; a connection is opened per call."""

    def __init__(self, method: str, address: tuple[str, int], authkey: bytes):
        if method not in METHODS or method == "ours":
            raise ValueError("RPC worker method must be one of the seven external planners")
        if not isinstance(address, tuple) or len(address) != 2 or address[0] not in ("127.0.0.1", "localhost"):
            raise ValueError("planner workers must bind to loopback")
        if not isinstance(authkey, bytes) or not authkey:
            raise ValueError("nonempty per-run RPC authkey required")
        self.method, self.address, self.authkey = method, address, authkey
        identity = self._request({"schema": SCHEMA, "cmd": "ping", "method": method})
        if identity.get("ok") is not True or identity.get("method") != method:
            raise RemotePlanningError("planner identity ping failed or method differs")
        if identity.get("schema") != SCHEMA:
            raise RemotePlanningError("planner identity schema differs")
        if _body_sha(identity, "identity_sha256") != identity.get("identity_sha256"):
            raise RemotePlanningError("planner identity digest mismatch")
        self.identity = identity
        self.identity_sha256 = identity["identity_sha256"]

    def _request(self, request: dict[str, Any]) -> dict[str, Any]:
        connection = Client(self.address, authkey=self.authkey)
        try:
            connection.send(request)
            response = connection.recv()
        finally:
            connection.close()
        if not isinstance(response, dict):
            raise RemotePlanningError("planner returned a non-dictionary RPC message")
        if response.get("ok") is not True:
            raise RemotePlanningError(
                f"{response.get('error_type', 'RemotePlanningError')}: {response.get('error', 'unspecified worker error')}"
            )
        return response

    def infer(self, observation: Observation, method: str | None = None) -> dict[str, Any]:
        if not isinstance(observation, Observation):
            raise TypeError("infer requires a validated Observation")
        if method is not None and method != self.method:
            raise ValueError("requested method differs from the bound RPC worker")
        if observation.world_from_model is None:
            raise ValueError("world_from_model must be explicit for this benchmark RPC")
        request = {"schema": SCHEMA, "cmd": "plan", "method": self.method,
                   "request_id": observation.request_id, "scene_id": observation.scene_id,
                   "observation_index": observation.observation_index, "seed": observation.seed,
                   "rgb_uint8": observation.rgb_uint8, "depth_m": observation.depth_m, "points_world_m": observation.points_world_m,
                   "K": observation.K, "world_from_camera": observation.world_from_camera,
                   "world_from_model": observation.world_from_model}
        response = self._request(request)
        if response.get("schema") != SCHEMA or response.get("method") != self.method:
            raise RemotePlanningError("planner response schema/method mismatch")
        if response.get("request_id") != observation.request_id:
            raise RemotePlanningError("planner response request_id mismatch")
        if response.get("identity_sha256") != self.identity_sha256:
            raise RemotePlanningError("planner model identity changed during run")
        if response.get("input_identity") != observation.input_identity():
            raise RemotePlanningError("worker reports different input array identity")
        if _body_sha(response, "response_sha256") != response.get("response_sha256"):
            raise RemotePlanningError("planner response digest mismatch")
        normalized = validate_candidates(self.method, observation.request_id,
                                         response.get("candidates"), frame=response.get("frame"))
        if response.get("rotation_projection") is None:
            raise RemotePlanningError("planner response omitted rotation projection diagnostics")
        normalized["identity_sha256"] = self.identity_sha256
        normalized["native_metadata"] = response.get("native_metadata", {})
        normalized["candidate_filter_counts"] = response.get("candidate_filter_counts", {})
        normalized["rotation_projection"] = response["rotation_projection"]
        return normalized

    def shutdown(self) -> None:
        response = self._request({"schema": SCHEMA, "cmd": "shutdown", "method": self.method,
                                  "request_id": "client_shutdown"})
        if response.get("stopped") is not True:
            raise RemotePlanningError("planner worker did not acknowledge shutdown")


def serve_worker(method: str, address: tuple[str, int], authkey: bytes,
                 handler: Callable[[Observation], tuple[list[dict[str, Any]], dict[str, Any]]],
                 identity: dict[str, Any], *, error_log: str | None = None) -> None:
    """Serve one loaded model. ``handler`` returns candidates and timing/diagnostics."""
    if method not in METHODS or method == "ours":
        raise ValueError("RPC server method must be one of the seven external planners")
    if address[0] not in ("127.0.0.1", "localhost"):
        raise ValueError("planner worker must listen on loopback")
    if not isinstance(authkey, bytes) or not authkey:
        raise ValueError("nonempty per-run RPC authkey required")
    identity_body = _identity_body(method, identity)
    listener = Listener(address, authkey=authkey)
    try:
        while True:
            connection = listener.accept()
            try:
                request = connection.recv()
                command = request.get("cmd") if isinstance(request, dict) else None
                if command == "shutdown":
                    if request.get("schema") != SCHEMA or request.get("method") != method:
                        raise ValueError("invalid planner shutdown")
                    connection.send({"schema": SCHEMA, "ok": True, "method": method,
                                     "request_id": request.get("request_id"), "stopped": True})
                    break
                if command == "ping":
                    if request.get("schema") != SCHEMA or request.get("method") != method:
                        raise ValueError("invalid planner ping")
                    connection.send(identity_body)
                elif command == "plan":
                    started = time.perf_counter()
                    try:
                        obs = Observation.from_message({k: v for k, v in request.items()
                                                        if k not in ("cmd", "method")})
                        if request.get("method") != method or obs.world_from_model is None:
                            raise ValueError("method/workspace transform missing or mismatched")
                        candidates, native_metadata = handler(obs)
                        normalized = validate_candidates(method, obs.request_id, candidates)
                        body = {"schema": SCHEMA, "ok": True, "method": method,
                                "request_id": obs.request_id, "frame": normalized["frame"],
                                "candidates": normalized["candidates"],
                                "candidate_filter_counts": normalized["candidate_filter_counts"],
                                "rotation_projection": normalized["rotation_projection"],
                                "input_identity": obs.input_identity(),
                                "identity_sha256": identity_body["identity_sha256"],
                                "native_metadata": native_metadata,
                                "rpc_wall_s": time.perf_counter() - started}
                        body["response_sha256"] = json_sha256(body)
                        connection.send(body)
                    except Exception as exc:
                        error = {"schema": SCHEMA, "ok": False, "method": method,
                                 "request_id": request.get("request_id"),
                                 "error_type": type(exc).__name__, "error": str(exc),
                                 "traceback": traceback.format_exc()}
                        if error_log:
                            with open(error_log, "a", encoding="utf-8") as stream:
                                stream.write(error["traceback"] + "\n")
                        connection.send(error)
                else:
                    connection.send({"schema": SCHEMA, "ok": False, "method": method,
                                     "error_type": "ValueError", "error": "unknown RPC command"})
            finally:
                connection.close()
    finally:
        listener.close()


def planner_factory(demo: Any, method: str, *, address: tuple[str, int] | None = None,
                    authkey: bytes | None = None) -> Any:
    """Return the existing Ours entrypoint or a bound external-planner client.

    Ours deliberately remains on the old ``demo.observe_and_plan(names, tag)``
    parser path.  For every baseline, the return value is ``PlannerClient`` and
    callers invoke ``.infer(observation, method)``.  This avoids fabricating an
    observation for Ours or silently switching its algorithm.
    """
    if method not in METHODS:
        raise ValueError(f"unknown planner method: {method}")
    if method == "ours":
        callback = getattr(demo, "observe_and_plan", None)
        if not callable(callback):
            raise TypeError("Ours requires the original demo.observe_and_plan callback")
        return callback
    if address is None or authkey is None:
        raise ValueError("external planners require an explicit RPC address and authkey")
    return PlannerClient(method, address, authkey)

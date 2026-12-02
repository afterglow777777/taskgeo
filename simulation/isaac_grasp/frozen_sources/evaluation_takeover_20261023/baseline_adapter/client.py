"""Thin frozen-observation client for one independently hosted native method."""

import os as _artifact_os
_ARTIFACT_ROOT = _artifact_os.path.abspath(_artifact_os.environ.get("TASKGEO_ISAAC_ARTIFACT_ROOT", "artifacts"))
import importlib.util
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np


IPC_PROTOCOL = Path(f"{_ARTIFACT_ROOT}/taskgeo_r_mainline_20261005_01a101bd/formal/ipc_protocol.py")
IPC_PROTOCOL_SHA256 = "c6e40608a3eeb71f7e35f427afa98bcdc69408f92446620071f0df70b0018e14"


def _json_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _array_identity(array):
    value = np.asarray(array)
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}


def _payload_sha256(raw_arrays, size, seed, request_id):
    return _json_sha256({"raw_arrays": raw_arrays, "size": float(size),
                         "seed": int(seed), "request_id": request_id})


def _authkey():
    h = hashlib.sha256(IPC_PROTOCOL.read_bytes()).hexdigest()
    if h != IPC_PROTOCOL_SHA256:
        raise ValueError("frozen IPC protocol SHA256 mismatch")
    spec = importlib.util.spec_from_file_location("frozen_ipc_protocol_client", IPC_PROTOCOL)
    if spec is None or spec.loader is None:
        raise FileNotFoundError("frozen IPC protocol is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key = module.AUTHKEY
    if not isinstance(key, bytes) or not key:
        raise TypeError("frozen IPC protocol AUTHKEY is invalid")
    return key


class NativeBaselineClient:
    def __init__(self, method, port, expected_weight_sha256=None):
        self.method = method
        self.port = int(port)
        self._key = _authkey()
        self.identity = self._request({"cmd": "ping"})
        if not self.identity.get("ok") or self.identity.get("method") != method:
            raise RuntimeError("native baseline ping identity mismatch")
        identity_body = {key: value for key, value in self.identity.items()
                         if key not in ("ok", "identity_sha256")}
        if _json_sha256(identity_body) != self.identity.get("identity_sha256"):
            raise RuntimeError("native baseline full identity SHA256 mismatch")
        self.identity_sha256 = self.identity["identity_sha256"]
        self.metadata = self.identity
        if expected_weight_sha256 is not None:
            found = {entry["sha256"] for entry in self.identity["checkpoint"].values()}
            if expected_weight_sha256 not in found:
                raise RuntimeError("native baseline checkpoint SHA256 mismatch")

    def _request(self, message):
        connection = Client(("localhost", self.port), authkey=self._key)
        try:
            connection.send(message)
            response = connection.recv()
        finally:
            connection.close()
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def plan(self, *, depth, points, K, camera_extrinsic, size, seed, request_id):
        response = self._request({"cmd": "plan", "depth": depth, "points": points,
                                  "K": K, "camera_extrinsic": camera_extrinsic,
                                  "size": size, "seed": seed, "request_id": request_id})
        if response.get("method") != self.method or response.get("request_id") != request_id:
            raise RuntimeError("native baseline response identity mismatch")
        if response.get("identity_sha256") != self.identity["identity_sha256"]:
            raise RuntimeError("native baseline service identity changed")
        raw_arrays = {name: _array_identity(value) for name, value in
                      (("depth", depth), ("points", points), ("K", K),
                       ("camera_extrinsic", camera_extrinsic))}
        if response.get("request_raw_array_hashes") != raw_arrays:
            raise RuntimeError("native baseline input array hash mismatch")
        if response.get("request_payload_sha256") != _payload_sha256(raw_arrays, size, seed, request_id):
            raise RuntimeError("native baseline request payload SHA256 mismatch")
        body = {key: value for key, value in response.items() if key != "response_sha256"}
        if _json_sha256(body) != response.get("response_sha256"):
            raise RuntimeError("native baseline response SHA256 mismatch")
        return response

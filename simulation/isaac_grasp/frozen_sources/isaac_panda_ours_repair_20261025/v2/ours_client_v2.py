"""Client for ours_service_v2.  Transport failures raise ServiceUnavailable (retryable)."""
from __future__ import annotations

from multiprocessing.connection import Client

SCHEMA = "ours_v2_service_rpc_v1"


class ServiceUnavailable(RuntimeError):
    """The resident Ours service could not be reached: episode is retried, not scored."""


class ServiceError(RuntimeError):
    """The service ran and raised: a genuine method/interface error."""


class OursClient:
    def __init__(self, port: int, authkey: bytes):
        self.address = ("127.0.0.1", int(port))
        self.authkey = authkey
        answer = self._request(dict(cmd="ping"))
        if answer.get("schema") != SCHEMA:
            raise ServiceError("Ours service schema mismatch")
        self.identity = answer["identity"]

    def _request(self, request):
        try:
            conn = Client(self.address, authkey=self.authkey)
        except (OSError, EOFError, ConnectionError) as exc:
            raise ServiceUnavailable(f"connect {self.address}: {exc}") from exc
        try:
            conn.send(request)
            answer = conn.recv()
        except (OSError, EOFError, ConnectionError) as exc:
            raise ServiceUnavailable(f"transport {self.address}: {exc}") from exc
        finally:
            conn.close()
        if not isinstance(answer, dict) or answer.get("ok") is not True:
            raise ServiceError(f"{answer.get('error_type')}: {answer.get('error')}\n{answer.get('traceback', '')}")
        return answer

    def plan(self, **request):
        return self._request(dict(request, cmd="plan"))

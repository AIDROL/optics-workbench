"""Versioned file jobs and the formal HTTP job client for pre-hardware services."""
from hashlib import sha256
import http.client
import json
import re
import subprocess
import sys
from urllib.parse import urlparse

_JOB_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_UNKNOWN_HTTP = frozenset({502, 503, 504})

from .settings import PROJECT, ROOT
from .sim_io import read_bytes, read_json

HTTP_API_VERSION = "optics-job/v1"

JOB_VERSION = "optics-prehardware-job/v1"
BLOB_LIMIT = 3 * 256_000 + 4096
STAGES = {"vision", "controller", "sim", "execution"}


def digest(raw):
    return sha256(raw).hexdigest()


def job_identity(job, raw):
    return {"version": JOB_VERSION, "job_id": job["job_id"], "stage": job["stage"],
            "request_sha256": digest(raw)}


class FileTeamServices:
    """Service commands are supplied by trusted installation code, never by run input."""

    def __init__(self, commands=None):
        commands = commands or {}
        if commands.keys() - STAGES:
            raise ValueError("Unknown pre-hardware service")
        self.commands = dict(commands)

    def invoke(self, stage, path, payload, *, files=(), timeout=40):
        from .team_artifacts import atomic, encode

        inputs = {name: digest(read_bytes(path / name, limit=BLOB_LIMIT)) for name in files}
        job = {"version": JOB_VERSION, "job_id": f"{path.parents[1].name}:{path.name}",
               "stage": stage, "payload": payload, "files": inputs}
        raw = encode(job)
        request = path / "service-request.json"
        if request.exists():
            if read_bytes(request) != raw:
                raise ValueError("Service attempt request changed")
        else:
            atomic(request, raw)
        answer = path / "service-response.json"
        if not answer.exists():
            python = PROJECT / ".venv-mujoco/bin/python" if stage in {"vision", "sim"} else sys.executable
            command = self.commands.get(stage, (str(python), "-E", "-s", "-m", "optics_graph.team_service_worker"))
            proc = subprocess.run([*command, str(path.resolve())], cwd=ROOT, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin"}, timeout=timeout)
            if proc.returncode != 0:
                raise ValueError(f"{stage} service exited with code {proc.returncode}")
        response = read_json(answer)
        identity = job_identity(job, raw)
        if (not isinstance(response, dict) or set(response) != {*identity, "result"}
                or any(response[key] != value for key, value in identity.items())
                or not isinstance(response["result"], dict)):
            raise ValueError("Service response does not match this request")
        if read_bytes(request) != raw:
            raise ValueError("Service changed the request file")
        if any(digest(read_bytes(path / name, limit=BLOB_LIMIT)) != sha for name, sha in inputs.items()):
            raise ValueError("Service changed an input artifact")
        return response["result"]


class IdempotencyConflictError(ValueError):
    """Same idempotency key was sent with a different body. Do not retry."""


class ServiceIdentityError(ValueError):
    """The service version, frame, calibration, or robot model does not match."""


class ExecutionUnknownError(Exception):
    def __init__(self, message="POST /v1/jobs outcome is unknown"):
        super().__init__(message)
        self.status = "unknown"


def idempotency_key_for(payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(raw).hexdigest()


class HttpTeamServices:
    """One HTTP attempt per dispatch. A 409 or an unknown POST is never resent."""

    def __init__(self, base_url, *, robot_model_id, calibration_id, frame_id,
                 api_version=HTTP_API_VERSION, timeout=5.0):
        self.base_url = base_url.rstrip("/")
        self.expected = {
            "api_version": api_version,
            "robot_model_id": robot_model_id,
            "calibration_id": calibration_id,
            "frame_id": frame_id,
        }
        self.timeout = timeout

    def healthz(self):
        status, body = self._request("GET", "/healthz")
        if status != 200 or not isinstance(body, dict) or body.get("ok") is not True:
            raise ServiceIdentityError("healthz rejected")
        return body

    def version(self):
        status, body = self._request("GET", "/version")
        if status != 200 or not isinstance(body, dict):
            raise ServiceIdentityError("version rejected")
        return body

    def submit_job(self, payload, idempotency_key):
        if not isinstance(idempotency_key, str) or not idempotency_key:
            raise ValueError("idempotency_key is required")
        self._check_identity()
        body = dict(payload)
        if "idempotency_key" in body and body["idempotency_key"] != idempotency_key:
            raise IdempotencyConflictError("idempotency key header and payload disagree")
        body["idempotency_key"] = idempotency_key
        status, response = self._request(
            "POST", "/v1/jobs", body, {"Idempotency-Key": idempotency_key}, unknown_on_transport_error=True)
        if status == 409:
            raise IdempotencyConflictError("idempotency key was reused with a different body")
        if status in _UNKNOWN_HTTP:
            raise ExecutionUnknownError("POST /v1/jobs outcome is unknown")
        if status in (200, 201, 202) and isinstance(response, dict) and response.get("status") == "unknown":
            raise ExecutionUnknownError("POST /v1/jobs outcome is unknown")
        if status not in (200, 201, 202) or not isinstance(response, dict):
            raise ServiceIdentityError(f"job create rejected with status {status}")
        return response

    def job_status(self, job_id):
        self._require_job_id(job_id)
        status, body = self._request("GET", f"/v1/jobs/{job_id}")
        if status != 200 or not isinstance(body, dict):
            raise ServiceIdentityError(f"job status rejected with status {status}")
        return body

    def cancel_job(self, job_id):
        self._require_job_id(job_id)
        status, body = self._request("POST", f"/v1/jobs/{job_id}/cancel", {})
        if status != 200 or not isinstance(body, dict):
            raise ServiceIdentityError(f"job cancel rejected with status {status}")
        return body

    def _check_identity(self):
        self.healthz()
        remote = self.version()
        for key, expected in self.expected.items():
            if remote.get(key) != expected:
                raise ServiceIdentityError(f"{key} does not match the bound service")

    def _require_job_id(self, job_id):
        if not isinstance(job_id, str) or _JOB_ID.fullmatch(job_id) is None:
            raise ValueError("job_id must match [A-Za-z0-9._-]+")

    def _request(self, method, path, payload=None, headers=None, *, unknown_on_transport_error=False):
        parsed = urlparse(self.base_url)
        if (parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
            raise ServiceIdentityError("base_url must be http://host or http://host:port with no path, query, or fragment")
        port = parsed.port if parsed.port is not None else 80
        outbound = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            outbound["Content-Type"] = "application/json"
        if headers:
            outbound.update(headers)
        connection = http.client.HTTPConnection(parsed.hostname, port, timeout=self.timeout)
        try:
            connection.request(method, path, body=body, headers=outbound)
            response = connection.getresponse()
            raw = response.read()
            status = response.status
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            if unknown_on_transport_error:
                raise ExecutionUnknownError("POST /v1/jobs outcome is unknown") from exc
            raise ServiceIdentityError("job service request failed before dispatch") from exc
        finally:
            connection.close()
        if not raw:
            return status, {}
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError) as exc:
            if unknown_on_transport_error:
                raise ExecutionUnknownError("POST /v1/jobs outcome is unknown") from exc
            raise ServiceIdentityError("job service returned non-JSON") from exc
        return status, decoded

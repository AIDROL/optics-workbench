"""Loopback proof of the formal HTTP job client."""

import json
import socket
import threading
import time
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from optics_graph.algorithm_sim import CALIBRATION_ID, ROBOT_MODEL_ID
from optics_graph.team_services import (
    ExecutionUnknownError,
    HttpTeamServices,
    IdempotencyConflictError,
    ServiceIdentityError,
    idempotency_key_for,
)

VERSION = {
    "api_version": "optics-job/v1",
    "robot_model_id": ROBOT_MODEL_ID,
    "calibration_id": CALIBRATION_ID,
    "frame_id": "optical_table",
}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/healthz":
            self._json(200, {"ok": True})
            return
        if self.path == "/version":
            self._json(200, self.server.version)
            return
        if self.path.startswith("/v1/jobs/"):
            job_id = self.path.split("/")[3]
            job = self.server.jobs.get(job_id)
            if job is None:
                self._json(404, {"error": "missing"})
                return
            self._json(200, job)
            return
        self._json(404, {"error": "missing"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if self.path == "/v1/jobs":
            self.server.dispatches += 1
            if self.server.delay_s:
                time.sleep(self.server.delay_s)
            if self.server.force_status:
                self._json(self.server.force_status, {"status": "unknown" if self.server.force_status in (502, 503, 504) else "error"})
                return
            if self.server.drop:
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            payload = json.loads(raw.decode("utf-8"))
            key = self.headers.get("Idempotency-Key")
            if key != payload.get("idempotency_key"):
                self._json(400, {"error": "key"})
                return
            digest = sha256(raw).hexdigest()
            previous = self.server.keys.get(key)
            if previous is None:
                job_id = f"job-{len(self.server.jobs) + 1}"
                job = {"job_id": job_id, "status": "succeeded", "motions_sent": 0, "idempotency_key": key}
                self.server.jobs[job_id] = job
                self.server.keys[key] = (digest, job_id)
                self._json(201, job)
                return
            if previous[0] != digest:
                self._json(409, {"error": "conflict"})
                return
            self._json(200, self.server.jobs[previous[1]])
            return
        if self.path.startswith("/v1/jobs/") and self.path.endswith("/cancel"):
            job_id = self.path.split("/")[3]
            job = self.server.jobs.get(job_id)
            if job is None:
                self._json(404, {"error": "missing"})
                return
            job = dict(job, status="cancelled")
            self.server.jobs[job_id] = job
            self._json(200, job)
            return
        self._json(404, {"error": "missing"})

    def _json(self, status, body):
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.version = dict(VERSION)
    httpd.jobs = {}
    httpd.keys = {}
    httpd.dispatches = 0
    httpd.delay_s = 0
    httpd.drop = False
    httpd.force_status = None
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd
    finally:
        httpd.shutdown()
        thread.join(timeout=2)
        httpd.server_close()


def _client(httpd, **version):
    identity = dict(VERSION)
    identity.update(version)
    port = httpd.server_address[1]
    return HttpTeamServices(
        f"http://127.0.0.1:{port}",
        robot_model_id=identity["robot_model_id"],
        calibration_id=identity["calibration_id"],
        frame_id=identity["frame_id"],
        api_version=identity["api_version"],
        timeout=0.3,
    )


def test_happy_path_replay_conflict_and_cancel(server):
    client = _client(server)
    payload = {"task": "dry-run", "plan_sha256": "ab" * 32}
    key = idempotency_key_for(payload)
    created = client.submit_job(payload, key)
    assert created["status"] == "succeeded" and created["motions_sent"] == 0
    assert client.job_status(created["job_id"])["job_id"] == created["job_id"]
    replay = client.submit_job(payload, key)
    assert replay["job_id"] == created["job_id"]
    assert len(server.jobs) == 1
    with pytest.raises(IdempotencyConflictError):
        client.submit_job({**payload, "task": "other"}, key)
    assert isinstance(IdempotencyConflictError("x"), ValueError)
    cancelled = client.cancel_job(created["job_id"])
    assert cancelled["status"] == "cancelled"
    assert client.job_status(created["job_id"])["status"] == "cancelled"


def test_version_or_calibration_mismatch_does_not_dispatch(server):
    client = _client(server, calibration_id="other-calib")
    with pytest.raises(ServiceIdentityError):
        client.submit_job({"task": "dry-run"}, "key-1")
    assert server.dispatches == 0


def test_dropped_connection_and_gateway_timeout_are_unknown_once(server):
    server.drop = True
    client = _client(server)
    with pytest.raises(ExecutionUnknownError) as dropped:
        client.submit_job({"task": "dry-run"}, "key-drop")
    assert dropped.value.status == "unknown" and server.dispatches == 1
    server.drop = False
    server.force_status = 504
    with pytest.raises(ExecutionUnknownError) as timed:
        client.submit_job({"task": "dry-run"}, "key-504")
    assert timed.value.status == "unknown" and server.dispatches == 2


def test_malformed_job_id_and_base_url_are_rejected(server):
    client = _client(server)
    for job_id in ("../secret", "a/b", "has space", "id?x=1"):
        with pytest.raises(ValueError):
            client.job_status(job_id)
        with pytest.raises(ValueError):
            client.cancel_job(job_id)
    assert server.dispatches == 0
    with pytest.raises(ServiceIdentityError):
        HttpTeamServices(
            "http://127.0.0.1:9/v1",
            robot_model_id=ROBOT_MODEL_ID,
            calibration_id=CALIBRATION_ID,
            frame_id="optical_table",
        ).healthz()
    bare = HttpTeamServices(
        "http://127.0.0.1",
        robot_model_id=ROBOT_MODEL_ID,
        calibration_id=CALIBRATION_ID,
        frame_id="optical_table",
        timeout=0.2,
    )
    with pytest.raises(ServiceIdentityError) as caught:
        bare.healthz()
    assert "path, query, or fragment" not in str(caught.value)


def test_timeout_after_post_is_unknown_and_is_not_resent(server):
    server.delay_s = 1.0
    client = _client(server)
    with pytest.raises(ExecutionUnknownError) as caught:
        client.submit_job({"task": "dry-run"}, "key-timeout")
    assert caught.value.status == "unknown"
    assert server.dispatches == 1

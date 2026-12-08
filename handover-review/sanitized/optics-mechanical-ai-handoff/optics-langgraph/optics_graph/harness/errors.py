"""Structured harness failures. Tool results stay JSON; they do not raise past the gateway."""

from __future__ import annotations

from ..algorithm_sim import SOURCE


class HarnessError(Exception):
    def __init__(self, code: str, message: str, *, state=None, **details):
        super().__init__(message)
        self.code = code
        self.message = message
        self.state = state
        self.details = details

    def to_dict(self) -> dict:
        body = {
            "ok": False,
            "code": self.code,
            "message": self.message,
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }
        body.update(self.details)
        return body

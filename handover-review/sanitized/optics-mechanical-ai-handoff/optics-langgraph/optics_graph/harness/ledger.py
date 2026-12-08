"""Durable immutable ledger for one harness run.

Storage is ``<data_dir>/harness-runs/<run_id>/``. It is not a LangGraph run
directory and it is never written under the loopback server's ``data/`` tree by the
server entrypoint (that directory is refused before a ledger is opened).
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

from ..sim_io import read_bytes, read_json
from ..team_artifacts import atomic, digest, encode
from .errors import HarnessError

RUN_ID_RE = re.compile(r"[0-9a-f]{32}")
FILE_LIMIT = 8_000_000


def contains(outer: Path, inner: Path) -> bool:
    """True when ``inner`` is ``outer`` or lies below it, including macOS case folding."""
    outer, inner = Path(outer).resolve(), Path(inner).resolve()
    for candidate in (inner, *inner.parents):
        try:
            if candidate.exists() and outer.exists() and os.path.samefile(candidate, outer):
                return True
        except OSError:
            continue
    folded_outer = [part.casefold() for part in outer.parts]
    folded_inner = [part.casefold() for part in inner.parts]
    return folded_inner[:len(folded_outer)] == folded_outer


def check_run_id(run_id) -> str:
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise HarnessError("RUN_ID_REJECTED", "run_id must be exactly 32 lowercase hex characters")
    return run_id


def assert_isolated(data_dir: Path, panel: Path) -> Path:
    data = Path(data_dir).resolve()
    panel = Path(panel).resolve()
    if contains(panel, data) or contains(data, panel):
        raise HarnessError(
            "DATA_DIR_REJECTED",
            "refusing to use the loopback server's data directory (or one inside or containing it); "
            "use an isolated directory",
        )
    return data


class Ledger:
    def __init__(self, data_dir: Path):
        self.data = Path(data_dir).resolve()
        self.runs = self.data / "harness-runs"

    def ensure_root(self) -> Path:
        self.runs.parent.mkdir(parents=True, exist_ok=True)
        self.runs.mkdir(parents=True, exist_ok=True)
        if self.runs.is_symlink() or self.data.is_symlink():
            raise HarnessError("PATH_REJECTED", "harness-runs must be a real directory, not a symlink")
        return self.runs

    def allocate(self, run_id: str) -> Path:
        self.ensure_root()
        path = self.runs / check_run_id(run_id)
        if path.exists() or path.is_symlink():
            raise HarnessError("RUN_ID_COLLISION", "run_id already exists")
        path.mkdir(parents=False, exist_ok=False)
        return path

    def run_dir(self, run_id: str) -> Path:
        self.ensure_root()
        path = self.runs / check_run_id(run_id)
        if self.runs.is_symlink() or path.is_symlink() or not path.is_dir():
            raise HarnessError("RUN_NOT_FOUND", "run not found")
        if path.resolve().parent != self.runs.resolve():
            raise HarnessError("RUN_NOT_FOUND", "run not found")
        return path

    def write_new(self, path: Path, data: bytes) -> None:
        if path.exists() or path.is_symlink():
            raise HarnessError("IMMUTABLE_REJECTED", f"refusing to overwrite {path.name}")
        atomic(path, data)

    def write_json_new(self, path: Path, document: dict, *, limit: int | None = None) -> str:
        data = encode(document) if limit is None else encode(document, limit=limit)
        self.write_new(path, data)
        return digest(data)

    def save_state(self, run_dir: Path, state: dict) -> None:
        target = run_dir / "state.json"
        if target.is_symlink():
            raise HarnessError("PATH_REJECTED", "state.json must not be a symlink")
        atomic(target, encode(state, limit=FILE_LIMIT))

    def load_state(self, run_dir: Path) -> dict:
        state = read_json(run_dir / "state.json", limit=FILE_LIMIT)
        if not isinstance(state, dict):
            raise HarnessError("LEDGER_REJECTED", "state.json must be an object")
        return state

    def load_input(self, run_dir: Path) -> dict:
        document = read_json(run_dir / "input.json", limit=FILE_LIMIT)
        if not isinstance(document, dict) or "input_sha256" not in document:
            raise HarnessError("LEDGER_REJECTED", "input.json is missing its hash")
        return document

    def read_file(self, path: Path, *, limit: int = FILE_LIMIT) -> bytes:
        return read_bytes(path, limit=limit)

    def hash_file(self, path: Path, *, limit: int = FILE_LIMIT) -> str:
        return hashlib.sha256(self.read_file(path, limit=limit)).hexdigest()

    def resolve_inside(self, run_dir: Path, uri: str) -> Path:
        if not isinstance(uri, str) or not uri or "\\" in uri or uri.startswith(("/", "\x00")):
            raise HarnessError("PATH_REJECTED", "uri is not inside this run")
        parts = Path(uri).parts
        if not parts or any(part in ("", "..") for part in parts):
            raise HarnessError("PATH_REJECTED", "uri is not inside this run")
        current = run_dir
        for part in parts:
            if part == ".":
                continue
            current = current / part
            if current.is_symlink():
                raise HarnessError("PATH_REJECTED", "symlink rejected")
        if not current.exists():
            raise HarnessError("NOT_FOUND", "artifact not found")
        resolved = current.resolve()
        root = run_dir.resolve()
        if resolved != root and root not in resolved.parents:
            raise HarnessError("PATH_REJECTED", "uri is not inside this run")
        return current

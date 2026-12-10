"""JSON CLI for the atomic harness.

``operator-approve`` is for a human operator or a test fixture. Agents must never
call it to mint a human_approval_token. It is not an MCP tool.

Usage:  python -m optics_graph.harness [--data-dir DIR] <command> [--json '{}']
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from ..sim_io import decode_json
from .errors import HarnessError
from .gateway import Gateway

COMMANDS = (
    "run_init", "inventory_list", "bench_observe", "design_validate", "optics_test_eval",
    "motion_plan", "sim_execute", "evidence_read", "arm_request_approval", "arm_execute",
    "arm_verify_unknown", "finish_run", "operator-approve",
)


def _emit(payload: dict) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False, allow_nan=False, sort_keys=True)
    sys.stdout.write("\n")


def _fail(code: str, message: str) -> int:
    _emit({
        "ok": False, "code": code, "message": message, "source": "algorithm_v1",
        "physical_verified": False, "camera_measured": False, "motions_sent": 0,
    })
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m optics_graph.harness",
        description="Atomic simulated optics tools. operator-approve signs an approval locally; "
                    "agents must never call it to bypass a human.",
    )
    parser.add_argument("--data-dir", default=os.environ.get("OPTICS_MCP_DATA_DIR"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        item = sub.add_parser(name)
        item.add_argument("--json", default="{}")
    args = parser.parse_args(argv)
    if not args.data_dir:
        return _fail("DATA_DIR_REJECTED", "--data-dir (or OPTICS_MCP_DATA_DIR) is required")
    try:
        payload = decode_json(args.json)
    except ValueError as exc:
        return _fail("JSON_REJECTED", str(exc))
    if not isinstance(payload, dict):
        return _fail("JSON_REJECTED", "command JSON must be an object")
    try:
        gateway = Gateway(args.data_dir)
        if args.command == "operator-approve":
            result = gateway.approve_execution(**payload)
        else:
            result = getattr(gateway, args.command)(**payload)
    except HarnessError as exc:
        _emit(exc.to_dict())
        return 2
    except TypeError as exc:
        return _fail("ARGUMENTS_REJECTED", str(exc))
    _emit(result)
    return 0 if result.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""optics-harness: stdio MCP server for the atomic simulated tool gateway.

No tool in this server can sign a human approval. ``approve_execution`` stays on the
operator CLI. The server refuses the loopback server's ``data/`` directory, same as optics-runs.

Usage:  python -m optics_graph.harness.mcp_server [--data-dir DIR]
        (or env OPTICS_MCP_DATA_DIR)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from .gateway import Gateway


def register_tools(mcp: FastMCP, gateway: Gateway) -> FastMCP:
    @mcp.tool()
    def run_init(request: str, profile_id: str = "auto", algorithm_options: dict | None = None,
                 budgets: dict | None = None) -> dict:
        """Create an isolated simulated run and seed the synthetic bench. physical_verified is false."""
        return gateway.run_init(request, profile_id, algorithm_options, budgets)

    @mcp.tool()
    def inventory_list(profile_id: str | None = None) -> dict:
        """Read-only catalog of registered profiles, workspace boundaries, and server-owned tolerances."""
        return gateway.inventory_list(profile_id)

    @mcp.tool()
    def bench_observe(run_id: str, camera: str = "synthetic_table") -> dict:
        """Read-only synthetic_table observation. camera_measured is false. source is algorithm_v1."""
        return gateway.bench_observe(run_id, camera)

    @mcp.tool()
    def design_validate(run_id: str, target_layout: dict | None = None,
                        experiment_definition: dict | None = None, intent: dict | None = None,
                        design: dict | None = None, test_suite: dict | None = None) -> dict:
        """Validate a target against the stored experiment. Failures return a violation_hash. Tolerances cannot be loosened."""
        return gateway.design_validate(run_id, target_layout, experiment_definition, intent, design, test_suite)

    @mcp.tool()
    def optics_test_eval(run_id: str, test_suite: dict, intent: dict, design: dict) -> dict:
        """Run analytic optical tests. The report is persisted by hash. physical_verified is false."""
        return gateway.optics_test_eval(run_id, test_suite, intent, design)

    @mcp.tool()
    def motion_plan(run_id: str, design_cert_sha256: str, phase: str = "auto",
                    target_object_id: str | None = None, operation: str | None = None) -> dict:
        """Plan one repair of a component proven out of tolerance, or an initial assembly. Requires a live design certificate."""
        return gateway.motion_plan(run_id, design_cert_sha256, phase, target_object_id, operation)

    @mcp.tool()
    def sim_execute(run_id: str, plan_sha256: str, scope: str = "algorithm_v1") -> dict:
        """Apply a bound plan on the synthetic bench once. A repeat returns the recorded artifact and does not move twice."""
        return gateway.sim_execute(run_id, plan_sha256, scope)

    @mcp.tool()
    def evidence_read(run_id: str, uri: str, section: str = "summary") -> dict:
        """Read one bounded section of an artifact inside this run. Symlinks and path traversal are rejected."""
        return gateway.evidence_read(run_id, uri, section)

    @mcp.tool()
    def arm_request_approval(run_id: str, plan_sha256: str, artifact_sha256: str, summary: str = "") -> dict:
        """Record a pending human approval request. This never returns a human_approval_token."""
        return gateway.arm_request_approval(run_id, plan_sha256, artifact_sha256, summary)

    @mcp.tool()
    def arm_execute(run_id: str, plan_sha256: str, artifact_sha256: str, human_approval_token: str,
                    simulate_unknown: bool = False) -> dict:
        """Dry-run only after an operator-signed token. motions_sent is 0. Unknown execution locks the run."""
        return gateway.arm_execute(run_id, plan_sha256, artifact_sha256, human_approval_token, simulate_unknown)

    @mcp.tool()
    def arm_verify_unknown(run_id: str, camera: str = "synthetic_table") -> dict:
        """Read-only check after an unknown receipt. Does not clear HARD_LOCKED, replace the receipt, or resend motion."""
        return gateway.arm_verify_unknown(run_id, camera)

    @mcp.tool()
    def finish_run(run_id: str, artifact_sha256: str, summary: str = "") -> dict:
        """Independent verdict. The summary is ignored. physical_verified is false."""
        return gateway.finish_run(run_id, artifact_sha256, summary)

    for registered in mcp._tool_manager.list_tools():
        model = registered.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        registered.parameters = model.model_json_schema(by_alias=True)
    return mcp


def build_server(data_dir: Path | str) -> FastMCP:
    gateway = Gateway(data_dir)
    mcp = FastMCP("optics-harness")
    mcp._optics_gateway = gateway
    return register_tools(mcp, gateway)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="optics-harness")
    parser.add_argument("--data-dir", default=os.environ.get("OPTICS_MCP_DATA_DIR"))
    args = parser.parse_args(argv)
    if not args.data_dir:
        parser.error("--data-dir (or OPTICS_MCP_DATA_DIR) is required")
    build_server(Path(args.data_dir)).run("stdio")


if __name__ == "__main__":
    main()

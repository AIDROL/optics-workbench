"""Offline tests for the atomic harness. No cloud model and no hardware."""

import asyncio
import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from optics_graph import settings
from optics_graph.algorithm_sim import ANGLE_LIMIT, POSITION_LIMIT, SOURCE
from optics_graph.experiments import load_experiment
from optics_graph.harness.errors import HarnessError
from optics_graph.harness.gateway import Gateway
from optics_graph.harness.ledger import FILE_LIMIT, Ledger
from optics_graph.harness.mcp_server import build_server
from optics_graph.sim_io import read_json
from optics_graph.team_artifacts import digest

MICHELSON = "Assemble a 15-component complete Michelson interferometer."
TOOLS = {
    "run_init", "inventory_list", "bench_observe", "design_validate", "optics_test_eval",
    "motion_plan", "sim_execute", "evidence_read", "arm_request_approval", "arm_execute",
    "arm_verify_unknown", "finish_run",
}


def gateway(tmp_path):
    return Gateway(tmp_path)


def init_michelson(tmp_path, **options):
    gw = gateway(tmp_path)
    created = gw.run_init(MICHELSON, algorithm_options={"delay_s": 0, **options} or None)
    assert created["ok"], created
    assert "seeded_object_id" not in created and "world_revision" not in created
    assert created["physical_verified"] is False
    return gw, created["run_id"]


def poses_of(gw, run_id):
    observed = gw.bench_observe(run_id)
    assert observed["ok"] and observed["camera_measured"] is False
    observation = observed["observation"]
    assert observation["source"] == SOURCE and observation["camera_measured"] is False
    assert observation["schema_version"] == "bench-observable/v1"
    return observed, {item["object_id"]: item for item in observation["poses"]}


def repair_until_passed(gw, run_id, object_id="L25", rounds=4):
    operations = []
    sim = None
    for _ in range(rounds):
        cert = gw.design_validate(run_id)
        assert cert["ok"], cert
        plan = gw.motion_plan(run_id, cert["design_cert_sha256"], phase="auto")
        assert plan["ok"], plan
        assert plan["allowed_object_ids"] == [object_id]
        operations.append(plan["operation"])
        before = poses_of(gw, run_id)[1]
        sim = gw.sim_execute(run_id, plan["plan_sha256"])
        assert sim["ok"], sim
        after = poses_of(gw, run_id)[1]
        assert sim["moved_ids"] == [object_id]
        assert {key for key, pose in after.items() if pose != before[key]} <= {object_id}
        assert sim["physical_verified"] is False and sim["motions_sent"] == 0 and sim["source"] == SOURCE
        if sim["mechanical_passed"] and sim["optical_passed"]:
            return operations, sim
    raise AssertionError(sim)


def custom_request():
    return json.dumps({
        "title": "Two markers 0.2 m apart",
        "components": [
            {"object_id": "A", "label": "A", "position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "movable": True},
            {"object_id": "B", "label": "B", "position_m": [0.4, 0.2, 0.0], "yaw_rad": 0.0, "movable": True},
        ],
    })


def analytic_bundle():
    intent = {
        "title": "Two markers 0.2 m apart",
        "objective": "Hold the stated separation.",
        "requirements": [{"id": "gap", "text": "separation is 0.2 m", "source_quote": "0.2 m apart"}],
        "assumptions": ["Synthetic targets only."],
        "clarification_questions": [],
        "position_tolerance_m": None,
        "angle_tolerance_rad": None,
    }
    design = {
        "title": "Two markers 0.2 m apart",
        "rationale": "Two markers on the table at the stated separation.",
        "components": [
            {"object_id": "A", "label": "A", "kind": "marker", "role": "origin",
             "position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "movable": True, "parameters": []},
            {"object_id": "B", "label": "B", "kind": "marker", "role": "target",
             "position_m": [0.4, 0.2, 0.0], "yaw_rad": 0.0, "movable": True, "parameters": []},
        ],
        "connections": [{"from_id": "A", "to_id": "B", "role": "spacing"}],
        "requirements_coverage": [{
            "requirement_id": "gap", "component_ids": ["A", "B"],
            "explanation": "The distance between the markers is the requirement.",
        }],
        "assumptions": ["Positions are design targets, not measurements."],
        "unresolved_requirements": [],
    }
    suite = {
        "title": "Spacing",
        "tests": [{
            "id": "gap", "title": "gap", "requirement_ids": ["gap"],
            "expression": "distance('A','B')", "expected": "0.2", "comparison": "approx",
            "absolute_tolerance": 1e-9, "unit": "m", "rationale": "Stated separation.",
        }],
        "deferred": [],
    }
    return intent, design, suite


def test_michelson_closed_loop_repairs_the_seeded_error_and_passes_dry(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    observed, poses = poses_of(gw, run_id)
    assert "world_revision" not in observed and "out_of_tolerance" not in observed
    assert "seeded_object_id" not in observed
    l25 = poses["L25"]
    target = next(item for item in load_experiment("michelson_full")[1]["components"]
                  if item["object_id"] == "L25")["target_pose"]["position_m"]
    assert l25["position_m"][0] - target[0] == pytest.approx(0.003)

    operations, sim = repair_until_passed(gw, run_id)
    assert operations == ["translate", "translate", "align"]
    assert [item == "translate" for item in operations[:2]]
    finished = gw.finish_run(run_id, sim["artifact_sha256"], summary="claimed pass")
    assert finished["ok"], finished
    verdict = finished["verdict"]
    assert verdict["status"] == "passed"
    assert verdict["physical_verified"] is False
    assert verdict["camera_measured"] is False
    assert verdict["motions_sent"] == 0
    assert verdict["source"] == SOURCE
    assert verdict["core_unaccepted"] and verdict["deferred_physical"]
    on_disk = read_json(tmp_path / "harness-runs" / run_id / "verdict.json")
    assert on_disk["status"] == "passed" and on_disk["physical_verified"] is False
    assert "claimed pass" not in json.dumps(on_disk)


def test_custom_definition_repairs_and_evaluates_analytic_tests(tmp_path):
    gw = gateway(tmp_path)
    created = gw.run_init(custom_request())
    assert created["ok"] and created["profile_id"] == "algorithm_custom"
    assert "seeded_object_id" not in created
    intent, design, suite = analytic_bundle()
    report = gw.optics_test_eval(created["run_id"], suite, intent, design)
    assert report["ok"] and report["passed"] is True, report
    assert report["physical_verified"] is False
    assert report["tests"][0]["actual"] == pytest.approx(0.2)
    assert report["test_report_sha256"]
    _operations, sim = repair_until_passed(gw, created["run_id"], object_id="A")
    finished = gw.finish_run(created["run_id"], sim["artifact_sha256"])
    assert finished["ok"] and finished["verdict"]["status"] == "passed", finished
    assert finished["verdict"]["checks"]["analytic_tests"] is True
    assert finished["verdict"]["physical_verified"] is False


def test_provenance_tampering_is_rejected(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    cert = gw.design_validate(run_id)
    assert cert["ok"]
    missing = gw.motion_plan(run_id, "ab" * 32)
    assert missing["ok"] is False and missing["code"] == "CERT_REJECTED"
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], phase="repair",
                          target_object_id="L25", operation="translate")
    assert plan["ok"], plan
    plan_path = tmp_path / "harness-runs" / run_id / "plans" / plan["plan_sha256"] / "plan.json"
    original = plan_path.read_bytes()
    plan_path.write_bytes(original[:-1] + (b"{" if original[-1:] != b"{" else b"}"))
    tampered = gw.sim_execute(run_id, plan["plan_sha256"])
    assert tampered["code"] == "PLAN_TAMPERED"
    plan_path.write_bytes(original)

    sim = gw.sim_execute(run_id, plan["plan_sha256"])
    assert sim["ok"], sim
    zip_path = tmp_path / "harness-runs" / run_id / "sim" / sim["artifact_sha256"] / "artifact.zip"
    blob = bytearray(zip_path.read_bytes())
    blob[-1] ^= 1
    zip_path.write_bytes(blob)
    rejected = gw.finish_run(run_id, sim["artifact_sha256"])
    assert rejected["ok"] is False and rejected["code"] == "ARTIFACT_TAMPERED"
    mismatched = gw.finish_run(run_id, plan["plan_sha256"])
    assert mismatched["ok"] is False and mismatched["code"] == "ARTIFACT_NOT_FOUND"


def test_repair_scope_rejects_neighbors_fixed_parts_and_stale_revisions(tmp_path):
    request = json.dumps({
        "title": "Scope bench",
        "components": [
            {"object_id": "MOV", "label": "MOV", "position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "movable": True},
            {"object_id": "NBR", "label": "NBR", "position_m": [0.45, 0.2, 0.0], "yaw_rad": 0.0, "movable": True},
            {"object_id": "FIX", "label": "FIX", "position_m": [0.2, 0.45, 0.0], "yaw_rad": 0.0, "movable": False},
        ],
    })
    gw = gateway(tmp_path)
    created = gw.run_init(request)
    assert created["ok"] and "seeded_object_id" not in created
    run_id = created["run_id"]
    cert = gw.design_validate(run_id)
    assert cert["ok"], cert
    fixed = gw.motion_plan(run_id, cert["design_cert_sha256"], target_object_id="FIX", operation="translate")
    neighbor = gw.motion_plan(run_id, cert["design_cert_sha256"], target_object_id="NBR", operation="translate")
    assert fixed["code"] == "REPAIR_SCOPE_REJECTED" and "fixed" in fixed["message"]
    assert neighbor["code"] == "REPAIR_SCOPE_REJECTED"
    translate = gw.motion_plan(run_id, cert["design_cert_sha256"], target_object_id="MOV", operation="translate")
    align = gw.motion_plan(run_id, cert["design_cert_sha256"], target_object_id="MOV", operation="align")
    assert translate["ok"] and align["ok"], (translate, align)
    assert translate["allowed_object_ids"] == ["MOV"] and align["allowed_object_ids"] == ["MOV"]
    before = poses_of(gw, run_id)[1]
    sim = gw.sim_execute(run_id, translate["plan_sha256"])
    assert sim["ok"], sim
    after = poses_of(gw, run_id)[1]
    assert after["NBR"] == before["NBR"] and after["FIX"] == before["FIX"]
    assert after["MOV"] != before["MOV"]
    held = poses_of(gw, run_id)[1]
    stale = gw.sim_execute(run_id, align["plan_sha256"])
    assert stale["code"] == "STALE_WORLD_REVISION"
    assert poses_of(gw, run_id)[1] == held


def test_sim_execute_is_idempotent(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    cert = gw.design_validate(run_id)
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], operation="translate")
    assert plan["ok"], plan
    first = gw.sim_execute(run_id, plan["plan_sha256"])
    assert first["ok"] and first["idempotent_replay"] is False
    pose = poses_of(gw, run_id)[1]["L25"]
    second = gw.sim_execute(run_id, plan["plan_sha256"])
    assert second["ok"] and second["idempotent_replay"] is True
    assert second["artifact_sha256"] == first["artifact_sha256"]
    assert second["world_revision"] == first["world_revision"]
    assert poses_of(gw, run_id)[1]["L25"] == pose


def test_budgets_circuit_breaker_and_wall_clock(tmp_path):
    gw = gateway(tmp_path)
    created = gw.run_init(MICHELSON, budgets={"max_validate_calls": 1, "max_motion_calls": 1, "max_sim_calls": 1})
    run_id = created["run_id"]
    assert gw.design_validate(run_id)["ok"]
    assert gw.design_validate(run_id)["code"] == "BUDGET_EXCEEDED"

    motion = gateway(tmp_path)
    mid = motion.run_init(MICHELSON, budgets={"max_motion_calls": 1})["run_id"]
    cert = motion.design_validate(mid)
    assert motion.motion_plan(mid, cert["design_cert_sha256"], operation="translate")["ok"]
    assert motion.motion_plan(mid, cert["design_cert_sha256"], operation="align")["code"] == "BUDGET_EXCEEDED"

    sims = gateway(tmp_path)
    sid = sims.run_init(MICHELSON, budgets={"max_sim_calls": 1})["run_id"]
    first_cert = sims.design_validate(sid)
    first_plan = sims.motion_plan(sid, first_cert["design_cert_sha256"], operation="translate")
    assert sims.sim_execute(sid, first_plan["plan_sha256"])["ok"]
    second_cert = sims.design_validate(sid)
    second_plan = sims.motion_plan(sid, second_cert["design_cert_sha256"], operation="translate")
    assert second_plan["ok"], second_plan
    assert sims.sim_execute(sid, second_plan["plan_sha256"])["code"] == "BUDGET_EXCEEDED"

    breaker = gateway(tmp_path)
    bid = breaker.run_init(MICHELSON)["run_id"]
    _scene, layout = load_experiment("michelson_full")
    bad = deepcopy(layout)
    bad["components"][0]["target_pose"]["position_m"] = [0.0, 0.0, 0.0]
    first = breaker.design_validate(bid, target_layout=bad)
    second = breaker.design_validate(bid, target_layout=bad)
    assert first["ok"] is False and first["violation_hash"]
    assert second["code"] == "CIRCUIT_BREAKER_TRIPPED"
    assert "operator" in second["message"]

    walled = gateway(tmp_path)
    wid = walled.run_init(MICHELSON, budgets={"max_wall_s": 0})["run_id"]
    import time
    time.sleep(0.01)
    assert walled.design_validate(wid)["code"] == "BUDGET_EXCEEDED"


def test_approval_gate_cannot_self_approve_and_unknown_locks(tmp_path):
    gw = gateway(tmp_path)
    created = gw.run_init(
        MICHELSON, algorithm_options={"delay_s": 0, "position_response": 1, "angle_response": 1})
    run_id = created["run_id"]
    _operations, sim = repair_until_passed(gw, run_id)
    assert sim["mechanical_passed"] and sim["optical_passed"]
    requested = gw.arm_request_approval(run_id, sim["plan_sha256"], sim["artifact_sha256"], summary="ready")
    assert requested["ok"] and requested["status"] == "awaiting_approval"
    assert "human_approval_token" not in requested
    req_path = tmp_path / "harness-runs" / run_id / "certs" / f"approval-req-{requested['approval_request_id']}.json"
    assert "human_approval_token" not in req_path.read_text()
    assert gw.arm_execute(run_id, sim["plan_sha256"], sim["artifact_sha256"], "")["code"] == "APPROVAL_TOKEN_REJECTED"
    forged = gw.arm_execute(run_id, sim["plan_sha256"], sim["artifact_sha256"], "deadbeef" * 8)
    assert forged["code"] == "APPROVAL_TOKEN_REJECTED"
    assert gw.bench_observe(run_id)["ok"]
    signed = gw.approve_execution(run_id, requested["approval_request_id"])
    assert signed["ok"] and signed["human_approval_token"]
    dry = gw.arm_execute(run_id, sim["plan_sha256"], sim["artifact_sha256"], signed["human_approval_token"])
    assert dry["status"] == "accepted_dry_run"
    assert dry["motions_sent"] == 0 and dry["physical_verified"] is False and dry["source"] == SOURCE
    locked = gw.arm_execute(
        run_id, sim["plan_sha256"], sim["artifact_sha256"], signed["human_approval_token"], simulate_unknown=True)
    assert locked["code"] == "ALGORITHM_EXECUTION_UNKNOWN" and locked["lock"] == "HARD_LOCKED"
    assert gw.sim_execute(run_id, sim["plan_sha256"])["code"] == "HARD_LOCKED"
    assert gw.motion_plan(run_id, "ab" * 32)["code"] == "HARD_LOCKED"


def test_strict_json_and_path_limits(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    run = tmp_path / "harness-runs" / run_id
    (run / "dup.json").write_text('{"a": 1, "a": 2}', encoding="utf-8")
    (run / "nan.json").write_text('{"a": NaN}', encoding="utf-8")
    assert gw.evidence_read(run_id, "dup.json")["code"] == "JSON_REJECTED"
    assert gw.evidence_read(run_id, "nan.json")["code"] == "JSON_REJECTED"
    outside = tmp_path / "secret.json"
    outside.write_text("{}", encoding="utf-8")
    (run / "leak.json").symlink_to(outside)
    assert gw.evidence_read(run_id, "leak.json")["code"] == "PATH_REJECTED"
    assert gw.evidence_read(run_id, "../secret.json")["code"] == "PATH_REJECTED"
    assert gw.evidence_read(run_id, "/etc/passwd")["code"] == "PATH_REJECTED"
    listed = gw.evidence_read(run_id, "tool-calls", section="tool_calls")
    assert listed["ok"] and listed["names"]


def test_server_refuses_the_panel_data_directory():
    with pytest.raises(HarnessError) as caught:
        Gateway(settings.DATA)
    assert caught.value.code == "DATA_DIR_REJECTED"
    with pytest.raises(HarnessError):
        build_server(settings.DATA)


def test_mcp_lists_and_invokes_tools_without_an_approval_tool(tmp_path):
    server = build_server(tmp_path)

    async def go():
        async with create_connected_server_and_client_session(server._mcp_server) as session:
            listed = await session.list_tools()
            called = await session.call_tool("inventory_list", {})
            created = await session.call_tool("run_init", {"request": MICHELSON, "algorithm_options": {"delay_s": 0}})
            return listed, called, created

    listed, called, created = asyncio.run(go())
    names = {tool.name for tool in listed.tools}
    assert names == TOOLS
    for forbidden in ("approve_execution", "operator_approve", "operator-approve", "approve_review"):
        assert forbidden not in names
    assert called.isError is False
    body = called.structuredContent or json.loads(called.content[0].text)
    assert body["ok"] is True and any(item["profile_id"] == "michelson_full" for item in body["profiles"])
    started = created.structuredContent or json.loads(created.content[0].text)
    assert started["ok"] is True and started["physical_verified"] is False


def test_cli_inventory_and_rejected_json(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "optics_graph.harness", "--data-dir", str(tmp_path), "inventory_list"],
        check=False, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True
    rejected = subprocess.run(
        [sys.executable, "-m", "optics_graph.harness", "--data-dir", str(tmp_path), "inventory_list",
         "--json", '{"profile_id": "michelson_full", "profile_id": "x"}'],
        check=False, capture_output=True, text=True,
    )
    assert rejected.returncode != 0
    assert json.loads(rejected.stdout)["code"] == "JSON_REJECTED"
    nan = subprocess.run(
        [sys.executable, "-m", "optics_graph.harness", "--data-dir", str(tmp_path), "inventory_list",
         "--json", '{"profile_id": NaN}'],
        check=False, capture_output=True, text=True,
    )
    assert nan.returncode != 0
    assert json.loads(nan.stdout)["code"] == "JSON_REJECTED"


def test_position_curve_matches_the_seeded_response(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    _operations, _sim = repair_until_passed(gw, run_id)
    # The three recorded simulations are the tool results' error curve: 0.5 then 0.5 of the 3 mm seed,
    # then the 0.8 angle response leaves 0.4 degree. Read them back from the ledger summaries.
    calls = sorted((tmp_path / "harness-runs" / run_id / "tool-calls").glob("*-sim_execute.json"))
    summaries = [read_json(path)["summary"] for path in calls]
    assert [item["mechanical_passed"] for item in summaries] == [False, True, True]
    assert [item["optical_passed"] for item in summaries] == [False, False, True]
    assert [item["max_position_error_m"] for item in summaries] == pytest.approx([0.0015, 0.00075, 0.00075])
    assert [math.degrees(item["max_angle_error_rad"]) for item in summaries] == pytest.approx([2, 2, 0.4])
    assert POSITION_LIMIT == pytest.approx(0.001)
    assert ANGLE_LIMIT == pytest.approx(math.radians(0.5))


def _no_plaintext_token(value, token):
    if isinstance(value, dict):
        assert "human_approval_token" not in value
        for item in value.values():
            _no_plaintext_token(item, token)
    elif isinstance(value, list):
        for item in value:
            _no_plaintext_token(item, token)
    elif isinstance(value, str):
        assert token not in value


def test_evidence_read_does_not_return_the_approval_token(tmp_path):
    gw = gateway(tmp_path)
    created = gw.run_init(
        MICHELSON, algorithm_options={"delay_s": 0, "position_response": 1, "angle_response": 1})
    run_id = created["run_id"]
    _operations, sim = repair_until_passed(gw, run_id)
    requested = gw.arm_request_approval(run_id, sim["plan_sha256"], sim["artifact_sha256"])
    signed = gw.approve_execution(run_id, requested["approval_request_id"])
    token = signed["human_approval_token"]
    assert signed["ok"] and token
    uri = f"certs/approval-{signed['approval_sha256']}.json"
    cert_path = tmp_path / "harness-runs" / run_id / uri
    stored = json.loads(cert_path.read_text(encoding="utf-8"))
    assert "human_approval_token" not in stored
    assert stored["human_approval_token_sha256"] == digest(token.encode("utf-8"))
    for section in ("summary", "certs"):
        viewed = gw.evidence_read(run_id, uri, section=section)
        assert viewed["ok"], viewed
        _no_plaintext_token(viewed, token)
    again = gw.approve_execution(run_id, requested["approval_request_id"])
    assert again["ok"] and again["already_approved"] is True
    assert "human_approval_token" not in again
    assert again["approval_sha256"] == signed["approval_sha256"]
    dry = gw.arm_execute(run_id, sim["plan_sha256"], sim["artifact_sha256"], token)
    assert dry["status"] == "accepted_dry_run" and dry["motions_sent"] == 0


def test_run_init_rejects_options_that_erase_the_seed(tmp_path):
    gw = gateway(tmp_path)
    rejected = gw.run_init(MICHELSON, algorithm_options={"initial_position_error_m": 0})
    assert rejected["code"] == "OPTIONS_REJECTED"
    assert gw.run_init(MICHELSON, algorithm_options={"initial_angle_error_rad": 0})["code"] == "OPTIONS_REJECTED"
    assert gw.run_init(MICHELSON, algorithm_options={"not_a_knob": 1})["code"] == "OPTIONS_REJECTED"
    created = gw.run_init(MICHELSON)
    assert created["ok"], created
    target = next(item for item in load_experiment("michelson_full")[1]["components"]
                  if item["object_id"] == "L25")["target_pose"]["position_m"]
    poses = gw.bench_observe(created["run_id"])["observation"]["poses"]
    observed = next(item for item in poses if item["object_id"] == "L25")["position_m"]
    assert observed[0] - target[0] == pytest.approx(0.003)


def test_finished_run_malformed_layout_and_tampered_simulation_are_structured(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    assert gw.design_validate(run_id, target_layout={})["code"] == "DESIGN_REJECTED"
    assert gw.design_validate(run_id, target_layout={"tolerance": {}})["code"] == "DESIGN_REJECTED"
    cert = gw.design_validate(run_id)
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], operation="translate")
    sim = gw.sim_execute(run_id, plan["plan_sha256"])
    assert sim["ok"], sim
    sim_path = tmp_path / "harness-runs" / run_id / "sim" / sim["artifact_sha256"] / "simulation.json"
    original = sim_path.read_bytes()
    sim_path.write_text("{", encoding="utf-8")
    tampered = gw.finish_run(run_id, sim["artifact_sha256"])
    assert tampered["code"] == "ARTIFACT_TAMPERED"
    sim_path.write_bytes(original)
    finished = gw.finish_run(run_id, sim["artifact_sha256"])
    assert finished["ok"] and finished["verdict"]["status"] == "failed", finished
    assert gw.design_validate(run_id)["code"] == "RUN_FINISHED"
    assert gw.motion_plan(run_id, cert["design_cert_sha256"])["code"] == "RUN_FINISHED"
    assert gw.sim_execute(run_id, plan["plan_sha256"])["code"] == "RUN_FINISHED"
    assert gw.arm_request_approval(run_id, plan["plan_sha256"], sim["artifact_sha256"])["code"] == "RUN_FINISHED"
    assert gw.bench_observe(run_id)["ok"]


def test_optics_test_eval_rejects_an_unrelated_design_and_keeps_a_passing_report(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    intent, design, suite = analytic_bundle()
    mismatched = gw.optics_test_eval(run_id, suite, intent, design)
    assert mismatched["code"] == "DESIGN_TARGET_MISMATCH"

    custom = gateway(tmp_path)
    created = custom.run_init(custom_request())
    bound = custom.optics_test_eval(created["run_id"], suite, intent, design)
    assert bound["ok"] and bound["passed"] is True, bound
    bad_suite = deepcopy(suite)
    bad_suite["tests"][0]["expected"] = "9"
    failed = custom.optics_test_eval(created["run_id"], bad_suite, intent, design)
    assert failed["ok"] is False and failed["code"] == "OPTICAL_TEST_FAILED"
    state = read_json(tmp_path / "harness-runs" / created["run_id"] / "state.json", limit=FILE_LIMIT)
    assert state["test_report_sha256"] == bound["test_report_sha256"]
    reports = list((tmp_path / "harness-runs" / created["run_id"] / "reports").glob("test-*.json"))
    assert len(reports) == 2


def test_identical_sim_failures_trip_and_replay_stays_tripped(tmp_path):
    gw = gateway(tmp_path)
    created = gw.run_init(MICHELSON, algorithm_options={"delay_s": 0, "position_response": 0})
    run_id = created["run_id"]
    cert = gw.design_validate(run_id)
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], operation="translate")
    first = gw.sim_execute(run_id, plan["plan_sha256"])
    assert first["ok"] and first["mechanical_passed"] is False
    revision = read_json(tmp_path / "harness-runs" / run_id / "state.json", limit=FILE_LIMIT)["world"]["revision"]
    cert = gw.design_validate(run_id)
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], operation="translate")
    tripped = gw.sim_execute(run_id, plan["plan_sha256"])
    assert tripped["code"] == "CIRCUIT_BREAKER_TRIPPED" and tripped["ok"] is False
    again = gw.sim_execute(run_id, plan["plan_sha256"])
    assert again["code"] == "CIRCUIT_BREAKER_TRIPPED" and again["ok"] is False
    assert again["idempotent_replay"] is True
    assert read_json(tmp_path / "harness-runs" / run_id / "state.json", limit=FILE_LIMIT)["world"]["revision"] == revision + 1


def test_state_and_verdict_can_exceed_the_plan_size_limit(tmp_path):
    ledger = Ledger(tmp_path)
    run_id = "ab" * 16
    run = ledger.allocate(run_id)
    blob = "m" * 300_000
    ledger.save_state(run, {"run_id": run_id, "blob": blob})
    assert ledger.load_state(run)["blob"] == blob
    verdict = {"status": "failed", "physical_verified": False, "blob": blob}
    ledger.write_json_new(run / "verdict.json", verdict, limit=FILE_LIMIT)
    assert read_json(run / "verdict.json", limit=FILE_LIMIT)["status"] == "failed"
    with pytest.raises(ValueError):
        ledger.write_json_new(run / "certs" / "plan-too-big.json", verdict)

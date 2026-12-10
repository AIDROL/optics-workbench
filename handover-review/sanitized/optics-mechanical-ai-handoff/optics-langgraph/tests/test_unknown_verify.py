"""S-03R: pre-dispatch readout certification and read-only verify of an unknown receipt."""

import json

import pytest

from optics_graph.agent_algorithm import AgentAlgorithmServices
from optics_graph.algorithm_sim import CALIBRATION_ID
from optics_graph.harness.tools import readout_certificate
from optics_graph.team_artifacts import digest
from test_harness_atomic import MICHELSON, gateway, repair_until_passed


class _Stop(Exception):
    def __init__(self, code, message, target=None, details=None):
        super().__init__(message)
        self.code = code
        self.details = details


def _lock(tmp_path, outcome):
    gw = gateway(tmp_path)
    created = gw.run_init(
        MICHELSON, algorithm_options={"delay_s": 0, "position_response": 1, "angle_response": 1})
    run_id = created["run_id"]
    _operations, sim = repair_until_passed(gw, run_id)
    requested = gw.arm_request_approval(run_id, sim["plan_sha256"], sim["artifact_sha256"])
    assert requested["ok"] and requested["receipt_unresolvable"] is False
    signed = gw.approve_execution(run_id, requested["approval_request_id"])
    locked = gw.arm_execute(
        run_id, sim["plan_sha256"], sim["artifact_sha256"], signed["human_approval_token"],
        simulate_unknown=True, hidden_outcome=outcome)
    assert locked["code"] == "ALGORITHM_EXECUTION_UNKNOWN" and locked["lock"] == "HARD_LOCKED"
    assert locked["motions_sent"] == 0
    blob = json.dumps(locked)
    assert "seeded_object_id" not in blob and "hidden_outcome" not in blob
    return gw, run_id


def _receipt(tmp_path, run_id):
    state = json.loads((tmp_path / "harness-runs" / run_id / "state.json").read_text(encoding="utf-8"))
    return state["execution_receipt"], state["lock"], state["motions_sent"]


@pytest.mark.parametrize("outcome,verdict", [
    ("applied", "applied"),
    ("not_applied", "not_applied"),
    ("partial", "partial_or_ambiguous"),
    ("late_start", "partial_or_ambiguous"),
    ("noisy", "partial_or_ambiguous"),
])
def test_verify_names_only_a_separated_outcome_and_never_resends(tmp_path, outcome, verdict):
    case = tmp_path / outcome
    case.mkdir()
    gw, run_id = _lock(case, outcome)
    before = _receipt(case, run_id)
    checked = gw.arm_verify_unknown(run_id)
    assert checked["ok"] and checked["verdict"] == verdict
    assert checked["advisory_only"] is True
    assert checked["lock_cleared"] is False
    assert checked["resend_authorized"] is False
    assert checked["receipt_replaced"] is False
    assert checked["motions_sent"] == 0 and checked["physical_verified"] is False
    assert _receipt(case, run_id) == before
    again = gw.arm_verify_unknown(run_id)
    assert again["verdict"] == verdict and _receipt(case, run_id) == before
    resent = gw.arm_execute(run_id, "ab" * 32, "cd" * 32, "token")
    assert resent["code"] == "HARD_LOCKED"
    assert _receipt(case, run_id) == before


def test_unresolvable_readout_does_not_invent_a_definitive_verdict(tmp_path):
    gw, run_id = _lock(tmp_path, "applied")
    state_path = tmp_path / "harness-runs" / run_id / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["readout_cert"]["receipt_unresolvable"] = True
    state_path.write_text(json.dumps(state), encoding="utf-8")
    checked = gw.arm_verify_unknown(run_id)
    assert checked["verdict"] == "partial_or_ambiguous"
    assert checked["receipt_unresolvable"] is True
    assert checked["resend_authorized"] is False
    assert _receipt(tmp_path, run_id)[0]["status"] == "unknown"


def test_small_spot_motion_is_flagged_unresolvable_without_blocking_the_certificate():
    world = {
        "current": {"L1": {"position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "pitch_rad": 0.0}},
        "bench_truth": {"L1": {"position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "pitch_rad": 0.0}},
        "predicted": {"L1": {"position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "pitch_rad": 0.0}},
        "motion_state": "idle",
    }
    tiny = readout_certificate(
        world, [{
            "object_id": "L1", "operation": "translate",
            "delta_position_m": [1e-6, 0.0, 0.0], "delta_yaw_rad": 0.0, "delta_pitch_rad": 0.0,
        }],
        plan_sha256="ab" * 32, pre_obs_sha256="cd" * 32, calibration_id="sim-bench-calib/v1",
        camera="beam_cam")
    large = readout_certificate(
        world, [{
            "object_id": "L1", "operation": "translate",
            "delta_position_m": [0.003, 0.0, 0.0], "delta_yaw_rad": 0.0, "delta_pitch_rad": 0.0,
        }],
        plan_sha256="ab" * 32, pre_obs_sha256="cd" * 32, calibration_id="sim-bench-calib/v1",
        camera="beam_cam")
    assert tiny["receipt_unresolvable"] is True and tiny["k_sigma"] == 3.0
    assert large["receipt_unresolvable"] is False and large["snr"] >= 3.0


def test_verify_rejects_a_different_camera_or_calibration_and_persists_the_readback(tmp_path):
    gw, run_id = _lock(tmp_path, "not_applied")
    before = _receipt(tmp_path, run_id)
    wrong_camera = gw.arm_verify_unknown(run_id, camera="wrist_cam")
    assert wrong_camera["code"] == "VERIFY_CERT_MISMATCH"
    assert _receipt(tmp_path, run_id) == before
    state_path = tmp_path / "harness-runs" / run_id / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["readout_cert"]["calibration_id"] = "other-calib"
    state_path.write_text(json.dumps(state), encoding="utf-8")
    wrong_calibration = gw.arm_verify_unknown(run_id)
    assert wrong_calibration["code"] == "CALIBRATION_MISMATCH"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["readout_cert"]["calibration_id"] = CALIBRATION_ID
    state_path.write_text(json.dumps(state), encoding="utf-8")
    checked = gw.arm_verify_unknown(run_id)
    assert checked["verdict"] == "not_applied"
    obs_path = tmp_path / "harness-runs" / run_id / "observations" / f"{checked['obs_sha256']}.json"
    evidence_path = tmp_path / "harness-runs" / run_id / "reports" / f"verify-{checked['evidence_sha256']}.json"
    assert digest(obs_path.read_bytes()) == checked["obs_sha256"]
    assert digest(evidence_path.read_bytes()) == checked["evidence_sha256"]
    assert json.loads(evidence_path.read_text(encoding="utf-8"))["obs_sha256"] == checked["obs_sha256"]
    assert _receipt(tmp_path, run_id) == before


def test_bench_observe_and_the_plan_share_one_calibration_id(tmp_path):
    from test_harness_atomic import init_michelson

    gw, run_id = init_michelson(tmp_path)
    observed = gw.bench_observe(run_id)
    assert observed["observation"]["calibration_id"] == CALIBRATION_ID
    cert = gw.design_validate(run_id)
    plan = gw.motion_plan(run_id, cert["design_cert_sha256"], operation="translate")
    assert plan["ok"], plan
    document = json.loads((tmp_path / "harness-runs" / run_id / "plans" / plan["plan_sha256"] / "plan.json").read_text())
    assert document["calibration_id"] == CALIBRATION_ID


def test_agent_verify_stays_advisory_and_refuses_a_known_receipt(tmp_path):
    services = AgentAlgorithmServices(tmp_path, _Stop)
    evidence = services.verify_unknown({"result": {"status": "unknown", "motions_sent": 0}})
    assert evidence["resend_authorized"] is False and evidence["motions_sent"] == 0
    assert evidence["lock_cleared"] is False and evidence["receipt_replaced"] is False
    with pytest.raises(_Stop) as caught:
        services.verify_unknown({"result": {"status": "accepted_dry_run", "motions_sent": 0}})
    assert caught.value.code == "VERIFY_REQUIRES_UNKNOWN"

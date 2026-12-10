"""Agent-visible harness payloads hide bench ground truth."""

import json

import pytest

from optics_graph.algorithm_sim import POSITION_LIMIT, poses
from optics_graph.experiments import load_experiment
from optics_graph.harness.tools import leaked_ground_truth_keys, plan_repair, repair_limits
from test_harness_atomic import MICHELSON, analytic_bundle, gateway, init_michelson


def assert_no_ground_truth_leak(payload):
    assert leaked_ground_truth_keys(payload) == set()
    assert "seeded_object_id" not in json.dumps(payload)


def leaky_adapter(world):
    return {
        "ok": True,
        "seeded_object_id": world["seeded_object_id"],
        "world_revision": world["revision"],
        "out_of_tolerance": [{
            "object_id": world["seeded_object_id"],
            "position_error_m": 0.003,
            "angle_error_rad": 0.02,
        }],
        "observations": world["current"],
    }


def test_tool_responses_hide_ground_truth_and_the_leaky_adapter_does_not(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    created_text = json.dumps({"run_id": run_id})
    assert "seeded_object_id" not in created_text
    observed = gw.bench_observe(run_id)
    replay = gw.bench_observe(run_id)
    assert observed == replay
    assert_no_ground_truth_leak(observed)
    state = json.loads((tmp_path / "harness-runs" / run_id / "state.json").read_text(encoding="utf-8"))
    assert state["world"]["seeded_object_id"] == "L25"
    assert state["world"]["revision"] == 0
    with pytest.raises(AssertionError):
        assert_no_ground_truth_leak(leaky_adapter(state["world"]))


def test_other_cameras_resolve_and_unknown_cameras_are_rejected(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    legacy = gw.bench_observe(run_id, camera="synthetic_table")
    beam = gw.bench_observe(run_id, camera="beam_cam")
    wrist = gw.bench_observe(run_id, camera="wrist_cam")
    overview = gw.bench_observe(run_id, camera="global_cam")
    assert legacy["ok"] and legacy["observation"]["camera_id"] == "beam_cam"
    assert beam["observation"]["camera_id"] == "beam_cam"
    assert wrist["observation"]["camera_id"] == "wrist_cam"
    assert overview["observation"]["camera_id"] == "global_cam"
    assert len(legacy["observation"]["spot_planes"]) >= 2
    assert legacy["observation"]["camera_measured"] is False
    assert legacy["observation"]["fringe"]["aliasing_guard_triggered"] is False
    rejected = gw.bench_observe(run_id, camera="overhead")
    assert rejected["code"] == "CAMERA_REJECTED"


def test_design_validate_rejects_a_design_that_does_not_match_the_layout(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    intent, design, suite = analytic_bundle()
    rejected = gw.design_validate(run_id, intent=intent, design=design, test_suite=suite)
    assert rejected["code"] == "DESIGN_TARGET_MISMATCH"
    state = json.loads((tmp_path / "harness-runs" / run_id / "state.json").read_text(encoding="utf-8"))
    assert state["test_report_sha256"] is None


def test_plan_repair_follows_the_sensor_pose_not_the_hidden_delta():
    _scene, layout = load_experiment("michelson_full")
    from optics_graph.harness.tools import seed_world
    from optics_graph.algorithm_sim import AlgorithmOptions

    options = AlgorithmOptions().model_dump()
    world = seed_world(layout, options)
    hidden = world["current"]["L25"]["position_m"][0]
    goal = poses(layout)["L25"]["position_m"][0]
    hidden_delta = goal - hidden
    world["sensor_bias_m"] = [0.0004, 0.0, 0.0]
    _operation, ids, actions, _report = plan_repair(layout, world, repair_limits({}), None, None)
    assert ids == ["L25"]
    assert actions[0]["delta_position_m"][0] == pytest.approx(hidden_delta - 0.0004)
    assert actions[0]["delta_position_m"][0] != pytest.approx(hidden_delta)
    assert abs(hidden_delta) > POSITION_LIMIT


def test_evidence_read_rejects_state_json(tmp_path):
    gw, run_id = init_michelson(tmp_path)
    rejected = gw.evidence_read(run_id, "state.json", section="summary")
    assert rejected["code"] == "PATH_REJECTED"
    nested = gw.evidence_read(run_id, "observations/../state.json", section="poses")
    assert nested["code"] == "PATH_REJECTED"
    state = json.loads((tmp_path / "harness-runs" / run_id / "state.json").read_text(encoding="utf-8"))
    assert state["world"]["seeded_object_id"] == "L25"


def test_two_hidden_seeds_do_not_change_the_response_keys(tmp_path):
    michelson = gateway(tmp_path)
    first = michelson.run_init(MICHELSON)
    custom = gateway(tmp_path)
    second = custom.run_init(json.dumps({
        "title": "One marker",
        "components": [
            {"object_id": "M", "label": "M", "position_m": [0.2, 0.2, 0.0], "yaw_rad": 0.0, "movable": True},
        ],
    }))
    assert set(first) == set(second)
    assert_no_ground_truth_leak(first)
    assert_no_ground_truth_leak(second)
    left = json.loads((tmp_path / "harness-runs" / first["run_id"] / "state.json").read_text(encoding="utf-8"))
    right = json.loads((tmp_path / "harness-runs" / second["run_id"] / "state.json").read_text(encoding="utf-8"))
    assert left["world"]["seeded_object_id"] == "L25"
    assert right["world"]["seeded_object_id"] == "M"

"""Dry-run plan contract: required hardware fields, pitch, and hard rejection."""

import math

import pytest

from optics_graph.algorithm_sim import (
    ANGLE_LIMIT,
    CALIBRATION_ID,
    ROBOT_MODEL_ID,
    TOOL_FRAME,
    PlanRejected,
    complete_plan,
    evaluate,
    parse_plan,
)


def _current():
    return {"L1": {"position_m": [0.1, 0.2, 0.0], "yaw_rad": 0.01, "pitch_rad": 0.0}}


def _plan():
    current = _current()
    action = {
        "object_id": "L1",
        "operation": "translate",
        "delta_position_m": [0.0, 0.0, 0.0],
        "delta_yaw_rad": 0.0,
        "delta_pitch_rad": 0.0,
    }
    body = {
        "schema_version": "algorithm-rosi/v1",
        "source": "algorithm_v1",
        "scene_revision": "scene",
        "frame_id": "optical_table",
        "position_unit": "m",
        "angle_unit": "rad",
        "world_revision": 0,
        "current_sha256": "ab" * 32,
        "target_sha256": "cd" * 32,
        "assumptions_sha256": "ef" * 32,
        "phase": "repair",
        "allowed_object_ids": ["L1"],
        "actions": [action],
    }
    return complete_plan(body, current)


def test_builders_fill_the_contract_and_missing_fields_are_not_invented():
    plan = _plan()
    assert plan["robot_model_id"] == ROBOT_MODEL_ID
    assert plan["calibration_id"] == CALIBRATION_ID
    assert plan["tool_frame"] == TOOL_FRAME
    assert plan["waypoints"] and plan["waypoints"][0]["pitch_rad"] == 0.0
    assert plan["limits"]["velocity_m_s"] > 0
    assert plan["expires_at"].endswith("Z")
    parse_plan(plan)
    bare = dict(plan)
    del bare["robot_model_id"]
    with pytest.raises(PlanRejected) as caught:
        parse_plan(bare)
    assert caught.value.code == "PLAN_SCHEMA_REJECTED"
    assert "robot_model_id" not in bare


def test_mismatched_identity_expiry_and_limits_are_rejected():
    plan = _plan()
    wrong_robot = dict(plan, robot_model_id="other-arm")
    wrong_frame = dict(plan, frame_id="robot_base")
    wrong_calibration = dict(plan, calibration_id="other-calib")
    wrong_tool = dict(plan, tool_frame="wrist")
    wrong_schema = dict(plan, schema_version="algorithm-rosi/v0")
    expired = dict(plan, expires_at="2000-01-01T00:00:00Z")
    hot = dict(plan)
    hot["limits"] = dict(plan["limits"], velocity_m_s=50.0)
    infinite = dict(plan)
    infinite["limits"] = dict(plan["limits"], force_n=math.inf)
    cases = [
        (wrong_robot, "ROBOT_MODEL_MISMATCH"),
        (wrong_frame, "FRAME_MISMATCH"),
        (wrong_calibration, "CALIBRATION_MISMATCH"),
        (wrong_tool, "TOOL_FRAME_MISMATCH"),
        (wrong_schema, "SCHEMA_MISMATCH"),
        (expired, "PLAN_EXPIRED"),
        (hot, "LIMITS_REJECTED"),
        (infinite, "NON_FINITE"),
    ]
    for document, code in cases:
        with pytest.raises(PlanRejected) as caught:
            parse_plan(document)
        assert caught.value.code == code


def test_pitch_and_yaw_each_stay_inside_the_existing_angle_limit():
    target = {"A": {"position_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0, "pitch_rad": 0.0}}
    at_limit = {"A": {"position_m": [0.0, 0.0, 0.0], "yaw_rad": ANGLE_LIMIT, "pitch_rad": ANGLE_LIMIT}}
    pitch_over = {"A": {"position_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0, "pitch_rad": ANGLE_LIMIT + 1e-9}}
    yaw_over = {"A": {"position_m": [0.0, 0.0, 0.0], "yaw_rad": -(ANGLE_LIMIT + 1e-9), "pitch_rad": 0.0}}
    assert evaluate(at_limit, target)["optical_passed"] is True
    assert evaluate(pitch_over, target)["optical_passed"] is False
    assert evaluate(yaw_over, target)["optical_passed"] is False
    assert evaluate(pitch_over, target)["limits"]["angle_rad"] == ANGLE_LIMIT

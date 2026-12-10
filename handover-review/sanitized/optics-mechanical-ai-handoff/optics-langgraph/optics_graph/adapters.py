"""Replaceable boundaries between hidden bench state and the synthetic services."""

from __future__ import annotations

from copy import deepcopy
from typing import Protocol


class BenchObserver(Protocol):
    def observe(self, world: dict) -> dict: ...


class MotionPlanner(Protocol):
    def command(self, object_id: str, operation: str, current_pose: dict, target_pose: dict) -> dict: ...


class BenchSimulator(Protocol):
    def apply(self, pose: dict, action: dict, options: dict, seeded_hit: bool) -> dict: ...


class PlanExecutor(Protocol):
    def receipt(self, *, plan_hash: str, artifact_sha256: str, checks: dict) -> dict: ...


def command_action(object_id: str, operation: str, current_pose: dict, target_pose: dict) -> dict:
    from .algorithm_sim import angle_delta

    move_position = operation in ("translate", "place")
    move_angle = operation in ("align", "place")
    return {
        "object_id": object_id,
        "operation": operation,
        "delta_position_m": [
            float(left - right) if move_position else 0.0
            for left, right in zip(target_pose["position_m"], current_pose["position_m"])
        ],
        "delta_yaw_rad": (
            angle_delta(target_pose["yaw_rad"], current_pose["yaw_rad"]) if move_angle else 0.0
        ),
        "delta_pitch_rad": (
            angle_delta(float(target_pose.get("pitch_rad", 0.0)), float(current_pose.get("pitch_rad", 0.0)))
            if move_angle else 0.0
        ),
    }


class LegacyBenchObserver:
    def observe(self, world: dict) -> dict:
        from .algorithm_sim import SOURCE

        return {
            "schema_version": "algorithm-observation/v1",
            "source": SOURCE,
            "frame_id": "optical_table",
            "world_revision": world["revision"],
            "observations": deepcopy(world["current"]),
            "camera_measured": False,
        }


class LegacyMotionPlanner:
    def command(self, object_id: str, operation: str, current_pose: dict, target_pose: dict) -> dict:
        return command_action(object_id, operation, current_pose, target_pose)


class LegacyBenchSimulator:
    def apply(self, pose: dict, action: dict, options: dict, seeded_hit: bool) -> dict:
        delta = action["delta_position_m"]
        yaw = action["delta_yaw_rad"]
        pitch = action.get("delta_pitch_rad", 0.0)
        if action["operation"] == "place":
            pose["position_m"] = [left + right for left, right in zip(pose["position_m"], delta)]
            pose["yaw_rad"] = pose["yaw_rad"] + yaw
            if "pitch_rad" in pose or pitch:
                pose["pitch_rad"] = float(pose.get("pitch_rad", 0.0)) + pitch
            if seeded_hit:
                pose["position_m"][0] += options["initial_position_error_m"]
                pose["yaw_rad"] += options["initial_angle_error_rad"]
            return pose
        pose["position_m"] = [
            left + options["position_response"] * right for left, right in zip(pose["position_m"], delta)
        ]
        pose["yaw_rad"] = pose["yaw_rad"] + options["angle_response"] * yaw
        if "pitch_rad" in pose or pitch:
            pose["pitch_rad"] = float(pose.get("pitch_rad", 0.0)) + options["angle_response"] * pitch
        return pose


class DryRunExecutor:
    def receipt(self, *, plan_hash: str, artifact_sha256: str, checks: dict) -> dict:
        from .algorithm_sim import SOURCE

        return {
            "source": SOURCE,
            "status": "accepted_dry_run",
            "motions_sent": 0,
            "physical_verified": False,
            "plan_hash": plan_hash,
            "artifact_sha256": artifact_sha256,
            "checks": checks,
        }

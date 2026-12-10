"""Thin adapters over the existing synthetic workbench. No second optical model lives here."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..algorithm_experiment import ExperimentDefinition, build_experiment, verify_experiment, verify_target
from ..adapters import command_action
from ..algorithm_sim import (
    ANGLE_LIMIT,
    POSITION_LIMIT,
    SCHEMA,
    SOURCE,
    AlgorithmOptions,
    AlgorithmServices,
    CALIBRATION_ID,
    PlanRejected,
    complete_plan,
    parse_plan,
    angle_delta,
    evaluate,
    poses,
)
from ..beam_observables import render_beam
from ..design_agent import Design, Intent, check_design
from ..experiments import catalog, is_registered, load_experiment, validate_registered_layout
from ..contracts import validate_layout
from ..optical_tests import TestSuite, evaluate_suite
from ..sim_io import decode_json, read_bytes
from ..team_artifacts import digest, encode
from .errors import HarnessError


class ServiceFault(Exception):
    def __init__(self, code, message, target=None, details=None):
        super().__init__(message)
        self.code = code
        self.target = target
        self.details = details


def reject_bad_json(value, path="args") -> None:
    if value is None or isinstance(value, str):
        return
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise HarnessError("JSON_REJECTED", f"Non-finite number in {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            reject_bad_json(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise HarnessError("JSON_REJECTED", "JSON object keys must be strings")
            reject_bad_json(item, f"{path}.{key}")
        return
    raise HarnessError("JSON_REJECTED", f"Unsupported JSON value in {path}")


# Same allow-list as mcp_runs.ALLOWED_OPTIONS. initial_* would let an agent erase the seeded error.
ALLOWED_OPTIONS = {"delay_s": (0.0, 2.0), "position_response": (0.0, 1.0), "angle_response": (0.0, 1.0)}

CAMERA_REGISTRY = {
    "global_cam": "global_cam",
    "wrist_cam": "wrist_cam",
    "beam_cam": "beam_cam",
    "synthetic_table": "beam_cam",
}
OBSERVABLE_SCHEMA = "bench-observable/v1"
SENSOR_POSITION_COV_M2 = 2.5e-9
SENSOR_ANGLE_COV_RAD2 = math.radians(0.02) ** 2
_LEAKED_KEYS = frozenset({
    "seeded_object_id", "world_revision", "out_of_tolerance", "bench_truth",
    "hidden_delta", "position_error_m", "angle_error_rad",
})


class PoseEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    object_id: str = Field(min_length=1)
    position_m: list[float] = Field(min_length=3, max_length=3)
    yaw_rad: float
    pitch_rad: float
    position_cov_m2: float = Field(ge=0)
    angle_cov_rad2: float = Field(ge=0)


class SpotPlane(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    z_m: float
    centroid_m: list[float] = Field(min_length=2, max_length=2)
    radius_m: float = Field(ge=0)


class FringeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    visibility: float = Field(ge=0, le=1)
    fringe_freq_cpm: float = Field(ge=0)
    aliasing_guard_triggered: bool


class Observable(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal["bench-observable/v1"]
    source: Literal["algorithm_v1"]
    camera_id: Literal["global_cam", "wrist_cam", "beam_cam"]
    camera_measured: Literal[False]
    frame_id: Literal["optical_table"]
    calibration_id: str = Field(min_length=1)
    poses: list[PoseEstimate]
    spot_planes: list[SpotPlane] = Field(min_length=2)
    fringe: FringeSummary
    motion_state: Literal["idle", "moving", "unknown"]
    receipt_status: str


def resolve_camera(camera: str) -> str:
    if not isinstance(camera, str) or camera not in CAMERA_REGISTRY:
        raise HarnessError(
            "CAMERA_REJECTED",
            "camera must be global_cam, wrist_cam, beam_cam, or the legacy alias synthetic_table",
        )
    return CAMERA_REGISTRY[camera]


def leaked_ground_truth_keys(value) -> set[str]:
    found = set()
    if isinstance(value, dict):
        found.update(set(value) & _LEAKED_KEYS)
        for item in value.values():
            found.update(leaked_ground_truth_keys(item))
    elif isinstance(value, list):
        for item in value:
            found.update(leaked_ground_truth_keys(item))
    return found


def parse_options(raw) -> dict:
    if raw is None:
        raw = {}
    reject_bad_json(raw, "algorithm_options")
    if not isinstance(raw, dict):
        raise HarnessError("OPTIONS_REJECTED", "algorithm_options must be an object")
    unknown = sorted(set(raw) - set(ALLOWED_OPTIONS))
    if unknown:
        raise HarnessError(
            "OPTIONS_REJECTED",
            f"algorithm_options keys not allowed: {unknown}; allowed: {sorted(ALLOWED_OPTIONS)}",
        )
    cleaned = {"delay_s": 0.0}
    for key, value in raw.items():
        lo, hi = ALLOWED_OPTIONS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lo <= value <= hi:
            raise HarnessError("OPTIONS_REJECTED", f"{key} must be a number in [{lo}, {hi}]")
        cleaned[key] = float(value)
    try:
        return AlgorithmOptions.model_validate(cleaned).model_dump()
    except ValidationError as exc:
        raise HarnessError("OPTIONS_REJECTED", "algorithm_options rejected", issues=_issues(exc)) from exc


def repair_limits(experiment: dict) -> dict:
    limits = experiment.get("execution_limits")
    if not isinstance(limits, dict):
        return {"position_m": POSITION_LIMIT, "angle_rad": ANGLE_LIMIT}
    return {"position_m": float(limits["position_m"]), "angle_rad": float(limits["angle_rad"])}


def seed_world(layout: dict, options: dict) -> dict:
    current = poses(layout)
    movable = [item["object_id"] for item in layout["components"] if item["movable"]]
    part = "L25" if "L25" in movable else (movable[0] if movable else None)
    if part:
        current[part]["position_m"][0] += options["initial_position_error_m"]
        current[part]["yaw_rad"] += options["initial_angle_error_rad"]
    return {
        "current": current,
        "bench_truth": deepcopy(current),
        "predicted": deepcopy(current),
        "initial": deepcopy(current),
        "revision": 0,
        "source": SOURCE,
        "seeded_object_id": part,
        "motion_state": "idle",
    }


def _sensor_bias(world: dict) -> tuple[float, float, float]:
    raw = world.get("sensor_bias_m")
    if raw is None:
        return (0.0, 0.0, 0.0)
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise HarnessError("OBSERVATION_REJECTED", "sensor_bias_m must be three metres")
    bias = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise HarnessError("OBSERVATION_REJECTED", "sensor_bias_m must be finite")
        bias.append(float(item))
    return (bias[0], bias[1], bias[2])


def sync_known_plant(world: dict) -> dict:
    world["bench_truth"] = deepcopy(world["current"])
    world["predicted"] = deepcopy(world["current"])
    world["motion_state"] = "idle"
    return world


def _plant_poses(world: dict) -> dict:
    plant = world.get("bench_truth")
    if isinstance(plant, dict) and plant:
        return plant
    return world["current"]


def _yaw_bias(world: dict) -> float:
    raw = world.get("sensor_bias_yaw_rad", 0.0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise HarnessError("OBSERVATION_REJECTED", "sensor_bias_yaw_rad must be finite")
    return float(raw)


def _estimated_poses(world: dict) -> list[dict]:
    bias = _sensor_bias(world)
    yaw_bias = _yaw_bias(world)
    poses = []
    for object_id, pose in _plant_poses(world).items():
        poses.append({
            "object_id": object_id,
            "position_m": [float(pose["position_m"][i]) + bias[i] for i in range(3)],
            "yaw_rad": float(pose["yaw_rad"]) + yaw_bias,
            "pitch_rad": float(pose.get("pitch_rad", 0.0)),
            "position_cov_m2": SENSOR_POSITION_COV_M2,
            "angle_cov_rad2": SENSOR_ANGLE_COV_RAD2,
        })
    return poses


def _pose_map(source: dict) -> dict:
    return {
        object_id: {
            "position_m": [float(value) for value in pose["position_m"]],
            "yaw_rad": float(pose["yaw_rad"]),
            "pitch_rad": float(pose.get("pitch_rad", 0.0)),
        }
        for object_id, pose in source.items()
    }


def _spot_bundle(world: dict, poses: list[dict]) -> dict:
    actual = {
        item["object_id"]: {
            "position_m": list(item["position_m"]),
            "yaw_rad": item["yaw_rad"],
            "pitch_rad": item["pitch_rad"],
        }
        for item in poses
    }
    nominal_src = world.get("predicted")
    nominal = _pose_map(nominal_src) if isinstance(nominal_src, dict) and nominal_src else actual
    return render_beam(actual, nominal, seed=0, jacobian_scale=1.0, housing_offset_m=(0.0, 0.0),
                       pixel_m=0.0, noise_std_m=0.0)


def _motion_state(world: dict) -> str:
    state = world.get("motion_state", "idle")
    if state not in ("idle", "moving", "unknown"):
        raise HarnessError("OBSERVATION_REJECTED", "motion_state is not idle, moving, or unknown")
    return state


def observation_of(world: dict, camera: str = "synthetic_table", receipt_status: str | None = None) -> dict:
    camera_id = resolve_camera(camera)
    poses = _estimated_poses(world)
    beam = _spot_bundle(world, poses)
    document = {
        "schema_version": OBSERVABLE_SCHEMA,
        "source": SOURCE,
        "camera_id": camera_id,
        "camera_measured": False,
        "frame_id": "optical_table",
        "calibration_id": CALIBRATION_ID,
        "poses": poses,
        "spot_planes": beam["spot_planes"],
        "fringe": beam["fringe"],
        "motion_state": _motion_state(world),
        "receipt_status": receipt_status if receipt_status is not None else "absent",
    }
    try:
        return Observable.model_validate(document).model_dump()
    except ValidationError as exc:
        raise HarnessError("OBSERVATION_REJECTED", "Observable schema rejected", issues=_issues(exc)) from exc


def plant_world(plant: dict, nominal: dict) -> dict:
    return {
        "current": nominal,
        "bench_truth": plant,
        "predicted": nominal,
        "motion_state": "idle",
        "revision": 0,
    }


def apply_command_to_plant(plant: dict, actions: list[dict], scale: float) -> None:
    for action in actions:
        pose = plant[action["object_id"]]
        pose["position_m"] = [
            float(left) + scale * float(right)
            for left, right in zip(pose["position_m"], action["delta_position_m"])
        ]
        pose["yaw_rad"] = float(pose["yaw_rad"]) + scale * float(action.get("delta_yaw_rad", 0.0))
        pitch = float(action.get("delta_pitch_rad", 0.0))
        if "pitch_rad" in pose or pitch:
            pose["pitch_rad"] = float(pose.get("pitch_rad", 0.0)) + scale * pitch


def _centroid_separation(left: dict, right: dict) -> float:
    distances = [
        math.dist(a["centroid_m"], b["centroid_m"])
        for a, b in zip(left["spot_planes"], right["spot_planes"])
    ]
    return max(distances) if distances else 0.0


def readout_certificate(world, actions, *, plan_sha256, pre_obs_sha256, calibration_id, camera):
    camera_id = resolve_camera(camera)
    nominal = deepcopy(world.get("predicted") if isinstance(world.get("predicted"), dict) else _plant_poses(world))
    held = observation_of(plant_world(nominal, nominal), camera_id)
    moved = deepcopy(nominal)
    apply_command_to_plant(moved, actions, 1.0)
    applied = observation_of(plant_world(moved, nominal), camera_id)
    sigma = math.sqrt(SENSOR_POSITION_COV_M2)
    separation = _centroid_separation(held, applied)
    snr = separation / sigma if sigma > 0 else 0.0
    return {
        "plan_sha256": plan_sha256,
        "pre_obs_sha256": pre_obs_sha256,
        "calibration_id": calibration_id,
        "camera_id": camera_id,
        "window_s": 0.2,
        "snr": snr,
        "k_sigma": 3.0,
        "receipt_unresolvable": snr < 3.0,
    }


def classify_readback(observed, applied, held, *, motion_state, receipt_unresolvable):
    if motion_state != "idle" or receipt_unresolvable:
        return "partial_or_ambiguous"
    gap = _centroid_separation(applied, held)
    if gap <= 0:
        return "partial_or_ambiguous"
    toward_applied = _centroid_separation(observed, applied)
    toward_held = _centroid_separation(observed, held)
    if toward_applied < toward_held and toward_applied <= 0.25 * gap:
        return "applied"
    if toward_held < toward_applied and toward_held <= 0.25 * gap:
        return "not_applied"
    return "partial_or_ambiguous"


def estimated_layout(world: dict, camera: str = "synthetic_table") -> dict:
    observation = observation_of(world, camera)
    return {
        item["object_id"]: {
            "position_m": list(item["position_m"]),
            "yaw_rad": item["yaw_rad"],
            "pitch_rad": item["pitch_rad"],
        }
        for item in observation["poses"]
    }


def fault_rows(current: dict, layout: dict, limits: dict) -> tuple[dict, list[dict]]:
    target = poses(layout)
    report = evaluate(current, target, limits)
    rows = []
    for object_id in target:
        position = report["position_errors_m"][object_id]
        angle = report["angle_errors_rad"][object_id]
        if position > limits["position_m"] or angle > limits["angle_rad"]:
            rows.append({
                "object_id": object_id,
                "position_error_m": position,
                "angle_error_rad": angle,
                "position_over": position > limits["position_m"],
                "angle_over": angle > limits["angle_rad"],
            })
    return report, rows


def violation_hash(payload: dict) -> str:
    return digest(encode(payload))


def load_request(request: str, profile_id: str = "auto"):
    if not isinstance(request, str) or not request.strip():
        raise HarnessError("REQUEST_INVALID", "The experiment request cannot be empty")
    if not isinstance(profile_id, str) or not profile_id:
        raise HarnessError("PROFILE_UNKNOWN", "profile_id is invalid")
    known = catalog()
    if profile_id != "auto" and profile_id not in known:
        raise HarnessError("PROFILE_UNKNOWN", f"Unknown profile_id {profile_id}")
    try:
        selected, scene, layout, spec = build_experiment(request)
    except (ValueError, ValidationError) as exc:
        raise HarnessError("EXPERIMENT_REJECTED", str(exc)) from exc
    if profile_id != "auto" and selected != profile_id:
        raise HarnessError(
            "PROFILE_MISMATCH",
            f"The request resolves to {selected}, not {profile_id}",
            resolved_profile_id=selected,
        )
    return selected, scene, layout, spec


def inventory(profile_id: str | None = None) -> dict:
    known = catalog()
    if profile_id in (None, "auto"):
        keys = list(known)
    elif profile_id not in known:
        raise HarnessError("PROFILE_UNKNOWN", f"Unknown profile_id {profile_id}")
    else:
        keys = [profile_id]
    profiles = []
    for key in keys:
        scene, layout = load_experiment(key)
        profiles.append({
            "profile_id": key,
            "title": known[key]["title"],
            "count": known[key]["count"],
            "aliases": list(known[key]["aliases"]),
            "scene_revision": scene.get("scene_revision"),
            "workspace_polygon_m": scene.get("workspace_polygon_m"),
            "minimum_clearance_m": scene.get("minimum_clearance_m"),
            "components": [
                {"object_id": item["object_id"], "movable": bool(item["movable"])}
                for item in layout["components"]
            ],
            "registered_design_tolerance": deepcopy(layout.get("tolerance")),
        })
    return {
        "ok": True,
        "profiles": profiles,
        "enforced_repair_limits": {"position_m": POSITION_LIMIT, "angle_rad": ANGLE_LIMIT},
        "tolerances_are_server_owned": True,
        "source": SOURCE,
        "physical_verified": False,
        "camera_measured": False,
        "motions_sent": 0,
    }


def _issues(exc: ValidationError) -> list[dict]:
    return [{"code": "SCHEMA", "message": error["msg"], "loc": list(error["loc"])} for error in exc.errors()]


def structural_design(intent, design) -> tuple[dict, dict, list[str]]:
    reject_bad_json(intent, "intent")
    reject_bad_json(design, "design")
    try:
        parsed_intent = Intent.model_validate(intent).model_dump()
        parsed_design = Design.model_validate(design).model_dump()
    except ValidationError as exc:
        raise HarnessError("DESIGN_INVALID", "Intent or Design schema rejected", issues=_issues(exc)) from exc
    return parsed_intent, parsed_design, check_design(parsed_intent, parsed_design)


def assert_tolerances(intent: dict, limits: dict) -> None:
    for field, key in (("position_tolerance_m", "position_m"), ("angle_tolerance_rad", "angle_rad")):
        value = intent.get(field)
        if value is not None and value > limits[key]:
            raise HarnessError(
                "TOLERANCE_LOOSENED",
                "Tolerances are server-owned and cannot be loosened",
                field=field,
                limit=limits[key],
                requested=value,
            )


def layout_report(layout: dict, scene: dict, experiment: dict) -> dict:
    try:
        verify_experiment(experiment, experiment["request"])
        verify_target(experiment, layout)
    except ValueError as exc:
        return {"passed": False, "issues": [{"code": "TARGET_MISMATCH", "message": str(exc)}]}
    if experiment.get("source") == "registered_reference" and is_registered(scene):
        return validate_registered_layout(layout, scene, {})
    if experiment.get("source") == "registered_reference":
        return validate_layout(layout, scene, {})
    return {"passed": True, "issues": [], "kind": "experiment_target"}


def assert_layout_not_looser(candidate: dict, reference: dict) -> None:
    tolerance = candidate.get("tolerance") if isinstance(candidate, dict) else None
    reference_tolerance = reference.get("tolerance") if isinstance(reference, dict) else None
    if not isinstance(tolerance, dict) or not isinstance(reference_tolerance, dict):
        raise HarnessError("DESIGN_REJECTED", "target_layout tolerance is missing or not an object")
    for key in ("position_m", "angle_rad"):
        requested = tolerance.get(key)
        limit = reference_tolerance.get(key)
        if isinstance(requested, bool) or not isinstance(requested, (int, float)) or not math.isfinite(requested):
            raise HarnessError("DESIGN_REJECTED", "target_layout tolerance must be a finite number", field=key)
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not math.isfinite(limit):
            raise HarnessError("DESIGN_REJECTED", "stored tolerance is not a finite number", field=key)
        if requested > limit:
            raise HarnessError(
                "TOLERANCE_LOOSENED",
                "A target layout cannot loosen the stored tolerance",
                field=key,
                limit=limit,
                requested=requested,
            )


def assert_design_matches_layout(design: dict, layout: dict) -> None:
    """The analytic design must be this run's target layout, not an unrelated toy that happens to pass."""
    components = design.get("components") if isinstance(design, dict) else None
    layout_components = layout.get("components") if isinstance(layout, dict) else None
    if not isinstance(components, list) or not isinstance(layout_components, list):
        raise HarnessError("DESIGN_TARGET_MISMATCH", "design components do not match the run layout")
    layout_by_id = {}
    for item in layout_components:
        if not isinstance(item, dict) or not isinstance(item.get("object_id"), str):
            raise HarnessError("DESIGN_TARGET_MISMATCH", "run layout components are malformed")
        layout_by_id[item["object_id"]] = item
    design_by_id = {}
    for item in components:
        if not isinstance(item, dict) or not isinstance(item.get("object_id"), str):
            raise HarnessError("DESIGN_TARGET_MISMATCH", "design components do not match the run layout")
        if item["object_id"] in design_by_id:
            raise HarnessError("DESIGN_TARGET_MISMATCH", "design component ids are not unique")
        design_by_id[item["object_id"]] = item
    if set(design_by_id) != set(layout_by_id):
        raise HarnessError("DESIGN_TARGET_MISMATCH", "design component ids do not match the run layout")
    target = poses(layout)
    for object_id, item in design_by_id.items():
        pose = target[object_id]
        position = item.get("position_m")
        yaw = item.get("yaw_rad")
        if item.get("movable") is not layout_by_id[object_id].get("movable") or not _close_vec(position, pose["position_m"]) or not _close_angle(yaw, pose["yaw_rad"]):
            raise HarnessError(
                "DESIGN_TARGET_MISMATCH",
                "design pose or movable flag does not match the run layout",
                object_id=object_id,
            )


def _close_vec(got, expected) -> bool:
    if not isinstance(got, list) or not isinstance(expected, list) or len(got) != len(expected):
        return False
    try:
        return all(math.isfinite(float(item)) and abs(float(item) - float(other)) <= 1e-9 for item, other in zip(got, expected))
    except (TypeError, ValueError):
        return False


def _close_angle(got, expected) -> bool:
    try:
        return math.isfinite(float(got)) and abs(angle_delta(float(got), float(expected))) <= 1e-9
    except (TypeError, ValueError):
        return False


def component_flags(layout: dict) -> tuple[set[str], set[str]]:
    movable = {item["object_id"] for item in layout["components"] if item["movable"]}
    fixed = {item["object_id"] for item in layout["components"] if not item["movable"]}
    return movable, fixed


def plan_repair(layout: dict, world: dict, limits: dict, target_object_id, operation):
    current = estimated_layout(world)
    target = poses(layout)
    report, rows = fault_rows(current, layout, limits)
    by_id = {row["object_id"]: row for row in rows}
    movable, fixed = component_flags(layout)
    if target_object_id is not None:
        if target_object_id in fixed:
            raise HarnessError(
                "REPAIR_SCOPE_REJECTED",
                "A fixed component cannot be targeted",
                object_id=target_object_id,
            )
        if target_object_id not in movable and target_object_id not in fixed:
            raise HarnessError(
                "REPAIR_SCOPE_REJECTED",
                "Unknown component",
                object_id=target_object_id,
            )
        if target_object_id not in by_id:
            raise HarnessError(
                "REPAIR_SCOPE_REJECTED",
                "Only a component proven out of tolerance may be repaired",
                object_id=target_object_id,
            )
        object_id = target_object_id
    else:
        if not rows:
            raise HarnessError("NOTHING_TO_REPAIR", "No component is out of tolerance")
        position_rows = [row for row in rows if row["position_over"]]
        pool = position_rows or rows
        object_id = max(pool, key=lambda row: (row["position_error_m"], row["angle_error_rad"]))["object_id"]
    row = by_id[object_id]
    if operation is None:
        operation = "translate" if row["position_over"] else "align"
    if operation not in ("translate", "align"):
        raise HarnessError("REPAIR_SCOPE_REJECTED", "Repair operation must be translate or align")
    if operation == "translate" and not row["position_over"]:
        raise HarnessError(
            "REPAIR_SCOPE_REJECTED",
            "Translate requires a position fault on that component",
            object_id=object_id,
        )
    if operation == "align" and not row["angle_over"]:
        raise HarnessError(
            "REPAIR_SCOPE_REJECTED",
            "Align requires an angle fault on that component",
            object_id=object_id,
        )
    action = command_action(object_id, operation, current[object_id], target[object_id])
    return operation, [object_id], [action], report


def plan_assembly(layout: dict, world: dict):
    if world["revision"] != 0:
        raise HarnessError("STALE_WORLD_REVISION", "Assembly is only valid at world revision 0")
    current = world["current"]
    target = poses(layout)
    movable = [item["object_id"] for item in layout["components"] if item["movable"]]
    actions = [command_action(object_id, "place", current[object_id], target[object_id]) for object_id in movable]
    return "assembly", movable, actions


def canonical_plan(*, scene, layout, options, experiment, world, phase, allowed, actions) -> tuple[dict, bytes]:
    plan = {
        "schema_version": SCHEMA,
        "source": SOURCE,
        "scene_revision": scene["scene_revision"],
        "frame_id": "optical_table",
        "position_unit": "m",
        "angle_unit": "rad",
        "world_revision": world["revision"],
        "current_sha256": digest(encode(world["current"])),
        "target_sha256": digest(encode(layout)),
        "assumptions_sha256": digest(encode(options)),
        "experiment_sha256": experiment["contract_sha256"],
        "phase": phase,
        "allowed_object_ids": list(allowed),
        "actions": actions,
    }
    try:
        dumped = complete_plan(plan, world["current"])
    except PlanRejected as exc:
        raise HarnessError(exc.code, exc.message) from exc
    except ValidationError as exc:
        raise HarnessError("PLAN_REJECTED", "AlgorithmPlan schema rejected", issues=_issues(exc)) from exc
    return dumped, encode(dumped)


def _map_sim_error(message: str) -> str:
    text = message.lower()
    if "stale" in text:
        return "STALE_WORLD_REVISION"
    if "fixed" in text or "single-object" in text or "authorization" in text or "scope" in text:
        return "REPAIR_SCOPE_REJECTED"
    if "hash" in text or "changed" in text or "does not match" in text or "tamper" in text:
        return "PROVENANCE_REJECTED"
    return "SIM_REJECTED"


def _graph_state(*, request, experiment, scene, layout, options, world, plan_path, plan_sha, plan, result=None,
                 artifact_path=None, artifact_sha=None) -> dict:
    state = {
        "request": request,
        "algorithm_experiment": experiment,
        "layout": layout,
        "scene": scene,
        "provider": "agent" if plan.get("phase") == "assembly" else "replay",
        "plan_path": plan_path,
        "plan_sha256": plan_sha,
        "algorithm_state": world,
        "algorithm_options": options,
        "algorithm_decisions": [{
            "node": "controller",
            "target_object_ids": list(plan["allowed_object_ids"]),
        }],
    }
    if result is not None:
        state["algorithm_result"] = result
    if artifact_path is not None:
        state["artifact_path"] = artifact_path
        state["artifact_sha256"] = artifact_sha
    return state


def accept_plan_file(root: Path, **kwargs):
    raw = read_bytes(root / kwargs["plan_path"])
    try:
        plan = parse_plan(decode_json(raw.decode()))
    except PlanRejected as exc:
        raise HarnessError(exc.code, exc.message) from exc
    services = AlgorithmServices(root, ServiceFault)
    try:
        services.plan(_graph_state(plan=plan, **kwargs))
    except (ValueError, ServiceFault) as exc:
        raise HarnessError(_map_sim_error(str(exc)), str(exc)) from exc
    return plan


def apply_simulation(root: Path, staging: Path, **kwargs):
    plan = accept_plan_file(root, **kwargs)
    services = AlgorithmServices(root, ServiceFault)
    try:
        return services.sim(_graph_state(plan=plan, **kwargs), staging, 1)
    except (ValueError, ServiceFault) as exc:
        raise HarnessError(_map_sim_error(str(exc)), str(exc)) from exc


def verify_simulation(root: Path, **kwargs):
    raw = read_bytes(root / kwargs["plan_path"])
    try:
        plan = parse_plan(decode_json(raw.decode()))
    except PlanRejected as exc:
        raise HarnessError(exc.code, exc.message) from exc
    services = AlgorithmServices(root, ServiceFault)
    try:
        return services.verify_archive(_graph_state(plan=plan, **kwargs))
    except (ValueError, ServiceFault) as exc:
        raise HarnessError("INDEPENDENT_RECOMPUTE_FAILED", str(exc)) from exc


def run_suite(suite, intent, design):
    reject_bad_json(suite, "test_suite")
    parsed_intent, parsed_design, issues = structural_design(intent, design)
    try:
        TestSuite.model_validate(suite)
    except ValidationError as exc:
        raise HarnessError("TEST_SUITE_INVALID", "TestSuite schema rejected", issues=_issues(exc)) from exc
    # Re-encode so a non-finite number cannot hide inside a nested value.
    suite = decode_json(encode(suite).decode())
    report = evaluate_suite(suite, parsed_intent, parsed_design)
    return report, parsed_intent, parsed_design, issues


def out_of_tolerance_ids(result: dict) -> list[str]:
    limits = result["limits"]
    found = []
    for object_id, value in result["position_errors_m"].items():
        if value > limits["position_m"] or result["angle_errors_rad"][object_id] > limits["angle_rad"]:
            found.append(object_id)
    return sorted(found)


def sim_violation_payload(result: dict) -> dict:
    limits = result["limits"]
    return {
        "kind": "sim",
        "mechanical_passed": result["mechanical_passed"],
        "optical_passed": result["optical_passed"],
        "position_errors_m": result["position_errors_m"],
        "angle_errors_rad": result["angle_errors_rad"],
        "limits": {"position_m": limits["position_m"], "angle_rad": limits["angle_rad"]},
    }


def definition_matches(spec: dict, candidate) -> None:
    reject_bad_json(candidate, "experiment_definition")
    try:
        parsed = ExperimentDefinition.model_validate(candidate).model_dump()
    except ValidationError as exc:
        raise HarnessError("EXPERIMENT_REJECTED", "ExperimentDefinition schema rejected", issues=_issues(exc)) from exc
    stored = []
    for item in spec["components"]:
        stored.append({
            "object_id": item["object_id"],
            "label": item.get("label", ""),
            "position_m": item["position_m"],
            "yaw_rad": item.get("yaw_rad", 0.0),
            "movable": item["movable"],
        })
    if parsed["components"] != stored or parsed["title"] != spec["title"]:
        raise HarnessError("EXPERIMENT_CHANGED", "The experiment definition does not match this run")

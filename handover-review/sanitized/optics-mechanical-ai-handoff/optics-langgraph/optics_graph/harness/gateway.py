"""Harness gateway: provenance, schema checks, idempotency, and the independent verdict.

Coding agents choose the next atomic call. This module refuses to loosen a tolerance,
sign a human approval, move real hardware, or trust a verbal summary.
"""

from __future__ import annotations

import hmac
import secrets
import shutil
from copy import deepcopy
import threading
import time
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from ..algorithm_sim import SOURCE
from ..settings import DATA
from ..sim_io import decode_json, read_json
from ..team_artifacts import digest, encode
from . import tools
from .budget import breaker_message, check_wall, consume, normalize_budgets, note_failure, note_success
from .errors import HarnessError
from .ledger import FILE_LIMIT, Ledger, assert_isolated

_REDACT = {"human_approval_token", "token", "api_key", "authorization"}


class Gateway:
    def __init__(self, data_dir: Path | str):
        self.data = assert_isolated(Path(data_dir), DATA)
        self.ledger = Ledger(self.data)
        self._lock = threading.Lock()

    # ---- public tools -----------------------------------------------------------------
    def run_init(self, request, profile_id="auto", algorithm_options=None, budgets=None):
        return self._call("run_init", {
            "request": request, "profile_id": profile_id,
            "algorithm_options": algorithm_options, "budgets": budgets,
        }, lambda holder: self._run_init(holder, request, profile_id, algorithm_options, budgets))

    def inventory_list(self, profile_id=None):
        tools.reject_bad_json(profile_id, "profile_id")
        return tools.inventory(profile_id)

    def bench_observe(self, run_id, camera="synthetic_table"):
        return self._call("bench_observe", {"run_id": run_id, "camera": camera},
                          lambda holder: self._bench_observe(holder, run_id, camera))

    def design_validate(self, run_id, target_layout=None, experiment_definition=None,
                        intent=None, design=None, test_suite=None):
        return self._call("design_validate", {
            "run_id": run_id, "target_layout": target_layout, "experiment_definition": experiment_definition,
            "intent": intent, "design": design, "test_suite": test_suite,
        }, lambda holder: self._design_validate(
            holder, run_id, target_layout, experiment_definition, intent, design, test_suite))

    def optics_test_eval(self, run_id, test_suite, intent, design):
        return self._call("optics_test_eval", {
            "run_id": run_id, "test_suite": test_suite, "intent": intent, "design": design,
        }, lambda holder: self._optics_test_eval(holder, run_id, test_suite, intent, design))

    def motion_plan(self, run_id, design_cert_sha256, phase="auto", target_object_id=None, operation=None):
        return self._call("motion_plan", {
            "run_id": run_id, "design_cert_sha256": design_cert_sha256, "phase": phase,
            "target_object_id": target_object_id, "operation": operation,
        }, lambda holder: self._motion_plan(
            holder, run_id, design_cert_sha256, phase, target_object_id, operation))

    def sim_execute(self, run_id, plan_sha256, scope="algorithm_v1"):
        return self._call("sim_execute", {"run_id": run_id, "plan_sha256": plan_sha256, "scope": scope},
                          lambda holder: self._sim_execute(holder, run_id, plan_sha256, scope))

    def evidence_read(self, run_id, uri, section="summary"):
        return self._call("evidence_read", {"run_id": run_id, "uri": uri, "section": section},
                          lambda holder: self._evidence_read(holder, run_id, uri, section))

    def arm_request_approval(self, run_id, plan_sha256, artifact_sha256, summary=""):
        return self._call("arm_request_approval", {
            "run_id": run_id, "plan_sha256": plan_sha256, "artifact_sha256": artifact_sha256, "summary": summary,
        }, lambda holder: self._arm_request_approval(holder, run_id, plan_sha256, artifact_sha256, summary))

    def arm_execute(self, run_id, plan_sha256, artifact_sha256, human_approval_token, simulate_unknown=False,
                    hidden_outcome=None):
        return self._call("arm_execute", {
            "run_id": run_id, "plan_sha256": plan_sha256, "artifact_sha256": artifact_sha256,
            "human_approval_token": human_approval_token, "simulate_unknown": simulate_unknown,
        }, lambda holder: self._arm_execute(
            holder, run_id, plan_sha256, artifact_sha256, human_approval_token, simulate_unknown, hidden_outcome))

    def arm_verify_unknown(self, run_id, camera="synthetic_table"):
        return self._call("arm_verify_unknown", {"run_id": run_id, "camera": camera},
                          lambda holder: self._arm_verify_unknown(holder, run_id, camera))

    def finish_run(self, run_id, artifact_sha256, summary=""):
        return self._call("finish_run", {
            "run_id": run_id, "artifact_sha256": artifact_sha256, "summary": summary,
        }, lambda holder: self._finish_run(holder, run_id, artifact_sha256, summary))

    def approve_execution(self, run_id, approval_request_id):
        """Operator-only. Not an MCP tool. Agents must not call this to mint a token."""
        return self._call("operator_approve", {
            "run_id": run_id, "approval_request_id": approval_request_id,
        }, lambda holder: self._approve_execution(holder, run_id, approval_request_id))

    # ---- call wrapper -----------------------------------------------------------------
    def _call(self, tool, args, fn):
        started = time.perf_counter()
        holder = {}
        with self._lock:
            try:
                tools.reject_bad_json(args, tool)
                result = fn(holder)
            except HarnessError as exc:
                result = exc.to_dict()
                if exc.state is not None:
                    holder["state"] = exc.state
            state = holder.get("state")
            if state is not None:
                self._log_and_save(state, tool, args, result, started)
            return result

    def _raise(self, state, code, message, **details):
        raise HarnessError(code, message, state=state, **details)

    def _bind(self, state, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except HarnessError as exc:
            if exc.state is None:
                exc.state = state
            raise

    def _open(self, holder, run_id) -> tuple[Path, dict]:
        run_dir = self.ledger.run_dir(run_id)
        state = self.ledger.load_state(run_dir)
        holder["state"] = state
        if state.get("run_id") != run_id:
            self._raise(state, "LEDGER_REJECTED", "state.json does not belong to this run")
        return run_dir, state

    def _guard(self, state, kind):
        if state.get("lock") == "HARD_LOCKED" or state.get("status") == "locked_failed":
            self._raise(state, "HARD_LOCKED",
                        "Run is locked_failed and refuses further mutating calls.", lock="HARD_LOCKED")
        if state.get("status") in ("passed", "failed"):
            self._raise(state, "RUN_FINISHED",
                        "A verdict is already recorded; mutating calls are refused.")
        receipt = state.get("execution_receipt") or {}
        if receipt.get("status") == "unknown":
            state["lock"] = "HARD_LOCKED"
            state["status"] = "locked_failed"
            self._raise(state, "HARD_LOCKED",
                        "Execution status is unknown. The run is HARD_LOCKED and cannot be retried.",
                        lock="HARD_LOCKED")
        try:
            check_wall(state)
            if kind in ("validate", "motion", "sim"):
                if state.get("status") == "awaiting_approval":
                    self._raise(state, "APPROVAL_PENDING",
                                "Run is awaiting approval; validation and motion are paused.")
                consume(state, kind)
        except HarnessError as exc:
            exc.state = state
            raise

    def _lock_unknown(self, state, plan_sha, artifact_sha):
        receipt = {
            "source": SOURCE, "status": "unknown", "motions_sent": 0, "physical_verified": False,
            "camera_measured": False, "plan_hash": plan_sha, "artifact_sha256": artifact_sha,
        }
        state["execution_receipt"] = receipt
        state["lock"] = "HARD_LOCKED"
        state["status"] = "locked_failed"
        self._raise(state, "ALGORITHM_EXECUTION_UNKNOWN",
                    "Execution status is unknown. The run is HARD_LOCKED and cannot be retried.",
                    lock="HARD_LOCKED", status="locked_failed")

    def _plan_actions(self, state, run_dir, plan_sha):
        raw = self._plan_bytes(state, run_dir, plan_sha)
        try:
            plan = decode_json(raw.decode())
        except ValueError as exc:
            self._raise(state, "PLAN_REJECTED", str(exc))
        actions = plan.get("actions") if isinstance(plan, dict) else None
        if not isinstance(actions, list):
            self._raise(state, "PLAN_REJECTED", "plan actions are missing")
        return actions

    def _readout_certificate(self, state, run_dir, plan_sha):
        actions = self._plan_actions(state, run_dir, plan_sha)
        pre = self._bind(state, tools.observation_of, state["world"], "beam_cam", None)
        return tools.readout_certificate(
            state["world"], actions, plan_sha256=plan_sha, pre_obs_sha256=digest(encode(pre)),
            calibration_id=pre["calibration_id"], camera="beam_cam")

    def _conceal_plant(self, state, run_dir, plan_sha, outcome):
        if outcome not in ("applied", "not_applied", "partial", "late_start", "noisy"):
            self._raise(state, "JSON_REJECTED", "hidden outcome is not a simulated plant result")
        actions = self._plan_actions(state, run_dir, plan_sha)
        world = state["world"]
        if not isinstance(world.get("bench_truth"), dict):
            world["bench_truth"] = deepcopy(world["current"])
        if not isinstance(world.get("predicted"), dict):
            world["predicted"] = deepcopy(world["current"])
        scale = {"applied": 1.0, "late_start": 1.0, "partial": 0.5}.get(outcome, 0.0)
        if scale:
            tools.apply_command_to_plant(world["bench_truth"], actions, scale)
        if outcome == "late_start":
            world["motion_state"] = "moving"
        elif outcome == "noisy" and actions:
            world["sensor_bias_m"] = [0.5 * float(item) for item in actions[0]["delta_position_m"]]
            world["sensor_bias_yaw_rad"] = 0.5 * max(abs(float(action.get("delta_yaw_rad", 0.0))) for action in actions)
            world["motion_state"] = "idle"
        else:
            world["motion_state"] = "idle"

    def _arm_verify_unknown(self, holder, run_id, camera):
        run_dir, state = self._open(holder, run_id)
        receipt = state.get("execution_receipt") or {}
        if receipt.get("status") != "unknown" or state.get("lock") != "HARD_LOCKED":
            self._raise(state, "VERIFY_REQUIRES_UNKNOWN",
                        "verify is only available for a HARD_LOCKED unknown receipt")
        certificate = state.get("readout_cert") or {}
        if certificate.get("plan_sha256") != receipt.get("plan_hash"):
            self._raise(state, "VERIFY_REQUIRES_UNKNOWN",
                        "no pre-dispatch readout certificate is bound to this plan")
        frozen_receipt = dict(receipt)
        frozen_lock = state.get("lock")
        frozen_motions = state.get("motions_sent")
        camera_id = self._bind(state, tools.resolve_camera, camera)
        if camera_id != certificate.get("camera_id"):
            self._raise(state, "VERIFY_CERT_MISMATCH", "camera_id does not match the pre-dispatch certificate")
        actions = self._plan_actions(state, run_dir, receipt["plan_hash"])
        nominal = state["world"].get("predicted") or state["world"]["current"]
        moved = deepcopy(nominal)
        tools.apply_command_to_plant(moved, actions, 1.0)
        held = tools.observation_of(tools.plant_world(nominal, nominal), camera_id, "unknown")
        applied = tools.observation_of(tools.plant_world(moved, nominal), camera_id, "unknown")
        observed = self._bind(state, tools.observation_of, state["world"], camera, "unknown")
        if observed.get("calibration_id") != certificate.get("calibration_id"):
            self._raise(state, "CALIBRATION_MISMATCH", "observation calibration_id does not match the certificate")
        verdict = tools.classify_readback(
            observed, applied, held,
            motion_state=state["world"].get("motion_state", "idle"),
            receipt_unresolvable=bool(certificate.get("receipt_unresolvable")),
        )
        obs_sha = digest(encode(observed))
        obs_path = run_dir / "observations" / f"{obs_sha}.json"
        if not obs_path.exists():
            self.ledger.write_json_new(obs_path, observed)
        advisory = {
            "schema_version": "harness-verify-advisory/v1",
            "run_id": state["run_id"],
            "plan_sha256": receipt["plan_hash"],
            "obs_sha256": obs_sha,
            "camera_id": observed["camera_id"],
            "calibration_id": observed["calibration_id"],
            "verdict": verdict,
            "advisory_only": True,
            "lock_cleared": False,
            "resend_authorized": False,
            "receipt_replaced": False,
            "receipt_unresolvable": bool(certificate.get("receipt_unresolvable")),
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }
        evidence_sha = digest(encode(advisory))
        evidence_path = run_dir / "reports" / f"verify-{evidence_sha}.json"
        if not evidence_path.exists():
            self.ledger.write_json_new(evidence_path, advisory)
        if (state.get("execution_receipt") != frozen_receipt or state.get("lock") != frozen_lock
                or state.get("motions_sent") != frozen_motions):
            self._raise(state, "VERIFY_MUTATED", "verify changed the receipt or the lock")
        return {
            "ok": True,
            "verdict": verdict,
            "advisory_only": True,
            "lock_cleared": False,
            "resend_authorized": False,
            "receipt_replaced": False,
            "receipt_unresolvable": bool(certificate.get("receipt_unresolvable")),
            "obs_sha256": obs_sha,
            "evidence_sha256": evidence_sha,
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }

    # ---- run lifecycle ----------------------------------------------------------------
    def _run_init(self, holder, request, profile_id, algorithm_options, budgets):
        options = tools.parse_options(algorithm_options)
        limits = normalize_budgets(budgets)
        selected, scene, layout, spec = self._bind(None, tools.load_request, request, profile_id or "auto")
        run_id = secrets.token_hex(16)
        run_dir = self.ledger.allocate(run_id)
        body = {
            "schema_version": "harness-input/v1",
            "request": request,
            "profile_id": profile_id or "auto",
            "resolved_profile_id": selected,
            "algorithm_options": options,
            "budgets": limits,
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }
        input_sha = digest(encode(body))
        document = dict(body)
        document["input_sha256"] = input_sha
        self.ledger.write_json_new(run_dir / "input.json", document)
        world = tools.seed_world(layout, options)
        state = {
            "schema_version": "harness-state/v1",
            "run_id": run_id,
            "status": "running",
            "lock": None,
            "request": request,
            "profile_id": selected,
            "input_sha256": input_sha,
            "scene": scene,
            "layout": layout,
            "experiment": spec,
            "algorithm_options": options,
            "world": world,
            "budgets": limits,
            "counters": {"validate": 0, "motion": 0, "sim": 0},
            "started_at": time.time(),
            "last_violation_hash": None,
            "violation_streak": 0,
            "tool_seq": 0,
            "plans": {},
            "sims": {},
            "idempotency": {},
            "design_certs": [],
            "test_suite": None,
            "test_intent": None,
            "test_design": None,
            "test_report": None,
            "test_report_sha256": None,
            "test_suite_sha256": None,
            "approval_request_sha256": None,
            "execution_receipt": None,
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }
        holder["state"] = state
        self.ledger.save_state(run_dir, state)
        return {
            "ok": True, "run_id": run_id, "profile_id": selected, "input_sha256": input_sha,
            "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0,
            "uri": f"harness-runs/{run_id}/input.json",
        }

    def _bench_observe(self, holder, run_id, camera):
        run_dir, state = self._open(holder, run_id)
        receipt = (state.get("execution_receipt") or {}).get("status")
        observation = self._bind(state, tools.observation_of, state["world"], camera, receipt)
        blob = encode(observation)
        obs_sha = digest(blob)
        path = run_dir / "observations" / f"{obs_sha}.json"
        if not path.exists():
            self.ledger.write_json_new(path, observation)
        return {
            "ok": True, "observation": observation, "obs_sha256": obs_sha,
            "uri": f"observations/{obs_sha}.json",
            "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0,
        }

    def _design_validate(self, holder, run_id, target_layout, experiment_definition, intent, design, test_suite):
        run_dir, state = self._open(holder, run_id)
        self._guard(state, "validate")
        if experiment_definition is not None:
            self._bind(state, tools.definition_matches, state["experiment"], experiment_definition)
        layout = state["layout"]
        if target_layout is not None:
            tools.reject_bad_json(target_layout, "target_layout")
            self._bind(state, tools.assert_layout_not_looser, target_layout, state["layout"])
            layout = target_layout
        report = tools.layout_report(layout, state["scene"], state["experiment"])
        suite_sha = report_sha = None
        if any(item is not None for item in (intent, design, test_suite)):
            if intent is None or design is None:
                self._raise(state, "TEST_CONTEXT_MISSING", "intent and design are both required when either is set")
            parsed_intent, parsed_design, issues = self._bind(state, tools.structural_design, intent, design)
            self._bind(state, tools.assert_tolerances, parsed_intent, tools.repair_limits(state["experiment"]))
            if issues:
                report = {"passed": False, "issues": [{"code": "DESIGN_STRUCTURE", "message": item} for item in issues]}
            elif test_suite is not None:
                pure, parsed_intent, parsed_design, structure = self._bind(
                    state, tools.run_suite, test_suite, parsed_intent, parsed_design)
                self._bind(state, tools.assert_design_matches_layout, parsed_design, state["layout"])
                if structure or not pure.get("passed"):
                    report = {"passed": False, "issues": [
                        {"code": "OPTICAL_TEST_FAILED", "message": "Analytic tests did not pass", "report": pure},
                        *[{"code": "DESIGN_STRUCTURE", "message": item} for item in structure],
                    ]}
                else:
                    suite_sha = digest(encode(test_suite))
                    report_sha = digest(encode(pure))
                    self._store_report(run_dir, state, test_suite, parsed_intent, parsed_design, pure, suite_sha, report_sha)
            else:
                self._bind(state, tools.assert_design_matches_layout, parsed_design, state["layout"])
        if not report.get("passed"):
            payload = {"kind": "design", "issues": report.get("issues", [])}
            self._counterexample(state, payload, "DESIGN_REJECTED", "Design validation failed")
        note_success(state)
        cert = {
            "schema_version": "harness-design-cert/v1",
            "run_id": state["run_id"],
            "initial_sha256": state["input_sha256"],
            "target_sha256": digest(encode(state["layout"])),
            "experiment_sha256": state["experiment"]["contract_sha256"],
            "world_revision": state["world"]["revision"],
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
        }
        if suite_sha and report_sha:
            cert["test_suite_sha256"] = suite_sha
            cert["test_report_sha256"] = report_sha
        sha = digest(encode(cert))
        path = run_dir / "certs" / f"design-{sha}.json"
        if not path.exists():
            self.ledger.write_json_new(path, cert)
        if sha not in state["design_certs"]:
            state["design_certs"].append(sha)
        return {
            "ok": True, "design_cert_sha256": sha, "world_revision": state["world"]["revision"],
            "target_sha256": cert["target_sha256"], "experiment_sha256": cert["experiment_sha256"],
            "initial_sha256": cert["initial_sha256"], "test_suite_sha256": suite_sha,
            "test_report_sha256": report_sha, "uri": f"certs/design-{sha}.json",
            "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0,
        }

    def _optics_test_eval(self, holder, run_id, test_suite, intent, design):
        run_dir, state = self._open(holder, run_id)
        self._guard(state, "validate")
        pure, parsed_intent, parsed_design, issues = self._bind(
            state, tools.run_suite, test_suite, intent, design)
        self._bind(state, tools.assert_tolerances, parsed_intent, tools.repair_limits(state["experiment"]))
        self._bind(state, tools.assert_design_matches_layout, parsed_design, state["layout"])
        suite_sha = digest(encode(test_suite))
        report_sha = digest(encode(pure))
        passed = bool(pure.get("passed")) and not issues
        self._store_report(
            run_dir, state, test_suite, parsed_intent, parsed_design, pure, suite_sha, report_sha, bind=passed)
        if not passed:
            payload = {"kind": "tests", "issues": issues, "tests": [
                {"id": item.get("id"), "status": item.get("status")} for item in pure.get("tests", [])
            ]}
            self._counterexample(state, payload, "OPTICAL_TEST_FAILED", "Analytic tests did not pass")
        note_success(state)
        return {
            "ok": True, "passed": True, "tests": pure.get("tests", []), "deferred": pure.get("deferred", []),
            "test_report_sha256": report_sha, "test_suite_sha256": suite_sha,
            "structure_issues": issues, "physical_verified": False, "source": SOURCE,
            "camera_measured": False, "motions_sent": 0,
            "uri": f"reports/test-{report_sha}.json",
        }

    def _motion_plan(self, holder, run_id, design_cert_sha256, phase, target_object_id, operation):
        run_dir, state = self._open(holder, run_id)
        self._guard(state, "motion")
        if not isinstance(design_cert_sha256, str) or len(design_cert_sha256) != 64:
            self._raise(state, "CERT_REJECTED", "design_cert_sha256 is missing or malformed")
        cert = self._read_cert(state, run_dir, "design", design_cert_sha256)
        if (cert.get("run_id") != state["run_id"] or cert.get("initial_sha256") != state["input_sha256"]
                or cert.get("experiment_sha256") != state["experiment"]["contract_sha256"]
                or cert.get("target_sha256") != digest(encode(state["layout"]))
                or cert.get("world_revision") != state["world"]["revision"]):
            self._raise(state, "STALE_WORLD_REVISION" if cert.get("world_revision") != state["world"]["revision"]
                        else "CERT_REJECTED",
                        "design certificate does not match this run, target, or world revision")
        if phase not in ("auto", "repair", "assembly"):
            self._raise(state, "PHASE_REJECTED", "phase must be auto, repair, or assembly")
        limits = tools.repair_limits(state["experiment"])
        if phase == "assembly" or (phase == "auto" and operation == "place"):
            phase_name, allowed, actions = self._bind(state, tools.plan_assembly, state["layout"], state["world"])
            operation_name = "place"
        else:
            phase_name = "repair"
            operation_name, allowed, actions, _report = self._bind(
                state, tools.plan_repair, state["layout"], state["world"], limits, target_object_id,
                None if operation in (None, "auto") else operation)
        _dumped, raw = self._bind(
            state, tools.canonical_plan, scene=state["scene"], layout=state["layout"],
            options=state["algorithm_options"], experiment=state["experiment"], world=state["world"],
            phase=phase_name, allowed=allowed, actions=actions)
        plan_sha = digest(raw)
        plan_path = f"team/controller-{state['counters']['motion']:02d}/plan.json"
        team_file = run_dir / plan_path
        public = run_dir / "plans" / plan_sha / "plan.json"
        created = []
        try:
            if not team_file.exists():
                self.ledger.write_new(team_file, raw)
                created.append(team_file)
            if not public.exists():
                self.ledger.write_new(public, raw)
                created.append(public)
            self._bind(state, tools.accept_plan_file, run_dir, request=state["request"],
                       experiment=state["experiment"], scene=state["scene"], layout=state["layout"],
                       options=state["algorithm_options"], world=state["world"], plan_path=plan_path,
                       plan_sha=plan_sha)
        except HarnessError:
            for path in created:
                if path.is_file() and not path.is_symlink():
                    path.unlink()
            raise
        plan_cert = {
            "schema_version": "harness-plan-cert/v1", "run_id": state["run_id"], "plan_sha256": plan_sha,
            "design_cert_sha256": design_cert_sha256, "world_revision": state["world"]["revision"],
            "current_sha256": digest(encode(state["world"]["current"])), "phase": phase_name,
            "operation": operation_name, "allowed_object_ids": list(allowed),
            "source": SOURCE, "physical_verified": False,
        }
        plan_cert_sha = digest(encode(plan_cert))
        cert_path = run_dir / "certs" / f"plan-{plan_cert_sha}.json"
        if not cert_path.exists():
            self.ledger.write_json_new(cert_path, plan_cert)
        state["plans"][plan_sha] = {
            "plan_path": plan_path, "plan_uri": f"plans/{plan_sha}/plan.json",
            "design_cert_sha256": design_cert_sha256, "plan_cert_sha256": plan_cert_sha,
            "world_revision": state["world"]["revision"], "phase": phase_name, "operation": operation_name,
            "allowed_object_ids": list(allowed),
            "current_sha256": plan_cert["current_sha256"],
        }
        return {
            "ok": True, "plan_sha256": plan_sha, "plan_uri": f"plans/{plan_sha}/plan.json",
            "plan_cert_sha256": plan_cert_sha, "phase": phase_name, "operation": operation_name,
            "world_revision": state["world"]["revision"], "allowed_object_ids": list(allowed),
            "actions": actions, "source": SOURCE, "physical_verified": False,
            "camera_measured": False, "motions_sent": 0,
        }

    def _sim_execute(self, holder, run_id, plan_sha256, scope):
        _run_dir, state = self._open(holder, run_id)
        if scope != "algorithm_v1":
            self._raise(state, "SCOPE_REJECTED", "scope must be algorithm_v1")
        if state.get("lock") == "HARD_LOCKED" or state.get("status") == "locked_failed":
            self._raise(state, "HARD_LOCKED", "Run is locked_failed and refuses further mutating calls.",
                        lock="HARD_LOCKED")
        if state.get("status") in ("passed", "failed"):
            self._raise(state, "RUN_FINISHED", "A verdict is already recorded; mutating calls are refused.")
        key = digest(encode({"args": {"plan_sha256": plan_sha256, "scope": scope},
                             "run_id": state["run_id"], "tool": "sim_execute"}))
        recorded = (state.get("idempotency") or {}).get(key)
        if recorded is not None:
            if recorded.get("circuit_breaker_tripped"):
                self._raise(state, "CIRCUIT_BREAKER_TRIPPED", breaker_message(),
                            violation_hash=recorded.get("violation_hash"),
                            idempotent_replay=True, circuit_breaker_tripped=True)
            replay = dict(recorded)
            replay["idempotent_replay"] = True
            replay["ok"] = True
            return replay
        self._guard(state, "sim")
        record = (state.get("plans") or {}).get(plan_sha256)
        if not isinstance(plan_sha256, str) or record is None:
            self._raise(state, "PLAN_NOT_FOUND", "plan_sha256 is not in this run")
        raw = self._plan_bytes(state, self.ledger.run_dir(state["run_id"]), plan_sha256)
        if digest(raw) != plan_sha256:
            self._raise(state, "PLAN_TAMPERED", "plan.json bytes do not match plan_sha256")
        plan = decode_json(raw.decode())
        current_sha = digest(encode(state["world"]["current"]))
        if plan.get("world_revision") != state["world"]["revision"] or plan.get("current_sha256") != current_sha:
            self._raise(state, "STALE_WORLD_REVISION",
                        "The plan was built against a different world revision or bench hash")
        run_dir = self.ledger.run_dir(state["run_id"])
        staging = run_dir / "sim" / f"_staging-{state['counters']['sim']:02d}"
        if staging.exists() or staging.is_symlink():
            self._raise(state, "SIM_REJECTED", "A simulation staging directory already exists")
        staging.mkdir(parents=True)
        try:
            out = self._bind(
                state, tools.apply_simulation, run_dir, staging, request=state["request"],
                experiment=state["experiment"], scene=state["scene"], layout=state["layout"],
                options=state["algorithm_options"], world=state["world"], plan_path=record["plan_path"],
                plan_sha=plan_sha256)
            artifact_sha = out["artifact_sha256"]
            final = run_dir / "sim" / artifact_sha
            if final.exists():
                self._raise(state, "SIM_REJECTED", "artifact already exists")
            staging.rename(final)
        except Exception:
            if staging.is_dir() and not staging.is_symlink():
                shutil.rmtree(staging)
            raise
        result = read_json(final / "simulation.json")
        state["world"] = tools.sync_known_plant(out["algorithm_state"])
        summary = self._sim_summary(result, artifact_sha, plan_sha256, replay=False)
        state["sims"][artifact_sha] = {
            "plan_sha256": plan_sha256,
            "artifact_path": f"sim/{artifact_sha}/artifact.zip",
            "world_revision": result["revision"],
            "mechanical_passed": result["mechanical_passed"],
            "optical_passed": result["optical_passed"],
            "idempotency_key": key,
        }
        if not (result["mechanical_passed"] and result["optical_passed"]):
            payload = tools.sim_violation_payload(result)
            digest_value = tools.violation_hash(payload)
            repeated = state.get("last_sim_violation_hash") == digest_value
            state["last_sim_violation_hash"] = digest_value
            summary["violation_hash"] = digest_value
            if note_failure(state, digest_value) or repeated:
                state["idempotency"][key] = {
                    "ok": False, "code": "CIRCUIT_BREAKER_TRIPPED", "circuit_breaker_tripped": True,
                    "violation_hash": digest_value, "artifact_sha256": artifact_sha,
                    "plan_sha256": plan_sha256, "world_revision": result["revision"],
                }
                self._raise(state, "CIRCUIT_BREAKER_TRIPPED", breaker_message(), violation_hash=digest_value)
            state["idempotency"][key] = summary
            return summary
        state["last_sim_violation_hash"] = None
        note_success(state)
        state["idempotency"][key] = dict(summary)
        return summary

    def _evidence_read(self, holder, run_id, uri, section):
        run_dir, state = self._open(holder, run_id)
        if section not in ("summary", "errors", "poses", "manifest", "tool_calls", "certs", "verdict"):
            self._raise(state, "SECTION_REJECTED", "section is not one of the bounded evidence views")
        if section == "tool_calls" and uri in ("tool-calls", "tool-calls/"):
            return self._list_dir_section(state, run_dir / "tool-calls", "tool_calls")
        if section == "certs" and uri in ("certs", "certs/"):
            return self._list_dir_section(state, run_dir / "certs", "certs")
        if section == "verdict" and uri in ("verdict.json", "verdict"):
            path = run_dir / "verdict.json"
            if not path.is_file() or path.is_symlink():
                self._raise(state, "NOT_FOUND", "verdict.json has not been written")
            return {"ok": True, "section": "verdict", "verdict": read_json(path, limit=FILE_LIMIT),
                    "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0}
        path = self.ledger.resolve_inside(run_dir, uri)
        if path.resolve() == (run_dir / "state.json").resolve():
            self._raise(state, "PATH_REJECTED", "state.json is server state and is not an evidence artifact")
        if path.is_dir():
            self._raise(state, "PATH_REJECTED", "uri names a directory; choose a file or a listed section")
        if path.suffix == ".zip" or path.name.endswith(".zip"):
            return self._zip_section(state, path, section)
        try:
            document = read_json(path, limit=FILE_LIMIT) if path.suffix == ".json" else None
        except ValueError as exc:
            self._raise(state, "JSON_REJECTED", str(exc))
        if document is None:
            blob = self.ledger.read_file(path, limit=64_000)
            return {"ok": True, "section": section, "byte_length": len(blob), "sha256": digest(blob),
                    "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0}
        view = _redact(self._json_section(document, section))
        return {"ok": True, "section": section, "uri": uri, "view": view, "source": SOURCE,
                "physical_verified": False, "camera_measured": False, "motions_sent": 0}

    def _arm_request_approval(self, holder, run_id, plan_sha256, artifact_sha256, summary):
        run_dir, state = self._open(holder, run_id)
        self._guard(state, "arm")
        self._require_passing_pair(state, run_dir, plan_sha256, artifact_sha256)
        if not isinstance(summary, str) or len(summary) > 500:
            self._raise(state, "SUMMARY_REJECTED", "summary must be a string of at most 500 characters")
        request = {
            "schema_version": "harness-approval-request/v1",
            "run_id": state["run_id"],
            "plan_sha256": plan_sha256,
            "artifact_sha256": artifact_sha256,
            "summary_untrusted": summary,
            "source": SOURCE,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
        }
        sha = digest(encode(request))
        path = run_dir / "certs" / f"approval-req-{sha}.json"
        if not path.exists():
            self.ledger.write_json_new(path, request)
        state["approval_request_sha256"] = sha
        state["status"] = "awaiting_approval"
        certificate = self._readout_certificate(state, run_dir, plan_sha256)
        state["readout_cert"] = certificate
        return {
            "ok": True, "approval_request_id": sha, "status": "awaiting_approval",
            "plan_sha256": plan_sha256, "artifact_sha256": artifact_sha256,
            "uri": f"certs/approval-req-{sha}.json",
            "receipt_unresolvable": certificate["receipt_unresolvable"],
            "readout_snr": certificate["snr"],
            "source": SOURCE, "physical_verified": False, "camera_measured": False, "motions_sent": 0,
        }

    def _arm_execute(self, holder, run_id, plan_sha256, artifact_sha256, human_approval_token, simulate_unknown,
                     hidden_outcome=None):
        run_dir, state = self._open(holder, run_id)
        self._guard(state, "arm")
        self._require_passing_pair(state, run_dir, plan_sha256, artifact_sha256)
        if not isinstance(human_approval_token, str) or not human_approval_token:
            self._raise(state, "APPROVAL_TOKEN_REJECTED", "human_approval_token is missing")
        if type(simulate_unknown) is not bool:
            self._raise(state, "JSON_REJECTED", "simulate_unknown must be a boolean")
        if hidden_outcome is not None and simulate_unknown is not True:
            self._raise(state, "JSON_REJECTED", "hidden_outcome is only the concealed plant for an unknown receipt")
        approval = self._matching_approval(state, run_dir, human_approval_token, plan_sha256, artifact_sha256)
        if approval is None:
            self._raise(state, "APPROVAL_TOKEN_REJECTED", "human_approval_token does not match an operator signature")
        if simulate_unknown:
            self._conceal_plant(state, run_dir, plan_sha256, hidden_outcome or "not_applied")
            self._lock_unknown(state, plan_sha256, artifact_sha256)
        previous = state.get("execution_receipt") or {}
        if (previous.get("status") == "accepted_dry_run" and previous.get("plan_hash") == plan_sha256
                and previous.get("artifact_sha256") == artifact_sha256):
            return {"ok": True, **previous, "idempotent_replay": True}
        receipt = {
            "source": SOURCE, "status": "accepted_dry_run", "motions_sent": 0, "physical_verified": False,
            "camera_measured": False, "plan_hash": plan_sha256, "artifact_sha256": artifact_sha256,
        }
        state["execution_receipt"] = receipt
        state["status"] = "running"
        state["motions_sent"] = 0
        receipt_path = run_dir / "execution_receipt.json"
        if not receipt_path.exists():
            self.ledger.write_json_new(receipt_path, receipt)
        return {"ok": True, **receipt}

    def _approve_execution(self, holder, run_id, approval_request_id):
        run_dir, state = self._open(holder, run_id)
        if state.get("lock") == "HARD_LOCKED":
            self._raise(state, "HARD_LOCKED", "Run is locked_failed.", lock="HARD_LOCKED")
        if not isinstance(approval_request_id, str) or len(approval_request_id) != 64:
            self._raise(state, "APPROVAL_REQUEST_REJECTED", "approval_request_id is malformed")
        request = self._read_cert(state, run_dir, "approval-req", approval_request_id)
        plan_sha = request["plan_sha256"]
        artifact_sha = request["artifact_sha256"]
        self._require_passing_pair(state, run_dir, plan_sha, artifact_sha)
        existing = self._approval_for_request(run_dir, approval_request_id)
        if existing is not None:
            return {
                "ok": True, "already_approved": True, "approval_request_id": approval_request_id,
                "approval_sha256": existing["_sha"], "signer": "operator",
                "source": SOURCE, "physical_verified": False, "motions_sent": 0, "camera_measured": False,
            }
        token = secrets.token_hex(32)
        document = {
            "schema_version": "harness-approval/v1",
            "run_id": state["run_id"],
            "approval_request_sha256": approval_request_id,
            "plan_sha256": plan_sha,
            "artifact_sha256": artifact_sha,
            "human_approval_token_sha256": digest(token.encode("utf-8")),
            "signer": "operator",
            "source": SOURCE,
            "physical_verified": False,
        }
        sha = digest(encode(document))
        self.ledger.write_json_new(run_dir / "certs" / f"approval-{sha}.json", document)
        return {
            "ok": True, "approval_request_id": approval_request_id, "human_approval_token": token,
            "approval_sha256": sha, "signer": "operator", "source": SOURCE,
            "physical_verified": False, "camera_measured": False, "motions_sent": 0,
        }

    def _finish_run(self, holder, run_id, artifact_sha256, summary):
        del summary  # verbal claims are not evidence
        run_dir, state = self._open(holder, run_id)
        if not isinstance(artifact_sha256, str) or len(artifact_sha256) != 64:
            self._raise(state, "ARTIFACT_NOT_FOUND", "artifact_sha256 is malformed")
        verdict_path = run_dir / "verdict.json"
        if verdict_path.is_file() and not verdict_path.is_symlink():
            previous = read_json(verdict_path, limit=FILE_LIMIT)
            if previous.get("artifact_sha256") == artifact_sha256:
                return {"ok": True, "verdict": previous, "idempotent_replay": True,
                        "source": SOURCE, "physical_verified": False}
            self._raise(state, "VERDICT_EXISTS", "A verdict for a different artifact is already recorded")
        try:
            check_wall(state)
        except HarnessError as exc:
            exc.state = state
            raise
        if state.get("lock") == "HARD_LOCKED" or state.get("status") == "locked_failed":
            verdict = self._emit_verdict(run_dir, state, artifact_sha256, status="failed", checks={
                "hard_locked": True, "mechanical_proxy": False, "optical_proxy": False,
            }, plan_sha=None, design_sha=None)
            return {"ok": True, "verdict": verdict, "source": SOURCE, "physical_verified": False,
                    "camera_measured": False, "motions_sent": 0}
        sim = (state.get("sims") or {}).get(artifact_sha256)
        if sim is None:
            self._raise(state, "ARTIFACT_NOT_FOUND", "artifact_sha256 is not in this run")
        plan_sha = sim["plan_sha256"]
        plan_bytes = self._plan_bytes(state, run_dir, plan_sha)
        if digest(plan_bytes) != plan_sha:
            self._raise(state, "PLAN_TAMPERED", "plan.json bytes do not match plan_sha256")
        artifact_path = run_dir / sim["artifact_path"]
        blob = self.ledger.read_file(artifact_path, limit=FILE_LIMIT)
        if digest(blob) != artifact_sha256:
            self._raise(state, "ARTIFACT_TAMPERED", "artifact.zip bytes do not match artifact_sha256")
        manifest, result, zipped_plan = self._read_zip(state, blob)
        if zipped_plan != plan_bytes or manifest.get("plan_hash") != plan_sha or result.get("plan_hash") != plan_sha:
            self._raise(state, "PLAN_MISMATCH", "artifact plan bytes do not match the persisted plan.json")
        input_doc = self.ledger.load_input(run_dir)
        input_sha = input_doc.pop("input_sha256")
        input_ok = input_sha == state["input_sha256"] and digest(encode(input_doc)) == input_sha
        design_sha = state["plans"][plan_sha]["design_cert_sha256"]
        design = self._read_cert(state, run_dir, "design", design_sha)
        design_ok = (design.get("initial_sha256") == input_sha
                     and design.get("experiment_sha256") == state["experiment"]["contract_sha256"]
                     and design.get("target_sha256") == digest(encode(state["layout"]))
                     and design.get("run_id") == state["run_id"])
        try:
            result_doc = read_json(run_dir / "sim" / artifact_sha256 / "simulation.json")
        except ValueError as exc:
            self._raise(state, "ARTIFACT_TAMPERED", f"simulation.json is unreadable: {exc}")
        try:
            self._bind(
                state, tools.verify_simulation, run_dir, request=state["request"],
                experiment=state["experiment"], scene=state["scene"], layout=state["layout"],
                options=state["algorithm_options"], world=state["world"], result=result_doc,
                plan_path=state["plans"][plan_sha]["plan_path"], plan_sha=plan_sha,
                artifact_path=sim["artifact_path"], artifact_sha=artifact_sha256)
            recomputed = True
        except HarnessError as exc:
            if exc.code != "INDEPENDENT_RECOMPUTE_FAILED":
                raise
            recomputed = False
        analytic = None
        if state.get("test_report_sha256"):
            fresh, _intent, _design, issues = self._bind(
                state, tools.run_suite, state["test_suite"], state["test_intent"], state["test_design"])
            analytic = not issues and fresh == state["test_report"] and fresh.get("passed") is True
        checks = {
            "input_intact": input_ok,
            "design_cert": design_ok,
            "plan_bytes": True,
            "artifact_zip": True,
            "independent_recompute": recomputed,
            "mechanical_proxy": bool(result.get("mechanical_passed")),
            "optical_proxy": bool(result.get("optical_passed")),
            "ledger_integrity": True,
        }
        if analytic is not None:
            checks["analytic_tests"] = analytic
        required = ["input_intact", "design_cert", "plan_bytes", "artifact_zip", "independent_recompute",
                    "mechanical_proxy", "optical_proxy", "ledger_integrity"]
        if analytic is not None:
            required.append("analytic_tests")
        status = "passed" if all(checks[key] is True for key in required) else "failed"
        if not input_ok:
            self._raise(state, "INPUT_TAMPERED", "input.json does not match input_sha256")
        if not design_ok:
            self._raise(state, "CERT_REJECTED", "design certificate does not match this run")
        if not recomputed:
            self._raise(state, "INDEPENDENT_RECOMPUTE_FAILED", "Independent recomputation rejected the artifact")
        verdict = self._emit_verdict(run_dir, state, artifact_sha256, status=status, checks=checks,
                                     plan_sha=plan_sha, design_sha=design_sha)
        state["status"] = status
        return {"ok": True, "verdict": verdict, "source": SOURCE, "physical_verified": False,
                "camera_measured": False, "motions_sent": 0}

    # ---- pieces -----------------------------------------------------------------------
    def _counterexample(self, state, payload, code, message):
        digest_value = tools.violation_hash(payload)
        if note_failure(state, digest_value):
            self._raise(state, "CIRCUIT_BREAKER_TRIPPED", breaker_message(), violation_hash=digest_value)
        self._raise(state, code, message, violation_hash=digest_value, issues=payload.get("issues", []),
                    tests=payload.get("tests"))

    def _store_report(self, run_dir, state, suite, intent, design, report, suite_sha, report_sha, *, bind=True):
        path = run_dir / "reports" / f"test-{report_sha}.json"
        if not path.exists():
            self.ledger.write_json_new(path, report)
        if not bind:
            return
        state["test_suite"] = suite
        state["test_intent"] = intent
        state["test_design"] = design
        state["test_report"] = report
        state["test_suite_sha256"] = suite_sha
        state["test_report_sha256"] = report_sha

    def _sim_summary(self, result, artifact_sha, plan_sha, *, replay):
        positions = result["position_errors_m"]
        angles = result["angle_errors_rad"]
        return {
            "ok": True,
            "mechanical_passed": result["mechanical_passed"],
            "optical_passed": result["optical_passed"],
            "out_of_tolerance_ids": tools.out_of_tolerance_ids(result),
            "max_position_error_m": max(positions.values()) if positions else 0.0,
            "max_angle_error_rad": max(angles.values()) if angles else 0.0,
            "artifact_uri": f"sim/{artifact_sha}/artifact.zip",
            "artifact_sha256": artifact_sha,
            "plan_sha256": plan_sha,
            "world_revision": result["revision"],
            "moved_ids": list(result["moved_ids"]),
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
            "source": SOURCE,
            "idempotent_replay": replay,
        }

    def _plan_bytes(self, state, run_dir, plan_sha) -> bytes:
        record = (state.get("plans") or {}).get(plan_sha)
        if record is None:
            self._raise(state, "PLAN_NOT_FOUND", "plan_sha256 is not in this run")
        public = run_dir / "plans" / plan_sha / "plan.json"
        team = run_dir / record["plan_path"]
        public_bytes = self.ledger.read_file(public)
        team_bytes = self.ledger.read_file(team)
        if public_bytes != team_bytes or digest(public_bytes) != plan_sha:
            self._raise(state, "PLAN_TAMPERED", "persisted plan.json copies disagree")
        return public_bytes

    def _read_cert(self, state, run_dir, kind, sha) -> dict:
        path = run_dir / "certs" / f"{kind}-{sha}.json"
        try:
            blob = self.ledger.read_file(path)
        except (ValueError, HarnessError) as exc:
            self._raise(state, "CERT_REJECTED", f"{kind} certificate is missing or unreadable")
        if digest(blob) != sha:
            self._raise(state, "CERT_REJECTED", f"{kind} certificate bytes do not match its name")
        try:
            document = decode_json(blob.decode())
        except ValueError as exc:
            self._raise(state, "JSON_REJECTED", str(exc))
        if not isinstance(document, dict):
            self._raise(state, "CERT_REJECTED", f"{kind} certificate is not an object")
        return document

    def _require_passing_pair(self, state, run_dir, plan_sha, artifact_sha):
        sim = (state.get("sims") or {}).get(artifact_sha)
        if sim is None or sim.get("plan_sha256") != plan_sha:
            self._raise(state, "ARTIFACT_NOT_FOUND", "artifact_sha256 is not bound to that plan_sha256")
        if not (sim.get("mechanical_passed") and sim.get("optical_passed")):
            self._raise(state, "ARTIFACT_NOT_PASSING", "Approval requires a passing algorithm_v1 artifact")
        self._plan_bytes(state, run_dir, plan_sha)
        blob = self.ledger.read_file(run_dir / sim["artifact_path"], limit=FILE_LIMIT)
        if digest(blob) != artifact_sha:
            self._raise(state, "ARTIFACT_TAMPERED", "artifact.zip bytes do not match artifact_sha256")

    def _matching_approval(self, state, run_dir, token, plan_sha, artifact_sha):
        certs = run_dir / "certs"
        if not certs.is_dir() or certs.is_symlink():
            return None
        for path in sorted(certs.iterdir()):
            if path.is_symlink() or not path.is_file() or not path.name.startswith("approval-"):
                continue
            if path.name.startswith("approval-req-"):
                continue
            try:
                blob = self.ledger.read_file(path)
                document = decode_json(blob.decode())
            except (ValueError, HarnessError, OSError):
                continue
            name_sha = path.name[len("approval-"):-len(".json")]
            if digest(blob) != name_sha or not isinstance(document, dict):
                continue
            stored = document.get("human_approval_token_sha256")
            if not isinstance(stored, str) or document.get("human_approval_token") is not None:
                continue
            try:
                same = hmac.compare_digest(stored, digest(token.encode("utf-8")))
            except (TypeError, ValueError):
                same = False
            if not same:
                continue
            if document.get("plan_sha256") != plan_sha or document.get("artifact_sha256") != artifact_sha:
                self._raise(state, "APPROVAL_TOKEN_REJECTED", "token is not bound to this plan and artifact")
            if document.get("run_id") != state["run_id"]:
                continue
            request_sha = document.get("approval_request_sha256")
            request = self._read_cert(state, run_dir, "approval-req", request_sha)
            if request.get("plan_sha256") != plan_sha or request.get("artifact_sha256") != artifact_sha:
                self._raise(state, "APPROVAL_TOKEN_REJECTED", "approval request binding does not match")
            return document
        return None

    def _approval_for_request(self, run_dir, request_sha):
        certs = run_dir / "certs"
        if not certs.is_dir():
            return None
        for path in sorted(certs.iterdir()):
            if path.is_symlink() or not path.name.startswith("approval-") or path.name.startswith("approval-req-"):
                continue
            try:
                blob = self.ledger.read_file(path)
                document = decode_json(blob.decode())
            except (ValueError, HarnessError, OSError):
                continue
            if not isinstance(document, dict) or document.get("approval_request_sha256") != request_sha:
                continue
            if digest(blob) != path.name[len("approval-"):-len(".json")]:
                continue
            document["_sha"] = path.name[len("approval-"):-len(".json")]
            return document
        return None

    def _emit_verdict(self, run_dir, state, artifact_sha, *, status, checks, plan_sha, design_sha):
        experiment = state["experiment"]
        core = list(experiment.get("pending_requirements") or [])
        if experiment.get("design_verified") is not True:
            core.append("design_verified is false: the experiment design itself has not been verified.")
        if not state.get("test_report_sha256"):
            core.append("Analytic optical tests were not bound to this run.")
        deferred = [
            "Physical execution and measurement: not performed (motions_sent=0, dry run only).",
            "Camera calibration, reachability, collision avoidance and a real trajectory interface: "
            "not part of this offline workflow.",
        ]
        for item in (state.get("test_report") or {}).get("deferred") or []:
            if isinstance(item, dict) and item.get("reason"):
                deferred.append(item["reason"])
        files = {}
        for path in sorted(run_dir.rglob("*")):
            if path.is_symlink():
                self._raise(state, "LEDGER_SYMLINK", "symlink rejected while hashing the ledger")
            if path.is_file() and path.name not in ("verdict.json", "state.json"):
                files[path.relative_to(run_dir).as_posix()] = self.ledger.hash_file(path)
        verdict = {
            "schema_version": "harness-verdict/v1",
            "run_id": state["run_id"],
            "status": status,
            "physical_verified": False,
            "camera_measured": False,
            "motions_sent": 0,
            "source": SOURCE,
            "artifact_sha256": artifact_sha,
            "plan_sha256": plan_sha,
            "design_cert_sha256": design_sha,
            "input_sha256": state["input_sha256"],
            "core_unaccepted": core,
            "deferred_physical": deferred,
            "checks": checks,
            "files": files,
        }
        self.ledger.write_json_new(run_dir / "verdict.json", verdict, limit=FILE_LIMIT)
        return verdict

    def _list_dir_section(self, state, directory: Path, section: str):
        if directory.is_symlink():
            self._raise(state, "PATH_REJECTED", "symlink rejected")
        if not directory.is_dir():
            self._raise(state, "NOT_FOUND", "artifact not found")
        names = []
        for path in sorted(directory.iterdir()):
            if path.is_symlink():
                self._raise(state, "PATH_REJECTED", "symlink rejected")
            if path.is_file():
                names.append(path.name)
            if len(names) > 200:
                break
        return {"ok": True, "section": section, "names": names, "source": SOURCE,
                "physical_verified": False, "camera_measured": False, "motions_sent": 0}

    def _read_zip(self, state, blob: bytes):
        if len(blob) > FILE_LIMIT:
            self._raise(state, "ARTIFACT_TAMPERED", "artifact.zip exceeds the size limit")
        try:
            with ZipFile(BytesIO(blob)) as archive:
                entries = archive.infolist()
                names = [item.filename for item in entries]
                if len(entries) != 3 or set(names) != {"plan.json", "manifest.json", "result.json"}:
                    self._raise(state, "ARTIFACT_TAMPERED", "ZIP member names or count rejected")
                if any(item.file_size > 256_000 or item.flag_bits & 1 for item in entries):
                    self._raise(state, "ARTIFACT_TAMPERED", "ZIP member limit or encryption rejected")
                plan = archive.read("plan.json")
                manifest_raw = archive.read("manifest.json")
                result_raw = archive.read("result.json")
        except (BadZipFile, OSError, ValueError) as exc:
            self._raise(state, "ARTIFACT_TAMPERED", f"artifact.zip is unreadable: {exc}")
        try:
            manifest = decode_json(manifest_raw.decode())
            result = decode_json(result_raw.decode())
        except ValueError as exc:
            self._raise(state, "JSON_REJECTED", str(exc))
        if (not isinstance(manifest, dict) or not isinstance(result, dict)
                or manifest.get("plan_hash") != digest(plan)
                or manifest.get("result_hash") != digest(result_raw)
                or manifest.get("source") != SOURCE):
            self._raise(state, "ARTIFACT_TAMPERED", "ZIP manifest does not match its members")
        return manifest, result, plan

    def _zip_section(self, state, path: Path, section: str):
        blob = self.ledger.read_file(path, limit=FILE_LIMIT)
        manifest, result, _plan = self._read_zip(state, blob)
        if section == "manifest":
            view = manifest
        elif section == "poses":
            view = result.get("after")
        elif section == "errors":
            view = {
                "out_of_tolerance_ids": tools.out_of_tolerance_ids(result),
                "max_position_error_m": max(result["position_errors_m"].values()),
                "max_angle_error_rad": max(result["angle_errors_rad"].values()),
                "mechanical_passed": result["mechanical_passed"],
                "optical_passed": result["optical_passed"],
            }
        else:
            view = {
                "mechanical_passed": result.get("mechanical_passed"),
                "optical_passed": result.get("optical_passed"),
                "moved_ids": result.get("moved_ids"),
                "plan_hash": result.get("plan_hash"),
                "world_revision": result.get("revision"),
                "physical_verified": False,
                "source": SOURCE,
            }
        return {"ok": True, "section": section, "sha256": digest(blob), "view": view, "source": SOURCE,
                "physical_verified": False, "camera_measured": False, "motions_sent": 0}

    def _json_section(self, document, section):
        if section == "summary":
            if isinstance(document, dict):
                return {key: document[key] for key in list(document)[:24]}
            return document
        if section == "errors":
            if isinstance(document, dict) and "issues" in document:
                return document["issues"]
            if isinstance(document, dict) and "position_errors_m" in document:
                return {"position_errors_m": document["position_errors_m"],
                        "angle_errors_rad": document["angle_errors_rad"]}
            return document
        if section == "poses":
            if isinstance(document, dict) and "observations" in document:
                return document["observations"]
            if isinstance(document, dict) and "after" in document:
                return document["after"]
            return document
        return document

    def _log_and_save(self, state, tool, args, result, started):
        run_dir = self.ledger.run_dir(state["run_id"])
        state["tool_seq"] = int(state.get("tool_seq") or 0) + 1
        safe_args = _redact(args)
        safe_result = _redact(result)
        try:
            output_hash = digest(encode(safe_result))
        except (TypeError, ValueError):
            output_hash = digest(encode({"ok": safe_result.get("ok"), "code": safe_result.get("code")}))
        record = {
            "seq": state["tool_seq"],
            "tool": tool,
            "args_sha256": digest(encode(safe_args)),
            "idempotency_key": digest(encode({
                "args": safe_args, "run_id": state["run_id"], "tool": tool,
            })),
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "status": "ok" if result.get("ok") else "error",
            "summary": _summary(safe_result),
            "output_sha256": output_hash,
            "code": result.get("code"),
            "source": SOURCE,
        }
        path = run_dir / "tool-calls" / f"{state['tool_seq']:03d}-{tool}.json"
        self.ledger.write_json_new(path, record)
        self.ledger.save_state(run_dir, state)


def _redact(value):
    if isinstance(value, dict):
        return {key: ("REDACTED" if key in _REDACT else _redact(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _summary(result: dict) -> dict:
    keys = ("ok", "code", "status", "run_id", "plan_sha256", "artifact_sha256", "design_cert_sha256",
            "mechanical_passed", "optical_passed", "world_revision", "physical_verified", "motions_sent",
            "idempotent_replay", "message", "max_position_error_m", "max_angle_error_rad")
    return {key: result[key] for key in keys if key in result and not isinstance(result[key], (dict, list))}

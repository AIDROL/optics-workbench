---
name: optics-harness
description: Use the optics-harness MCP server or CLI to observe a simulated bench, validate a design, plan one repair, run algorithm_v1, and finish with an independent verdict. Simulation only.
---

# Optics harness

This is a simulation. `physical_verified` is false, `camera_measured` is false, and `motions_sent` is 0. The source is `algorithm_v1`. Do not claim a real camera, arm, or optical measurement.

Use the tools from fast checks to a slow simulated move:

1. `inventory_list` for registered profiles, the workspace polygon, and the server-owned tolerances. A tolerance cannot be loosened.
2. `run_init`, then `bench_observe` with camera `synthetic_table`.
3. `design_validate`. A failure carries `violation_hash`. Two identical failures return CIRCUIT_BREAKER_TRIPPED; change strategy or ask the operator.
4. `optics_test_eval` when the run needs analytic tests. Expected values come from the request or a stated physical law, never from the candidate design.
5. `motion_plan` using the design certificate just returned. In repair, target only a movable component the latest evidence shows out of tolerance. A stale world revision is rejected (STALE_WORLD_REVISION).
6. `sim_execute` once for that plan. The same `plan_sha256` returns the recorded artifact and does not apply the motion again.
7. `evidence_read` for one bounded section (`summary`, `errors`, `poses`, `manifest`, `tool_calls`, `certs`, or `verdict`).
8. `finish_run`. Read `verdict.json`. Report `core_unaccepted` and `deferred_physical`. Status `passed` means the simulated checks held. It does not mean every requirement was verified.

Human approval, only after a passing artifact:

- `arm_request_approval` writes a pending request. It does not return a token.
- `arm_execute` accepts a token that `operator-approve` returns once. The ledger stores only a hash of that token. The command is operator-only and is not an MCP tool. Agents must never call it.
- The only successful execution is `accepted_dry_run` with `motions_sent` 0.
- `simulate_unknown`, or an unknown receipt, sets HARD_LOCKED and ALGORITHM_EXECUTION_UNKNOWN. Do not retry.
- `arm_verify_unknown(run_id)` is allowed on that locked receipt. It is read-only. The result is advisory (`advisory_only`). `lock_cleared` stays false, `resend_authorized` stays false, and `receipt_replaced` stays false. A low `readout_snr` sets `receipt_unresolvable` and does not block a fine alignment by itself.

Forbidden: loosening a tolerance, editing the ledger, self-approval, retrying a HARD_LOCKED run, and any claim that hardware moved.

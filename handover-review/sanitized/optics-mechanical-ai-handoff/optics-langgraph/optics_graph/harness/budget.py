"""Server-side budgets and the duplicate-counterexample circuit breaker.

Limits are fixed when the run is created. Later tool arguments cannot raise them.
"""

from __future__ import annotations

import time

from .errors import HarnessError

DEFAULT_BUDGETS = {
    "max_validate_calls": 30,
    "max_motion_calls": 6,
    "max_sim_calls": 3,
    "max_wall_s": 1800,
}
_COUNTER = {
    "validate": "max_validate_calls",
    "motion": "max_motion_calls",
    "sim": "max_sim_calls",
}
STREAK_LIMIT = 2


def normalize_budgets(raw) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise HarnessError("BUDGET_REJECTED", "budgets must be an object")
    unknown = sorted(set(raw) - set(DEFAULT_BUDGETS))
    if unknown:
        raise HarnessError("BUDGET_REJECTED", f"budgets keys not allowed: {unknown}")
    cleaned = dict(DEFAULT_BUDGETS)
    for key, value in raw.items():
        ceiling = DEFAULT_BUDGETS[key]
        if isinstance(value, bool) or type(value) not in (int, float):
            raise HarnessError("BUDGET_REJECTED", f"{key} must be a number")
        if key == "max_wall_s":
            if not 0 <= float(value) <= ceiling:
                raise HarnessError("BUDGET_REJECTED", f"{key} must be in [0, {ceiling}]")
            cleaned[key] = float(value)
            continue
        if type(value) is not int or not 0 <= value <= ceiling:
            raise HarnessError(
                "BUDGET_REJECTED",
                f"{key} must be an integer in [0, {ceiling}] and cannot be raised above the server default",
            )
        cleaned[key] = value
    return cleaned


def check_wall(state: dict) -> None:
    limit = state["budgets"]["max_wall_s"]
    elapsed = time.time() - state["started_at"]
    if elapsed > limit:
        raise HarnessError(
            "BUDGET_EXCEEDED",
            "max_wall_s exhausted",
            budget="max_wall_s",
            elapsed_s=elapsed,
            limit=limit,
        )


def consume(state: dict, kind: str) -> None:
    field = _COUNTER[kind]
    used = state["counters"][kind]
    limit = state["budgets"][field]
    if used >= limit:
        raise HarnessError(
            "BUDGET_EXCEEDED",
            f"{field} exhausted",
            budget=field,
            used=used,
            limit=limit,
        )
    state["counters"][kind] = used + 1


def note_failure(state: dict, violation_hash: str) -> bool:
    """Record one failing counterexample. True when two identical hashes are consecutive."""
    if state.get("last_violation_hash") == violation_hash:
        state["violation_streak"] = int(state.get("violation_streak") or 0) + 1
    else:
        state["violation_streak"] = 1
    state["last_violation_hash"] = violation_hash
    return state["violation_streak"] >= STREAK_LIMIT


def note_success(state: dict) -> None:
    state["last_violation_hash"] = None
    state["violation_streak"] = 0


def breaker_message() -> str:
    return ("CIRCUIT_BREAKER_TRIPPED: the same counterexample was produced twice. "
            "Change strategy or ask the operator.")

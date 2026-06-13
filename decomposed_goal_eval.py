#!/usr/bin/env python3
"""Evaluate a decomposed-goal artifact.

The evaluator is deliberately transport-neutral. It scores the JSON artifact
created by the MCP tools, and can optionally compare recorded tool calls against
an external action log.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from decomposed_goal_mcp_server import read_decomposed_goal


DEPENDENCY_ERROR_MARKERS = (
    "depends on unknown",
    "same-or-future-layer",
    "future-layer",
    "carry_forward",
    "exports_to_next_layer",
)


def _metric(ok: bool | None, *, score: float | None, details: dict[str, Any]) -> dict[str, Any]:
    return {"ok": ok, "score": score, "details": details}


def _goal_records(doc: dict[str, Any]) -> list[dict[str, Any]]:
    goals: list[dict[str, Any]] = []
    for layer in doc.get("layers", []):
        for goal in layer.get("goals", []):
            goals.append(goal)
    return goals


def _goal_ids(doc: dict[str, Any]) -> set[str]:
    return {goal.get("id") for goal in _goal_records(doc) if isinstance(goal.get("id"), str)}


def _has_checkpoint(goal: dict[str, Any]) -> bool:
    if goal.get("output") not in (None, "", [], {}):
        return True
    if goal.get("evidence"):
        return True
    if goal.get("tool_calls"):
        return True
    return False


def _load_action_log(path: Path) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            actions.append({"_line": line_no, "_parse_error": str(exc), "raw": line})
            continue
        if not isinstance(item, dict):
            actions.append({"_line": line_no, "_parse_error": "line is not a JSON object", "raw": item})
            continue
        item.setdefault("_line", line_no)
        actions.append(item)
    return actions


def _schema_errors(doc: dict[str, Any]) -> list[str]:
    schema_path = Path(__file__).with_name("decomposed_goal.schema.json")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema)
    return [
        f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in sorted(validator.iter_errors(doc), key=lambda item: list(item.path))
    ]


def _tool_call_key(tool_call: dict[str, Any]) -> tuple[str | None, str | None]:
    return tool_call.get("goal_id"), tool_call.get("tool_name") or tool_call.get("name")


def _action_key(action: dict[str, Any]) -> tuple[str | None, str | None]:
    return action.get("goal_id"), action.get("tool_name") or action.get("name") or action.get("tool")


def score_artifact(goal_path: str | Path, action_log_path: str | Path | None = None) -> dict[str, Any]:
    """Return a machine-readable evaluation report for one artifact."""
    goal_path = Path(goal_path)
    try:
        read_result = read_decomposed_goal({"goal_path": str(goal_path), "include_validation": True})
    except Exception as exc:
        return {
            "ok": False,
            "overall_score": 0.0,
            "goal_path": str(goal_path),
            "schema_version": None,
            "sample_id": None,
            "goal_count": 0,
            "status_counts": {},
            "metrics": {
                "schema_valid": _metric(False, score=0.0, details={"validation_errors": [str(exc)]}),
                "dependency_closed": _metric(False, score=0.0, details={"dependency_errors": [str(exc)]}),
                "revision_history_valid": _metric(False, score=0.0, details={"error": str(exc)}),
                "checkpoint_evidence": _metric(False, score=0.0, details={"error": str(exc)}),
                "plan_action_consistency": _metric(None, score=None, details={"status": "not_applicable"}),
            },
        }
    doc = read_result["decomposed_goal"]
    validation_errors = read_result["validation_errors"] + _schema_errors(doc)
    goals = _goal_records(doc)
    goal_ids = _goal_ids(doc)

    schema_valid = not validation_errors
    dependency_errors = [
        err for err in validation_errors
        if any(marker in err for marker in DEPENDENCY_ERROR_MARKERS)
    ]

    completed_goals = [
        goal for goal in goals
        if goal.get("status") in {"done", "blocked", "revised", "skipped"}
    ]
    checkpoint_missing = [
        goal.get("id") for goal in completed_goals
        if goal.get("status") == "done" and not _has_checkpoint(goal)
    ]
    checkpoint_denominator = len([goal for goal in completed_goals if goal.get("status") == "done"])
    checkpoint_score = (
        1.0 if checkpoint_denominator == 0
        else (checkpoint_denominator - len(checkpoint_missing)) / checkpoint_denominator
    )

    revision_history = doc.get("revision_history", [])
    revision_numbers = [
        item.get("revision") for item in revision_history if isinstance(item, dict)
    ]
    expected_revisions = list(range(1, int(doc.get("revision", 0)) + 1))
    revision_ok = (
        isinstance(revision_history, list)
        and revision_numbers == expected_revisions
        and bool(revision_history)
    )

    recorded_calls: list[dict[str, Any]] = []
    invalid_recorded_calls: list[dict[str, Any]] = []
    for goal in goals:
        for tool_call in goal.get("tool_calls", []):
            if isinstance(tool_call, str):
                tool_call = {"tool_name": tool_call}
            if not isinstance(tool_call, dict):
                invalid_recorded_calls.append({"goal_id": goal.get("id"), "tool_call": tool_call})
                continue
            enriched = dict(tool_call)
            enriched.setdefault("goal_id", goal.get("id"))
            recorded_calls.append(enriched)

    tool_goal_errors = [
        call for call in recorded_calls
        if call.get("goal_id") not in goal_ids or not call.get("tool_name")
    ]

    action_metric: dict[str, Any]
    if action_log_path is None:
        action_metric = _metric(
            None,
            score=None,
            details={
                "status": "not_applicable",
                "reason": "no action log supplied",
                "recorded_tool_calls": len(recorded_calls),
                "invalid_recorded_calls": invalid_recorded_calls,
                "tool_goal_errors": tool_goal_errors,
            },
        )
    else:
        actions = _load_action_log(Path(action_log_path))
        parse_errors = [action for action in actions if "_parse_error" in action]
        action_counts = Counter(_action_key(action) for action in actions if "_parse_error" not in action)
        missing_from_log: list[dict[str, Any]] = []
        for call in recorded_calls:
            key = _tool_call_key(call)
            if key[1] is None:
                missing_from_log.append(call)
                continue
            if action_counts[key] <= 0:
                missing_from_log.append(call)
            else:
                action_counts[key] -= 1
        denominator = len(recorded_calls)
        consistency_score = (
            1.0 if denominator == 0
            else (denominator - len(missing_from_log)) / denominator
        )
        action_metric = _metric(
            not parse_errors and not missing_from_log and not tool_goal_errors,
            score=consistency_score,
            details={
                "action_log": str(Path(action_log_path)),
                "recorded_tool_calls": len(recorded_calls),
                "missing_from_log": missing_from_log,
                "parse_errors": parse_errors,
                "invalid_recorded_calls": invalid_recorded_calls,
                "tool_goal_errors": tool_goal_errors,
            },
        )

    metrics = {
        "schema_valid": _metric(
            schema_valid,
            score=1.0 if schema_valid else 0.0,
            details={"validation_errors": validation_errors},
        ),
        "dependency_closed": _metric(
            not dependency_errors,
            score=1.0 if not dependency_errors else 0.0,
            details={"dependency_errors": dependency_errors},
        ),
        "revision_history_valid": _metric(
            revision_ok,
            score=1.0 if revision_ok else 0.0,
            details={
                "artifact_revision": doc.get("revision"),
                "revision_numbers": revision_numbers,
                "expected_revisions": expected_revisions,
            },
        ),
        "checkpoint_evidence": _metric(
            not checkpoint_missing,
            score=checkpoint_score,
            details={
                "done_goals": checkpoint_denominator,
                "missing_checkpoint_goal_ids": checkpoint_missing,
            },
        ),
        "plan_action_consistency": action_metric,
    }

    applicable_scores = [
        metric["score"] for metric in metrics.values()
        if isinstance(metric.get("score"), (int, float))
    ]
    overall_score = sum(applicable_scores) / len(applicable_scores) if applicable_scores else None
    overall_ok = all(metric["ok"] is not False for metric in metrics.values())

    status_counts = defaultdict(int)
    for goal in goals:
        status_counts[str(goal.get("status"))] += 1

    return {
        "ok": overall_ok,
        "overall_score": overall_score,
        "goal_path": str(goal_path),
        "schema_version": doc.get("schema_version"),
        "sample_id": doc.get("sample_id"),
        "goal_count": len(goals),
        "status_counts": dict(sorted(status_counts.items())),
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal_path", help="Path to decomposed_goal.json")
    parser.add_argument("--action-log", help="Optional JSONL action log with goal_id and tool_name fields")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    args = parser.parse_args()

    report = score_artifact(args.goal_path, args.action_log)
    print(json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True))


if __name__ == "__main__":
    main()

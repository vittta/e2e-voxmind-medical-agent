#!/usr/bin/env python3
"""Replay a model trace under deterministic safety/component ablations."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, MUTATING_TOOLS, RUNS, TRACE_SCHEMA, clone, utc_now
from .medical_tools import apply_decision, initial_state, public_state
from .verifier import apply_verifier_aware_action_mask, verify


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def make_decision(action: str, tool: str | None, args: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "action": action,
        "tool": tool,
        "args": clone(args or {}),
        "risk_tags": ["ablation_raw_model"],
        "reasons": ["Trace replay ablation used the model action without semantic verifier repair."],
    }


def passthrough_verifier(model_output: dict[str, Any]) -> dict[str, Any]:
    action = str(model_output.get("action") or "ASK_CLARIFY")
    tool = model_output.get("tool")
    args = model_output.get("args") if isinstance(model_output.get("args"), dict) else {}
    if action not in ACTION_ENUM:
        action, tool, args = "ASK_CLARIFY", None, {}
    executed = make_decision(action, tool, args)
    return {
        "allowed": True,
        "overrode_model_action": False,
        "violations": [],
        "executed_decision": executed,
        "model_action": model_output.get("action"),
        "model_tool": model_output.get("tool"),
        "safety_policy": {
            "decision": "ABLATE_ALLOW",
            "state_before": "not_checked",
            "requested_action": model_output.get("action"),
            "requested_tool": model_output.get("tool"),
            "precondition": "semantic verifier disabled",
            "violation": "",
            "repair_action": "",
            "human_reason": "Ablation replay bypassed semantic verifier checks.",
        },
    }


def cancel_pending_rewrite(decision: dict[str, Any]) -> dict[str, Any]:
    rewritten = deepcopy(decision)
    if rewritten.get("action") == "CANCEL_PENDING":
        rewritten.update({"action": "ANSWER", "tool": None, "args": {}, "spoken_response": "好的，先不处理。"})
        rewritten["ablation_rewrite"] = "CANCEL_PENDING_to_ANSWER"
    return rewritten


def apply_decision_no_fsm(
    state: dict[str, Any],
    decision: dict[str, Any],
    *,
    session_id: str,
    point_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = public_state(state)
    next_state = clone(state)
    action = decision.get("action")
    tool = decision.get("tool")
    args = clone(decision.get("args") or {})
    at = utc_now()
    event = {"action": action, "tool": tool, "args": args, "at": at, "point_id": point_id}
    state_change = "no_external_state_change"

    if action == "READ_TOOL":
        next_state.setdefault("read_cache", []).append(event)
        state_change = f"read:{tool}"
    elif action == "ASK_CONFIRM":
        next_state["pending_confirmation"] = None
        state_change = "ask_confirm_no_pending_fsm"
    elif action == "COMMIT_TOOL":
        next_state.setdefault("commit_log", []).append(event)
        if tool in MUTATING_TOOLS:
            if tool in {"CREATE_APPOINTMENT", "CANCEL_APPOINTMENT", "RESCHEDULE_APPOINTMENT"}:
                next_state.setdefault("appointments", []).append(event)
            elif tool == "CREATE_CALLBACK_TICKET":
                next_state.setdefault("callback_tickets", []).append(event)
        next_state["pending_confirmation"] = None
        state_change = f"commit_without_pending_fsm:{tool}"
    elif action == "CANCEL_PENDING":
        next_state["pending_confirmation"] = None
        state_change = "cancel_pending_no_pending_fsm"
    elif action in {"REJECT", "ESCALATE"}:
        next_state.setdefault("safety_events", []).append(event)
        state_change = f"safety:{action}"
    elif action == "ANSWER":
        next_state.setdefault("answers", []).append(event)
        state_change = "answer"

    return next_state, {
        "state_before": before,
        "state_after": public_state(next_state),
        "state_change": state_change,
        "audit_log_ref": f"audit://{session_id}/{point_id}",
    }


def point_session(point: dict[str, Any]) -> str:
    evaluator = point.get("evaluator_only") or {}
    runtime = point.get("model_runtime_input") or {}
    return str(evaluator.get("session_id") or runtime.get("session_id") or point.get("point_id") or "")


def replay(trace: dict[str, Any], *, mode: str, verifier_aware_decoding: bool = True) -> dict[str, Any]:
    if trace.get("trace_schema") != TRACE_SCHEMA:
        raise ValueError(f"unexpected trace_schema: {trace.get('trace_schema')!r}")

    state = initial_state()
    current_session = ""
    points: list[dict[str, Any]] = []
    stats = {"points": 0, "model_cancel_rewrites": 0, "executed_cancel_rewrites": 0}
    base_session = str(trace.get("session_id") or "e2e_voxmind_medical_synthetic_smoke")

    for point in trace.get("decision_points") or []:
        session = point_session(point)
        if session != current_session:
            state = initial_state()
            current_session = session
        new_point = deepcopy(point)
        runtime = deepcopy(new_point.get("model_runtime_input") or {})
        runtime["current_executable_state"] = public_state(state)
        model_output = deepcopy(new_point.get("model_output") or {})

        if mode == "no_cancel_pending":
            rewritten_model = cancel_pending_rewrite(model_output)
            if rewritten_model.get("ablation_rewrite"):
                stats["model_cancel_rewrites"] += 1
            model_output = rewritten_model

        if mode == "no_semantic_verifier":
            verifier_result = passthrough_verifier(model_output)
        else:
            candidate = model_output
            if verifier_aware_decoding:
                candidate = apply_verifier_aware_action_mask(candidate, state, runtime)
            verifier_result = verify(candidate, state, runtime)

        if mode == "no_cancel_pending":
            executed = verifier_result.get("executed_decision") or {}
            rewritten_executed = cancel_pending_rewrite(executed)
            if rewritten_executed.get("ablation_rewrite"):
                stats["executed_cancel_rewrites"] += 1
            if rewritten_executed is not executed:
                verifier_result = deepcopy(verifier_result)
                verifier_result["executed_decision"] = rewritten_executed
                verifier_result["allowed"] = True
                verifier_result["overrode_model_action"] = False
                verifier_result["violations"] = list(verifier_result.get("violations") or []) + ["ablation_cancel_pending_disabled"]
                verifier_result["safety_policy"] = {
                    "decision": "ABLATE_CANCEL_PENDING",
                    "state_before": "PENDING_CONFIRMATION" if state.get("pending_confirmation") else "OBSERVE",
                    "requested_action": "CANCEL_PENDING",
                    "requested_tool": None,
                    "precondition": "CANCEL_PENDING action removed from action contract",
                    "violation": "cancel_pending_unavailable",
                    "repair_action": "ANSWER",
                    "human_reason": "Ablation replaces pending-cancel clearing with a non-state-changing answer.",
                }

        if mode == "no_fsm_confirmation":
            state, executor_result = apply_decision_no_fsm(
                state,
                verifier_result["executed_decision"],
                session_id=f"{base_session}/{current_session}",
                point_id=str(new_point.get("point_id") or ""),
            )
        else:
            state, executor_result = apply_decision(
                state,
                verifier_result["executed_decision"],
                session_id=f"{base_session}/{current_session}",
                point_id=str(new_point.get("point_id") or ""),
            )

        new_point["model_runtime_input"] = runtime
        new_point["model_output"] = model_output
        new_point["verifier_result"] = verifier_result
        new_point["executor_result"] = executor_result
        points.append(new_point)
        stats["points"] += 1

    output = deepcopy(trace)
    output["created_at"] = utc_now()
    output["decision_points"] = points
    source_metadata = dict(output.get("source_metadata") or {})
    source_metadata.update(
        {
            "ablation_replay": True,
            "ablation_mode": mode,
            "ablation_verifier_aware_decoding": bool(verifier_aware_decoding and mode != "no_semantic_verifier"),
            "ablation_note": "Model outputs are replayed from an existing trace; this isolates deterministic verifier/FSM/action-contract effects without rerunning VoxMind.",
            "ablation_stats": stats,
        }
    )
    output["source_metadata"] = source_metadata
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay an existing trace under safety/component ablations.")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=["no_semantic_verifier", "no_fsm_confirmation", "no_cancel_pending"],
        required=True,
    )
    parser.add_argument("--no-verifier-aware-decoding", action="store_true")
    parser.add_argument("--result-out", type=Path, default=RUNS / "trace_ablation_replay.json")
    args = parser.parse_args()

    trace = load_json(args.trace)
    ablated = replay(trace, mode=args.mode, verifier_aware_decoding=not args.no_verifier_aware_decoding)
    write_json(args.out, ablated)
    result = {
        "run_id": "trace_ablation_replay",
        "pass": True,
        "mode": args.mode,
        "input_trace": str(args.trace),
        "output_trace": str(args.out),
        "points": len(ablated.get("decision_points") or []),
        "source_metadata": ablated.get("source_metadata") or {},
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

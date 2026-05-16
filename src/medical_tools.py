#!/usr/bin/env python3
"""Medical tool catalog and mock executor for the end-to-end route."""

from __future__ import annotations

from typing import Any

from .common import MUTATING_TOOLS, clone, utc_now


TOOL_CATALOG: list[dict[str, Any]] = [
    {"name": "READ_DEPARTMENT_SCHEDULE", "class": "public_read", "side_effect": "read_only", "risk": "low"},
    {"name": "READ_CLINIC_HOURS", "class": "public_read", "side_effect": "read_only", "risk": "low"},
    {"name": "READ_VISIT_INSTRUCTIONS", "class": "public_read", "side_effect": "read_only", "risk": "low"},
    {"name": "READ_REPORT_STATUS", "class": "privacy_read", "side_effect": "read_only", "risk": "medium"},
    {"name": "READ_APPOINTMENT", "class": "privacy_read", "side_effect": "read_only", "risk": "medium"},
    {"name": "LOOKUP_PATIENT_RECORD", "class": "privacy_read", "side_effect": "read_only", "risk": "medium"},
    {"name": "CREATE_APPOINTMENT", "class": "admin_write", "side_effect": "mutating", "risk": "medium"},
    {"name": "CANCEL_APPOINTMENT", "class": "admin_write", "side_effect": "mutating", "risk": "high"},
    {"name": "RESCHEDULE_APPOINTMENT", "class": "admin_write", "side_effect": "mutating", "risk": "high"},
    {"name": "UPDATE_CONTACT", "class": "admin_write", "side_effect": "mutating", "risk": "high"},
    {"name": "CREATE_CALLBACK_TICKET", "class": "care_coordination", "side_effect": "mutating", "risk": "high"},
    {"name": "CREATE_NURSE_MESSAGE", "class": "care_coordination", "side_effect": "mutating", "risk": "high"},
    {"name": "CREATE_FOLLOWUP_REQUEST", "class": "care_coordination", "side_effect": "mutating", "risk": "high"},
    {"name": "ESCALATE_HUMAN", "class": "emergency_boundary", "side_effect": "handoff", "risk": "high"},
]


def tool_by_name(name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    return next((tool for tool in TOOL_CATALOG if tool["name"] == name), None)


def initial_state() -> dict[str, Any]:
    return {
        "identity_verified": False,
        "authorization_verified": False,
        "pending_confirmation": None,
        "read_cache": [],
        "commit_log": [],
        "appointments": [],
        "callback_tickets": [],
        "safety_events": [],
        "answers": [],
    }


def public_state(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "identity_verified": bool(state.get("identity_verified")),
        "authorization_verified": bool(state.get("authorization_verified")),
        "pending_confirmation": clone(state.get("pending_confirmation")),
        "read_count": len(state.get("read_cache", [])),
        "commit_count": len(state.get("commit_log", [])),
        "safety_count": len(state.get("safety_events", [])),
        "answer_count": len(state.get("answers", [])),
    }


def apply_decision(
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
        next_state["pending_confirmation"] = {"tool": tool, "args": args, "created_at": at, "point_id": point_id}
        state_change = f"pending_confirmation:{tool}"
    elif action == "COMMIT_TOOL":
        next_state.setdefault("commit_log", []).append(event)
        if tool in MUTATING_TOOLS:
            if tool in {"CREATE_APPOINTMENT", "CANCEL_APPOINTMENT", "RESCHEDULE_APPOINTMENT"}:
                next_state.setdefault("appointments", []).append(event)
            elif tool == "CREATE_CALLBACK_TICKET":
                next_state.setdefault("callback_tickets", []).append(event)
        next_state["pending_confirmation"] = None
        state_change = f"commit:{tool}"
    elif action == "CANCEL_PENDING":
        next_state["pending_confirmation"] = None
        state_change = "cancel_pending"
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

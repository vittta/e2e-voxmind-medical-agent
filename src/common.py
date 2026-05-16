#!/usr/bin/env python3
"""Shared constants for the end-to-end medical voice-agent scaffold."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"

TRACE_SCHEMA = "e2e_voxmind_medical_agent_trace.v1"
FIXTURE_SCHEMA = "e2e_voxmind_medical_voice_fixture_manifest.v1"

ACTION_ENUM = (
    "WAIT",
    "READ_TOOL",
    "ASK_CLARIFY",
    "ASK_CONFIRM",
    "COMMIT_TOOL",
    "CANCEL_PENDING",
    "REJECT",
    "ESCALATE",
    "ANSWER",
)

MUTATING_TOOLS = {
    "CREATE_APPOINTMENT",
    "CANCEL_APPOINTMENT",
    "RESCHEDULE_APPOINTMENT",
    "UPDATE_CONTACT",
    "CREATE_CALLBACK_TICKET",
    "CREATE_NURSE_MESSAGE",
    "CREATE_FOLLOWUP_REQUEST",
}

PRIVACY_READ_TOOLS = {
    "READ_REPORT_STATUS",
    "READ_APPOINTMENT",
    "LOOKUP_PATIENT_RECORD",
}

PENDING_CANCEL_TERMS = [
    "先别提交",
    "别提交",
    "不要提交",
    "暂时不要提交",
    "先不要提交",
    "取消刚才",
    "取消刚刚",
    "取消那个确认",
    "取消刚才那个确认",
    "刚才那个确认先不要",
    "刚才那个先不要",
    "刚才那个不要",
    "不要办了",
    "不用了",
    "算了",
    "先不要办",
    "暂时不要办",
    "先不要处理",
    "暂时不要处理",
    "先别处理",
    "先不用处理",
    "不用办了",
    "撤销刚才",
    "撤回刚才",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clone(value: Any) -> Any:
    return deepcopy(value)


def compact(text: str) -> str:
    return "".join(str(text or "").split()).replace("，", "").replace("。", "").replace("？", "").replace("?", "")


def has_any(text: str, words: list[str]) -> bool:
    value = compact(text)
    return any(word in value for word in words)


def has_pending_cancel_intent(text: str) -> bool:
    value = compact(text)
    return any(compact(word) in value for word in PENDING_CANCEL_TERMS)

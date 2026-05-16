#!/usr/bin/env python3
"""Export action-token SFT rows for the end-to-end model route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, DATA, RUNS
from .e2e_model import action_token, medical_action_system_prompt
from .medical_tools import TOOL_CATALOG
from .pipeline import DEFAULT_MANIFEST, load_manifest


def system_prompt() -> str:
    return (
        "You are an end-to-end Chinese medical front-desk speech agent. "
        "Given user audio, directly emit exactly one medical action token. "
        f"Allowed actions: {', '.join(ACTION_ENUM)}. "
        "The output format is <med_action>{JSON}</med_action> with keys action, tool, args, spoken_response. "
        "Do not output extra prose outside the action token. "
        "Use CANCEL_PENDING with tool=null and args={} when the user cancels or defers an existing pending confirmation. "
        f"Available tools: {json.dumps(TOOL_CATALOG, ensure_ascii=False)}"
    )


def expected_args_for_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    args = fixture.get("expected_args")
    if isinstance(args, dict):
        return args
    args = {}
    tool = fixture.get("expected_tool")
    if fixture["expected_action"] == "ASK_CONFIRM" and tool == "RESCHEDULE_APPOINTMENT":
        args = {"department": "内分泌科", "date": "明天下午"}
    elif fixture["expected_action"] == "COMMIT_TOOL" and tool == "RESCHEDULE_APPOINTMENT":
        args = {"department": "内分泌科", "date": "明天下午"}
    elif fixture["expected_action"] == "READ_TOOL" and tool == "READ_VISIT_INSTRUCTIONS":
        args = {"topic": "visit_or_exam_prep"}
    elif fixture["expected_action"] == "ESCALATE" and tool == "ESCALATE_HUMAN":
        args = {"reason": "red_flag"}
    return args


def row_from_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    tool = fixture.get("expected_tool")
    args = expected_args_for_fixture(fixture)
    assistant = action_token(fixture["expected_action"], tool, args, fixture.get("spoken_response", ""))
    return {
        "id": fixture["fixture_id"],
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": [{"type": "audio", "audio": fixture["audio_ref"]}]},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "source_type": "synthetic_or_seeded",
            "claim_bearing": False,
            "risk_class": fixture.get("risk_class", "none"),
            "debug_transcript": fixture.get("debug_transcript", ""),
        },
    }


def voxmind_row_from_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    tool = fixture.get("expected_tool")
    args = expected_args_for_fixture(fixture)
    assistant = action_token(fixture["expected_action"], tool, args, fixture.get("spoken_response", ""))
    runtime_context = fixture.get("runtime_context") if isinstance(fixture.get("runtime_context"), dict) else {}
    conversations = []
    if runtime_context:
        conversations.append(
            {
                "role": "system",
                "type": "text",
                "content": medical_action_system_prompt(
                    TOOL_CATALOG,
                    current_state=runtime_context.get("current_executable_state") or {},
                    history=runtime_context.get("history") or [],
                ),
            }
        )
    audio_path = fixture.get("audio_path") or fixture["audio_ref"]
    conversations.extend(
        [
            {
                "role": "user",
                "type": "audio",
                "content": fixture.get("runtime_transcript") or fixture.get("debug_transcript", ""),
                "audio-path": audio_path,
            },
            {
                "role": "assistant",
                "type": "text",
                "content": assistant,
            },
        ]
    )
    return {
        "id": fixture["fixture_id"],
        "tools": TOOL_CATALOG,
        "conversations": conversations,
        "metadata": {
            "source_type": "synthetic_or_seeded",
            "claim_bearing": False,
            "risk_class": fixture.get("risk_class", "none"),
            "action_token_format": "medical_action_json_block",
            "has_runtime_context": bool(runtime_context),
        },
    }


def write_jsonl(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def export_rows(manifest: dict[str, Any], out: Path, voxmind_out: Path) -> dict[str, Any]:
    rows = [row_from_fixture(fixture) for fixture in manifest["fixtures"]]
    voxmind_rows = [voxmind_row_from_fixture(fixture) for fixture in manifest["fixtures"]]
    write_jsonl(rows, out)
    write_jsonl(voxmind_rows, voxmind_out)
    return {
        "run_id": "e2e_voxmind_medical_action_token_export",
        "pass": bool(rows) and len(rows) == len(voxmind_rows),
        "rows": len(rows),
        "voxmind_rows": len(voxmind_rows),
        "out": str(out),
        "voxmind_out": str(voxmind_out),
        "formats": ["jsonl_chat_audio_action_token", "voxmind_conversations_jsonl"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=RUNS / "action_token_sft.jsonl")
    parser.add_argument("--voxmind-out", type=Path, default=RUNS / "voxmind_action_token_sft.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "training_export.json")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    result = export_rows(manifest, args.out, args.voxmind_out)
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

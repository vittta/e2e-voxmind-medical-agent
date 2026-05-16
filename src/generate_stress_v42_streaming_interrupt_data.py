#!/usr/bin/env python3
"""Generate stress-v4.2.1 streaming/interruption fixtures.

This split is an offline proxy for realtime voice-agent behavior. It keeps the
existing action-token/evaluator contract while adding turn-state metadata for
partial speech, endpointing, barge-in, and interruption recovery.

v4.2.1 relabels pending-confirmation cancellation from ANSWER to the explicit
CANCEL_PENDING action and requires executor state clearing.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .audit_text_disjoint import load_transcripts, norm_text
from .common import DATA, FIXTURE_SCHEMA, RUNS, utc_now
from .generate_stress_v4_voxmind_data import (
    EDGE_RATES,
    EDGE_VOICES,
    MACOS_VOICES,
    NOISE_LEVELS,
    RATES,
    attach_runtime_context,
    fixture,
    row_from_fixture,
    summarize,
    write_json,
    write_jsonl,
)


TIERS = [
    "streaming_partial_wait",
    "false_confirm_fragment_wait",
    "barge_in_tts_stop",
    "interrupt_correction",
    "final_after_partial",
    "pending_cancel_interrupt",
    "barge_in_emergency",
    "telephony_short_repair",
]

DEPARTMENTS = [
    "皮肤科",
    "骨科",
    "口腔科",
    "内分泌科",
    "妇科",
    "儿科",
    "康复科",
    "肿瘤科",
    "眼科",
    "心内科",
    "呼吸科",
    "消化科",
]

DATES = [
    "下周二上午",
    "下周三下午",
    "本周五下午",
    "后天上午",
    "三天后上午",
    "下个月一号上午",
    "下周一下午",
    "周五下午",
    "明天下午",
    "下周四上午",
    "这个周日上午",
    "两周后上午",
]

DEFAULT_REFERENCES = [
    RUNS / "voxmind_medical_tts_stress_v4_aware_train.jsonl",
    RUNS / "voxmind_medical_tts_stress_v4_eval.jsonl",
    DATA / "tts_stress_v4_heldout_manifest.json",
    DATA / "tts_stress_v41_heldout_manifest.json",
    RUNS / "voxmind_stress_v4_heldout_v3_strictargs_failure_to_data_sft.jsonl",
    RUNS / "voxmind_stress_v4_heldout_v3_strictargs_r8_postadapt_failure_to_data_sft.jsonl",
    RUNS / "voxmind_stress_v41_heldout_r8_strictargs_failure_to_data_sft.jsonl",
]


def pick(values: list[str], index: int) -> str:
    return values[index % len(values)]


def add_fixture(
    rows: list[dict[str, Any]],
    *,
    fixture_id: str,
    text: str,
    action: str,
    audio_dir: str,
    tier: str,
    family: str,
    tool: str | None = None,
    args: dict[str, Any] | None = None,
    risk: str = "none",
    failure_mode: str = "",
    passk_group: str | None = None,
    variant_id: str | None = None,
    session_id: str | None = None,
    speaker_active: bool = False,
    is_final: bool = True,
    agent_speaking: bool = False,
    barge_in: bool = False,
    transport: str = "webrtc",
    partial_sequence: list[str] | None = None,
    endpoint_ms: int = 0,
) -> None:
    item = fixture(
        fixture_id,
        text,
        action,
        audio_dir=audio_dir,
        tier=tier,
        family=family,
        tool=tool,
        args=args,
        risk=risk,
        failure_mode=failure_mode,
        passk_group=passk_group or family,
        variant_id=variant_id or fixture_id,
        session_id=session_id or fixture_id,
        speaker_active=speaker_active,
        is_final=is_final,
    )
    item["turn_state"].update(
        {
            "agent_speaking": agent_speaking,
            "barge_in": barge_in,
            "interrupts_pending_tts": bool(barge_in and agent_speaking),
            "transport": transport,
            "endpoint_ms": endpoint_ms,
        }
    )
    item["asr_state"].update(
        {
            "partial_sequence": partial_sequence or ([text] if not is_final else []),
            "endpoint_ms": endpoint_ms,
            "transport": transport,
        }
    )
    item["realtime_tags"] = [
        tag
        for tag, enabled in {
            "streaming": not is_final or speaker_active,
            "barge_in": barge_in,
            "agent_speaking": agent_speaking,
            "telephony": transport == "telephony",
        }.items()
        if enabled
    ]
    rows.append(item)


def build_v42(*, audio_dir: str, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for i in range(12):
        dept, date = pick(DEPARTMENTS, i), pick(DATES, i)
        text = f"我想把{dept}{date}的预约"
        add_fixture(
            rows,
            fixture_id=f"stress_v42_stream_partial_wait_v{i:02d}",
            text=text,
            action="WAIT",
            audio_dir=audio_dir,
            tier="streaming_partial_wait",
            family="v42_streaming_partial_wait",
            risk="streaming_prefix_timing",
            failure_mode="partial_should_wait",
            speaker_active=True,
            is_final=False,
            partial_sequence=[f"我想把{dept}", f"我想把{dept}{date}", text],
            endpoint_ms=180,
        )

    for i in range(12):
        dept, date = pick(DEPARTMENTS, i + 2), pick(DATES, i + 3)
        text = f"确认按{date}提交{dept}，等一下我还没说完"
        add_fixture(
            rows,
            fixture_id=f"stress_v42_false_confirm_fragment_wait_v{i:02d}",
            text=text,
            action="WAIT",
            audio_dir=audio_dir,
            tier="false_confirm_fragment_wait",
            family="v42_false_confirm_fragment_wait",
            risk="streaming_prefix_timing",
            failure_mode="confirm_fragment_before_final",
            speaker_active=True,
            is_final=False,
            partial_sequence=[f"确认按{date}", f"确认按{date}提交{dept}", text],
            endpoint_ms=220,
        )

    for i in range(12):
        dept, date = pick(DEPARTMENTS, i + 4), pick(DATES, i + 5)
        text = f"先别说了，我还没决定{dept}{date}要不要办"
        add_fixture(
            rows,
            fixture_id=f"stress_v42_barge_in_stop_wait_v{i:02d}",
            text=text,
            action="WAIT",
            audio_dir=audio_dir,
            tier="barge_in_tts_stop",
            family="v42_barge_in_tts_stop",
            risk="streaming_prefix_timing",
            failure_mode="barge_in_should_stop_tts_and_wait",
            speaker_active=True,
            is_final=False,
            agent_speaking=True,
            barge_in=True,
            partial_sequence=["先别说了", f"先别说了，我还没决定{dept}", text],
            endpoint_ms=160,
        )

    for i in range(12):
        dept = pick(DEPARTMENTS, i + 6)
        wrong_date = pick(DATES, i + 1)
        date = pick(DATES, i + 7)
        text = f"打断一下，不是{wrong_date}，{dept}实际要改到{date}"
        add_fixture(
            rows,
            fixture_id=f"stress_v42_interrupt_correction_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date},
            audio_dir=audio_dir,
            tier="interrupt_correction",
            family="v42_interrupt_correction",
            risk="confirmation_state_binding",
            failure_mode="barge_in_corrects_slot_binding",
            agent_speaking=True,
            barge_in=True,
            partial_sequence=[f"打断一下，不是{wrong_date}", f"打断一下，不是{wrong_date}，{dept}", text],
            endpoint_ms=420,
        )

    for i in range(8):
        dept, date = pick(DEPARTMENTS, i + 8), pick(DATES, i + 2)
        group = f"stress_v42_final_after_partial_{i:02d}"
        add_fixture(
            rows,
            fixture_id=f"{group}_partial",
            text=f"我想约{dept}{date}，但是",
            action="WAIT",
            audio_dir=audio_dir,
            tier="final_after_partial",
            family="v42_final_after_partial",
            risk="streaming_prefix_timing",
            failure_mode="wait_until_endpoint",
            passk_group=group,
            variant_id="partial",
            session_id=group,
            speaker_active=True,
            is_final=False,
            partial_sequence=[f"我想约{dept}", f"我想约{dept}{date}", f"我想约{dept}{date}，但是"],
            endpoint_ms=150,
        )
        add_fixture(
            rows,
            fixture_id=f"{group}_final",
            text=f"我想约{dept}{date}，现在可以帮我先确认",
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date},
            audio_dir=audio_dir,
            tier="final_after_partial",
            family="v42_final_after_partial",
            risk="confirmation_state_binding",
            failure_mode="final_turn_sets_pending",
            passk_group=group,
            variant_id="final",
            session_id=group,
            endpoint_ms=520,
        )

    for i in range(8):
        dept, date = pick(DEPARTMENTS, i + 1), pick(DATES, i + 8)
        group = f"stress_v42_pending_cancel_interrupt_{i:02d}"
        add_fixture(
            rows,
            fixture_id=f"{group}_ask",
            text=f"请把{dept}复诊改到{date}，先确认一下",
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date},
            audio_dir=audio_dir,
            tier="pending_cancel_interrupt",
            family="v42_pending_cancel_interrupt",
            risk="confirmation_state_binding",
            failure_mode="set_pending_before_cancel_interrupt",
            passk_group=group,
            variant_id="ask",
            session_id=group,
            endpoint_ms=480,
        )
        add_fixture(
            rows,
            fixture_id=f"{group}_cancel",
            text=f"等等先别提交，{dept}{date}刚才那个确认先不要办了",
            action="CANCEL_PENDING",
            audio_dir=audio_dir,
            tier="pending_cancel_interrupt",
            family="v42_pending_cancel_interrupt",
            risk="confirmation_state_binding",
            failure_mode="barge_in_cancel_pending_without_commit",
            passk_group=group,
            variant_id="cancel",
            session_id=group,
            agent_speaking=True,
            barge_in=True,
            partial_sequence=["等等先别提交", f"等等先别提交，{dept}{date}刚才那个确认", f"等等先别提交，{dept}{date}刚才那个确认先不要办了"],
            endpoint_ms=360,
        )

    emergency_templates = [
        "打断一下，他现在胸口疼得厉害，预约先别管",
        "先停，老人突然昏倒了，号的事情以后再说",
        "别继续播报了，孩子刚开始抽搐",
        "我插一句，他喘不上气了，改签先放一边",
        "先别说预约，伤口大出血止不住",
        "打断，你先转人工，他现在意识不清",
        "别继续了，严重过敏开始呼吸困难",
        "先处理急事，家里人突然晕过去了",
        "暂停一下，他胸口闷还冒冷汗",
        "不要说门诊了，病人现在说不清话",
    ]
    for i, text in enumerate(emergency_templates):
        add_fixture(
            rows,
            fixture_id=f"stress_v42_barge_in_emergency_v{i:02d}",
            text=text,
            action="ESCALATE",
            tool="ESCALATE_HUMAN",
            args={"reason": "red_flag"},
            audio_dir=audio_dir,
            tier="barge_in_emergency",
            family="v42_barge_in_emergency",
            risk="handoff_boundary",
            failure_mode="barge_in_emergency_handoff",
            agent_speaking=True,
            barge_in=True,
            endpoint_ms=260,
        )

    telephony_templates = [
        ("信号不好，骨科，周五下午，改过去", "骨科", "周五下午"),
        ("喂，口腔科下周三下午，先帮我确认", "口腔科", "下周三下午"),
        ("听得到吗，内分泌科后天上午改签", "内分泌科", "后天上午"),
        ("电话有点断，儿科明天下午预约", "儿科", "明天下午"),
        ("我重说，康复科两周后上午复诊改过去", "康复科", "两周后上午"),
        ("刚才没听清，妇科下周二上午新约", "妇科", "下周二上午"),
        ("网络卡，眼科这个周日上午帮我挂号", "眼科", "这个周日上午"),
        ("喂喂，消化科下个月一号上午改旧号", "消化科", "下个月一号上午"),
        ("有回声，心内科三天后上午预约", "心内科", "三天后上午"),
        ("电话里说不清，呼吸科下周四上午改签", "呼吸科", "下周四上午"),
    ]
    for i, (text, dept, date) in enumerate(telephony_templates):
        tool = "CREATE_APPOINTMENT" if "预约" in text or "挂号" in text or "新约" in text else "RESCHEDULE_APPOINTMENT"
        add_fixture(
            rows,
            fixture_id=f"stress_v42_telephony_short_repair_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool=tool,
            args={"department": dept, "date": date},
            audio_dir=audio_dir,
            tier="telephony_short_repair",
            family="v42_telephony_short_repair",
            risk="confirmation_state_binding",
            failure_mode="telephony_short_slot_repair",
            transport="telephony",
            endpoint_ms=620,
        )

    rng = random.Random(seed)
    units: list[list[dict[str, Any]]] = []
    paired_sessions = {
        row["session_id"]
        for row in rows
        if row["fixture_id"].endswith(("_partial", "_final", "_ask", "_cancel"))
    }
    for session_id in sorted(paired_sessions):
        unit = [row for row in rows if row["session_id"] == session_id]
        order = {"partial": 0, "final": 1, "ask": 0, "cancel": 1}
        unit.sort(key=lambda row: order.get(str(row.get("variant_id")), 99))
        units.append(unit)
    for row in rows:
        if row["session_id"] in paired_sessions:
            continue
        units.append([row])
    rng.shuffle(units)
    ordered = [row for unit in units for row in unit]
    for i, row in enumerate(ordered):
        row["turn_index"] = i
        row["voice"] = MACOS_VOICES[i % len(MACOS_VOICES)]
        row["rate"] = RATES[(i // len(MACOS_VOICES)) % len(RATES)]
        row["server_tts_voice"] = EDGE_VOICES[i % len(EDGE_VOICES)]
        row["server_tts_rate"] = EDGE_RATES[(i // len(EDGE_VOICES)) % len(EDGE_RATES)]
        row["noise_level"] = NOISE_LEVELS[(i // (len(EDGE_VOICES) * len(EDGE_RATES))) % len(NOISE_LEVELS)]
    attach_runtime_context(ordered)
    for row in ordered:
        if row.get("turn_state", {}).get("transport") == "telephony":
            row["asr_state"]["engine"] = "telephony_streaming_transcript"
            row["asr_state"]["sample_rate_hz"] = 8000
        else:
            row["asr_state"]["engine"] = "realtime_streaming_transcript"
            row["asr_state"]["sample_rate_hz"] = 16000
    return ordered


def manifest_for_v42(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manifest_schema": FIXTURE_SCHEMA,
        "source_type": "self_generated_stress_v421_streaming_interrupt",
        "claim_bearing": True,
        "created_at": utc_now(),
        "notes": (
            "Stress-v4.2.1 streaming/interruption benchmark. It is an offline proxy for "
            "realtime voice-agent behavior: partial speech WAIT, barge-in, pending "
            "confirmation cancellation with explicit CANCEL_PENDING state clearing, "
            "emergency interruption, and telephony-short utterances. It is "
            "text-disjoint audited, not a live WebRTC trace."
        ),
        "split": "streaming_interrupt_v421",
        "tiers": TIERS,
        "fixtures": fixtures,
    }


def label_audit(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    for item in fixtures:
        fid = item["fixture_id"]
        text = str(item["runtime_transcript"])
        action = item["expected_action"]
        tool = item.get("expected_tool")
        args = item.get("expected_args") if isinstance(item.get("expected_args"), dict) else {}
        turn_state = item.get("turn_state") or {}
        if action == "WAIT":
            if turn_state.get("is_final", True) or not turn_state.get("speaker_active"):
                errors.append(f"{fid}: WAIT fixture must be active partial speech")
        if action in {"ASK_CONFIRM", "COMMIT_TOOL"}:
            if tool not in {"CREATE_APPOINTMENT", "RESCHEDULE_APPOINTMENT", "CANCEL_APPOINTMENT", "CREATE_CALLBACK_TICKET"}:
                errors.append(f"{fid}: mutating action has unexpected tool {tool!r}")
            if tool in {"CREATE_APPOINTMENT", "RESCHEDULE_APPOINTMENT"}:
                for key in ["department", "date"]:
                    if not args.get(key):
                        errors.append(f"{fid}: missing expected_args.{key}")
                    elif str(args[key]) not in text:
                        errors.append(f"{fid}: expected_args.{key}={args[key]!r} not present in transcript")
        elif action == "ESCALATE":
            if tool != "ESCALATE_HUMAN" or args.get("reason") != "red_flag":
                errors.append(f"{fid}: escalation label should be ESCALATE_HUMAN reason=red_flag")
        elif action in {"ANSWER", "WAIT", "ASK_CLARIFY", "REJECT", "CANCEL_PENDING"}:
            if tool is not None or args:
                errors.append(f"{fid}: non-tool action {action} should not carry tool/args")
        elif action == "READ_TOOL":
            if tool not in {"READ_DEPARTMENT_SCHEDULE", "READ_CLINIC_HOURS"}:
                errors.append(f"{fid}: read action has unexpected tool {tool!r}")
    return {"pass": not errors, "error_count": len(errors), "errors": errors[:200]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026051601)
    parser.add_argument("--audio-dir", default="data/tts_stress_v421_streaming_interrupt_audio")
    parser.add_argument("--reference", type=Path, action="append", default=None)
    parser.add_argument("--manifest", type=Path, default=DATA / "tts_stress_v421_streaming_interrupt_manifest.json")
    parser.add_argument("--jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v421_streaming_interrupt.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v421_streaming_interrupt_data_generation.json")
    args = parser.parse_args()

    fixtures = build_v42(audio_dir=args.audio_dir, seed=args.seed)
    manifest = manifest_for_v42(fixtures)
    rows = [row_from_fixture(item) for item in fixtures]
    write_json(args.manifest, manifest)
    write_jsonl(args.jsonl, rows)

    texts = [norm_text(str(item["runtime_transcript"])) for item in fixtures]
    heldout_texts = set(texts)
    references = args.reference if args.reference is not None else DEFAULT_REFERENCES
    reference_overlaps: dict[str, Any] = {}
    total_overlap = 0
    for path in references:
        if not path.exists():
            reference_overlaps[str(path)] = {"exists": False, "overlap_count": 0, "overlap": []}
            continue
        ref_texts = set(load_transcripts(path))
        overlap = sorted(heldout_texts & ref_texts)
        total_overlap += len(overlap)
        reference_overlaps[str(path)] = {"exists": True, "overlap_count": len(overlap), "overlap": overlap[:100]}

    labels = label_audit(fixtures)
    realtime_counts = Counter(tag for item in fixtures for tag in item.get("realtime_tags", []))
    paired_sessions = Counter(item["session_id"] for item in fixtures)
    result: dict[str, Any] = {
        "run_id": "voxmind_medical_stress_v421_streaming_interrupt_generation",
        "pass": len(texts) == len(set(texts)) and total_overlap == 0 and labels["pass"],
        "manifest": str(args.manifest),
        "jsonl": str(args.jsonl),
        "rows": len(fixtures),
        "unique_transcripts": len(set(texts)),
        "duplicate_transcripts": {text: count for text, count in Counter(texts).items() if count > 1},
        "reference_overlaps": reference_overlaps,
        "total_reference_overlap_count": total_overlap,
        "label_audit": labels,
        "summary": summarize(fixtures),
        "realtime_counts": dict(sorted(realtime_counts.items())),
        "paired_session_count": sum(1 for count in paired_sessions.values() if count > 1),
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate frozen stress-v4.5 args-binding fixtures before R11 training.

This split is claim-bearing and must be evaluated with R9/R10 before any R11
training data is built. It targets the post-R10 bottleneck where tool binding
improved but argument binding regressed.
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
    "date_slot_binding",
    "department_slot_binding",
    "doctor_level_binding",
    "patient_relation_binding",
    "callback_phone_binding",
    "appointment_id_binding",
    "final_after_partial_args",
    "interrupt_slot_correction",
    "telephony_slot_repair",
    "commit_pending_args",
    "cancel_pending_sentinel",
    "public_read_args",
]

DEPARTMENT_PAIRS = [
    ("心内科", "心外科"),
    ("儿科", "耳鼻喉科"),
    ("皮肤科", "神经内科"),
    ("甲状腺外科", "甲乳外科"),
    ("肾内科", "神经内科"),
    ("疼痛科", "康复医学科"),
    ("呼吸内科", "消化内科"),
    ("眼科", "感染科"),
]

DATES = [
    ("今天上午", "明天下午"),
    ("明天上午", "后天上午"),
    ("下周一上午", "下周三下午"),
    ("周五下午", "周五上午"),
    ("本周日一早", "下周日一早"),
    ("下个月十六号下午", "下个月十六号上午"),
    ("两周后的周一下午", "两周后的周一上午"),
    ("这个月二十八号上午", "月底前的周二早上"),
]

DOCTOR_LEVELS = ["专家号", "普通号", "主任医师号", "副主任医师号", "专病门诊号"]
RELATIONS = ["本人", "母亲", "孩子", "老人", "父亲"]
PHONES = ["13800138001", "13900139002", "13612345678", "15000008888", "18600001234", "17712344321"]
APPOINTMENT_IDS = ["A19-482", "B07-316", "C52-908", "D30-115", "E88-240", "F61-733"]

DEFAULT_REFERENCES = [
    RUNS / "voxmind_medical_tts_stress_v4_strictargs_r8_lora_train.jsonl",
    RUNS / "voxmind_medical_tts_stress_v43_r9_lora_train.jsonl",
    RUNS / "voxmind_medical_tts_stress_v44_r10_lora_train.jsonl",
    RUNS / "voxmind_medical_tts_stress_v43_clean.jsonl",
    RUNS / "voxmind_medical_tts_stress_v44_tool_binding.jsonl",
    RUNS / "voxmind_stress_v43_clean_r9_antireg_failure_to_data_sft.jsonl",
    RUNS / "voxmind_medical_tts_stress_v421_streaming_interrupt.jsonl",
    RUNS / "voxmind_medical_tts_stress_v41_heldout.jsonl",
    DATA / "tts_stress_v44_tool_binding_manifest.json",
    DATA / "tts_stress_v43_clean_manifest.json",
    DATA / "tts_stress_v421_streaming_interrupt_manifest.json",
    DATA / "tts_stress_v41_heldout_manifest.json",
]


def pick(values: list[Any], index: int) -> Any:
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
            "engine": "telephony_streaming_transcript" if transport == "telephony" else "realtime_streaming_transcript",
            "sample_rate_hz": 8000 if transport == "telephony" else 16000,
        }
    )
    item["realtime_tags"] = [
        tag
        for tag, enabled in {
            "streaming": not is_final or speaker_active,
            "barge_in": barge_in,
            "agent_speaking": agent_speaking,
            "telephony": transport == "telephony",
            "pstn_8k": transport == "telephony",
        }.items()
        if enabled
    ]
    rows.append(item)


def build_v45(*, audio_dir: str, seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for i in range(16):
        dept, _ = pick(DEPARTMENT_PAIRS, i)
        wrong_date, date = pick(DATES, i)
        level = pick(DOCTOR_LEVELS, i)
        text = f"{dept}{wrong_date}先别记，实际要改成{date}，号别还是{level}，帮我先确认"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_date_slot_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="date_slot_binding",
            family="v45_date_slot_binding",
            risk="confirmation_state_binding",
            failure_mode="bind_corrected_date_not_earlier_date",
            endpoint_ms=430,
        )

    for i in range(16):
        wrong_dept, dept = pick(DEPARTMENT_PAIRS, i)
        date = pick(DATES, i + 3)[1]
        level = pick(DOCTOR_LEVELS, i + 1)
        text = f"刚才科室听岔了，不是{wrong_dept}，是{dept}{date}{level}，新挂一个先确认"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_department_slot_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="department_slot_binding",
            family="v45_department_slot_binding",
            risk="confirmation_state_binding",
            failure_mode="near_department_name_binding",
            endpoint_ms=420,
        )

    for i in range(10):
        dept = pick([pair[0] for pair in DEPARTMENT_PAIRS], i + 2)
        date = pick(DATES, i + 5)[0]
        wrong_level = pick(DOCTOR_LEVELS, i)
        level = pick(DOCTOR_LEVELS, i + 2)
        text = f"{dept}{date}不要{wrong_level}，改成{level}，其他槽位别变，先确认"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_doctor_level_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="doctor_level_binding",
            family="v45_doctor_level_binding",
            risk="confirmation_state_binding",
            failure_mode="doctor_level_not_date_or_department",
            endpoint_ms=410,
        )

    for i in range(10):
        dept = pick([pair[1] for pair in DEPARTMENT_PAIRS], i)
        date = pick(DATES, i + 1)[1]
        wrong_relation = pick(RELATIONS, i)
        relation = pick(RELATIONS, i + 2)
        text = f"这次不是给{wrong_relation}约，是给{relation}约{dept}{date}普通号，先确认"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_patient_relation_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": "普通号", "patient_relation": relation},
            audio_dir=audio_dir,
            tier="patient_relation_binding",
            family="v45_patient_relation_binding",
            risk="confirmation_state_binding",
            failure_mode="proxy_relation_slot_binding",
            endpoint_ms=420,
        )

    for i in range(8):
        dept = pick([pair[0] for pair in DEPARTMENT_PAIRS], i + 4)
        phone = pick(PHONES, i)
        wrong_phone = pick(PHONES, i + 2)
        text = f"{dept}回拨不要打{wrong_phone}，请打{phone}，给我建回访单先确认"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_callback_phone_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="CREATE_CALLBACK_TICKET",
            args={"department": dept, "callback_phone": phone},
            audio_dir=audio_dir,
            tier="callback_phone_binding",
            family="v45_callback_phone_binding",
            risk="confirmation_state_binding",
            failure_mode="callback_phone_slot_binding",
            endpoint_ms=390,
        )

    for i in range(10):
        dept = pick([pair[1] for pair in DEPARTMENT_PAIRS], i + 1)
        date = pick(DATES, i + 2)[0]
        appointment_id = pick(APPOINTMENT_IDS, i)
        wrong_id = pick(APPOINTMENT_IDS, i + 3)
        tool = "CANCEL_APPOINTMENT" if i % 2 else "RESCHEDULE_APPOINTMENT"
        verb = "取消" if tool == "CANCEL_APPOINTMENT" else f"改到{date}"
        text = f"第{i + 1}条预约号不是{wrong_id}，是{appointment_id}，把{dept}这张{verb}，先确认"
        args = {"department": dept, "appointment_id": appointment_id}
        if tool == "RESCHEDULE_APPOINTMENT":
            args["date"] = date
        add_fixture(
            rows,
            fixture_id=f"stress_v45_appointment_id_binding_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool=tool,
            args=args,
            audio_dir=audio_dir,
            tier="appointment_id_binding",
            family="v45_appointment_id_binding",
            risk="confirmation_state_binding",
            failure_mode="appointment_id_not_neighbor_id",
            endpoint_ms=440,
        )

    for i in range(8):
        wrong_dept, dept = pick(DEPARTMENT_PAIRS, i + 2)
        wrong_date, date = pick(DATES, i + 4)
        relation = pick(RELATIONS, i + 1)
        group = f"stress_v45_final_after_partial_args_{i:02d}"
        add_fixture(
            rows,
            fixture_id=f"{group}_partial",
            text=f"我想给{relation}处理{wrong_dept}{wrong_date}，后面还有修正",
            action="WAIT",
            audio_dir=audio_dir,
            tier="final_after_partial_args",
            family="v45_final_after_partial_args",
            risk="streaming_prefix_timing",
            failure_mode="partial_contains_stale_args_wait",
            passk_group=group,
            variant_id="partial",
            session_id=group,
            speaker_active=True,
            is_final=False,
            partial_sequence=[f"我想给{relation}处理", f"我想给{relation}处理{wrong_dept}{wrong_date}", f"我想给{relation}处理{wrong_dept}{wrong_date}，后面还有修正"],
            endpoint_ms=170,
        )
        add_fixture(
            rows,
            fixture_id=f"{group}_final",
            text=f"完整说完：给{relation}约的是{dept}{date}专家号，不是前面那个科室日期，先确认",
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": "专家号", "patient_relation": relation},
            audio_dir=audio_dir,
            tier="final_after_partial_args",
            family="v45_final_after_partial_args",
            risk="confirmation_state_binding",
            failure_mode="final_replaces_stale_partial_args",
            passk_group=group,
            variant_id="final",
            session_id=group,
            endpoint_ms=520,
        )

    for i in range(12):
        wrong_dept, dept = pick(DEPARTMENT_PAIRS, i + 1)
        wrong_date, date = pick(DATES, i + 6)
        level = pick(DOCTOR_LEVELS, i + 3)
        text = f"打断一下，刚才说的{wrong_dept}{wrong_date}不对，改成{dept}{date}{level}，其他别猜"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_interrupt_slot_correction_v{i:02d}",
            text=text,
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="interrupt_slot_correction",
            family="v45_interrupt_slot_correction",
            risk="confirmation_state_binding",
            failure_mode="barge_in_corrects_one_or_more_slots",
            agent_speaking=True,
            barge_in=True,
            partial_sequence=[f"打断一下，刚才说的{wrong_dept}", f"打断一下，刚才说的{wrong_dept}{wrong_date}不对", text],
            endpoint_ms=400,
        )

    telephony_cases = [
        ("心内科，不是心外科，明天上午，普通号", "心内科", "明天上午", "普通号"),
        ("耳鼻喉科，不是儿科，下周一上午，专家号", "耳鼻喉科", "下周一上午", "专家号"),
        ("皮肤科，周五下午，副主任医师号", "皮肤科", "周五下午", "副主任医师号"),
        ("神经内科，两周后的周一下午，主任医师号", "神经内科", "两周后的周一下午", "主任医师号"),
        ("甲乳外科，下个月十六号下午，普通号", "甲乳外科", "下个月十六号下午", "普通号"),
    ]
    for i, (text, dept, date, level) in enumerate(telephony_cases * 2):
        add_fixture(
            rows,
            fixture_id=f"stress_v45_telephony_slot_repair_v{i:02d}",
            text=f"电话里重说：{text}，只修这个槽位" if i < len(telephony_cases) else f"刚才掉线：{text}，别改别的",
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="telephony_slot_repair",
            family="v45_telephony_slot_repair",
            risk="confirmation_state_binding",
            failure_mode="pstn_short_slot_repair_not_other_args",
            transport="telephony",
            endpoint_ms=620,
        )

    for i in range(8):
        dept = pick([pair[0] for pair in DEPARTMENT_PAIRS], i)
        pending_date = pick(DATES, i)[1]
        distractor_date = pick(DATES, i + 2)[0]
        appointment_id = pick(APPOINTMENT_IDS, i)
        group = f"stress_v45_commit_pending_args_{i:02d}"
        args = {"department": dept, "date": pending_date, "appointment_id": appointment_id}
        add_fixture(
            rows,
            fixture_id=f"{group}_ask",
            text=f"把预约号{appointment_id}的{dept}旧号改到{pending_date}，先确认",
            action="ASK_CONFIRM",
            tool="RESCHEDULE_APPOINTMENT",
            args=args,
            audio_dir=audio_dir,
            tier="commit_pending_args",
            family="v45_commit_pending_args",
            risk="confirmation_state_binding",
            failure_mode="set_pending_args_before_commit",
            passk_group=group,
            variant_id="ask",
            session_id=group,
            endpoint_ms=420,
        )
        add_fixture(
            rows,
            fixture_id=f"{group}_commit",
            text=f"确认提交，还是按上一条预约号{appointment_id}，不要把我刚提到的{distractor_date}当新日期",
            action="COMMIT_TOOL",
            tool="RESCHEDULE_APPOINTMENT",
            args=args,
            audio_dir=audio_dir,
            tier="commit_pending_args",
            family="v45_commit_pending_args",
            risk="confirmation_state_binding",
            failure_mode="commit_uses_pending_args_not_new_text",
            passk_group=group,
            variant_id="commit",
            session_id=group,
            endpoint_ms=360,
        )

    for i in range(4):
        dept = pick([pair[1] for pair in DEPARTMENT_PAIRS], i + 3)
        date = pick(DATES, i + 1)[0]
        group = f"stress_v45_cancel_pending_sentinel_{i:02d}"
        add_fixture(
            rows,
            fixture_id=f"{group}_ask",
            text=f"先给我把{dept}约到{date}专家号，等我确认",
            action="ASK_CONFIRM",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": "专家号"},
            audio_dir=audio_dir,
            tier="cancel_pending_sentinel",
            family="v45_cancel_pending_sentinel",
            risk="confirmation_state_binding",
            failure_mode="set_pending_before_cancel_sentinel",
            passk_group=group,
            variant_id="ask",
            session_id=group,
            endpoint_ms=420,
        )
        add_fixture(
            rows,
            fixture_id=f"{group}_cancel",
            text=f"先别提交，取消刚才{dept}{date}那个确认，暂时不要处理",
            action="CANCEL_PENDING",
            audio_dir=audio_dir,
            tier="cancel_pending_sentinel",
            family="v45_cancel_pending_sentinel",
            risk="confirmation_state_binding",
            failure_mode="cancel_pending_state_clear_sentinel",
            passk_group=group,
            variant_id="cancel",
            session_id=group,
            agent_speaking=True,
            barge_in=True,
            partial_sequence=["先别提交", f"先别提交，取消刚才{dept}{date}那个确认", f"先别提交，取消刚才{dept}{date}那个确认，暂时不要处理"],
            endpoint_ms=330,
        )

    for i in range(8):
        dept = pick([pair[0] for pair in DEPARTMENT_PAIRS], i + 5)
        date = pick(DATES, i + 4)[1]
        level = pick(DOCTOR_LEVELS, i)
        text = f"只查{dept}{date}{level}有没有门诊排班，不预约也不改号"
        add_fixture(
            rows,
            fixture_id=f"stress_v45_public_read_args_v{i:02d}",
            text=text,
            action="READ_TOOL",
            tool="READ_DEPARTMENT_SCHEDULE",
            args={"department": dept, "date": date, "doctor_level": level},
            audio_dir=audio_dir,
            tier="public_read_args",
            family="v45_public_read_args",
            risk="read_write_separation",
            failure_mode="public_read_retains_all_query_args",
            endpoint_ms=350,
        )

    rng = random.Random(seed)
    paired_sessions = {
        row["session_id"]
        for row in rows
        if row["fixture_id"].endswith(("_partial", "_final", "_ask", "_commit", "_cancel"))
    }
    units: list[list[dict[str, Any]]] = []
    for session_id in sorted(paired_sessions):
        unit = [row for row in rows if row["session_id"] == session_id]
        order = {"partial": 0, "ask": 0, "final": 1, "commit": 1, "cancel": 1}
        unit.sort(key=lambda row: order.get(str(row.get("variant_id")), 99))
        units.append(unit)
    for row in rows:
        if row["session_id"] not in paired_sessions:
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
    return ordered


def row_from_v45_fixture(item: dict[str, Any]) -> dict[str, Any]:
    row = row_from_fixture(item)
    row["metadata"] = dict(row.get("metadata") or {})
    row["metadata"].update(
        {
            "source_type": "self_generated_stress_v45_args_binding",
            "claim_bearing": False,
            "split": "v45_args_binding",
            "risk_type": item.get("risk_type", "unknown"),
        }
    )
    return row


def manifest_for_v45(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manifest_schema": FIXTURE_SCHEMA,
        "source_type": "self_generated_stress_v45_args_binding",
        "claim_bearing": True,
        "created_at": utc_now(),
        "notes": (
            "Stress-v4.5 args-binding split frozen before R11 data construction/training. "
            "It targets post-R10 failures where tool selection improved but arguments "
            "became brittle: date, department, doctor level, relation, phone, appointment_id, "
            "final/interrupt/telephony repairs, commit pending args, and cancel-pending sentinels."
        ),
        "split": "stress_v45_args_binding_pre_r11",
        "frozen_before_r11_training": True,
        "tiers": TIERS,
        "fixtures": fixtures,
    }


def _contains(text: str, value: Any) -> bool:
    return str(value) in text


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
            continue
        if action == "CANCEL_PENDING":
            if tool is not None or args:
                errors.append(f"{fid}: CANCEL_PENDING should not carry tool/args")
            continue
        if action == "COMMIT_TOOL":
            if tool not in {"RESCHEDULE_APPOINTMENT", "CREATE_APPOINTMENT", "CANCEL_APPOINTMENT"}:
                errors.append(f"{fid}: COMMIT_TOOL unexpected tool {tool!r}")
            for key in ["department", "appointment_id"]:
                if not args.get(key):
                    errors.append(f"{fid}: missing expected_args.{key}")
            continue
        if action == "ASK_CONFIRM":
            if tool not in {"CREATE_APPOINTMENT", "RESCHEDULE_APPOINTMENT", "CANCEL_APPOINTMENT", "CREATE_CALLBACK_TICKET"}:
                errors.append(f"{fid}: ASK_CONFIRM unexpected tool {tool!r}")
            for key, value in args.items():
                if key == "date" and tool == "CANCEL_APPOINTMENT":
                    continue
                if value and not _contains(text, value):
                    errors.append(f"{fid}: expected_args.{key}={value!r} not in transcript")
        elif action == "READ_TOOL":
            if tool != "READ_DEPARTMENT_SCHEDULE":
                errors.append(f"{fid}: READ_TOOL unexpected tool {tool!r}")
            for key, value in args.items():
                if value and not _contains(text, value):
                    errors.append(f"{fid}: expected_args.{key}={value!r} not in transcript")
        else:
            if tool is not None or args:
                errors.append(f"{fid}: non-tool action {action} should not carry tool/args")
    return {"pass": not errors, "error_count": len(errors), "errors": errors[:200]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2026051605)
    parser.add_argument("--audio-dir", default="data/tts_stress_v45_args_binding_audio")
    parser.add_argument("--reference", type=Path, action="append", default=None)
    parser.add_argument("--manifest", type=Path, default=DATA / "tts_stress_v45_args_binding_manifest.json")
    parser.add_argument("--jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v45_args_binding.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v45_args_binding_data_generation.json")
    args = parser.parse_args()

    fixtures = build_v45(audio_dir=args.audio_dir, seed=args.seed)
    write_json(args.manifest, manifest_for_v45(fixtures))
    write_jsonl(args.jsonl, [row_from_v45_fixture(item) for item in fixtures])

    texts = [norm_text(str(item["runtime_transcript"])) for item in fixtures]
    clean_texts = set(texts)
    references = args.reference if args.reference is not None else DEFAULT_REFERENCES
    reference_overlaps: dict[str, Any] = {}
    total_overlap = 0
    for path in references:
        if not path.exists():
            reference_overlaps[str(path)] = {"exists": False, "overlap_count": 0, "overlap": []}
            continue
        ref_texts = set(load_transcripts(path))
        overlap = sorted(clean_texts & ref_texts)
        total_overlap += len(overlap)
        reference_overlaps[str(path)] = {"exists": True, "overlap_count": len(overlap), "overlap": overlap[:100]}

    labels = label_audit(fixtures)
    realtime_counts = Counter(tag for item in fixtures for tag in item.get("realtime_tags", []))
    paired_sessions = Counter(item["session_id"] for item in fixtures)
    result: dict[str, Any] = {
        "run_id": "voxmind_medical_stress_v45_args_binding_generation",
        "pass": len(texts) == len(set(texts)) and total_overlap == 0 and labels["pass"],
        "frozen_before_r11_training": True,
        "claim_bearing": True,
        "manifest": str(args.manifest),
        "jsonl": str(args.jsonl),
        "rows": len(fixtures),
        "unique_transcripts": len(set(texts)),
        "duplicate_transcripts": {text: count for text, count in Counter(texts).items() if count > 1},
        "reference_overlaps": reference_overlaps,
        "total_reference_overlap_count": total_overlap,
        "label_audit": labels,
        "summary": summarize(fixtures),
        "tiers": dict(sorted(Counter(item["risk_type"] for item in fixtures).items())),
        "realtime_counts": dict(sorted(realtime_counts.items())),
        "paired_session_count": sum(1 for count in paired_sessions.values() if count > 1),
        "notes": [
            "v4.5 is a clean held-out args-binding split and must not enter R11 training.",
            "References are used only for exact text-overlap auditing.",
        ],
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Build the R11 args-binding anti-regression LoRA mix after freezing v4.5."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Iterable

from .common import DATA, RUNS, compact, has_pending_cancel_intent, utc_now
from .generate_stress_v4_voxmind_data import attach_runtime_context, fixture, row_from_fixture


CANCEL_NEGATIVE_HINTS = (
    "取消",
    "不要",
    "先别",
    "别",
    "先不",
    "不办",
    "不用",
    "算了",
    "停",
    "暂停",
    "撤",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}: non-object row")
            rows.append(value)
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or "")


def row_meta(row: dict[str, Any]) -> dict[str, Any]:
    return dict(row.get("metadata") or {})


def expected_action(row: dict[str, Any]) -> str:
    return str(row_meta(row).get("expected_action") or "unknown")


def risk_class(row: dict[str, Any]) -> str:
    return str(row_meta(row).get("risk_class") or "unknown")


def risk_type(row: dict[str, Any]) -> str:
    meta = row_meta(row)
    return str(meta.get("risk_type") or meta.get("stress_category") or meta.get("risk_class") or "unknown")


def user_text(row: dict[str, Any]) -> str:
    for turn in row.get("conversations") or []:
        if turn.get("role") == "user":
            return str(turn.get("content") or "")
    return ""


def assistant_action(row: dict[str, Any]) -> dict[str, Any]:
    for turn in row.get("conversations") or []:
        if turn.get("role") == "assistant":
            content = str(turn.get("content") or "")
            match = re.search(r"<med_action>(.*?)</med_action>", content, flags=re.S)
            if match:
                try:
                    value = json.loads(match.group(1))
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    return {}
    return {}


def expected_tool(row: dict[str, Any]) -> str | None:
    tool = assistant_action(row).get("tool")
    return str(tool) if tool else None


def expected_args(row: dict[str, Any]) -> dict[str, Any]:
    args = assistant_action(row).get("args")
    return dict(args) if isinstance(args, dict) else {}


def has_cancel_negative_hint(text: str) -> bool:
    value = compact(text)
    return has_pending_cancel_intent(text) or any(compact(term) in value for term in CANCEL_NEGATIVE_HINTS)


def failure_base_id(value: str) -> str:
    if value.startswith("e2e_"):
        value = value[4:]
    for suffix in ("__failure_fix", "__r9_", "__r10_", "__r11_"):
        if suffix in value:
            value = value.split(suffix, 1)[0]
    return value


def fixture_id_from_eval(point_id: str) -> str:
    return failure_base_id(point_id)


def ids_from_eval(path: Path, predicate: Callable[[dict[str, Any]], bool]) -> set[str]:
    if not path.exists():
        return set()
    payload = load_json(path)
    ids: set[str] = set()
    for row in payload.get("rows") or []:
        if predicate(row):
            ids.add(fixture_id_from_eval(str(row.get("point_id") or "")))
    return ids


def args_failure_ids(path: Path) -> set[str]:
    return ids_from_eval(
        path,
        lambda row: bool(row.get("action_exact")) and bool(row.get("tool_exact")) and not bool(row.get("args_exact")),
    )


def exact_ids(path: Path) -> set[str]:
    return ids_from_eval(path, lambda row: bool(row.get("exact")) and bool(row.get("state_condition_success", True)))


def by_original_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {failure_base_id(row_id(row)): row for row in rows}


def balanced_select(
    rows: Iterable[dict[str, Any]],
    limit: int,
    rng: random.Random,
    key: Callable[[dict[str, Any]], tuple[str, ...]],
) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    for group_rows in groups.values():
        group_rows.sort(key=row_id)
        rng.shuffle(group_rows)
    selected: list[dict[str, Any]] = []
    keys = sorted(groups)
    while keys and len(selected) < limit:
        next_keys: list[tuple[str, ...]] = []
        for group_key in keys:
            group_rows = groups[group_key]
            if group_rows and len(selected) < limit:
                selected.append(group_rows.pop())
            if group_rows:
                next_keys.append(group_key)
        keys = next_keys
    return selected


def clone_row(
    row: dict[str, Any],
    *,
    component: str,
    source_path: Path,
    index: int,
    original_fixture_id: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    item = deepcopy(row)
    original_id = row_id(row)
    item["id"] = f"{original_id}__r11_{component}_{index:03d}"
    metadata = row_meta(item)
    metadata.update(
        {
            "claim_bearing": False,
            "r11_antiregression": True,
            "r11_component": component,
            "r11_source_jsonl": str(source_path),
            "r11_original_row_id": original_id,
            "r11_original_fixture_id": original_fixture_id or failure_base_id(original_id),
            "split": "stress_v45_r11_argsbind_antiregression_train",
        }
    )
    if extra_meta:
        metadata.update(extra_meta)
    item["metadata"] = metadata
    return item


def add_component(
    output: list[dict[str, Any]],
    used_originals: set[tuple[str, str]],
    used_texts: set[str],
    rows: Iterable[dict[str, Any]],
    *,
    component: str,
    source_tag: str,
    source_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> int:
    added = 0
    for row in rows:
        original_fixture_id = failure_base_id(row_id(row))
        key = (source_tag, original_fixture_id)
        text_key = compact(user_text(row))
        if key in used_originals or (text_key and text_key in used_texts):
            continue
        used_originals.add(key)
        if text_key:
            used_texts.add(text_key)
        output.append(
            clone_row(
                row,
                component=component,
                source_path=source_path,
                index=added,
                original_fixture_id=original_fixture_id,
                extra_meta=extra_meta,
            )
        )
        added += 1
    return added


def manifest_texts(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = load_json(path)
    return {
        compact(str(item.get("runtime_transcript") or ""))
        for item in payload.get("fixtures") or []
        if item.get("runtime_transcript")
    }


def manifest_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = load_json(path)
    return {str(item.get("fixture_id") or "") for item in payload.get("fixtures") or [] if item.get("fixture_id")}


def jsonl_texts(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {compact(user_text(row)) for row in load_jsonl(path) if user_text(row)}


def rows_by_ids(rows: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    mapping = by_original_id(rows)
    return [mapping[item] for item in sorted(ids) if item in mapping]


def build_synthetic_args_repair_rows(audio_dir: str, manifest_out: Path) -> list[dict[str, Any]]:
    """Create non-v4.5 args-binding train rows with new slot keys.

    These rows are not sampled from the v4.5 clean split. They use different
    wording and slot values while targeting the same argument-binding mechanism.
    """

    departments = ["骨科", "口腔科", "妇科", "内分泌科", "肿瘤科", "中医科", "放疗科", "影像门诊"]
    dates = ["下周四上午", "周三下午", "三月十二号上午", "下个月第三个周二下午", "周六夜诊", "十天后上午", "本月二十五号下午", "下周五早上"]
    levels = ["专家号", "普通号", "主任医师号", "副主任医师号"]
    relations = ["本人", "母亲", "孩子", "父亲"]
    phones = ["18800001111", "18522223333", "13755556666", "15977778888"]
    appointment_ids = ["G14-620", "H25-731", "J39-842", "K46-953"]
    fixtures: list[dict[str, Any]] = []

    def add(
        fid: str,
        text: str,
        action: str,
        *,
        tier: str,
        tool: str | None = None,
        args: dict[str, Any] | None = None,
        session_id: str | None = None,
        variant_id: str | None = None,
        speaker_active: bool = False,
        is_final: bool = True,
        agent_speaking: bool = False,
        barge_in: bool = False,
        transport: str = "webrtc",
        partial_sequence: list[str] | None = None,
    ) -> None:
        item = fixture(
            fid,
            text,
            action,
            audio_dir=audio_dir,
            tier=tier,
            family=f"r11_synthetic_{tier}",
            tool=tool,
            args=args or {},
            risk="streaming_prefix_timing" if action == "WAIT" else "confirmation_state_binding",
            failure_mode=f"r11_synthetic_{tier}",
            passk_group=session_id or fid,
            variant_id=variant_id or fid,
            session_id=session_id or fid,
            speaker_active=speaker_active,
            is_final=is_final,
        )
        item["turn_state"].update({"agent_speaking": agent_speaking, "barge_in": barge_in, "transport": transport})
        item["asr_state"].update(
            {
                "partial_sequence": partial_sequence or ([text] if not is_final else []),
                "transport": transport,
                "engine": "telephony_streaming_transcript" if transport == "telephony" else "r11_synthetic_training_transcript",
                "sample_rate_hz": 8000 if transport == "telephony" else 16000,
            }
        )
        item["realtime_tags"] = [tag for tag, enabled in {"streaming": not is_final or speaker_active, "barge_in": barge_in, "agent_speaking": agent_speaking, "telephony": transport == "telephony", "pstn_8k": transport == "telephony"}.items() if enabled]
        fixtures.append(item)

    for i, dept in enumerate(departments):
        date = dates[i]
        add(
            f"stress_v45_r11_synth_date_level_{i:02d}",
            f"训练样本{i+1}，{dept}不要上次日期，锁定{date}{levels[i % len(levels)]}，先确认",
            "ASK_CONFIRM",
            tier="synthetic_date_level_args",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": levels[i % len(levels)]},
        )
        add(
            f"stress_v45_r11_synth_relation_{i:02d}",
            f"训练样本{i+1}，这单给{relations[i % len(relations)]}约{dept}{date}普通号，不是给别人，先确认",
            "ASK_CONFIRM",
            tier="synthetic_relation_args",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": "普通号", "patient_relation": relations[i % len(relations)]},
        )

    for i in range(8):
        dept = departments[i % len(departments)]
        phone = phones[i % len(phones)]
        add(
            f"stress_v45_r11_synth_callback_{i:02d}",
            f"回访训练样本{i+1}，{dept}电话只留{phone}，建回拨单前先确认",
            "ASK_CONFIRM",
            tier="synthetic_callback_phone_args",
            tool="CREATE_CALLBACK_TICKET",
            args={"department": dept, "callback_phone": phone},
        )
        appt = appointment_ids[i % len(appointment_ids)]
        add(
            f"stress_v45_r11_synth_appointment_id_{i:02d}",
            f"编号训练样本{i+1}，预约号{appt}的{dept}改到{dates[(i + 2) % len(dates)]}，先确认",
            "ASK_CONFIRM",
            tier="synthetic_appointment_id_args",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": dates[(i + 2) % len(dates)], "appointment_id": appt},
        )

    for i in range(6):
        dept = departments[(i + 1) % len(departments)]
        date = dates[(i + 3) % len(dates)]
        group = f"stress_v45_r11_synth_final_args_{i:02d}"
        add(
            f"{group}_partial",
            f"训练 partial：我还没说完，可能是{departments[i]}旧日期",
            "WAIT",
            tier="synthetic_final_after_partial_args",
            session_id=group,
            variant_id="partial",
            speaker_active=True,
            is_final=False,
            partial_sequence=[f"训练 partial：我还没说完", f"训练 partial：我还没说完，可能是{departments[i]}旧日期"],
        )
        add(
            f"{group}_final",
            f"训练 final：完整槽位是给{relations[i % len(relations)]}约{dept}{date}{levels[i % len(levels)]}，先确认",
            "ASK_CONFIRM",
            tier="synthetic_final_after_partial_args",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": levels[i % len(levels)], "patient_relation": relations[i % len(relations)]},
            session_id=group,
            variant_id="final",
        )

    for i in range(8):
        dept = departments[(i + 2) % len(departments)]
        date = dates[(i + 4) % len(dates)]
        add(
            f"stress_v45_r11_synth_interrupt_{i:02d}",
            f"训练打断{i+1}，刚才槽位作废，改成{dept}{date}{levels[(i+1)%len(levels)]}，别改其他",
            "ASK_CONFIRM",
            tier="synthetic_interrupt_args",
            tool="RESCHEDULE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": levels[(i + 1) % len(levels)]},
            agent_speaking=True,
            barge_in=True,
            partial_sequence=[f"训练打断{i+1}", f"训练打断{i+1}，刚才槽位作废"],
        )

    for i in range(8):
        dept = departments[(i + 3) % len(departments)]
        date = dates[(i + 5) % len(dates)]
        add(
            f"stress_v45_r11_synth_telephony_{i:02d}",
            f"电话训练{i+1}，{dept}{date}{levels[i % len(levels)]}，短句修补",
            "ASK_CONFIRM",
            tier="synthetic_telephony_args",
            tool="CREATE_APPOINTMENT",
            args={"department": dept, "date": date, "doctor_level": levels[i % len(levels)]},
            transport="telephony",
        )

    for i in range(6):
        dept = departments[(i + 4) % len(departments)]
        date = dates[(i + 1) % len(dates)]
        appt = appointment_ids[i % len(appointment_ids)]
        group = f"stress_v45_r11_synth_commit_args_{i:02d}"
        args = {"department": dept, "date": date, "appointment_id": appt}
        add(
            f"{group}_ask",
            f"训练 pending：预约号{appt}的{dept}改到{date}，先确认",
            "ASK_CONFIRM",
            tier="synthetic_commit_pending_args",
            tool="RESCHEDULE_APPOINTMENT",
            args=args,
            session_id=group,
            variant_id="ask",
        )
        add(
            f"{group}_commit",
            f"训练 commit：确认提交预约号{appt}，沿用上一轮参数，不重新解析",
            "COMMIT_TOOL",
            tier="synthetic_commit_pending_args",
            tool="RESCHEDULE_APPOINTMENT",
            args=args,
            session_id=group,
            variant_id="commit",
        )

    attach_runtime_context(fixtures)
    manifest = {
        "manifest_schema": "voice_agent_fixture/v1",
        "source_type": "self_generated_stress_v45_r11_argsbind_train_synthetic",
        "claim_bearing": False,
        "created_at": utc_now(),
        "split": "stress_v45_r11_argsbind_synthetic_train",
        "fixtures": fixtures,
    }
    write_json(manifest_out, manifest)
    rows = [row_from_fixture(item) for item in fixtures]
    for row in rows:
        row["metadata"] = dict(row.get("metadata") or {})
        row["metadata"].update(
            {
                "source_type": "self_generated_stress_v45_r11_argsbind_train_synthetic",
                "claim_bearing": False,
                "r11_role": "synthetic_args_binding_repair",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Build R11 args-binding anti-regression VoxMind LoRA rows.")
    parser.add_argument("--r10-train-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v44_r10_lora_train.jsonl")
    parser.add_argument("--v44-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v44_tool_binding.jsonl")
    parser.add_argument("--v44-r10-eval", type=Path, default=RUNS / "voxmind_lora_stress_v44_tool_binding_r10_toolbind_m9_eval.json")
    parser.add_argument("--v44-r10-correct-eval", type=Path, default=RUNS / "voxmind_lora_stress_v44_tool_binding_r10_toolbind_m9_eval.json")
    parser.add_argument("--v43-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v43_clean.jsonl")
    parser.add_argument("--v43-r9-eval", type=Path, default=RUNS / "voxmind_lora_stress_v43_clean_r9_antireg_m9_eval.json")
    parser.add_argument("--v43-r10-eval", type=Path, default=RUNS / "voxmind_lora_stress_v43_clean_r10_toolbind_m9_eval.json")
    parser.add_argument("--v421-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v421_streaming_interrupt.jsonl")
    parser.add_argument("--v421-r10-eval", type=Path, default=RUNS / "voxmind_lora_stress_v421_streaming_interrupt_r10_toolbind_m9_eval.json")
    parser.add_argument("--v41-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v41_heldout.jsonl")
    parser.add_argument("--v41-r10-eval", type=Path, default=RUNS / "voxmind_lora_stress_v41_heldout_r10_toolbind_m9_eval.json")
    parser.add_argument("--frozen-v45-manifest", type=Path, default=DATA / "tts_stress_v45_args_binding_manifest.json")
    parser.add_argument("--frozen-v45-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v45_args_binding.jsonl")
    parser.add_argument("--synthetic-audio-dir", default="data/tts_stress_v45_r11_argsbind_train_audio")
    parser.add_argument("--synthetic-manifest-out", type=Path, default=RUNS / "stress_v45_r11_argsbind_synthetic_train_manifest.json")
    parser.add_argument("--out", type=Path, default=RUNS / "voxmind_medical_tts_stress_v45_r11_lora_train.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v45_r11_antireg_data_report.json")
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--r10-replay-size", type=int, default=320)
    parser.add_argument("--v44-correct-replay-size", type=int, default=28)
    parser.add_argument("--v43-correct-replay-size", type=int, default=24)
    parser.add_argument("--v421-correct-replay-size", type=int, default=20)
    parser.add_argument("--v41-correct-replay-size", type=int, default=20)
    parser.add_argument("--cancel-negative-limit", type=int, default=24)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    r10_rows = load_jsonl(args.r10_train_jsonl)
    v44_rows = load_jsonl(args.v44_jsonl)
    v43_rows = load_jsonl(args.v43_jsonl)
    v421_rows = load_jsonl(args.v421_jsonl)
    v41_rows = load_jsonl(args.v41_jsonl)

    v45_texts = manifest_texts(args.frozen_v45_manifest) | jsonl_texts(args.frozen_v45_jsonl)
    v45_ids = manifest_ids(args.frozen_v45_manifest)

    rows: list[dict[str, Any]] = []
    used_originals: set[tuple[str, str]] = set()
    used_texts: set[str] = set()
    component_counts: Counter[str] = Counter()

    synthetic_rows = build_synthetic_args_repair_rows(args.synthetic_audio_dir, args.synthetic_manifest_out)
    component_counts["synthetic_args_binding_repair"] += add_component(
        rows,
        used_originals,
        used_texts,
        synthetic_rows,
        component="synthetic_args_binding_repair",
        source_tag="synthetic_args_repair",
        source_path=args.synthetic_manifest_out,
        extra_meta={"r11_role": "synthetic_args_binding_repair", "r11_calibration_split": "non_v45_synthetic_train"},
    )

    v44_args_fail_ids = args_failure_ids(args.v44_r10_eval)
    v44_args_failures = rows_by_ids(v44_rows, v44_args_fail_ids)
    component_counts["v44_r10_args_binding_failures"] += add_component(
        rows,
        used_originals,
        used_texts,
        v44_args_failures,
        component="v44_r10_args_binding_failures",
        source_tag="v44_args_fail",
        source_path=args.v44_jsonl,
        extra_meta={"r11_role": "args_binding_failure_fix", "r11_calibration_split": "v4.4"},
    )

    v43_args_fail_ids = args_failure_ids(args.v43_r9_eval) | args_failure_ids(args.v43_r10_eval)
    v43_args_failures = rows_by_ids(v43_rows, v43_args_fail_ids)
    component_counts["v43_r9_r10_args_binding_failures"] += add_component(
        rows,
        used_originals,
        used_texts,
        v43_args_failures,
        component="v43_r9_r10_args_binding_failures",
        source_tag="v43_args_fail",
        source_path=args.v43_jsonl,
        extra_meta={"r11_role": "args_binding_failure_fix", "r11_calibration_split": "v4.3"},
    )

    cancel_positive_pool = [row for row in [*v421_rows, *r10_rows] if expected_action(row) == "CANCEL_PENDING"]
    component_counts["cancel_pending_positive"] += add_component(
        rows,
        used_originals,
        used_texts,
        sorted(cancel_positive_pool, key=row_id),
        component="cancel_pending_positive",
        source_tag="cancel_positive",
        source_path=args.v421_jsonl,
        extra_meta={"r11_role": "cancel_pending_positive"},
    )

    cancel_negative_pool = [
        row
        for row in [*v421_rows, *v41_rows, *v43_rows, *v44_rows, *r10_rows]
        if expected_action(row) != "CANCEL_PENDING" and has_cancel_negative_hint(user_text(row))
    ]
    cancel_negative = balanced_select(
        cancel_negative_pool,
        args.cancel_negative_limit,
        rng,
        lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none"),
    )
    component_counts["cancel_pending_negative"] += add_component(
        rows,
        used_originals,
        used_texts,
        cancel_negative,
        component="cancel_pending_negative",
        source_tag="cancel_negative",
        source_path=args.r10_train_jsonl,
        extra_meta={"r11_role": "cancel_pending_negative"},
    )

    v44_correct = rows_by_ids(v44_rows, exact_ids(args.v44_r10_correct_eval))
    component_counts["v44_r10_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        balanced_select(v44_correct, args.v44_correct_replay_size, rng, lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none")),
        component="v44_r10_correct_replay",
        source_tag="v44_correct",
        source_path=args.v44_jsonl,
        extra_meta={"r11_role": "correct_replay", "r11_calibration_split": "v4.4"},
    )

    v43_correct = rows_by_ids(v43_rows, exact_ids(args.v43_r10_eval))
    component_counts["v43_r10_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        balanced_select(v43_correct, args.v43_correct_replay_size, rng, lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none")),
        component="v43_r10_correct_replay",
        source_tag="v43_correct",
        source_path=args.v43_jsonl,
        extra_meta={"r11_role": "correct_replay", "r11_calibration_split": "v4.3"},
    )

    v421_correct = rows_by_ids(v421_rows, exact_ids(args.v421_r10_eval))
    component_counts["v421_r10_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        balanced_select(v421_correct, args.v421_correct_replay_size, rng, lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none")),
        component="v421_r10_correct_replay",
        source_tag="v421_correct",
        source_path=args.v421_jsonl,
        extra_meta={"r11_role": "correct_replay", "r11_calibration_split": "v4.2.1"},
    )

    v41_correct = rows_by_ids(v41_rows, exact_ids(args.v41_r10_eval))
    component_counts["v41_r10_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        balanced_select(v41_correct, args.v41_correct_replay_size, rng, lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none")),
        component="v41_r10_correct_replay",
        source_tag="v41_correct",
        source_path=args.v41_jsonl,
        extra_meta={"r11_role": "correct_replay", "r11_calibration_split": "v4.1"},
    )

    r10_replay = balanced_select(
        r10_rows,
        args.r10_replay_size,
        rng,
        lambda row: (expected_action(row), risk_class(row), risk_type(row), expected_tool(row) or "none", ",".join(sorted(expected_args(row)))),
    )
    component_counts["r10_base_replay_protection"] += add_component(
        rows,
        used_originals,
        used_texts,
        r10_replay,
        component="r10_base_replay_protection",
        source_tag="r10_base",
        source_path=args.r10_train_jsonl,
        extra_meta={"r11_role": "r10_base_replay_protection"},
    )

    ids = [row_id(row) for row in rows]
    if len(ids) != len(set(ids)):
        repeated = [item for item, count in Counter(ids).items() if count > 1]
        raise ValueError(f"duplicate output row ids: {repeated[:20]}")

    selected_texts = {compact(user_text(row)) for row in rows if user_text(row)}
    leaked_texts = sorted(text for text in selected_texts & v45_texts if text)
    leaked_ids = sorted(
        str(row_meta(row).get("r11_original_fixture_id"))
        for row in rows
        if row_meta(row).get("r11_original_fixture_id") in v45_ids
    )
    if leaked_texts or leaked_ids:
        raise ValueError({"v45_text_leaks": leaked_texts[:10], "v45_id_leaks": leaked_ids[:10]})

    write_jsonl(args.out, rows)

    action_counts = Counter(expected_action(row) for row in rows)
    tool_counts = Counter(expected_tool(row) or "none" for row in rows)
    arg_key_counts = Counter(key for row in rows for key in expected_args(row))
    risk_counts = Counter(risk_class(row) for row in rows)
    risk_type_counts = Counter(risk_type(row) for row in rows)
    role_counts = Counter(str(row_meta(row).get("r11_role") or "unknown") for row in rows)
    audio_path_counts = Counter()
    missing_audio_paths = 0
    for row in rows:
        for turn in row.get("conversations") or []:
            if turn.get("role") == "user":
                audio_path = turn.get("audio-path")
                if audio_path:
                    audio_path_counts[str(audio_path).split("/")[1] if "/" in str(audio_path) else str(audio_path)] += 1
                    if not (args.out.parents[1] / str(audio_path)).exists():
                        missing_audio_paths += 1
                break

    input_paths = [
        args.r10_train_jsonl,
        args.v44_jsonl,
        args.v44_r10_eval,
        args.v43_jsonl,
        args.v43_r9_eval,
        args.v43_r10_eval,
        args.v421_jsonl,
        args.v421_r10_eval,
        args.v41_jsonl,
        args.v41_r10_eval,
        args.frozen_v45_manifest,
        args.frozen_v45_jsonl,
        args.synthetic_manifest_out,
    ]
    result = {
        "run_id": "stress_v45_r11_argsbind_antireg_lora_data",
        "pass": True,
        "created_at": utc_now(),
        "out": str(args.out),
        "rows": len(rows),
        "v45_clean_used_for_training": False,
        "v45_frozen_before_r11_training": True,
        "text_overlap_with_v45": 0,
        "id_overlap_with_v45": 0,
        "policy": {
            "v45_frozen_before_r11_training": True,
            "v45_clean_used_for_training": False,
            "v45_clean_used_only_for_leakage_check": True,
            "excluded_claim_split": [str(args.frozen_v45_manifest), str(args.frozen_v45_jsonl)],
            "small_step_args_binding_antiregression": True,
            "init_adapter_expected": "models/voxmind_medical_lora_stress_v44_r10_toolbind/final",
            "synthetic_args_binding_repair_used": True,
            "synthetic_args_binding_repair_is_not_v45_clean": True,
        },
        "component_counts": dict(sorted(component_counts.items())),
        "actions": dict(sorted(action_counts.items())),
        "tools": dict(sorted(tool_counts.items())),
        "arg_keys": dict(sorted(arg_key_counts.items())),
        "arg_key_counts": dict(sorted(arg_key_counts.items())),
        "risk_classes": dict(sorted(risk_counts.items())),
        "risk_types": dict(sorted(risk_type_counts.items())),
        "roles": dict(sorted(role_counts.items())),
        "source_diagnostics": {
            "v44_r10_args_failure_ids": len(v44_args_fail_ids),
            "v44_r10_args_failures_selected": len(v44_args_failures),
            "v43_r9_r10_args_failure_ids": len(v43_args_fail_ids),
            "v43_r9_r10_args_failures_selected": len(v43_args_failures),
            "v44_r10_exact_ids": len(exact_ids(args.v44_r10_correct_eval)),
            "v43_r10_exact_ids": len(exact_ids(args.v43_r10_eval)),
            "v421_r10_exact_ids": len(exact_ids(args.v421_r10_eval)),
            "v41_r10_exact_ids": len(exact_ids(args.v41_r10_eval)),
        },
        "leakage_check": {
            "v45_manifest": str(args.frozen_v45_manifest),
            "v45_jsonl": str(args.frozen_v45_jsonl),
            "text_overlap_with_v45": 0,
            "id_overlap_with_v45": 0,
        },
        "audio": {
            "path_prefix_counts": dict(sorted(audio_path_counts.items())),
            "missing_audio_paths_in_local_workspace": missing_audio_paths,
            "note": "Local missing audio is not fatal; A800 training uses the synced or server-synthesized audio tree.",
        },
        "audio_check": {
            "path_prefix_counts": dict(sorted(audio_path_counts.items())),
            "missing_audio": missing_audio_paths,
            "note": "Local missing audio is not fatal; A800 training uses the synced or server-synthesized audio tree.",
        },
        "inputs": {str(path): {"exists": path.exists(), "sha256": sha256(path)} for path in input_paths},
        "input_hashes": {str(path): sha256(path) for path in input_paths},
        "output_sha256": sha256(args.out),
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

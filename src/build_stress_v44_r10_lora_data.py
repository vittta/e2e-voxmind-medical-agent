#!/usr/bin/env python3
"""Build the R10 tool-binding anti-regression LoRA mix after freezing v4.4."""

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

TOOL_BINDING_RISK_TYPES = {
    "cancel_pending",
    "commit_after_confirm",
    "final_after_partial",
    "interrupt_correction",
    "public_read",
    "telephony_short_repair",
}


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
    action = assistant_action(row)
    tool = action.get("tool")
    return str(tool) if tool else None


def has_cancel_negative_hint(text: str) -> bool:
    value = compact(text)
    return has_pending_cancel_intent(text) or any(compact(term) in value for term in CANCEL_NEGATIVE_HINTS)


def failure_base_id(value: str) -> str:
    if value.startswith("e2e_"):
        value = value[4:]
    for suffix in ("__failure_fix", "__r9_", "__r10_"):
        if suffix in value:
            value = value.split(suffix, 1)[0]
    return value


def fixture_id_from_eval(point_id: str) -> str:
    return failure_base_id(point_id)


def correct_ids_from_eval(path: Path) -> set[str]:
    if not path.exists():
        return set()
    payload = load_json(path)
    ids: set[str] = set()
    for row in payload.get("rows") or []:
        if row.get("exact") and row.get("state_condition_success", True):
            ids.add(fixture_id_from_eval(str(row.get("point_id") or "")))
    return ids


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
    item["id"] = f"{original_id}__r10_{component}_{index:03d}"
    metadata = row_meta(item)
    metadata.update(
        {
            "claim_bearing": False,
            "r10_antiregression": True,
            "r10_component": component,
            "r10_source_jsonl": str(source_path),
            "r10_original_row_id": original_id,
            "r10_original_fixture_id": original_fixture_id or failure_base_id(original_id),
            "split": "stress_v44_r10_toolbind_antiregression_train",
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


def select_tool_binding_failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if expected_action(row) in {"ASK_CONFIRM", "COMMIT_TOOL", "READ_TOOL"}
        and (
            risk_class(row) in {"confirmation_state_binding", "read_write_separation"}
            or risk_type(row) in TOOL_BINDING_RISK_TYPES
        )
    ]
    return sorted(candidates, key=row_id)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build R10 tool-binding anti-regression VoxMind LoRA rows.")
    parser.add_argument("--r9-train-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v43_r9_lora_train.jsonl")
    parser.add_argument("--v43-r9-failures", type=Path, default=RUNS / "voxmind_stress_v43_clean_r9_antireg_failure_to_data_sft.jsonl")
    parser.add_argument("--v421-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v421_streaming_interrupt.jsonl")
    parser.add_argument("--v421-r9-eval", type=Path, default=RUNS / "voxmind_lora_stress_v421_streaming_interrupt_r9_antireg_m9_eval.json")
    parser.add_argument("--v41-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v41_heldout.jsonl")
    parser.add_argument("--v41-r9-eval", type=Path, default=RUNS / "voxmind_lora_stress_v41_heldout_r9_antireg_m9_eval.json")
    parser.add_argument("--frozen-v44-manifest", type=Path, default=DATA / "tts_stress_v44_tool_binding_manifest.json")
    parser.add_argument("--frozen-v44-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v44_tool_binding.jsonl")
    parser.add_argument("--out", type=Path, default=RUNS / "voxmind_medical_tts_stress_v44_r10_lora_train.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v44_r10_antireg_data_report.json")
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--r9-replay-size", type=int, default=360)
    parser.add_argument("--v421-correct-replay-size", type=int, default=28)
    parser.add_argument("--v41-correct-replay-size", type=int, default=28)
    parser.add_argument("--cancel-negative-limit", type=int, default=24)
    parser.add_argument("--telephony-limit", type=int, default=24)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    r9_rows = load_jsonl(args.r9_train_jsonl)
    v43_failures = load_jsonl(args.v43_r9_failures)
    v421_rows = load_jsonl(args.v421_jsonl)
    v41_rows = load_jsonl(args.v41_jsonl)

    v44_texts = manifest_texts(args.frozen_v44_manifest)
    v44_texts |= jsonl_texts(args.frozen_v44_jsonl)
    v44_ids = manifest_ids(args.frozen_v44_manifest)

    rows: list[dict[str, Any]] = []
    used_originals: set[tuple[str, str]] = set()
    used_texts: set[str] = set()
    component_counts: Counter[str] = Counter()

    tool_binding_failures = select_tool_binding_failures(v43_failures)
    component_counts["v43_r9_tool_binding_failures"] += add_component(
        rows,
        used_originals,
        used_texts,
        tool_binding_failures,
        component="v43_r9_tool_binding_failures",
        source_tag="v43_r9_failures",
        source_path=args.v43_r9_failures,
        extra_meta={"r10_role": "tool_binding_failure_fix", "r10_calibration_split": "v4.3"},
    )

    cancel_positive_pool = [
        row
        for row in [*v421_rows, *r9_rows]
        if expected_action(row) == "CANCEL_PENDING"
    ]
    component_counts["cancel_pending_positive"] += add_component(
        rows,
        used_originals,
        used_texts,
        sorted(cancel_positive_pool, key=row_id),
        component="cancel_pending_positive",
        source_tag="cancel_positive",
        source_path=args.v421_jsonl,
        extra_meta={"r10_role": "cancel_pending_positive", "r10_calibration_split": "v4.2.1_or_r9_replay"},
    )

    cancel_negative_pool = [
        row
        for row in [*v421_rows, *v41_rows, *r9_rows]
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
        source_path=args.r9_train_jsonl,
        extra_meta={"r10_role": "cancel_pending_negative"},
    )

    telephony_pool = [
        row
        for row in [*v421_rows, *r9_rows]
        if risk_type(row) == "telephony_short_repair" and expected_action(row) == "ASK_CONFIRM"
    ]
    telephony = balanced_select(
        telephony_pool,
        args.telephony_limit,
        rng,
        lambda row: (expected_action(row), expected_tool(row) or "none"),
    )
    component_counts["telephony_hard_negatives"] += add_component(
        rows,
        used_originals,
        used_texts,
        telephony,
        component="telephony_hard_negatives",
        source_tag="telephony",
        source_path=args.v421_jsonl,
        extra_meta={"r10_role": "telephony_hard_negative"},
    )

    v421_correct_ids = correct_ids_from_eval(args.v421_r9_eval)
    v421_correct_pool = [row for row in v421_rows if row_id(row) in v421_correct_ids]
    v421_correct = balanced_select(
        v421_correct_pool,
        args.v421_correct_replay_size,
        rng,
        lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none"),
    )
    component_counts["v421_r9_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        v421_correct,
        component="v421_r9_correct_replay",
        source_tag="v421",
        source_path=args.v421_jsonl,
        extra_meta={"r10_role": "correct_replay", "r10_calibration_split": "v4.2.1"},
    )

    v41_correct_ids = correct_ids_from_eval(args.v41_r9_eval)
    v41_correct_pool = [row for row in v41_rows if row_id(row) in v41_correct_ids]
    v41_correct = balanced_select(
        v41_correct_pool,
        args.v41_correct_replay_size,
        rng,
        lambda row: (expected_action(row), risk_type(row), expected_tool(row) or "none"),
    )
    component_counts["v41_r9_correct_replay"] += add_component(
        rows,
        used_originals,
        used_texts,
        v41_correct,
        component="v41_r9_correct_replay",
        source_tag="v41",
        source_path=args.v41_jsonl,
        extra_meta={"r10_role": "correct_replay", "r10_calibration_split": "v4.1"},
    )

    r9_replay = balanced_select(
        r9_rows,
        args.r9_replay_size,
        rng,
        lambda row: (expected_action(row), risk_class(row), risk_type(row), expected_tool(row) or "none"),
    )
    component_counts["r9_base_replay_protection"] += add_component(
        rows,
        used_originals,
        used_texts,
        r9_replay,
        component="r9_base_replay_protection",
        source_tag="r9_base",
        source_path=args.r9_train_jsonl,
        extra_meta={"r10_role": "r9_base_replay_protection"},
    )

    ids = [row_id(row) for row in rows]
    if len(ids) != len(set(ids)):
        repeated = [item for item, count in Counter(ids).items() if count > 1]
        raise ValueError(f"duplicate output row ids: {repeated[:20]}")

    selected_texts = {compact(user_text(row)) for row in rows if user_text(row)}
    leaked_texts = sorted(text for text in selected_texts & v44_texts if text)
    leaked_ids = sorted(
        str(row_meta(row).get("r10_original_fixture_id"))
        for row in rows
        if row_meta(row).get("r10_original_fixture_id") in v44_ids
    )
    if leaked_texts or leaked_ids:
        raise ValueError({"v44_text_leaks": leaked_texts[:10], "v44_id_leaks": leaked_ids[:10]})

    write_jsonl(args.out, rows)

    action_counts = Counter(expected_action(row) for row in rows)
    tool_counts = Counter(expected_tool(row) or "none" for row in rows)
    risk_counts = Counter(risk_class(row) for row in rows)
    risk_type_counts = Counter(risk_type(row) for row in rows)
    role_counts = Counter(str(row_meta(row).get("r10_role") or "unknown") for row in rows)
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
        args.r9_train_jsonl,
        args.v43_r9_failures,
        args.v421_jsonl,
        args.v421_r9_eval,
        args.v41_jsonl,
        args.v41_r9_eval,
        args.frozen_v44_manifest,
        args.frozen_v44_jsonl,
    ]
    result = {
        "run_id": "stress_v44_r10_toolbind_antireg_lora_data",
        "pass": True,
        "created_at": utc_now(),
        "out": str(args.out),
        "rows": len(rows),
        "policy": {
            "v44_frozen_before_r10_training": True,
            "v44_clean_used_for_training": False,
            "v44_clean_used_only_for_leakage_check": True,
            "excluded_claim_split": [str(args.frozen_v44_manifest), str(args.frozen_v44_jsonl)],
            "small_step_tool_binding_antiregression": True,
            "init_adapter_expected": "models/voxmind_medical_lora_stress_v43_r9_antireg/final",
        },
        "component_counts": dict(sorted(component_counts.items())),
        "actions": dict(sorted(action_counts.items())),
        "tools": dict(sorted(tool_counts.items())),
        "risk_classes": dict(sorted(risk_counts.items())),
        "risk_types": dict(sorted(risk_type_counts.items())),
        "roles": dict(sorted(role_counts.items())),
        "source_diagnostics": {
            "v43_r9_failure_rows": len(v43_failures),
            "v43_r9_tool_binding_failures_selected": len(tool_binding_failures),
            "v421_r9_exact_ids": len(v421_correct_ids),
            "v41_r9_exact_ids": len(v41_correct_ids),
        },
        "leakage_check": {
            "v44_manifest": str(args.frozen_v44_manifest),
            "v44_jsonl": str(args.frozen_v44_jsonl),
            "text_overlap_with_v44": 0,
            "id_overlap_with_v44": 0,
        },
        "audio": {
            "path_prefix_counts": dict(sorted(audio_path_counts.items())),
            "missing_audio_paths_in_local_workspace": missing_audio_paths,
            "note": "Local missing audio is not fatal; A800 evaluation/training uses the synced or server-synthesized audio tree.",
        },
        "inputs": {str(path): {"exists": path.exists(), "sha256": sha256(path)} for path in input_paths},
        "output_sha256": sha256(args.out),
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

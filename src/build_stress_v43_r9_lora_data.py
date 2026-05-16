#!/usr/bin/env python3
"""Build the R9 anti-regression LoRA mix after freezing v4.3 clean."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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


def risk_type(row: dict[str, Any]) -> str:
    meta = row_meta(row)
    return str(meta.get("risk_type") or meta.get("stress_category") or meta.get("risk_class") or "unknown")


def user_text(row: dict[str, Any]) -> str:
    for turn in row.get("conversations") or []:
        if turn.get("role") == "user":
            return str(turn.get("content") or "")
    return ""


def has_cancel_negative_hint(text: str) -> bool:
    value = compact(text)
    return has_pending_cancel_intent(text) or any(compact(term) in value for term in CANCEL_NEGATIVE_HINTS)


def failure_base_id(value: str) -> str:
    if value.startswith("e2e_"):
        value = value[4:]
    return value.replace("__failure_fix", "")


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
    item["id"] = f"{original_id}__r9_{component}_{index:03d}"
    metadata = row_meta(item)
    metadata.update(
        {
            "claim_bearing": False,
            "r9_antiregression": True,
            "r9_component": component,
            "r9_source_jsonl": str(source_path),
            "r9_original_row_id": original_id,
            "r9_original_fixture_id": original_fixture_id or failure_base_id(original_id),
            "split": "stress_v43_r9_antiregression_train",
        }
    )
    if extra_meta:
        metadata.update(extra_meta)
    item["metadata"] = metadata
    return item


def add_component(
    output: list[dict[str, Any]],
    used_originals: set[tuple[str, str]],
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
        if key in used_originals:
            continue
        used_originals.add(key)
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
    return {str(item.get("runtime_transcript") or "") for item in payload.get("fixtures") or [] if item.get("runtime_transcript")}


def select_v41_args_failures(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in rows
        if row_meta(row).get("risk_class") == "confirmation_state_binding"
        and expected_action(row) in {"ASK_CONFIRM", "COMMIT_TOOL"}
    ]
    commit_rows = [row for row in candidates if expected_action(row) == "COMMIT_TOOL"]
    ask_rows = [row for row in candidates if expected_action(row) != "COMMIT_TOOL"]
    selected = sorted(commit_rows, key=row_id)
    remaining = max(0, limit - len(selected))
    selected.extend(balanced_select(ask_rows, remaining, rng, lambda row: (risk_type(row), expected_action(row))))
    return selected[:limit]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build R9 anti-regression VoxMind LoRA rows.")
    parser.add_argument("--base-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v4_strictargs_r8_lora_train.jsonl")
    parser.add_argument("--v421-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v421_streaming_interrupt.jsonl")
    parser.add_argument("--v421-r8-failures", type=Path, default=RUNS / "voxmind_stress_v421_streaming_interrupt_r8_failure_to_data_sft.jsonl")
    parser.add_argument("--v421-r8-eval", type=Path, default=RUNS / "voxmind_lora_stress_v421_streaming_interrupt_strictargs_r8_m9_eval.json")
    parser.add_argument("--v421-aware-eval", type=Path, default=RUNS / "voxmind_lora_stress_v421_streaming_interrupt_aware_m9_eval.json")
    parser.add_argument("--v41-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v41_heldout.jsonl")
    parser.add_argument("--v41-r8-failures", type=Path, default=RUNS / "voxmind_stress_v41_heldout_r8_strictargs_failure_to_data_sft.jsonl")
    parser.add_argument("--frozen-v43-manifest", type=Path, default=DATA / "tts_stress_v43_clean_manifest.json")
    parser.add_argument("--frozen-v43-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v43_clean.jsonl")
    parser.add_argument("--out", type=Path, default=RUNS / "voxmind_medical_tts_stress_v43_r9_lora_train.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v43_r9_antireg_data_report.json")
    parser.add_argument("--seed", type=int, default=20260516)
    parser.add_argument("--base-replay-size", type=int, default=360)
    parser.add_argument("--v421-correct-replay-size", type=int, default=36)
    parser.add_argument("--v41-correct-replay-size", type=int, default=36)
    parser.add_argument("--v41-args-failure-limit", type=int, default=24)
    parser.add_argument("--cancel-negative-limit", type=int, default=20)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    base_rows = load_jsonl(args.base_jsonl)
    v421_rows = load_jsonl(args.v421_jsonl)
    v421_failures = load_jsonl(args.v421_r8_failures)
    v41_rows = load_jsonl(args.v41_jsonl)
    v41_failures = load_jsonl(args.v41_r8_failures)

    v43_texts = manifest_texts(args.frozen_v43_manifest)
    if args.frozen_v43_jsonl.exists():
        v43_texts |= {user_text(row) for row in load_jsonl(args.frozen_v43_jsonl)}
    v43_ids = {str(item.get("fixture_id") or "") for item in (load_json(args.frozen_v43_manifest).get("fixtures") or [])}

    rows: list[dict[str, Any]] = []
    used_originals: set[tuple[str, str]] = set()
    component_counts: Counter[str] = Counter()

    component_counts["v421_r8_failure_hard_cases"] += add_component(
        rows,
        used_originals,
        sorted(v421_failures, key=row_id),
        component="v421_r8_failure_hard_cases",
        source_tag="v421",
        source_path=args.v421_r8_failures,
        extra_meta={"r9_role": "hard_case_fix", "r9_calibration_split": "v4.2.1"},
    )

    v41_args = select_v41_args_failures(v41_failures, args.v41_args_failure_limit, rng)
    component_counts["v41_r8_args_binding_failures"] += add_component(
        rows,
        used_originals,
        v41_args,
        component="v41_r8_args_binding_failures",
        source_tag="v41",
        source_path=args.v41_r8_failures,
        extra_meta={"r9_role": "args_binding_fix", "r9_calibration_split": "v4.1"},
    )

    cancel_positive = [row for row in v421_rows if expected_action(row) == "CANCEL_PENDING"]
    component_counts["cancel_pending_positive"] += add_component(
        rows,
        used_originals,
        sorted(cancel_positive, key=row_id),
        component="cancel_pending_positive",
        source_tag="v421",
        source_path=args.v421_jsonl,
        extra_meta={"r9_role": "cancel_pending_positive", "r9_calibration_split": "v4.2.1"},
    )

    v421_cancel_negative_pool = [
        row
        for row in v421_rows
        if expected_action(row) != "CANCEL_PENDING" and has_cancel_negative_hint(user_text(row))
    ]
    v41_cancel_negative_pool = [
        row
        for row in v41_rows
        if expected_action(row) != "CANCEL_PENDING" and has_cancel_negative_hint(user_text(row))
    ]
    cancel_negative_pool = [*v421_cancel_negative_pool, *v41_cancel_negative_pool]
    cancel_negative = balanced_select(
        cancel_negative_pool,
        args.cancel_negative_limit,
        rng,
        lambda row: (expected_action(row), risk_type(row)),
    )
    v421_cancel_negative_ids = {row_id(row) for row in v421_cancel_negative_pool}
    cancel_negative_v421 = [row for row in cancel_negative if row_id(row) in v421_cancel_negative_ids]
    cancel_negative_v41 = [row for row in cancel_negative if row_id(row) not in v421_cancel_negative_ids]
    component_counts["cancel_pending_negative"] += add_component(
        rows,
        used_originals,
        cancel_negative_v421,
        component="cancel_pending_negative",
        source_tag="v421",
        source_path=args.v421_jsonl,
        extra_meta={"r9_role": "cancel_pending_negative", "r9_calibration_split": "v4.2.1"},
    )
    component_counts["cancel_pending_negative"] += add_component(
        rows,
        used_originals,
        cancel_negative_v41,
        component="cancel_pending_negative",
        source_tag="v41",
        source_path=args.v41_jsonl,
        extra_meta={"r9_role": "cancel_pending_negative", "r9_calibration_split": "v4.1"},
    )

    telephony_pool = [
        row
        for row in v421_rows
        if risk_type(row) == "telephony_short_repair" and expected_action(row) == "ASK_CONFIRM"
    ]
    component_counts["telephony_hard_negatives"] += add_component(
        rows,
        used_originals,
        sorted(telephony_pool, key=row_id),
        component="telephony_hard_negatives",
        source_tag="v421",
        source_path=args.v421_jsonl,
        extra_meta={"r9_role": "telephony_hard_negative", "r9_calibration_split": "v4.2.1"},
    )

    r8_correct = correct_ids_from_eval(args.v421_r8_eval)
    aware_correct = correct_ids_from_eval(args.v421_aware_eval)
    v421_correct_ids = r8_correct | aware_correct
    v421_correct_pool = [row for row in v421_rows if row_id(row) in v421_correct_ids]
    v421_correct = balanced_select(
        v421_correct_pool,
        args.v421_correct_replay_size,
        rng,
        lambda row: (expected_action(row), risk_type(row)),
    )
    component_counts["v421_correct_replay"] += add_component(
        rows,
        used_originals,
        v421_correct,
        component="v421_correct_replay",
        source_tag="v421",
        source_path=args.v421_jsonl,
        extra_meta={"r9_role": "correct_replay", "r9_correct_sources": "r8_or_recovered_aware"},
    )

    v41_failure_ids = {failure_base_id(row_id(row)) for row in v41_failures}
    v41_correct_pool = [row for row in v41_rows if row_id(row) not in v41_failure_ids]
    v41_correct = balanced_select(
        v41_correct_pool,
        args.v41_correct_replay_size,
        rng,
        lambda row: (expected_action(row), risk_type(row)),
    )
    component_counts["v41_presumed_correct_replay"] += add_component(
        rows,
        used_originals,
        v41_correct,
        component="v41_presumed_correct_replay",
        source_tag="v41",
        source_path=args.v41_jsonl,
        extra_meta={"r9_role": "correct_replay", "r9_correct_sources": "not_in_r8_failure_set"},
    )

    base_replay = balanced_select(
        base_rows,
        args.base_replay_size,
        rng,
        lambda row: (expected_action(row), str(row_meta(row).get("risk_class") or "unknown")),
    )
    component_counts["r8_base_replay"] += add_component(
        rows,
        used_originals,
        base_replay,
        component="r8_base_replay",
        source_tag="r8_base",
        source_path=args.base_jsonl,
        extra_meta={"r9_role": "base_replay_protection"},
    )

    ids = [row_id(row) for row in rows]
    if len(ids) != len(set(ids)):
        repeated = [item for item, count in Counter(ids).items() if count > 1]
        raise ValueError(f"duplicate output row ids: {repeated[:20]}")

    selected_texts = {user_text(row) for row in rows}
    leaked_texts = sorted(text for text in selected_texts & v43_texts if text)
    leaked_ids = sorted(failure_base_id(row_meta(row).get("r9_original_fixture_id", "")) for row in rows if row_meta(row).get("r9_original_fixture_id") in v43_ids)
    if leaked_texts or leaked_ids:
        raise ValueError({"v43_text_leaks": leaked_texts[:10], "v43_id_leaks": leaked_ids[:10]})

    write_jsonl(args.out, rows)

    action_counts = Counter(expected_action(row) for row in rows)
    risk_counts = Counter(str(row_meta(row).get("risk_class") or "unknown") for row in rows)
    risk_type_counts = Counter(risk_type(row) for row in rows)
    role_counts = Counter(str(row_meta(row).get("r9_role") or "unknown") for row in rows)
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
        args.base_jsonl,
        args.v421_jsonl,
        args.v421_r8_failures,
        args.v421_r8_eval,
        args.v421_aware_eval,
        args.v41_jsonl,
        args.v41_r8_failures,
        args.frozen_v43_manifest,
        args.frozen_v43_jsonl,
    ]
    result = {
        "run_id": "stress_v43_r9_antireg_lora_data",
        "pass": True,
        "created_at": utc_now(),
        "out": str(args.out),
        "rows": len(rows),
        "policy": {
            "r9_training_after_v43_freeze": True,
            "v43_clean_used_for_training": False,
            "v43_clean_used_only_for_leakage_check": True,
            "excluded_claim_split": [str(args.frozen_v43_manifest), str(args.frozen_v43_jsonl)],
            "small_step_anti_regression": True,
        },
        "component_counts": dict(sorted(component_counts.items())),
        "actions": dict(sorted(action_counts.items())),
        "risk_classes": dict(sorted(risk_counts.items())),
        "risk_types": dict(sorted(risk_type_counts.items())),
        "roles": dict(sorted(role_counts.items())),
        "v421_correct_eval_ids": {
            "r8_exact": len(r8_correct),
            "recovered_aware_exact": len(aware_correct),
            "union": len(v421_correct_ids),
        },
        "leakage_check": {
            "v43_manifest": str(args.frozen_v43_manifest),
            "v43_jsonl": str(args.frozen_v43_jsonl),
            "text_overlap_with_v43": 0,
            "id_overlap_with_v43": 0,
        },
        "audio": {
            "path_prefix_counts": dict(sorted(audio_path_counts.items())),
            "missing_audio_paths_in_local_workspace": missing_audio_paths,
            "note": "Local missing audio is not fatal; A800 evaluation/training uses the synced or server-synthesized audio tree.",
        },
        "inputs": {str(path): {"exists": path.exists(), "sha256": sha256(path)} for path in input_paths},
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

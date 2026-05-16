#!/usr/bin/env python3
"""Build a combined JSONL for stress-aware VoxMind LoRA training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-jsonl", type=Path, required=True)
    parser.add_argument("--stress-jsonl", type=Path, required=True)
    parser.add_argument("--stress-repeat", type=int, default=1, help="Repeat stress rows with unique ids for hard-case upsampling.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--result-out", type=Path, required=True)
    args = parser.parse_args()

    base_rows = load_jsonl(args.base_jsonl)
    raw_stress_rows = load_jsonl(args.stress_jsonl)
    stress_rows: list[dict[str, Any]] = []
    for repeat_index in range(max(1, args.stress_repeat)):
        for row in raw_stress_rows:
            item = dict(row)
            if args.stress_repeat > 1:
                item["id"] = f"{row.get('id')}__repeat_{repeat_index:02d}"
                metadata = dict(item.get("metadata") or {})
                metadata["stress_repeat_index"] = repeat_index
                metadata["stress_repeat_total"] = args.stress_repeat
                item["metadata"] = metadata
            stress_rows.append(item)
    rows = base_rows + stress_rows
    ids = [str(row.get("id")) for row in rows]
    if len(ids) != len(set(ids)):
        repeated = [item for item, count in Counter(ids).items() if count > 1]
        raise ValueError(f"duplicate row ids: {repeated[:20]}")

    write_jsonl(args.out, rows)
    action_counts = Counter()
    source_counts = Counter()
    risk_counts = Counter()
    for row in rows:
        metadata = row.get("metadata") or {}
        action_counts[str(metadata.get("expected_action", "unknown"))] += 1
        source_counts[str(metadata.get("source_type", "unknown"))] += 1
        risk_counts[str(metadata.get("risk_class", "unknown"))] += 1

    result = {
        "run_id": "voxmind_stress_aware_lora_data",
        "pass": True,
        "base_jsonl": str(args.base_jsonl),
        "stress_jsonl": str(args.stress_jsonl),
        "stress_repeat": args.stress_repeat,
        "out": str(args.out),
        "rows": len(rows),
        "base_rows": len(base_rows),
        "stress_rows": len(stress_rows),
        "raw_stress_rows": len(raw_stress_rows),
        "actions": dict(sorted(action_counts.items())),
        "sources": dict(sorted(source_counts.items())),
        "risks": dict(sorted(risk_counts.items())),
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

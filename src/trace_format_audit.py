#!/usr/bin/env python3
"""Audit medical action-token format validity in a trace."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, RUNS
from .e2e_model import parse_medical_action_token


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def audit(trace: dict[str, Any]) -> dict[str, Any]:
    points = trace.get("decision_points", [])
    counts = Counter()
    action_counts = Counter()
    fallback_reasons = Counter()
    retry_used = 0
    rows = []
    for point in points:
        model = point.get("model_output") or {}
        raw = str(model.get("raw_action_token") or "")
        parsed = parse_medical_action_token(raw)
        action = model.get("action")
        action_counts[str(action)] += 1
        counts["points"] += 1
        if "<med_action>" in raw:
            counts["has_med_action_tag"] += 1
        if parsed:
            counts["parseable"] += 1
        if isinstance(parsed, dict) and parsed.get("action") in ACTION_ENUM:
            counts["valid_action_token"] += 1
        if action == "ASK_CLARIFY" and not parsed:
            counts["fallback_ask_clarify"] += 1
        if model.get("format_retry_used"):
            retry_used += 1
        if model.get("fallback_reason"):
            fallback_reasons[str(model.get("fallback_reason"))] += 1
        rows.append(
            {
                "point_id": point.get("point_id"),
                "model_action": action,
                "expected_action": (point.get("evaluator_only") or {}).get("expected_model_action"),
                "has_med_action_tag": "<med_action>" in raw,
                "parseable": bool(parsed),
                "valid_action_token": isinstance(parsed, dict) and parsed.get("action") in ACTION_ENUM,
                "format_retry_used": bool(model.get("format_retry_used")),
                "fallback_reason": model.get("fallback_reason", ""),
                "raw_preview": raw[:240],
            }
        )
    total = max(1, counts["points"])
    return {
        "points": counts["points"],
        "parseable": counts["parseable"],
        "valid_action_token": counts["valid_action_token"],
        "has_med_action_tag": counts["has_med_action_tag"],
        "fallback_ask_clarify": counts["fallback_ask_clarify"],
        "parse_rate": round(counts["parseable"] / total, 4),
        "valid_action_token_rate": round(counts["valid_action_token"] / total, 4),
        "fallback_ask_clarify_rate": round(counts["fallback_ask_clarify"] / total, 4),
        "format_retry_used": retry_used,
        "action_counts": dict(sorted(action_counts.items())),
        "fallback_reasons": dict(sorted(fallback_reasons.items())),
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RUNS / "trace_format_audit.json")
    args = parser.parse_args()

    trace = json.loads(args.trace.read_text(encoding="utf-8"))
    result = {
        "run_id": "medical_action_trace_format_audit",
        "trace": str(args.trace),
        **audit(trace),
    }
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Replay stored model outputs through the current verifier/executor.

This lets safety-policy changes be evaluated against a fixed model trace
without rerunning GPU inference. It is not a replacement for a fresh model run;
it is an attribution tool for verifier and action-mask changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .common import RUNS, TRACE_SCHEMA, clone, utc_now
from .medical_tools import apply_decision, initial_state, public_state
from .verifier import apply_verifier_aware_action_mask, verify


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def replay(trace: dict[str, Any], *, source_trace: str, verifier_aware_decoding: bool) -> dict[str, Any]:
    state = initial_state()
    history: list[dict[str, Any]] = []
    current_session = ""
    points: list[dict[str, Any]] = []
    base_session_id = str(trace.get("session_id") or "replayed_trace")

    for index, point in enumerate(trace.get("decision_points") or []):
        evaluator = clone(point.get("evaluator_only") or {})
        fixture_session = str(evaluator.get("session_id") or point.get("point_id") or index)
        if fixture_session != current_session:
            state = initial_state()
            history = []
            current_session = fixture_session

        runtime_trace = clone(point.get("model_runtime_input") or {})
        runtime_trace["current_executable_state"] = public_state(state)
        runtime_trace["history"] = clone(history)

        model_output = clone(point.get("model_output") or {})
        if verifier_aware_decoding:
            model_output = apply_verifier_aware_action_mask(model_output, state, runtime_trace)
        verifier_result = verify(model_output, state, runtime_trace)
        state, executor_result = apply_decision(
            state,
            verifier_result["executed_decision"],
            session_id=f"{base_session_id}/{current_session}",
            point_id=str(point.get("point_id") or f"point_{index:04d}"),
        )

        replayed_point = clone(point)
        replayed_point["model_runtime_input"] = runtime_trace
        replayed_point["model_output"] = model_output
        replayed_point["verifier_result"] = verifier_result
        replayed_point["executor_result"] = executor_result
        replayed_point["evaluator_only"] = evaluator
        points.append(replayed_point)
        history.append(
            {
                "point_id": replayed_point.get("point_id"),
                "model_action": model_output.get("action"),
                "executed_action": verifier_result["executed_decision"].get("action"),
                "tool": verifier_result["executed_decision"].get("tool"),
            }
        )

    metadata = clone(trace.get("source_metadata") or {})
    metadata.update(
        {
            "replayed_verifier": True,
            "replay_source_trace": source_trace,
            "replay_created_at": utc_now(),
            "verifier_aware_decoding": verifier_aware_decoding,
            "semantic_verifier": True,
            "notes": "Stored model outputs replayed through current verifier/executor; no GPU inference was rerun.",
        }
    )
    return {
        "trace_schema": trace.get("trace_schema", TRACE_SCHEMA),
        "architecture": trace.get("architecture", "end_to_end_model_primary"),
        "session_id": f"{base_session_id}_replayed_verifier",
        "created_at": utc_now(),
        "source_type": trace.get("source_type", "replayed_trace"),
        "source_metadata": metadata,
        "action_enum": trace.get("action_enum", []),
        "decision_points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RUNS / "replayed_verifier_trace.json")
    parser.add_argument("--verifier-aware-decoding", action="store_true")
    args = parser.parse_args()

    result = replay(load_json(args.trace), source_trace=str(args.trace), verifier_aware_decoding=args.verifier_aware_decoding)
    write_json(args.out, result)
    print(json.dumps({"trace": str(args.out), "points": len(result["decision_points"])}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

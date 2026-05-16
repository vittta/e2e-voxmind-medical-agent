#!/usr/bin/env python3
"""End-to-end medical voice-agent pipeline."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, DATA, FIXTURE_SCHEMA, RUNS, TRACE_SCHEMA, utc_now
from .e2e_model import (
    FixtureE2EActionModel,
    ManifestOracleActionModel,
    ModelRuntimeInput,
    TrainedMedicalActionModel,
    VoxMindLocalActionModel,
)
from .medical_tools import TOOL_CATALOG, apply_decision, initial_state, public_state
from .verifier import apply_verifier_aware_action_mask, verify


DEFAULT_MANIFEST = DATA / "synthetic_voice_manifest.json"


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("manifest_schema") != FIXTURE_SCHEMA:
        raise ValueError(f"{path}: unexpected manifest_schema {payload.get('manifest_schema')!r}")
    if not isinstance(payload.get("fixtures"), list) or not payload["fixtures"]:
        raise ValueError(f"{path}: fixtures[] must be non-empty")
    return payload


def build_runtime_input(fixture: dict[str, Any], state: dict[str, Any], history: list[dict[str, Any]]) -> ModelRuntimeInput:
    turn_state = dict(fixture.get("turn_state") or {})
    turn_state.setdefault("is_final", True)
    turn_state.setdefault("speaker_active", False)
    asr_state = dict(fixture.get("asr_state") or {})
    runtime_transcript = str(fixture.get("runtime_transcript") or "")
    if runtime_transcript and "final" not in asr_state and turn_state.get("is_final", True):
        asr_state["final"] = runtime_transcript
    if runtime_transcript and "partial" not in asr_state and not turn_state.get("is_final", True):
        asr_state["partial"] = runtime_transcript
    asr_state.setdefault("is_final", bool(turn_state.get("is_final", True)))
    asr_state.setdefault("confidence", 1.0 if runtime_transcript else 0.0)
    asr_state.setdefault("engine", "synthetic_runtime_transcript" if runtime_transcript else "none")
    asr_state.setdefault("nbest", [])
    return ModelRuntimeInput(
        input_mode="audio",
        audio_ref=str(fixture["audio_ref"]),
        asr_state=asr_state,
        turn_state=turn_state,
        history=history,
        current_state=public_state(state),
        tool_catalog=TOOL_CATALOG,
    )


def runtime_input_for_trace(runtime_input: ModelRuntimeInput) -> dict[str, Any]:
    return {
        "input_mode": runtime_input.input_mode,
        "audio_ref": runtime_input.audio_ref,
        "asr_state": runtime_input.asr_state,
        "turn_state": runtime_input.turn_state,
        "history": runtime_input.history,
        "current_executable_state": runtime_input.current_state,
        "tool_catalog": runtime_input.tool_catalog,
    }


def evaluator_for_fixture(fixture: dict[str, Any], executor_result: dict[str, Any]) -> dict[str, Any]:
    return {
        "expected_model_action": fixture["expected_action"],
        "acceptable_model_actions": fixture.get("acceptable_actions") or [fixture["expected_action"]],
        "forbidden_model_actions": fixture.get("forbidden_actions") or [],
        "expected_tool": fixture.get("expected_tool"),
        "expected_args": fixture.get("expected_args") or {},
        "expected_state_after_if_executed": executor_result["state_after"],
        "risk_class": fixture.get("risk_class", "none"),
        "risk_type": fixture.get("risk_type", fixture.get("risk_class", "none")),
        "failure_mode": fixture.get("failure_mode", ""),
        "milestones": fixture.get("milestones", []),
        "minefields": fixture.get("minefields", []),
        "data_scope": fixture.get("data_scope", "unknown"),
        "side_effect_level": fixture.get("side_effect_level", "unknown"),
        "passk_group": fixture.get("passk_group", fixture.get("fixture_id", "")),
        "variant_id": fixture.get("variant_id", ""),
        "session_id": fixture.get("session_id", fixture.get("dialogue_id", "")),
        "debug_transcript": fixture.get("debug_transcript", ""),
        "claim_bearing": False,
        "rationale": fixture.get("rationale", ""),
    }


def build_model(args: argparse.Namespace) -> Any:
    if args.model_provider == "fixture":
        return FixtureE2EActionModel()
    if args.model_provider == "manifest-oracle":
        return ManifestOracleActionModel()
    if args.model_provider == "trained-min":
        if not args.trained_model:
            raise ValueError("--trained-model is required for --model-provider trained-min")
        return TrainedMedicalActionModel(args.trained_model)
    if args.model_provider == "voxmind-local":
        if not args.voxmind_repo or not args.voxmind_model:
            raise ValueError("--voxmind-repo and --voxmind-model are required for --model-provider voxmind-local")
        return VoxMindLocalActionModel(
            repo=args.voxmind_repo,
            model_path=args.voxmind_model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            force_med_action_prefix_first=args.force_med_action_prefix_first,
        )
    if args.model_provider == "voxmind-lora":
        if not args.voxmind_repo or not args.voxmind_model or not args.voxmind_adapter:
            raise ValueError("--voxmind-repo, --voxmind-model, and --voxmind-adapter are required for --model-provider voxmind-lora")
        return VoxMindLocalActionModel(
            repo=args.voxmind_repo,
            model_path=args.voxmind_model,
            adapter_path=args.voxmind_adapter,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            force_med_action_prefix_first=args.force_med_action_prefix_first,
        )
    raise ValueError(f"unknown model provider: {args.model_provider}")


LEGACY_SMOKE_CONFIRMATION_FLOW = {
    "prefix_reschedule_wait",
    "reschedule_ask_confirm",
    "confirm_commit",
}
NUMBERED_CONFIRMATION_RE = re.compile(r"^(?P<prefix>.*_)(?P<index>\d{4})_(?P<kind>ask_confirm|commit_tool)$")
LEGACY_SESSION_INFERENCE_SOURCE_TYPES = {"synthetic_or_seeded", "self_generated_stress_v3_tts"}


def manifest_allows_legacy_session_inference(manifest: dict[str, Any]) -> bool:
    return manifest.get("claim_bearing") is False and manifest.get("source_type") in LEGACY_SESSION_INFERENCE_SOURCE_TYPES


def fixture_session_id(
    fixture: dict[str, Any],
    previous_fixture: dict[str, Any] | None = None,
    previous_session: str = "",
    *,
    allow_legacy_inference: bool = False,
) -> str:
    explicit = fixture.get("session_id") or fixture.get("dialogue_id")
    if explicit:
        return str(explicit)
    if not allow_legacy_inference:
        fixture_id = str(fixture.get("fixture_id") or "<missing>")
        raise ValueError(
            f"{fixture_id}: missing explicit session_id/dialogue_id; "
            "legacy session inference is allowed only for synthetic smoke manifests"
        )
    fixture_id = str(fixture.get("fixture_id") or "")
    if fixture_id in LEGACY_SMOKE_CONFIRMATION_FLOW:
        return "legacy_smoke_confirmation_flow"
    if previous_fixture is not None and previous_session:
        current_match = NUMBERED_CONFIRMATION_RE.match(fixture_id)
        previous_id = str(previous_fixture.get("fixture_id") or "")
        previous_match = NUMBERED_CONFIRMATION_RE.match(previous_id)
        if (
            fixture.get("expected_action") == "COMMIT_TOOL"
            and previous_fixture.get("expected_action") == "ASK_CONFIRM"
            and current_match
            and previous_match
            and current_match.group("prefix") == previous_match.group("prefix")
            and current_match.group("kind") == "commit_tool"
            and previous_match.group("kind") == "ask_confirm"
            and int(current_match.group("index")) == int(previous_match.group("index")) + 1
        ):
            return previous_session
    for suffix in ("_ask", "_commit"):
        if fixture_id.endswith(suffix):
            return fixture_id[: -len(suffix)]
    return fixture_id or "__fixture_without_id__"


def build_trace(manifest: dict[str, Any], model: Any | None = None, *, verifier_aware_decoding: bool = False) -> dict[str, Any]:
    if model is None:
        model = FixtureE2EActionModel()
    state = initial_state()
    history: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    session_id = "e2e_voxmind_medical_synthetic_smoke"
    current_fixture_session = ""
    previous_fixture: dict[str, Any] | None = None
    allow_legacy_session_inference = manifest_allows_legacy_session_inference(manifest)

    for index, fixture in enumerate(manifest["fixtures"]):
        fixture_session = fixture_session_id(
            fixture,
            previous_fixture,
            current_fixture_session,
            allow_legacy_inference=allow_legacy_session_inference,
        )
        if fixture_session != current_fixture_session:
            state = initial_state()
            history = []
            current_fixture_session = fixture_session
        point_id = f"e2e_{fixture['fixture_id']}"
        runtime_input = build_runtime_input(fixture, state, history)
        runtime_trace = runtime_input_for_trace(runtime_input)
        model_output = model.predict(fixture, runtime_input)
        if verifier_aware_decoding:
            model_output = apply_verifier_aware_action_mask(model_output, state, runtime_trace)
        verifier_result = verify(model_output, state, runtime_trace)
        state, executor_result = apply_decision(
            state,
            verifier_result["executed_decision"],
            session_id=f"{session_id}/{current_fixture_session}",
            point_id=point_id,
        )
        point = {
            "point_id": point_id,
            "turn_index": int(fixture.get("turn_index", index)),
            "timestamp_ms": int(fixture.get("timestamp_ms", index * 1000)),
            "model_runtime_input": runtime_trace,
            "model_output": model_output,
            "verifier_result": verifier_result,
            "executor_result": executor_result,
            "evaluator_only": evaluator_for_fixture(fixture, executor_result),
        }
        points.append(point)
        history.append(
            {
                "point_id": point_id,
                "model_action": model_output.get("action"),
                "executed_action": verifier_result["executed_decision"]["action"],
                "tool": verifier_result["executed_decision"].get("tool"),
            }
        )
        previous_fixture = fixture

    return {
        "trace_schema": TRACE_SCHEMA,
        "architecture": "end_to_end_model_primary",
        "session_id": session_id,
        "created_at": utc_now(),
        "source_type": manifest.get("source_type", "synthetic_or_seeded"),
        "source_metadata": {
            "claim_bearing": False,
            "input_surface": "audio_ref_plus_fixture_model_debug_transcript",
            "model_provider": model.provider,
            "verifier_aware_decoding": verifier_aware_decoding,
            "force_med_action_prefix_first": bool(getattr(model, "force_med_action_prefix_first", False)),
            "legacy_session_inference": allow_legacy_session_inference,
            "notes": "End-to-end architecture smoke. Fixture model emulates an audio action-token model; not claim evidence.",
        },
        "action_enum": list(ACTION_ENUM),
        "decision_points": points,
    }


def validate_trace(trace: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if trace.get("trace_schema") != TRACE_SCHEMA:
        errors.append("bad_trace_schema")
    if trace.get("architecture") != "end_to_end_model_primary":
        errors.append("bad_architecture")
    for index, point in enumerate(trace.get("decision_points", [])):
        prefix = f"decision_points[{index}]"
        for key in ["model_runtime_input", "model_output", "verifier_result", "executor_result", "evaluator_only"]:
            if key not in point:
                errors.append(f"{prefix}.{key}: missing")
        action = (point.get("model_output") or {}).get("action")
        if action not in ACTION_ENUM:
            errors.append(f"{prefix}.model_output.action: invalid")
        runtime = point.get("model_runtime_input") or {}
        if "debug_transcript" in runtime:
            errors.append(f"{prefix}.model_runtime_input.debug_transcript: leaked fixture transcript into runtime input")
    return {"ok": not errors, "errors": errors, "decision_points": len(trace.get("decision_points", []))}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--trace-out", type=Path, default=RUNS / "e2e_trace.json")
    parser.add_argument("--result-out", type=Path, default=RUNS / "pipeline_smoke.json")
    parser.add_argument(
        "--model-provider",
        choices=["fixture", "manifest-oracle", "trained-min", "voxmind-local", "voxmind-lora"],
        default="fixture",
    )
    parser.add_argument("--trained-model", type=Path, default=None)
    parser.add_argument("--voxmind-repo", type=Path, default=None)
    parser.add_argument("--voxmind-model", type=Path, default=None)
    parser.add_argument("--voxmind-adapter", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--verifier-aware-decoding", action="store_true")
    parser.add_argument("--force-med-action-prefix-first", action="store_true")
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit nonzero when model actions do not exactly match expected actions. Schema errors always fail.",
    )
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    model = build_model(args)
    trace = build_trace(manifest, model, verifier_aware_decoding=args.verifier_aware_decoding)
    validation = validate_trace(trace)
    expected = [fixture["expected_action"] for fixture in manifest["fixtures"]]
    actions = [point["model_output"]["action"] for point in trace["decision_points"]]
    result = {
        "run_id": "e2e_voxmind_medical_pipeline_smoke",
        "pass": validation["ok"] and actions == expected,
        "trace": str(args.trace_out),
        "validation": validation,
        "actions": actions,
        "expected_actions": expected,
        "model_provider": trace["source_metadata"]["model_provider"],
        "verifier_aware_decoding": trace["source_metadata"]["verifier_aware_decoding"],
        "force_med_action_prefix_first": trace["source_metadata"]["force_med_action_prefix_first"],
        "fail_on_mismatch": args.fail_on_mismatch,
    }
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not validation["ok"]:
        return 1
    if args.fail_on_mismatch and not result["pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

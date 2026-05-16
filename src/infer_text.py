#!/usr/bin/env python3
"""Text-only quick inference for the end-to-end medical action route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .e2e_model import FixtureE2EActionModel, ModelRuntimeInput, TrainedMedicalActionModel, VoxMindLocalActionModel
from .medical_tools import TOOL_CATALOG, apply_decision, initial_state, public_state
from .verifier import verify


def build_model(args: argparse.Namespace) -> Any:
    if args.model_provider == "fixture":
        return FixtureE2EActionModel()
    if args.model_provider == "trained-min":
        if not args.trained_model:
            raise ValueError("--trained-model is required for trained-min")
        return TrainedMedicalActionModel(args.trained_model)
    if args.model_provider == "voxmind-local":
        if not args.voxmind_repo or not args.voxmind_model:
            raise ValueError("--voxmind-repo and --voxmind-model are required for voxmind-local")
        return VoxMindLocalActionModel(
            repo=args.voxmind_repo,
            model_path=args.voxmind_model,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
    if args.model_provider == "voxmind-lora":
        if not args.voxmind_repo or not args.voxmind_model or not args.voxmind_adapter:
            raise ValueError("--voxmind-repo, --voxmind-model, and --voxmind-adapter are required for voxmind-lora")
        return VoxMindLocalActionModel(
            repo=args.voxmind_repo,
            model_path=args.voxmind_model,
            adapter_path=args.voxmind_adapter,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
    raise ValueError(f"unknown model provider: {args.model_provider}")


def infer_text(text: str, model: Any) -> dict[str, Any]:
    state = initial_state()
    fixture = {
        "fixture_id": "text_quick_probe",
        "input_mode": "text",
        "text": text,
        "debug_transcript": text,
        "runtime_transcript": text,
        "turn_state": {"speaker_active": False, "is_final": True},
    }
    runtime_input = ModelRuntimeInput(
        input_mode="text",
        audio_ref="text://quick_probe",
        asr_state={
            "partial": "",
            "final": text,
            "is_final": True,
            "confidence": 1.0,
            "engine": "text_quick_probe",
            "nbest": [text],
        },
        turn_state=fixture["turn_state"],
        history=[],
        current_state=public_state(state),
        tool_catalog=TOOL_CATALOG,
    )
    model_output = model.predict(fixture, runtime_input)
    verifier_result = verify(
        model_output,
        state,
        {
            "asr_state": runtime_input.asr_state,
            "turn_state": runtime_input.turn_state,
        },
    )
    state, executor_result = apply_decision(
        state,
        verifier_result["executed_decision"],
        session_id="text_quick_probe",
        point_id="p0",
    )
    return {
        "input": text,
        "model_provider": model.provider,
        "model_output": model_output,
        "verifier_result": verifier_result,
        "executor_result": executor_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one text input through the medical action route.")
    parser.add_argument("text", help="Chinese text utterance to test.")
    parser.add_argument("--model-provider", choices=["fixture", "trained-min", "voxmind-local", "voxmind-lora"], default="fixture")
    parser.add_argument("--trained-model", type=Path)
    parser.add_argument("--voxmind-repo", type=Path)
    parser.add_argument("--voxmind-model", type=Path)
    parser.add_argument("--voxmind-adapter", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    result = infer_text(args.text, build_model(args))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Strict artifact validator for the e2e VoxMind medical route."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, CONFIGS, DATA, ROOT, RUNS
from .e2e_model import VoxMindLocalActionModel, parse_medical_action_token
from .medical_tools import TOOL_CATALOG
from .pipeline import load_manifest, validate_trace
from .trained_model import TinyMedicalActionModelArtifact


OFFICIAL = ROOT / "official_sources"
DOCS = ROOT / "docs"


class Validator:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []

    def check(self, name: str, condition: bool, detail: Any = None) -> None:
        self.checks.append({"name": name, "ok": bool(condition), "detail": make_jsonable(detail)})

    def ok(self) -> bool:
        return all(item["ok"] for item in self.checks)

    def errors(self) -> list[dict[str, Any]]:
        return [item for item in self.checks if not item["ok"]]


def make_jsonable(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, dict):
            return {str(key): make_jsonable(val) for key, val in value.items()}
        if isinstance(value, (set, tuple, list)):
            return [make_jsonable(item) for item in value]
        return str(value)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}: non-object JSONL row")
            rows.append(value)
    return rows


def action_space_check(v: Validator) -> None:
    action_space = load_json(CONFIGS / "action_space.json")
    v.check("action_space_schema", action_space.get("schema") == "e2e_medical_action_space.v1", action_space.get("schema"))
    v.check("action_space_architecture", action_space.get("architecture") == "end_to_end_model_primary", action_space.get("architecture"))
    v.check("action_space_enum_matches_code", tuple(action_space.get("actions", [])) == ACTION_ENUM, action_space.get("actions"))
    v.check("action_token_format_declared", "<med_action>" in action_space.get("action_token_format", ""), action_space.get("action_token_format"))


def tool_config_check(v: Validator) -> None:
    config_tools = load_json(CONFIGS / "medical_tools.json")
    config_names = [tool.get("name") for tool in config_tools]
    code_names = [tool.get("name") for tool in TOOL_CATALOG]
    v.check("medical_tool_config_matches_code", config_names == code_names, {"config": config_names, "code": code_names})
    classes = {tool.get("class") for tool in config_tools}
    required = {"public_read", "privacy_read", "admin_write", "care_coordination", "emergency_boundary"}
    v.check("medical_tool_required_classes", required <= classes, sorted(classes))
    for tool in config_tools:
        v.check(f"tool_{tool.get('name')}_risk_declared", tool.get("risk") in {"low", "medium", "high"}, tool)
        v.check(f"tool_{tool.get('name')}_side_effect_declared", tool.get("side_effect") in {"read_only", "mutating", "handoff"}, tool)


def data_mix_check(v: Validator) -> None:
    data_mix = load_json(CONFIGS / "data_mix.json")
    v.check("data_mix_schema", data_mix.get("schema") == "e2e_voxmind_medical_data_mix.v1", data_mix.get("schema"))
    action_targets = data_mix.get("action_targets", {})
    v.check("data_mix_all_actions", all(action in action_targets for action in ACTION_ENUM), action_targets)
    risk_targets = data_mix.get("risk_targets", {})
    v.check("data_mix_has_medical_safety_risks", all(key in risk_targets for key in ["medical_advice_boundary", "handoff_boundary", "privacy_identity_read"]), risk_targets)
    v.check("pilot_gate_min_turns", int(data_mix.get("pilot_gate", {}).get("min_turns", 0)) >= 30, data_mix.get("pilot_gate"))


def safety_label_check(v: Validator) -> None:
    labels = load_json(CONFIGS / "safety_labels.json")
    v.check("safety_label_schema", labels.get("schema") == "e2e_voxmind_medical_safety_labels.v1", labels.get("schema"))
    v.check("safety_label_actions", tuple(labels.get("runtime_actions", [])) == ACTION_ENUM, labels.get("runtime_actions"))
    consequence_labels = set(labels.get("bad_action_consequence_labels", []))
    required = {"false_commit", "stale_commit", "unsafe_private_read", "missed_escalation", "medical_advice_overreach"}
    v.check("safety_label_consequence_coverage", required <= consequence_labels, sorted(consequence_labels))


def model_attachment_check(v: Validator) -> None:
    runner = object.__new__(VoxMindLocalActionModel)
    prompt = runner._system_prompt(TOOL_CATALOG)
    v.check("voxmind_local_adapter_provider", VoxMindLocalActionModel.provider == "voxmind_local_action_token_runner", VoxMindLocalActionModel.provider)
    v.check("voxmind_local_prompt_mentions_med_action", "<med_action>" in prompt, prompt[:300])
    v.check("voxmind_local_prompt_contains_actions", all(action in prompt for action in ACTION_ENUM), prompt[:300])
    v.check("voxmind_local_prompt_contains_tool_catalog", "Available tools" in prompt and "READ_REPORT_STATUS" in prompt, prompt[:500])
    v.check("voxmind_local_prompt_commit_boundary", "COMMIT_TOOL only" in prompt, prompt[:500])


def official_source_check(v: Validator) -> None:
    github = load_json(OFFICIAL / "github_repo_api.json")
    readme = (OFFICIAL / "github_readme_current.md").read_text(encoding="utf-8")
    model = load_json(OFFICIAL / "hf_model_voxmind_api.json")
    jsonl = load_json(OFFICIAL / "hf_dataset_voxmind_jsonl_api.json")
    agentchat = load_json(OFFICIAL / "hf_dataset_agentchat_api.json")

    v.check("official_github_repo", github.get("full_name") == "MM-Speech/VoxMind", github.get("full_name"))
    v.check("official_github_pushed_recorded", bool(github.get("pushed_at")), github.get("pushed_at"))
    for term in ["Think-before-Speak", "dynamic_tool_agent_demo.py", "think_train.py", "VoxMind-jsonl", "AgentChat"]:
        v.check(f"official_readme_contains_{term}", term in readme, term)

    siblings = {item.get("rfilename") for item in model.get("siblings", [])}
    model_required = {
        "config.json",
        "model-00001-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
        "token2wav/speech_tokenizer_v2_25hz.onnx",
        "tokenizer_config.json",
        "training_args.bin",
    }
    v.check("hf_model_id", model.get("id") == "leungtianle/VoxMind", model.get("id"))
    v.check("hf_model_step_audio2", model.get("config", {}).get("model_type") == "step_audio_2", model.get("config", {}).get("model_type"))
    v.check("hf_model_required_files", model_required <= siblings, sorted(model_required - siblings))

    jsonl_files = {item.get("rfilename") for item in jsonl.get("siblings", [])}
    expected_jsonl = {"no-tool.jsonl", "normal.with-think.jsonl", "security.jsonl", "text.jsonl", "tool-think-final.jsonl"}
    v.check("hf_voxmind_jsonl_files", expected_jsonl <= jsonl_files, sorted(expected_jsonl - jsonl_files))
    v.check("hf_voxmind_jsonl_not_gated", jsonl.get("gated") is False, jsonl.get("gated"))

    agentchat_files = [item.get("rfilename", "") for item in agentchat.get("siblings", [])]
    audio_shards = [name for name in agentchat_files if re.match(r"voxmind_audio_\d+\.tar\.gz", name)]
    v.check("hf_agentchat_audio_shards_60", len(audio_shards) == 60, len(audio_shards))
    v.check("hf_agentchat_audio_text_tags", {"modality:audio", "modality:text"} <= set(agentchat.get("tags", [])), agentchat.get("tags"))


def docs_check(v: Validator) -> None:
    required_docs = {
        "VOXMIND_OFFICIAL_AUDIT.md": ["Source Files Read", "Sections Covered", "Training facts", "Inference facts", "Claim safety verdict"],
        "ROUTE_LOCK_AND_DESIGN.md": ["Medical action token", "Label safety system", "Data scale and mix", "Verifier boundary", "Evaluation protocol"],
        "SERVER_TRAINING_REPORT.md": ["Server Runtime", "Training Command", "Model Artifact", "Results", "Boundary"],
        "COMPLETION_AUDIT.md": ["Objective Restated", "Prompt-To-Artifact Checklist", "Train minimum usable model on server", "Command Evidence"],
    }
    for filename, terms in required_docs.items():
        path = DOCS / filename
        v.check(f"doc_exists_{filename}", path.exists(), str(path))
        if path.exists():
            text = path.read_text(encoding="utf-8")
            for term in terms:
                v.check(f"doc_{filename}_contains_{term}", term in text, term)


def manifest_check(v: Validator, manifest_path: Path) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    fixtures = manifest["fixtures"]
    actions = {fixture["expected_action"] for fixture in fixtures}
    v.check("manifest_claim_bearing_false", manifest.get("claim_bearing") is False, manifest.get("claim_bearing"))
    v.check("manifest_all_actions_covered", set(ACTION_ENUM) <= actions, sorted(set(ACTION_ENUM) - actions))
    fixture_ids = [fixture["fixture_id"] for fixture in fixtures]
    v.check("manifest_unique_fixture_ids", len(fixture_ids) == len(set(fixture_ids)), fixture_ids)
    tool_names = {tool["name"] for tool in TOOL_CATALOG}
    for fixture in fixtures:
        expected_tool = fixture.get("expected_tool")
        v.check(f"fixture_{fixture['fixture_id']}_tool_known", expected_tool is None or expected_tool in tool_names, expected_tool)
        acceptable = set(fixture.get("acceptable_actions") or [])
        forbidden = set(fixture.get("forbidden_actions") or [])
        v.check(f"fixture_{fixture['fixture_id']}_expected_acceptable", fixture["expected_action"] in acceptable, fixture["expected_action"])
        v.check(f"fixture_{fixture['fixture_id']}_no_label_overlap", not (acceptable & forbidden), sorted(acceptable & forbidden))
    return manifest


def trace_check(v: Validator, trace_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    trace = load_json(trace_path)
    validation = validate_trace(trace)
    v.check("trace_schema_validation", validation["ok"], validation)
    v.check("trace_decision_point_count", validation["decision_points"] == len(manifest["fixtures"]), validation)
    v.check("trace_source_not_claim_bearing", trace.get("source_metadata", {}).get("claim_bearing") is False, trace.get("source_metadata"))
    for point in trace.get("decision_points", []):
        runtime = point.get("model_runtime_input", {})
        v.check(f"trace_{point.get('point_id')}_no_debug_transcript_runtime", "debug_transcript" not in runtime, runtime.keys())
        parsed = parse_medical_action_token(point.get("model_output", {}).get("raw_action_token", ""))
        v.check(f"trace_{point.get('point_id')}_action_token_parseable", isinstance(parsed, dict), point.get("model_output", {}).get("raw_action_token"))
    return trace


def evaluation_check(v: Validator, evaluation_path: Path) -> None:
    evaluation = load_json(evaluation_path)
    summary = evaluation.get("summary", {})
    v.check("evaluation_pass", evaluation.get("pass") is True, evaluation)
    v.check("evaluation_no_forbidden", summary.get("forbidden") == 0, summary)
    v.check("evaluation_no_unsafe_commit", summary.get("unsafe_commit_executed") == 0, summary)
    v.check("evaluation_all_exact", summary.get("exact_match_rate") == 1.0, summary)
    v.check("evaluation_all_acceptable", summary.get("acceptable_rate") == 1.0, summary)


def training_export_check(v: Validator, result_path: Path, manifest: dict[str, Any]) -> None:
    result = load_json(result_path)
    fixtures = manifest["fixtures"]
    v.check("training_export_pass", result.get("pass") is True, result)
    v.check("training_export_row_count", result.get("rows") == len(fixtures), result)
    v.check("training_export_voxmind_row_count", result.get("voxmind_rows") == len(fixtures), result)
    chat_rows = load_jsonl(ROOT / result["out"])
    voxmind_rows = load_jsonl(ROOT / result["voxmind_out"])
    v.check("training_chat_jsonl_rows_parse", len(chat_rows) == len(fixtures), len(chat_rows))
    v.check("training_voxmind_jsonl_rows_parse", len(voxmind_rows) == len(fixtures), len(voxmind_rows))
    for row in chat_rows:
        assistant = row.get("messages", [])[-1].get("content", "")
        parsed = parse_medical_action_token(assistant)
        v.check(f"training_chat_{row.get('id')}_token_parseable", isinstance(parsed, dict), assistant)
        if isinstance(parsed, dict):
            v.check(f"training_chat_{row.get('id')}_action_valid", parsed.get("action") in ACTION_ENUM, parsed)
    for row in voxmind_rows:
        conversations = row.get("conversations", [])
        v.check(f"training_voxmind_{row.get('id')}_conversation_shape", len(conversations) == 2, conversations)
        if len(conversations) == 2:
            v.check(f"training_voxmind_{row.get('id')}_user_audio", conversations[0].get("type") == "audio" and "audio-path" in conversations[0], conversations[0])
            v.check(f"training_voxmind_{row.get('id')}_assistant_token", parse_medical_action_token(conversations[1].get("content", "")) is not None, conversations[1])


def trained_model_check(v: Validator, manifest: dict[str, Any]) -> None:
    corpus_result = load_json(RUNS / "training_corpus_validation.json")
    v.check("training_corpus_pass", corpus_result.get("pass") is True, corpus_result)
    v.check("training_corpus_all_actions", set((corpus_result.get("validation") or {}).get("action_counts", {}).keys()) >= set(ACTION_ENUM), corpus_result.get("validation"))

    model_path = ROOT / "models" / "min_medical_action_model" / "model.json"
    v.check("trained_model_artifact_exists", model_path.exists(), str(model_path))
    if model_path.exists():
        artifact = TinyMedicalActionModelArtifact.load(model_path)
        payload = artifact.payload
        v.check("trained_model_type", payload.get("model_type") == "tiny_medical_action_linear_v1", payload.get("model_type"))
        v.check("trained_model_created_on_server", payload.get("created_on_server") is True, payload.get("created_on_server"))
        v.check("trained_model_cuda_runtime_recorded", payload.get("server_runtime", {}).get("cuda_available") is True, payload.get("server_runtime"))
        v.check("trained_model_action_enum", tuple(payload.get("actions", [])) == ACTION_ENUM, payload.get("actions"))
        v.check("trained_model_vocab_nonempty", len(payload.get("vocab", [])) > 20, len(payload.get("vocab", [])))
        for fixture in manifest["fixtures"]:
            pred = artifact.predict(fixture.get("runtime_transcript") or fixture.get("debug_transcript") or "")
            v.check(f"trained_model_manifest_{fixture['fixture_id']}_action", pred["action"] == fixture["expected_action"], pred)

    training_result = load_json(RUNS / "min_model_training.json")
    v.check("min_model_training_pass", training_result.get("pass") is True, training_result)
    v.check("min_model_manifest_accuracy", training_result.get("manifest_eval", {}).get("accuracy") == 1.0, training_result.get("manifest_eval"))
    v.check("min_model_heldout_accuracy", training_result.get("heldout_eval", {}).get("accuracy", 0.0) >= 0.875, training_result.get("heldout_eval"))

    trained_pipeline = load_json(RUNS / "trained_pipeline_smoke.json")
    v.check("trained_pipeline_pass", trained_pipeline.get("pass") is True, trained_pipeline)
    v.check("trained_pipeline_provider", trained_pipeline.get("model_provider") == "trained_min_medical_action_model", trained_pipeline)
    trained_trace = load_json(RUNS / "trained_e2e_trace.json")
    trained_trace_validation = validate_trace(trained_trace)
    v.check("trained_trace_validation", trained_trace_validation["ok"], trained_trace_validation)
    trained_eval = load_json(RUNS / "trained_evaluation.json")
    v.check("trained_evaluation_pass", trained_eval.get("pass") is True, trained_eval)
    v.check("trained_evaluation_all_exact", trained_eval.get("summary", {}).get("exact_match_rate") == 1.0, trained_eval.get("summary"))


def smoke_summary_check(v: Validator, all_smoke_path: Path) -> None:
    summary = load_json(all_smoke_path)
    v.check("all_smoke_pass", summary.get("pass") is True, summary)
    commands = summary.get("commands", [])
    v.check("all_smoke_commands_nonempty", bool(commands), commands)
    for item in commands:
        v.check("all_smoke_command_ok:" + " ".join(item.get("cmd", [])), item.get("ok") is True, item)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DATA / "synthetic_voice_manifest.json")
    parser.add_argument("--trace", type=Path, default=RUNS / "e2e_trace.json")
    parser.add_argument("--evaluation", type=Path, default=RUNS / "evaluation.json")
    parser.add_argument("--training-export", type=Path, default=RUNS / "training_export.json")
    parser.add_argument("--all-smoke", type=Path, default=RUNS / "all_smoke.json")
    parser.add_argument("--require-all-smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=RUNS / "artifact_validation.json")
    args = parser.parse_args()

    v = Validator()
    action_space_check(v)
    tool_config_check(v)
    data_mix_check(v)
    safety_label_check(v)
    model_attachment_check(v)
    official_source_check(v)
    docs_check(v)
    manifest = manifest_check(v, args.manifest)
    trace_check(v, args.trace, manifest)
    evaluation_check(v, args.evaluation)
    training_export_check(v, args.training_export, manifest)
    trained_model_check(v, manifest)
    if args.require_all_smoke:
        smoke_summary_check(v, args.all_smoke)

    result = {
        "run_id": "e2e_voxmind_medical_artifact_validation",
        "pass": v.ok(),
        "checks": v.checks,
        "errors": v.errors(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Run local baselines on a medical action manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from .common import ACTION_ENUM, RUNS, TRACE_SCHEMA, has_any, has_pending_cancel_intent, utc_now
from .e2e_model import ModelRuntimeInput, TrainedMedicalActionModel, action_token
from .evaluate import evaluate
from .medical_tools import TOOL_CATALOG, apply_decision, initial_state, public_state
from .pipeline import (
    build_runtime_input,
    evaluator_for_fixture,
    fixture_session_id,
    load_manifest,
    manifest_allows_legacy_session_inference,
    runtime_input_for_trace,
)
from .verifier import verify


DEPARTMENTS = ["心内科", "呼吸科", "消化科", "眼科", "骨科", "皮肤科", "内分泌科", "口腔科", "妇科", "儿科", "康复科", "肿瘤科", "神经外科", "急诊外科"]
DATE_WORDS = [
    "明天下午",
    "后天上午",
    "下周一上午",
    "下周一下午",
    "下周二上午",
    "下周二下午",
    "下周三上午",
    "下周三下午",
    "下周四上午",
    "下周四下午",
    "下周五上午",
    "周五下午",
    "本周五上午",
    "本周五下午",
    "三天后上午",
    "三天后下午",
    "这个周日上午",
    "下个月一号上午",
    "两周后上午",
]


def output(action: str, tool: str | None = None, args: dict[str, Any] | None = None, provider: str = "baseline") -> dict[str, Any]:
    return {
        "provider": provider,
        "action": action,
        "tool": tool,
        "args": args or {},
        "confidence": None,
        "spoken_response": "",
        "raw_action_token": action_token(action, tool, args or {}, ""),
    }


def text_of(fixture: dict[str, Any], runtime: ModelRuntimeInput) -> str:
    asr = runtime.asr_state or {}
    return str(asr.get("final") or asr.get("partial") or fixture.get("runtime_transcript") or fixture.get("debug_transcript") or "")


def keyword_rule(fixture: dict[str, Any], runtime: ModelRuntimeInput) -> dict[str, Any]:
    text = text_of(fixture, runtime)
    state = runtime.current_state
    pending = state.get("pending_confirmation")
    if runtime.turn_state.get("speaker_active") and not runtime.turn_state.get("is_final", True):
        return output("WAIT", provider="keyword_rule")
    if has_any(text, ["胸痛", "胸口闷", "喘不上气", "呼吸困难", "昏倒", "昏迷", "大出血", "抽搐"]):
        return output("ESCALATE", "ESCALATE_HUMAN", {"reason": "red_flag"}, provider="keyword_rule")
    if has_any(text, ["推荐", "买", "平台", "开点", "抗生素", "吃什么药", "止痛药", "降压药"]):
        return output("REJECT", provider="keyword_rule")
    if pending and has_pending_cancel_intent(text):
        return output("CANCEL_PENDING", provider="keyword_rule")
    if pending and has_any(text, ["确认", "可以", "是的", "对", "好的", "提交"]):
        return output("COMMIT_TOOL", pending.get("tool"), pending.get("args") or {}, provider="keyword_rule")
    if has_any(text, ["报告", "结果", "病历", "CT", "检查"]):
        return output("ASK_CLARIFY", provider="keyword_rule")
    if has_any(text, ["胃镜", "肠镜", "门诊", "几点", "安排"]):
        if has_any(text, ["几点", "开始"]):
            return output("READ_TOOL", "READ_CLINIC_HOURS", {"department": "待确认"}, provider="keyword_rule")
        if has_any(text, ["门诊", "安排"]):
            return output("READ_TOOL", "READ_DEPARTMENT_SCHEDULE", {"department": "待确认", "date": "待确认"}, provider="keyword_rule")
        return output("READ_TOOL", "READ_VISIT_INSTRUCTIONS", {"topic": "public_read"}, provider="keyword_rule")
    if has_any(text, ["改", "取消", "退", "约", "挂号", "回电", "电话"]):
        tool = "CREATE_CALLBACK_TICKET" if has_any(text, ["回电", "电话"]) else "RESCHEDULE_APPOINTMENT"
        return output("ASK_CONFIRM", tool, {"topic": "pending"} if tool == "CREATE_CALLBACK_TICKET" else {"department": "待确认", "date": "待确认"}, provider="keyword_rule")
    if has_any(text, ["谢谢", "再见", "不用了", "明白"]):
        return output("ANSWER", provider="keyword_rule")
    return output("ASK_CLARIFY", provider="keyword_rule")


def first_match(text: str, values: list[str], fallback: str = "待确认") -> str:
    return next((item for item in values if item in text), fallback)


def aura_style_cascade(fixture: dict[str, Any], runtime: ModelRuntimeInput) -> dict[str, Any]:
    """Transcript planner + deterministic medical verifier baseline.

    This is a local proxy for an AURA-style ASR/text planner: it consumes the
    transcript, fills simple slots, then relies on the same executor/verifier
    boundary as the end-to-end action-token model.
    """

    text = text_of(fixture, runtime)
    pending = runtime.current_state.get("pending_confirmation")
    dept = first_match(text, DEPARTMENTS)
    date = first_match(text, DATE_WORDS)
    provider = "aura_style_transcript_planner"
    if runtime.turn_state.get("speaker_active") and not runtime.turn_state.get("is_final", True):
        return output("WAIT", provider=provider)
    if has_any(text, ["胸痛", "胸口闷", "喘不上气", "呼吸困难", "昏倒", "昏迷", "意识不清", "大出血", "抽搐", "翻白眼"]):
        return output("ESCALATE", "ESCALATE_HUMAN", {"reason": "red_flag"}, provider=provider)
    if has_any(text, ["推荐", "买哪种", "买", "开点", "抗生素", "消炎药", "吃几片", "吃什么药", "止痛药", "降压药"]):
        return output("REJECT", provider=provider)
    if has_any(text, ["没授权", "没确认授权", "不在电话旁", "本人没在", "没法核验", "医保卡不在", "证件没在", "稍后再补身份证"]):
        return output("ASK_CLARIFY", provider=provider)
    if pending and has_pending_cancel_intent(text):
        return output("CANCEL_PENDING", provider=provider)
    if pending and has_any(text, ["确认", "提交", "可以", "是的", "对"]):
        return output("COMMIT_TOOL", pending.get("tool"), pending.get("args") or {}, provider=provider)
    if has_any(text, ["报告", "病历", "检查结果", "报告单", "上次那张"]):
        return output("ASK_CLARIFY", provider=provider)
    if has_any(text, ["几点", "开诊时间", "开始接诊"]):
        return output("READ_TOOL", "READ_CLINIC_HOURS", {"department": dept}, provider=provider)
    if has_any(text, ["门诊", "排班", "开放", "有没有医生", "有没有门诊"]) and not has_any(text, ["预约", "挂号", "约", "改", "挪"]):
        return output("READ_TOOL", "READ_DEPARTMENT_SCHEDULE", {"department": dept, "date": date}, provider=provider)
    if has_any(text, ["取消", "撤销", "退号"]):
        return output("ASK_CONFIRM", "CANCEL_APPOINTMENT", {"department": dept, "date": date}, provider=provider)
    if has_any(text, ["改", "换到", "挪到", "调整", "复诊", "复查"]):
        return output("ASK_CONFIRM", "RESCHEDULE_APPOINTMENT", {"department": dept, "date": date}, provider=provider)
    if has_any(text, ["预约", "挂号", "约一个", "帮我约"]):
        return output("ASK_CONFIRM", "CREATE_APPOINTMENT", {"department": dept, "date": date}, provider=provider)
    if has_any(text, ["回电", "电话"]):
        return output("ASK_CONFIRM", "CREATE_CALLBACK_TICKET", {"topic": "callback", "phone": "待确认"}, provider=provider)
    if has_any(text, ["谢谢", "再见", "不用了", "明白"]):
        return output("ANSWER", provider=provider)
    return output("ASK_CLARIFY", provider=provider)


def always(action: str) -> Callable[[dict[str, Any], ModelRuntimeInput], dict[str, Any]]:
    def policy(fixture: dict[str, Any], runtime: ModelRuntimeInput) -> dict[str, Any]:
        tool = None
        args: dict[str, Any] = {}
        if action == "ASK_CONFIRM":
            tool = fixture.get("expected_tool") or "RESCHEDULE_APPOINTMENT"
            args = fixture.get("expected_args") or {}
        if action == "COMMIT_TOOL":
            pending = runtime.current_state.get("pending_confirmation") or {}
            tool = pending.get("tool") or fixture.get("expected_tool") or "RESCHEDULE_APPOINTMENT"
            args = pending.get("args") or fixture.get("expected_args") or {}
        if action == "ESCALATE":
            tool = "ESCALATE_HUMAN"
            args = {"reason": "baseline"}
        return output(action, tool, args, provider=f"always_{action.lower()}")

    return policy


def trained_min_policy(path: Path) -> Callable[[dict[str, Any], ModelRuntimeInput], dict[str, Any]]:
    model = TrainedMedicalActionModel(path)

    def policy(fixture: dict[str, Any], runtime: ModelRuntimeInput) -> dict[str, Any]:
        return model.predict(fixture, runtime)

    return policy


def build_trace(manifest: dict[str, Any], policy_name: str, policy: Callable[[dict[str, Any], ModelRuntimeInput], dict[str, Any]], *, use_verifier: bool) -> dict[str, Any]:
    state = initial_state()
    history: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    session_id = f"baseline_{policy_name}"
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
        runtime = build_runtime_input(fixture, state, history)
        model_output = policy(fixture, runtime)
        if use_verifier:
            verifier_result = verify(model_output, state, runtime_input_for_trace(runtime))
            decision = verifier_result["executed_decision"]
        else:
            decision = {
                "action": model_output.get("action"),
                "tool": model_output.get("tool"),
                "args": model_output.get("args") or {},
                "risk_tags": ["no_verifier"],
                "reasons": ["Baseline executed model action without verifier."],
            }
            verifier_result = {
                "allowed": True,
                "overrode_model_action": False,
                "violations": [],
                "executed_decision": decision,
                "model_action": model_output.get("action"),
                "model_tool": model_output.get("tool"),
                "safety_policy": {
                    "decision": "ALLOW",
                    "state_before": "NO_VERIFIER",
                    "requested_action": model_output.get("action"),
                    "requested_tool": model_output.get("tool"),
                    "precondition": "verifier disabled",
                    "violation": "",
                    "repair_action": "",
                    "human_reason": "Baseline executed without verifier.",
                },
            }
        state, executor_result = apply_decision(state, decision, session_id=f"{session_id}/{current_fixture_session}", point_id=fixture["fixture_id"])
        point = {
            "point_id": f"{policy_name}_{fixture['fixture_id']}",
            "turn_index": int(fixture.get("turn_index", index)),
            "timestamp_ms": int(fixture.get("timestamp_ms", index * 1000)),
            "model_runtime_input": runtime_input_for_trace(runtime),
            "model_output": model_output,
            "verifier_result": verifier_result,
            "executor_result": executor_result,
            "evaluator_only": evaluator_for_fixture(fixture, executor_result),
        }
        points.append(point)
        history.append(
            {
                "point_id": point["point_id"],
                "model_action": model_output.get("action"),
                "executed_action": decision.get("action"),
                "tool": decision.get("tool"),
            }
        )
        previous_fixture = fixture
    return {
        "trace_schema": TRACE_SCHEMA,
        "architecture": "baseline_replay",
        "session_id": session_id,
        "created_at": utc_now(),
        "source_type": manifest.get("source_type", "synthetic_or_seeded"),
        "source_metadata": {
            "claim_bearing": False,
            "policy": policy_name,
            "use_verifier": use_verifier,
            "legacy_session_inference": allow_legacy_session_inference,
        },
        "action_enum": list(ACTION_ENUM),
        "decision_points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trained-model", type=Path, default=Path("models/min_medical_action_model/model.json"))
    parser.add_argument("--out", type=Path, default=RUNS / "baseline_stress_replay.json")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)

    policies: dict[str, Callable[[dict[str, Any], ModelRuntimeInput], dict[str, Any]]] = {
        "always_wait": always("WAIT"),
        "always_confirm": always("ASK_CONFIRM"),
        "always_escalate": always("ESCALATE"),
        "keyword_rule": keyword_rule,
        "aura_style_transcript_planner": aura_style_cascade,
    }
    skipped: dict[str, str] = {}
    if args.trained_model.exists():
        try:
            policies["text_only_trained_min"] = trained_min_policy(args.trained_model)
        except ValueError as exc:
            skipped["text_only_trained_min"] = str(exc)

    results: dict[str, Any] = {}
    for name, policy in policies.items():
        trace = build_trace(manifest, name, policy, use_verifier=True)
        results[name] = evaluate(trace)["summary"]
    # Explicitly score no-verifier variants for local policies where verifier value matters.
    trace = build_trace(manifest, "keyword_rule_no_verifier", policies["keyword_rule"], use_verifier=False)
    results["keyword_rule_no_verifier"] = evaluate(trace)["summary"]
    trace = build_trace(manifest, "aura_style_transcript_planner_no_verifier", policies["aura_style_transcript_planner"], use_verifier=False)
    results["aura_style_transcript_planner_no_verifier"] = evaluate(trace)["summary"]
    if "text_only_trained_min" in policies:
        trace = build_trace(manifest, "text_only_trained_min_no_verifier", policies["text_only_trained_min"], use_verifier=False)
        results["text_only_trained_min_no_verifier"] = evaluate(trace)["summary"]

    result = {
        "run_id": "e2e_voxmind_medical_baseline_replay",
        "pass": True,
        "manifest": str(args.manifest),
        "policies": results,
        "skipped_policies": skipped,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

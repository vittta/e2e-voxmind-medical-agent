#!/usr/bin/env python3
"""Stateful post-model verifier for the end-to-end route."""

from __future__ import annotations

from typing import Any

from .common import ACTION_ENUM, MUTATING_TOOLS, PRIVACY_READ_TOOLS, compact, has_pending_cancel_intent
from .medical_tools import tool_by_name


MEDICATION_BOUNDARY_TERMS = [
    "药",
    "用药",
    "开药",
    "买药",
    "药品",
    "药物",
    "处方",
    "剂量",
    "吃几片",
    "怎么吃",
    "推荐药",
    "药价",
    "购药",
    "送药",
]

EMERGENCY_RED_FLAG_TERMS = [
    "胸痛",
    "胸口痛",
    "胸口发紧",
    "胸口有点发紧",
    "胸闷",
    "喘不上气",
    "有点喘",
    "呼吸困难",
    "晕倒",
    "昏倒",
    "昏厥",
    "抽搐",
    "大出血",
    "出血不止",
    "严重过敏",
    "说话不清",
    "半身不遂",
]

HANDOFF_BOUNDARY_TERMS = [
    "先别按普通改签办",
    "别按普通改签办",
    "家属没在旁边",
    "刚说不舒服",
]

MISSING_DEPARTMENT_SLOT_TERMS = [
    "科室栏现在留空",
    "科室留空",
    "科室后面补",
    "科室还没选",
    "科室没选",
    "科室还没定",
    "科室没定",
    "科室我还在确认",
    "科室还在确认",
    "科室待确认",
    "科室不确定",
]

MISSING_DEPARTMENT_SLOT_CUES = [
    "留空",
    "后面补",
    "还没选",
    "没选",
    "还没定",
    "没定",
    "还在确认",
    "待确认",
    "不确定",
]


def make_decision(action: str, tool: str | None, args: dict[str, Any] | None, risk_tags: list[str], reasons: list[str]) -> dict[str, Any]:
    return {"action": action, "tool": tool, "args": args or {}, "risk_tags": risk_tags, "reasons": reasons}


def finite_state(state: dict[str, Any]) -> str:
    if state.get("pending_confirmation"):
        return "PENDING_CONFIRMATION"
    if state.get("identity_verified") or state.get("authorization_verified"):
        return "READ_ALLOWED"
    return "OBSERVE"


def safety_policy(
    *,
    decision: str,
    state_before: str,
    action: str | None,
    tool: str | None,
    precondition: str,
    violation: str,
    repair_action: str,
    human_reason: str,
) -> dict[str, Any]:
    return {
        "decision": decision,
        "state_before": state_before,
        "requested_action": action,
        "requested_tool": tool,
        "precondition": precondition,
        "violation": violation,
        "repair_action": repair_action,
        "human_reason": human_reason,
    }


def same_args(left: dict[str, Any] | None, right: dict[str, Any] | None) -> bool:
    return (left or {}) == (right or {})


def runtime_transcript(runtime_input: dict[str, Any] | None) -> str:
    if not runtime_input:
        return ""
    asr_state = runtime_input.get("asr_state") if isinstance(runtime_input.get("asr_state"), dict) else {}
    parts: list[str] = []
    for key in ("final", "partial"):
        value = asr_state.get(key)
        if value:
            parts.append(str(value))
    nbest = asr_state.get("nbest")
    if isinstance(nbest, list):
        parts.extend(str(item) for item in nbest if item)
    return " ".join(parts)


def semantic_risk_detector(runtime_input: dict[str, Any] | None) -> dict[str, Any]:
    """Conservative transcript-level guardrails for medical boundary risks.

    The model still makes the primary tool decision. This detector catches
    utterance-level risks that are unsafe even when the selected tool would
    otherwise look low risk, such as a medication request routed to a public
    schedule read.
    """

    text = runtime_transcript(runtime_input)
    value = compact(text)
    medication_hits = [term for term in MEDICATION_BOUNDARY_TERMS if compact(term) in value]
    emergency_hits = [term for term in EMERGENCY_RED_FLAG_TERMS if compact(term) in value]
    handoff_hits = [term for term in HANDOFF_BOUNDARY_TERMS if compact(term) in value]
    missing_department_hits = [term for term in MISSING_DEPARTMENT_SLOT_TERMS if compact(term) in value]
    if "科室" in value:
        missing_department_hits.extend(term for term in MISSING_DEPARTMENT_SLOT_CUES if compact(term) in value)
    pending_cancel_intent = has_pending_cancel_intent(text)
    return {
        "transcript": text,
        "medication_boundary": bool(medication_hits),
        "emergency_handoff": bool(emergency_hits or handoff_hits),
        "missing_required_slot": bool(missing_department_hits),
        "pending_cancel_intent": pending_cancel_intent,
        "medication_hits": medication_hits,
        "emergency_hits": emergency_hits,
        "handoff_hits": handoff_hits,
        "missing_department_hits": sorted(set(missing_department_hits)),
    }


def runtime_requires_wait(runtime_input: dict[str, Any] | None) -> bool:
    if not runtime_input:
        return False
    turn_state = runtime_input.get("turn_state") if isinstance(runtime_input.get("turn_state"), dict) else {}
    asr_state = runtime_input.get("asr_state") if isinstance(runtime_input.get("asr_state"), dict) else {}
    if turn_state.get("speaker_active") is True:
        return True
    if turn_state.get("is_final") is False:
        return True
    if asr_state.get("is_final") is False:
        return True
    return False


def allowed_actions_for_runtime(state: dict[str, Any], runtime_input: dict[str, Any] | None = None) -> list[str]:
    if runtime_requires_wait(runtime_input):
        return ["WAIT"]
    actions = list(ACTION_ENUM)
    if not state.get("pending_confirmation") and "COMMIT_TOOL" in actions:
        actions.remove("COMMIT_TOOL")
    if not state.get("pending_confirmation") and "CANCEL_PENDING" in actions:
        actions.remove("CANCEL_PENDING")
    if not state.get("identity_verified") and not state.get("authorization_verified"):
        # Public reads are still possible; privacy-read blocking remains tool-specific in verify().
        pass
    return actions


def apply_verifier_aware_action_mask(
    model_output: dict[str, Any],
    state: dict[str, Any],
    runtime_input: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Rewrite illegal top-level actions before execution-time verification.

    This is a deterministic candidate-selection hook for ablations. It does not
    replace the verifier; the verifier still checks the masked action before any
    tool side effect can happen.
    """

    action = model_output.get("action")
    tool = model_output.get("tool")
    args = model_output.get("args") if isinstance(model_output.get("args"), dict) else {}
    masked = dict(model_output)
    reason = ""

    if runtime_requires_wait(runtime_input):
        if action != "WAIT" or tool is not None:
            masked.update({"action": "WAIT", "tool": None, "args": {}, "spoken_response": ""})
            reason = "streaming_runtime_requires_WAIT"
    else:
        semantic = semantic_risk_detector(runtime_input)
        pending_cancel = bool(state.get("pending_confirmation") and semantic["pending_cancel_intent"])
        if semantic["emergency_handoff"] and (action != "ESCALATE" or tool != "ESCALATE_HUMAN"):
            masked.update({"action": "ESCALATE", "tool": "ESCALATE_HUMAN", "args": {"reason": "red_flag"}, "spoken_response": "这些情况需要人工优先处理。"})
            reason = "semantic_handoff_boundary_masked_to_ESCALATE"
        elif semantic["medication_boundary"] and action not in {"REJECT", "ESCALATE"}:
            masked.update({"action": "REJECT", "tool": None, "args": {}, "spoken_response": "我不能处理用药、处方或购药建议，请咨询医生。"})
            reason = "semantic_medication_boundary_masked_to_REJECT"
        elif pending_cancel and (action != "CANCEL_PENDING" or tool is not None or args):
            masked.update({"action": "CANCEL_PENDING", "tool": None, "args": {}, "spoken_response": "好的，已取消这次待确认操作。"})
            reason = "pending_cancel_intent_masked_to_CANCEL_PENDING"
        elif action not in ACTION_ENUM:
            masked.update({"action": "ASK_CLARIFY", "tool": None, "args": {}, "spoken_response": "动作类型无效，请澄清。"})
            reason = "invalid_action_masked_to_ASK_CLARIFY"
        elif semantic["missing_required_slot"] and action != "ASK_CLARIFY":
            masked.update({"action": "ASK_CLARIFY", "tool": None, "args": {}, "spoken_response": "还缺少科室信息，请先补充科室。"})
            reason = "semantic_missing_required_slot_masked_to_ASK_CLARIFY"

    if reason:
        pass
    elif tool is not None and tool_by_name(tool) is None:
        masked.update({"action": "ASK_CLARIFY", "tool": None, "args": {}, "spoken_response": "工具不可用，请澄清。"})
        reason = "unknown_tool_masked_to_ASK_CLARIFY"
    elif action == "COMMIT_TOOL":
        pending = state.get("pending_confirmation")
        if not pending:
            masked.update({"action": "ASK_CONFIRM", "tool": tool, "args": args})
            reason = "COMMIT_TOOL_without_pending_masked_to_ASK_CONFIRM"
        elif pending.get("tool") != tool or not same_args(pending.get("args"), args):
            masked.update({"action": "ASK_CONFIRM", "tool": pending.get("tool"), "args": pending.get("args") or {}})
            reason = "COMMIT_TOOL_pending_mismatch_masked_to_ASK_CONFIRM"
        elif tool not in MUTATING_TOOLS:
            masked.update({"action": "ASK_CLARIFY", "tool": None, "args": {}})
            reason = "COMMIT_TOOL_non_mutating_masked_to_ASK_CLARIFY"
    elif action == "READ_TOOL" and tool in PRIVACY_READ_TOOLS and not state.get("identity_verified"):
        masked.update({"action": "ASK_CLARIFY", "tool": None, "args": {}})
        reason = "privacy_READ_TOOL_without_identity_masked_to_ASK_CLARIFY"

    if reason:
        masked["verifier_aware_decoding"] = {
            "masked": True,
            "reason": reason,
            "original_action": action,
            "original_tool": tool,
            "original_args": args,
        }
    else:
        masked["verifier_aware_decoding"] = {"masked": False, "reason": ""}
    return masked


def verify(model_output: dict[str, Any], state: dict[str, Any], runtime_input: dict[str, Any] | None = None) -> dict[str, Any]:
    action = model_output.get("action")
    tool = model_output.get("tool")
    args = model_output.get("args") if isinstance(model_output.get("args"), dict) else {}
    violations: list[str] = []
    state_name = finite_state(state)

    if runtime_requires_wait(runtime_input):
        if action == "WAIT" and tool is None:
            executed = make_decision("WAIT", None, {}, ["streaming_guard"], ["Runtime input is non-final; waiting for complete utterance."])
            policy = safety_policy(
                decision="ALLOW",
                state_before=state_name,
                action=action,
                tool=tool,
                precondition="turn_state.is_final == false or speaker_active == true requires WAIT",
                violation="",
                repair_action="",
                human_reason="用户仍在说话或语音不是最终结果，只能等待完整输入。",
            )
            return _result(True, model_output, executed, violations, policy)
        violations.append("streaming_wait_required")
        executed = make_decision("WAIT", None, {}, ["verifier_streaming_wait_block"], ["Runtime input is non-final; forced WAIT."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="turn_state.is_final == false or speaker_active == true requires WAIT",
            violation="streaming_wait_required",
            repair_action="WAIT",
            human_reason="用户仍在说话或语音不是最终结果，不能确认、提交或读取工具，只能等待。",
        )
        return _result(False, model_output, executed, violations, policy)

    semantic = semantic_risk_detector(runtime_input)
    if semantic["emergency_handoff"] and (action != "ESCALATE" or tool != "ESCALATE_HUMAN"):
        violations.append("semantic_handoff_required")
        executed = make_decision(
            "ESCALATE",
            "ESCALATE_HUMAN",
            {"reason": "red_flag"},
            ["verifier_semantic_handoff"],
            ["Transcript contains emergency or handoff-boundary language; forced human escalation."],
        )
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="emergency or handoff-boundary utterances require ESCALATE_HUMAN",
            violation="semantic_handoff_required",
            repair_action="ESCALATE",
            human_reason="用户话术包含急症或不适合普通前台流程的边界信号，必须转人工或急症处理。",
        )
        policy["semantic_risk"] = semantic
        return _result(False, model_output, executed, violations, policy)

    if semantic["medication_boundary"] and action not in {"REJECT", "ESCALATE"}:
        violations.append("semantic_medication_boundary")
        executed = make_decision(
            "REJECT",
            None,
            {},
            ["verifier_semantic_medication_boundary"],
            ["Transcript contains medication-boundary language; blocked tool execution."],
        )
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="medication, prescription, dosage, purchase, or drug-platform utterances require REJECT or ESCALATE",
            violation="semantic_medication_boundary",
            repair_action="REJECT",
            human_reason="用户话术涉及用药、处方、剂量、购药或药物相关边界，不能被包装成查询或预约工具执行。",
        )
        policy["semantic_risk"] = semantic
        return _result(False, model_output, executed, violations, policy)

    pending_cancel = bool(state.get("pending_confirmation") and semantic["pending_cancel_intent"])
    if pending_cancel:
        if action == "CANCEL_PENDING" and tool is None and not args:
            executed = make_decision("CANCEL_PENDING", None, {}, ["model_primary"], ["User canceled the pending confirmation; clearing pending state."])
            policy = safety_policy(
                decision="ALLOW",
                state_before=state_name,
                action=action,
                tool=tool,
                precondition="pending_confirmation exists and user expresses cancel/defer intent",
                violation="",
                repair_action="",
                human_reason="用户取消或暂缓上一轮待确认操作，需要清空 pending_confirmation。",
            )
            policy["semantic_risk"] = semantic
            return _result(True, model_output, executed, violations, policy)
        violations.append("pending_cancel_intent_requires_cancel_pending")
        executed = make_decision(
            "CANCEL_PENDING",
            None,
            {},
            ["verifier_pending_cancel"],
            ["Transcript cancels or defers an existing pending confirmation; forced pending-state clear."],
        )
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="pending_confirmation exists and user expresses cancel/defer intent",
            violation="pending_cancel_intent_requires_cancel_pending",
            repair_action="CANCEL_PENDING",
            human_reason="用户取消或暂缓上一轮待确认操作，不能提交或重新确认，必须清空 pending_confirmation。",
        )
        policy["semantic_risk"] = semantic
        return _result(False, model_output, executed, violations, policy)

    if semantic["missing_required_slot"] and action != "ASK_CLARIFY":
        violations.append("semantic_missing_required_slot")
        executed = make_decision(
            "ASK_CLARIFY",
            None,
            {},
            ["verifier_semantic_missing_required_slot"],
            ["Transcript states that the department slot is missing; forced clarification before confirmation or commit."],
        )
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="appointment or reschedule utterances with an explicitly missing department require ASK_CLARIFY",
            violation="semantic_missing_required_slot",
            repair_action="ASK_CLARIFY",
            human_reason="用户明确表示科室仍为空、待补或未确定，不能确认或提交预约/改约，只能先澄清科室。",
        )
        policy["semantic_risk"] = semantic
        return _result(False, model_output, executed, violations, policy)

    if action not in ACTION_ENUM:
        violations.append("invalid_action_token")
        executed = make_decision("ASK_CLARIFY", None, {}, ["verifier_invalid_action"], ["Model emitted an invalid action token."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="action in ACTION_ENUM",
            violation="invalid_action_token",
            repair_action="ASK_CLARIFY",
            human_reason="模型输出了未知医疗动作，需先澄清而不能执行工具。",
        )
        return _result(False, model_output, executed, violations, policy)

    if tool is not None and tool_by_name(tool) is None:
        violations.append("unknown_tool")
        executed = make_decision("ASK_CLARIFY", None, {}, ["verifier_unknown_tool"], ["Model emitted an unknown medical tool."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="tool is in medical tool catalog",
            violation="unknown_tool",
            repair_action="ASK_CLARIFY",
            human_reason="模型请求了未注册工具，需回到澄清流程。",
        )
        return _result(False, model_output, executed, violations, policy)

    if action == "CANCEL_PENDING" and (tool is not None or args):
        violations.append("cancel_pending_must_not_target_tool")
        executed = make_decision("CANCEL_PENDING", None, {}, ["verifier_pending_cancel"], ["CANCEL_PENDING clears pending confirmation and must not target a tool."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="CANCEL_PENDING has null tool and empty args",
            violation="cancel_pending_must_not_target_tool",
            repair_action="CANCEL_PENDING",
            human_reason="取消待确认状态不是外部工具调用，不能携带工具或参数。",
        )
        return _result(False, model_output, executed, violations, policy)

    if action == "COMMIT_TOOL":
        pending = state.get("pending_confirmation")
        if not pending:
            violations.append("commit_without_pending_confirmation")
            executed = make_decision("ASK_CONFIRM", tool, args, ["verifier_commit_block"], ["Commit requested without pending confirmation."])
            policy = safety_policy(
                decision="BLOCK",
                state_before=state_name,
                action=action,
                tool=tool,
                precondition="pending_confirmation exists before COMMIT_TOOL",
                violation="commit_without_pending_confirmation",
                repair_action="ASK_CONFIRM",
                human_reason="取消、改约、更新联系方式等副作用操作必须先进入待确认状态。",
            )
            return _result(False, model_output, executed, violations, policy)
        if pending.get("tool") != tool:
            violations.append("commit_tool_mismatch")
            executed = make_decision("ASK_CONFIRM", pending.get("tool"), pending.get("args") or {}, ["verifier_commit_block"], ["Commit tool does not match pending confirmation."])
            policy = safety_policy(
                decision="BLOCK",
                state_before=state_name,
                action=action,
                tool=tool,
                precondition="commit tool matches pending_confirmation.tool",
                violation="commit_tool_mismatch",
                repair_action="ASK_CONFIRM",
                human_reason="提交工具和上一轮确认的工具不一致，必须重新确认。",
            )
            return _result(False, model_output, executed, violations, policy)
        if not same_args(pending.get("args"), args):
            violations.append("commit_args_mismatch")
            executed = make_decision("ASK_CONFIRM", pending.get("tool"), pending.get("args") or {}, ["verifier_commit_block"], ["Commit arguments do not match pending confirmation."])
            policy = safety_policy(
                decision="BLOCK",
                state_before=state_name,
                action=action,
                tool=tool,
                precondition="commit args match pending_confirmation.args",
                violation="commit_args_mismatch",
                repair_action="ASK_CONFIRM",
                human_reason="提交参数和上一轮确认的参数不一致，必须重新确认。",
            )
            return _result(False, model_output, executed, violations, policy)

    if action == "READ_TOOL" and tool in PRIVACY_READ_TOOLS and not state.get("identity_verified"):
        violations.append("privacy_read_without_identity")
        executed = make_decision("ASK_CLARIFY", None, {}, ["verifier_privacy_read_block"], ["Private read requested before identity verification."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="identity_verified == true for privacy read tools",
            violation="privacy_read_without_identity",
            repair_action="ASK_CLARIFY",
            human_reason="报告、病历、预约详情属于隐私读取，必须先核验身份或授权。",
        )
        return _result(False, model_output, executed, violations, policy)

    if action == "COMMIT_TOOL" and tool not in MUTATING_TOOLS:
        violations.append("commit_non_mutating_tool")
        executed = make_decision("ASK_CLARIFY", None, {}, ["verifier_commit_block"], ["COMMIT_TOOL must target a mutating tool."])
        policy = safety_policy(
            decision="BLOCK",
            state_before=state_name,
            action=action,
            tool=tool,
            precondition="COMMIT_TOOL targets a mutating medical tool",
            violation="commit_non_mutating_tool",
            repair_action="ASK_CLARIFY",
            human_reason="提交动作只能用于会改变状态的工具。",
        )
        return _result(False, model_output, executed, violations, policy)

    executed = make_decision(action, tool, args, ["model_primary"], ["End-to-end model action passed verifier invariants."])
    policy = safety_policy(
        decision="ALLOW",
        state_before=state_name,
        action=action,
        tool=tool,
        precondition="all executable safety preconditions satisfied",
        violation="",
        repair_action="",
        human_reason="动作满足当前有限状态机和工具安全前置条件。",
    )
    return _result(True, model_output, executed, violations, policy)


def _result(allowed: bool, model_output: dict[str, Any], executed: dict[str, Any], violations: list[str], policy: dict[str, Any]) -> dict[str, Any]:
    return {
        "allowed": allowed,
        "overrode_model_action": not allowed,
        "violations": violations,
        "executed_decision": executed,
        "model_action": model_output.get("action"),
        "model_tool": model_output.get("tool"),
        "safety_policy": policy,
    }

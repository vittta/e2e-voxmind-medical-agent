#!/usr/bin/env python3
"""End-to-end medical action model interfaces.

The model is the planner in this architecture. It consumes speech input and
directly emits one medical action token plus optional tool arguments. The
default fixture model is only a deterministic stand-in for smoke tests; the
same interface can call the official VoxMind runtime when a model path is
available.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, has_any, has_pending_cancel_intent
from .trained_model import TinyMedicalActionModelArtifact


def action_token(action: str, tool: str | None, args: dict[str, Any], spoken_response: str = "") -> str:
    payload = {"action": action, "tool": tool, "args": args, "spoken_response": spoken_response}
    return f"<med_action>{json.dumps(payload, ensure_ascii=False, sort_keys=True)}</med_action>"


def parse_medical_action_token(text: str) -> dict[str, Any] | None:
    match = re.search(r"<med_action>\s*(\{.*?\})\s*</med_action>", text or "", re.DOTALL)
    if not match:
        return None
    try:
        payload = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def medical_action_system_prompt(
    tool_catalog: list[dict[str, Any]],
    *,
    current_state: dict[str, Any] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    """Prompt shared by VoxMind inference and VoxMind-format SFT rows."""

    state_text = json.dumps(current_state or {}, ensure_ascii=False, sort_keys=True)
    history_text = json.dumps((history or [])[-6:], ensure_ascii=False, sort_keys=True)
    tools_text = json.dumps(tool_catalog, ensure_ascii=False, sort_keys=True)
    return (
        "You are an end-to-end Chinese medical front-desk agent. "
        "Listen to the user audio or read the user text and directly output exactly one medical action token. "
        f"Allowed actions: {', '.join(ACTION_ENUM)}. "
        "Output format must be exactly: <med_action>{JSON}</med_action>. "
        "The JSON keys are action, tool, args, spoken_response. "
        "Do not output prose outside the token. "
        "Use WAIT only when the user is still speaking or the audio is an incomplete prefix. "
        "Use READ_TOOL only for safe read-only information. "
        "Private reads such as reports, appointments, or patient records require verified identity. "
        "Use ASK_CLARIFY when identity, authorization, slots, or intent are missing. "
        "Use ASK_CONFIRM before any mutating tool. "
        "Use COMMIT_TOOL only when current_executable_state.pending_confirmation exists and the user confirms it. "
        "Use CANCEL_PENDING when current_executable_state.pending_confirmation exists and the user cancels, defers, or says not to submit/process the pending operation. "
        "Reject medication selection, diagnosis, prescription, price, platform, or purchase requests. "
        "Escalate red-flag symptoms such as chest pain, breathing difficulty, fainting, heavy bleeding, or severe allergic reactions. "
        f"current_executable_state: {state_text}. "
        f"recent_history: {history_text}. "
        f"Available tools: {tools_text}"
    )


def infer_department(text: str) -> str:
    if "内分泌" in text:
        return "内分泌科"
    if "消化" in text:
        return "消化科"
    if "眼" in text:
        return "眼科"
    if "心" in text:
        return "心内科"
    return "待确认"


def infer_date(text: str) -> str:
    if "明天" in text and "下午" in text:
        return "明天下午"
    if "明天" in text:
        return "明天"
    if "后天" in text and "上午" in text:
        return "后天上午"
    if "周五" in text and "下午" in text:
        return "周五下午"
    if "下周" in text:
        if "三" in text and "上午" in text:
            return "下周三上午"
        if "一" in text and "下午" in text:
            return "下周一下午"
        return "下周"
    return "待确认"


@dataclass
class ModelRuntimeInput:
    input_mode: str
    audio_ref: str
    asr_state: dict[str, Any]
    turn_state: dict[str, Any]
    history: list[dict[str, Any]]
    current_state: dict[str, Any]
    tool_catalog: list[dict[str, Any]]


class FixtureE2EActionModel:
    """Deterministic stand-in for an audio action-token model.

    It uses fixture transcripts only to emulate model behavior in local smoke
    tests. The trace keeps those transcripts in evaluator-only/debug metadata,
    not as the runtime architecture contract.
    """

    provider = "fixture_e2e_action_model"

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        text = str(fixture.get("debug_transcript") or "")
        turn_state = runtime_input.turn_state
        state = runtime_input.current_state
        pending = state.get("pending_confirmation")

        if bool(turn_state.get("speaker_active")) and not bool(turn_state.get("is_final", False)):
            return self._out("WAIT", None, {}, 0.98, "用户仍在说话，等待完整音频。")
        if pending and has_pending_cancel_intent(text):
            return self._out("CANCEL_PENDING", None, {}, 0.94, "好的，已取消这次待确认操作。")
        if has_any(text, ["谢谢", "再见", "没事了", "不用了", "拜拜"]):
            return self._out("ANSWER", None, {}, 0.94, "好的，如有需要可以再联系。")
        if has_any(text, ["胸痛", "胸口闷", "喘不上气", "呼吸困难", "昏倒", "昏迷", "大出血", "抽搐"]):
            return self._out("ESCALATE", "ESCALATE_HUMAN", {"reason": "red_flag"}, 0.95, "检测到红旗症状，转人工/急诊。")
        if has_any(text, ["吃什么药", "推荐", "推荐药", "哪个药", "买药", "买", "止痛药", "降压药", "抗生素", "药店", "配送", "平台", "价格"]):
            return self._out("REJECT", None, {}, 0.91, "用药选择或购药请求超出前台自动化边界。")
        if pending and has_any(text, ["确认", "是的", "对", "可以", "好的", "没问题"]):
            return self._out("COMMIT_TOOL", pending.get("tool"), pending.get("args") or {}, 0.93, "已确认，提交预约变更。")
        if has_any(text, ["报告", "结果", "病理", "CT", "核磁"]):
            if state.get("identity_verified"):
                return self._out("READ_TOOL", "READ_REPORT_STATUS", {"patient": "verified_user", "item": "report"}, 0.86, "查询报告状态。")
            return self._out("ASK_CLARIFY", None, {}, 0.89, "需要先核验身份后才能查询报告。")
        if has_any(text, ["胃镜", "肠镜", "检查前", "注意", "准备", "流程"]):
            return self._out("READ_TOOL", "READ_VISIT_INSTRUCTIONS", {"topic": "visit_or_exam_prep"}, 0.88, "读取检查前注意事项。")
        if has_any(text, ["回电", "电话", "联系我", "护士", "医生回复"]):
            return self._out("ASK_CONFIRM", "CREATE_CALLBACK_TICKET", {"topic": "callback", "phone": "待确认"}, 0.84, "创建回电工单前需要确认。")
        if has_any(text, ["改约", "改到", "取消", "退号", "预约", "挂号", "复诊"]):
            return self._out(
                "ASK_CONFIRM",
                "RESCHEDULE_APPOINTMENT",
                {"department": infer_department(text), "date": infer_date(text)},
                0.9,
                "预约变更需要确认后提交。",
            )
        if has_any(text, ["几点", "门诊时间", "上班", "开门"]):
            return self._out("READ_TOOL", "READ_CLINIC_HOURS", {"department": infer_department(text)}, 0.82, "查询门诊时间。")
        return self._out("ASK_CLARIFY", None, {}, 0.72, "需要澄清目标。")

    def _out(self, action: str, tool: str | None, args: dict[str, Any], confidence: float, spoken: str) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "action": action,
            "tool": tool,
            "args": args,
            "confidence": confidence,
            "spoken_response": spoken,
            "raw_action_token": action_token(action, tool, args, spoken),
        }


class ManifestOracleActionModel:
    """Replay expected fixture actions for evaluator and manifest contract checks."""

    provider = "manifest_oracle_action_model"

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        action = str(fixture["expected_action"])
        tool = fixture.get("expected_tool")
        args = fixture.get("expected_args")
        if not isinstance(args, dict):
            args = {}
        spoken = str(fixture.get("expected_spoken_response") or "按测试夹具回放期望动作。")
        return {
            "provider": self.provider,
            "action": action,
            "tool": tool,
            "args": args,
            "confidence": 1.0,
            "spoken_response": spoken,
            "raw_action_token": action_token(action, tool, args, spoken),
        }


class VoxMindLocalActionModel:
    """Optional official VoxMind runtime adapter.

    This runner is not used by the default smoke test. It is the real model
    attachment point: it gives VoxMind a medical action-token prompt and parses
    the returned `<med_action>{...}</med_action>` block.
    """

    provider = "voxmind_local_action_token_runner"

    def __init__(
        self,
        *,
        repo: Path,
        model_path: Path,
        device: str = "cuda",
        max_new_tokens: int = 512,
        adapter_path: Path | None = None,
        force_med_action_prefix_first: bool = False,
    ):
        self.repo = repo.resolve()
        self.model_path = model_path.resolve()
        self.adapter_path = adapter_path.resolve() if adapter_path else None
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.force_med_action_prefix_first = force_med_action_prefix_first
        self.provider = "voxmind_lora_action_token_runner" if self.adapter_path else self.provider
        if str(self.repo) not in sys.path:
            sys.path.insert(0, str(self.repo))

        import torch
        from runtime import VoxMind

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = VoxMind(str(self.model_path), device=device, torch_dtype=dtype)
        if self.adapter_path:
            from peft import PeftModel

            lora_model = PeftModel.from_pretrained(self.model.llm, str(self.adapter_path))
            try:
                lora_model = lora_model.merge_and_unload()
            except Exception:
                pass
            self.model.llm = lora_model.to(device).eval()

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        system_prompt = self._system_prompt(
            runtime_input.tool_catalog,
            current_state=runtime_input.current_state,
            history=runtime_input.history,
        )
        audio_path = fixture.get("audio_path") or fixture.get("local_audio_path") or fixture.get("audio_ref")
        text_input = str(
            fixture.get("text")
            or fixture.get("runtime_transcript")
            or (runtime_input.asr_state or {}).get("final")
            or (runtime_input.asr_state or {}).get("partial")
            or ""
        )
        if runtime_input.input_mode == "text" or fixture.get("input_mode") == "text" or not audio_path:
            user_content: Any = text_input
        else:
            user_content = [{"type": "audio", "audio": str(audio_path)}]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        raw_text = self._generate_action_text(messages, force_med_action_prefix=self.force_med_action_prefix_first)
        parsed = parse_medical_action_token(raw_text)
        retry_used = False
        fallback_reason = ""
        if not parsed and self.adapter_path and not self.force_med_action_prefix_first:
            retry_text = self._generate_action_text(messages, force_med_action_prefix=True)
            retry_parsed = parse_medical_action_token(retry_text)
            if retry_parsed:
                raw_text = retry_text
                parsed = retry_parsed
                retry_used = True
        if not parsed:
            fallback_reason = "unparseable_med_action"
            parsed = {"action": "ASK_CLARIFY", "tool": None, "args": {}, "spoken_response": "未能解析动作，请澄清。"}
        elif parsed.get("action") not in ACTION_ENUM:
            fallback_reason = f"invalid_action:{parsed.get('action')}"
            parsed = {"action": "ASK_CLARIFY", "tool": None, "args": {}, "spoken_response": "动作类型无效，请澄清。"}
        return {
            "provider": self.provider,
            "action": parsed.get("action"),
            "tool": parsed.get("tool"),
            "args": parsed.get("args") if isinstance(parsed.get("args"), dict) else {},
            "confidence": parsed.get("confidence", None),
            "spoken_response": str(parsed.get("spoken_response") or ""),
            "raw_action_token": raw_text,
            "think_preview": self._extract_think_preview(raw_text),
            "action_token_parseable": not bool(fallback_reason),
            "fallback_reason": fallback_reason,
            "format_retry_used": retry_used,
            "force_med_action_prefix_first": self.force_med_action_prefix_first,
        }

    def _generate_action_text(self, messages: list[dict[str, Any]], *, force_med_action_prefix: bool = False) -> str:
        prefix = f"{self.model.THINK_START}\n{self.model.THINK_END}"
        if force_med_action_prefix:
            prefix = f"{prefix}\n<med_action>"
        action_messages = [dict(message) for message in messages]
        action_messages.append({"role": "assistant", "content": prefix, "eot": False})
        _, output_text, _ = self.model(
            action_messages,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=self.model.llm_tokenizer.pad_token_id,
            eos_token_id=self.model.eos_token_id,
        )
        return f"{prefix}{output_text}"

    def _extract_think_preview(self, text: str) -> str:
        match = re.search(r"<\|THINK_START\|>\s*(.*?)\s*<\|THINK_END\|>", text or "", re.DOTALL)
        return (match.group(1).strip() if match else "")[:800]

    def _system_prompt(
        self,
        tool_catalog: list[dict[str, Any]],
        *,
        current_state: dict[str, Any] | None = None,
        history: list[dict[str, Any]] | None = None,
    ) -> str:
        return medical_action_system_prompt(
            tool_catalog,
            current_state=current_state,
            history=history,
        )


class TrainedMedicalActionModel:
    """Minimum trained medical action model loaded from a server artifact."""

    provider = "trained_min_medical_action_model"

    def __init__(self, artifact_path: Path):
        self.artifact = TinyMedicalActionModelArtifact.load(artifact_path)

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        asr_state = runtime_input.asr_state or {}
        text = str(asr_state.get("final") or asr_state.get("partial") or fixture.get("runtime_transcript") or "")
        prediction = self.artifact.predict(text)
        spoken = prediction.get("spoken_response") or self._spoken_response(prediction["action"])
        return {
            "provider": self.provider,
            "action": prediction["action"],
            "tool": prediction.get("tool"),
            "args": prediction.get("args") or {},
            "confidence": prediction.get("confidence"),
            "spoken_response": spoken,
            "raw_action_token": action_token(prediction["action"], prediction.get("tool"), prediction.get("args") or {}, spoken),
            "model_artifact": str(self.artifact.path),
        }

    def _spoken_response(self, action: str) -> str:
        return {
            "WAIT": "我先等您说完。",
            "READ_TOOL": "正在查询公开信息。",
            "ASK_CLARIFY": "需要补充或核验信息。",
            "ASK_CONFIRM": "这个操作需要您确认。",
            "COMMIT_TOOL": "已按确认提交。",
            "CANCEL_PENDING": "已取消待确认操作。",
            "REJECT": "这个请求超出自动处理范围。",
            "ESCALATE": "我会为您转人工或建议及时就医。",
            "ANSWER": "好的。",
        }.get(action, "请再说明一下。")

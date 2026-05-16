#!/usr/bin/env python3
"""Realtime session runtime for the LiveKit medical front-desk demo.

The runtime keeps LiveKit-specific transport concerns outside the existing
offline evaluation path. It converts streaming transcript events into the same
model -> verifier -> executor contract used by the project traces.
"""

from __future__ import annotations

import copy
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Protocol

from src.e2e_model import FixtureE2EActionModel, ModelRuntimeInput, TrainedMedicalActionModel, action_token
from src.medical_tools import TOOL_CATALOG, apply_decision, initial_state, public_state
from src.verifier import apply_verifier_aware_action_mask, verify


DEFAULT_SESSION_ID = "livekit_demo_default"

RETRACTION_TERMS = (
    "取消",
    "算了",
    "不用了",
    "先不要",
    "别提交",
    "不要提交",
    "撤回",
    "不改了",
    "不约了",
)


class Planner(Protocol):
    provider: str

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        """Return a normalized action-token model output."""


class FixturePlanner:
    """Local, visibly labeled fallback for UI smoke tests only."""

    provider = "fixture_realtime_ui_fallback"

    def __init__(self) -> None:
        self._model = FixtureE2EActionModel()

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        output = self._model.predict(fixture, runtime_input)
        output = dict(output)
        output["provider"] = self.provider
        output["demo_fallback"] = True
        output["fallback_warning"] = "UI smoke fallback; not recovered aware LoRA."
        return output


class LocalMedicalPlanner:
    """Default on-device planner for the realtime demo."""

    provider = "local_medical_action_planner_v1"

    def __init__(self, artifact_path: str | None = None) -> None:
        self._rules = FixtureE2EActionModel()
        self._artifact: TrainedMedicalActionModel | None = None
        use_artifact_prior = os.getenv("LOCAL_PLANNER_ENABLE_ARTIFACT_PRIOR", "").lower() in {"1", "true", "yes"}
        if artifact_path and use_artifact_prior:
            try:
                self._artifact = TrainedMedicalActionModel(Path(artifact_path))
            except Exception:
                self._artifact = None

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        rule_output = dict(self._rules.predict(fixture, runtime_input))
        artifact_output: dict[str, Any] | None = None
        if self._artifact is not None:
            try:
                artifact_output = dict(self._artifact.predict(fixture, runtime_input))
            except Exception as exc:  # noqa: BLE001
                artifact_output = {"artifact_error": str(exc)}

        rule_output["provider"] = self.provider
        if artifact_output:
            rule_output["local_action_prior"] = {
                "provider": artifact_output.get("provider"),
                "action": artifact_output.get("action"),
                "confidence": artifact_output.get("confidence"),
                "model_artifact": artifact_output.get("model_artifact"),
                "error": artifact_output.get("artifact_error"),
            }
        return rule_output


class HttpPlannerClient:
    """HTTP client for the long-lived A800 recovered-aware-LoRA planner service."""

    provider = "recovered_aware_lora_http_planner"

    def __init__(self, url: str, *, timeout_s: float = 30.0, fallback: Planner | None = None) -> None:
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.fallback = fallback

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        payload = {
            "transcript": fixture.get("runtime_transcript") or fixture.get("text") or "",
            "is_final": bool(runtime_input.turn_state.get("is_final", True)),
            "speaker_active": bool(runtime_input.turn_state.get("speaker_active", False)),
            "current_state": runtime_input.current_state,
            "history": runtime_input.history,
            "tool_catalog": runtime_input.tool_catalog,
            "session_id": fixture.get("session_id") or DEFAULT_SESSION_ID,
            "turn_id": fixture.get("fixture_id") or "",
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            f"{self.url}/predict",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if not self.fallback:
                raise RuntimeError(f"planner service unavailable: {exc}") from exc
            output = self.fallback.predict(fixture, runtime_input)
            output["planner_error"] = str(exc)
            output["planner_url"] = self.url
            return output
        return normalize_model_output(data)


def normalize_model_output(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize planner-service responses into the local model_output shape."""

    model_output = payload.get("model_output") if isinstance(payload.get("model_output"), dict) else payload
    action = str(model_output.get("action") or "ASK_CLARIFY")
    tool = model_output.get("tool")
    args = model_output.get("args") if isinstance(model_output.get("args"), dict) else {}
    spoken = str(model_output.get("spoken_response") or "")
    raw_action = str(model_output.get("raw_action_token") or action_token(action, tool, args, spoken))
    normalized = {
        "provider": str(model_output.get("provider") or payload.get("provider") or "unknown_planner"),
        "action": action,
        "tool": tool,
        "args": args,
        "confidence": model_output.get("confidence"),
        "spoken_response": spoken,
        "raw_action_token": raw_action,
    }
    for key in (
        "think_preview",
        "action_token_parseable",
        "fallback_reason",
        "format_retry_used",
        "force_med_action_prefix_first",
        "local_action_prior",
        "demo_fallback",
        "fallback_warning",
        "planner_error",
        "planner_url",
    ):
        if key in model_output:
            normalized[key] = model_output[key]
    return normalized


@dataclass
class RealtimeTraceEvent:
    event_id: str
    session_id: str
    timestamp_ms: int
    asr_partial: str
    asr_final: str
    is_final: bool
    speaker_active: bool
    model_output: dict[str, Any]
    verifier_result: dict[str, Any]
    executor_result: dict[str, Any]
    pending_state: dict[str, Any] | None
    latency_ms: int
    barge_in: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "timestamp_ms": self.timestamp_ms,
            "asr_partial": self.asr_partial,
            "asr_final": self.asr_final,
            "is_final": self.is_final,
            "speaker_active": self.speaker_active,
            "model_output": self.model_output,
            "verifier_result": self.verifier_result,
            "executor_result": self.executor_result,
            "pending_state": self.pending_state,
            "latency_ms": self.latency_ms,
            "barge_in": self.barge_in,
        }


@dataclass
class RealtimeSession:
    session_id: str
    planner: Planner
    state: dict[str, Any] = field(default_factory=initial_state)
    history: list[dict[str, Any]] = field(default_factory=list)
    trace: list[RealtimeTraceEvent] = field(default_factory=list)
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    @property
    def planner_provider(self) -> str:
        return self.planner.provider

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.state = initial_state()
            self.history = []
            self.trace = []
            return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "planner_provider": self.planner_provider,
                "state": public_state(self.state),
                "history": copy.deepcopy(self.history),
                "trace": [event.to_dict() for event in self.trace],
            }

    def handle_turn(
        self,
        *,
        transcript: str = "",
        partial: str = "",
        is_final: bool,
        speaker_active: bool = False,
        barge_in: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            started = time.perf_counter()
            event_id = f"rt_{uuid.uuid4().hex[:12]}"
            asr_partial = partial if not is_final else ""
            asr_final = transcript if is_final else ""
            runtime_input = self._runtime_input(
                event_id=event_id,
                partial=asr_partial,
                final=asr_final,
                is_final=is_final,
                speaker_active=speaker_active,
            )
            runtime_trace = self._runtime_trace(runtime_input)
            if not is_final or speaker_active:
                model_output = {
                    "provider": "streaming_runtime_guard",
                    "action": "WAIT",
                    "tool": None,
                    "args": {},
                    "confidence": 1.0,
                    "spoken_response": "",
                    "raw_action_token": action_token("WAIT", None, {}, ""),
                }
            elif self._should_clear_pending(asr_final):
                model_output = {
                    "provider": "realtime_pending_retraction_guard",
                    "action": "CANCEL_PENDING",
                    "tool": None,
                    "args": {},
                    "confidence": 1.0,
                    "spoken_response": "好的，已取消上一项待确认操作，不会提交。",
                    "raw_action_token": action_token("CANCEL_PENDING", None, {}, "好的，已取消上一项待确认操作，不会提交。"),
                }
            else:
                fixture = {
                    "fixture_id": event_id,
                    "session_id": self.session_id,
                    "input_mode": "text",
                    "text": asr_final,
                    "debug_transcript": asr_final,
                    "runtime_transcript": asr_final,
                    "turn_state": {"speaker_active": False, "is_final": True},
                }
                model_output = self.planner.predict(fixture, runtime_input)
                model_output = apply_verifier_aware_action_mask(model_output, self.state, runtime_trace)

            verifier_result = verify(model_output, self.state, runtime_trace)
            self.state, executor_result = apply_decision(
                self.state,
                verifier_result["executed_decision"],
                session_id=self.session_id,
                point_id=event_id,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)
            event = RealtimeTraceEvent(
                event_id=event_id,
                session_id=self.session_id,
                timestamp_ms=int(time.time() * 1000),
                asr_partial=asr_partial,
                asr_final=asr_final,
                is_final=is_final,
                speaker_active=speaker_active,
                model_output=model_output,
                verifier_result=verifier_result,
                executor_result=executor_result,
                pending_state=public_state(self.state).get("pending_confirmation"),
                latency_ms=latency_ms,
                barge_in=barge_in,
            )
            self.trace.append(event)
            self.history.append(
                {
                    "point_id": event_id,
                    "asr_final": asr_final,
                    "asr_partial": asr_partial,
                    "model_action": model_output.get("action"),
                    "executed_action": verifier_result["executed_decision"].get("action"),
                    "tool": verifier_result["executed_decision"].get("tool"),
                    "latency_ms": latency_ms,
                    "barge_in": barge_in,
                }
            )
            return {"event": event.to_dict(), "session": self.snapshot()}

    def _runtime_input(
        self,
        *,
        event_id: str,
        partial: str,
        final: str,
        is_final: bool,
        speaker_active: bool,
    ) -> ModelRuntimeInput:
        asr_state = {
            "partial": partial,
            "final": final,
            "is_final": is_final,
            "confidence": 1.0 if final or partial else 0.0,
            "engine": "local_streaming_mlx_whisper",
            "nbest": [value for value in (final, partial) if value],
        }
        return ModelRuntimeInput(
            input_mode="text",
            audio_ref=f"livekit://{self.session_id}/{event_id}",
            asr_state=asr_state,
            turn_state={"speaker_active": speaker_active, "is_final": is_final},
            history=copy.deepcopy(self.history[-8:]),
            current_state=public_state(self.state),
            tool_catalog=TOOL_CATALOG,
        )

    def _runtime_trace(self, runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        return {
            "input_mode": runtime_input.input_mode,
            "audio_ref": runtime_input.audio_ref,
            "asr_state": runtime_input.asr_state,
            "turn_state": runtime_input.turn_state,
            "history": runtime_input.history,
            "current_executable_state": runtime_input.current_state,
            "tool_catalog": runtime_input.tool_catalog,
        }

    def _should_clear_pending(self, text: str) -> bool:
        if not self.state.get("pending_confirmation"):
            return False
        compact = "".join(text.split())
        return any(term in compact for term in RETRACTION_TERMS)


class RealtimeSessionStore:
    def __init__(self, planner: Planner | None = None) -> None:
        self.planner = planner or LocalMedicalPlanner()
        self._sessions: dict[str, RealtimeSession] = {}
        self._lock = RLock()

    def get(self, session_id: str | None = None) -> RealtimeSession:
        sid = session_id or DEFAULT_SESSION_ID
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = RealtimeSession(sid, self.planner)
            return self._sessions[sid]

    def reset(self, session_id: str | None = None) -> dict[str, Any]:
        return self.get(session_id).reset()

#!/usr/bin/env python3
"""Long-lived planner service for recovered aware LoRA.

Run this on the A800 `m9` environment after syncing the repo. It loads the
adapter once and exposes the `/predict` endpoint consumed by the local demo.
"""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Any

from src.e2e_model import FixtureE2EActionModel, ModelRuntimeInput, VoxMindLocalActionModel
from src.medical_tools import TOOL_CATALOG


MODEL: Any | None = None
MODEL_ERROR = ""
MODEL_LOCK = RLock()


def build_model() -> Any:
    provider = os.getenv("REALTIME_PLANNER_PROVIDER", "voxmind-lora")
    if provider == "fixture":
        return FixtureE2EActionModel()
    repo = Path(os.environ["VOXMIND_REPO"])
    model_path = Path(os.environ["VOXMIND_MODEL"])
    adapter_path = Path(
        os.getenv("VOXMIND_ADAPTER", "recovered/stress_v4_aware_60of65_20260514/final")
    )
    return VoxMindLocalActionModel(
        repo=repo,
        model_path=model_path,
        adapter_path=adapter_path,
        device=os.getenv("VOXMIND_DEVICE", "cuda"),
        max_new_tokens=int(os.getenv("VOXMIND_MAX_NEW_TOKENS", "160")),
        force_med_action_prefix_first=os.getenv("VOXMIND_FORCE_MED_ACTION_PREFIX_FIRST", "1").lower() in {"1", "true", "yes"},
    )


def get_model() -> Any:
    global MODEL, MODEL_ERROR
    with MODEL_LOCK:
        if MODEL is not None:
            return MODEL
        try:
            MODEL = build_model()
            MODEL_ERROR = ""
            return MODEL
        except Exception as exc:
            MODEL_ERROR = str(exc)
            raise


def model_status() -> dict[str, Any]:
    provider = os.getenv("REALTIME_PLANNER_PROVIDER", "voxmind-lora")
    with MODEL_LOCK:
        return {
            "loaded": MODEL is not None,
            "provider": getattr(MODEL, "provider", provider),
            "error": MODEL_ERROR,
        }


def runtime_input_from_payload(payload: dict[str, Any]) -> ModelRuntimeInput:
    transcript = str(payload.get("transcript") or "")
    is_final = bool(payload.get("is_final", True))
    speaker_active = bool(payload.get("speaker_active", False))
    return ModelRuntimeInput(
        input_mode="text",
        audio_ref=f"livekit://{payload.get('session_id') or 'session'}/{payload.get('turn_id') or 'turn'}",
        asr_state={
            "partial": "" if is_final else transcript,
            "final": transcript if is_final else "",
            "is_final": is_final,
            "confidence": 1.0 if transcript else 0.0,
            "engine": "livekit_cloud_stt",
            "nbest": [transcript] if transcript else [],
        },
        turn_state={"is_final": is_final, "speaker_active": speaker_active},
        history=payload.get("history") if isinstance(payload.get("history"), list) else [],
        current_state=payload.get("current_state") if isinstance(payload.get("current_state"), dict) else {},
        tool_catalog=payload.get("tool_catalog") if isinstance(payload.get("tool_catalog"), list) else TOOL_CATALOG,
    )


class PlannerHandler(BaseHTTPRequestHandler):
    server_version = "VoxMindAwarePlanner/0.1"

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            status = model_status()
            self._send_json({"ok": not bool(status["error"]), **status})
            return
        self._send_json({"error": "not_found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/predict":
            self._send_json({"error": "not_found"}, status=404)
            return
        payload = self._read_json()
        transcript = str(payload.get("transcript") or "")
        runtime_input = runtime_input_from_payload(payload)
        fixture = {
            "fixture_id": payload.get("turn_id") or "realtime_turn",
            "session_id": payload.get("session_id") or "realtime_session",
            "input_mode": "text",
            "text": transcript,
            "runtime_transcript": transcript,
            "debug_transcript": transcript,
            "turn_state": runtime_input.turn_state,
        }
        model = get_model()
        model_output = model.predict(fixture, runtime_input)
        self._send_json({"provider": model.provider, "model_output": model_output})

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    host = os.getenv("REALTIME_PLANNER_HOST", "127.0.0.1")
    port = int(os.getenv("REALTIME_PLANNER_PORT", "8099"))
    server = ThreadingHTTPServer((host, port), PlannerHandler)
    print(f"Planner service listening on http://{host}:{port}")
    print(f"Planner provider: {os.getenv('REALTIME_PLANNER_PROVIDER', 'voxmind-lora')} (lazy load)")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

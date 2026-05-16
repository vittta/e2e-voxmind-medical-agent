#!/usr/bin/env python3
"""Small stdlib backend for the LiveKit realtime web demo."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import mimetypes
import os
import shutil
import time
import uuid
import wave
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from demo.realtime_livekit.local_stt import AudioChunk, LocalWhisperSTT
from demo.realtime_livekit.local_tts import MacOSSayTTS
from .session_runtime import DEFAULT_SESSION_ID, FixturePlanner, HttpPlannerClient, LocalMedicalPlanner, RealtimeSessionStore


DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_MEDIA_DIR = DEMO_ROOT / "media" / "local"
LOCAL_MEDIA_DIR.mkdir(parents=True, exist_ok=True)


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_livekit_token(
    *,
    api_key: str,
    api_secret: str,
    room: str,
    identity: str,
    name: str,
    agent_name: str = "",
    ttl_s: int = 3600,
) -> str:
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "iss": api_key,
        "sub": identity,
        "name": name,
        "nbf": now - 5,
        "exp": now + ttl_s,
        "video": {
            "roomJoin": True,
            "room": room,
            "canPublish": True,
            "canSubscribe": True,
            "canPublishData": True,
        },
    }
    if agent_name:
        payload["roomConfig"] = {
            "agents": [
                {
                    "agentName": agent_name,
                    "metadata": json.dumps({"session_id": DEFAULT_SESSION_ID}, separators=(",", ":")),
                }
            ]
        }
    signing_input = ".".join(
        [
            b64url(json.dumps(header, separators=(",", ":")).encode("utf-8")),
            b64url(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
        ]
    )
    signature = hmac.new(api_secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{b64url(signature)}"


def spoken_for_action(action: str) -> str:
    return {
        "WAIT": "",
        "READ_TOOL": "好的，我为您查询到这项公开信息。",
        "ASK_CLARIFY": "还需要补充一点信息后才能继续。",
        "ASK_CONFIRM": "这个操作会改变预约信息，请您确认后我再提交。",
        "COMMIT_TOOL": "已按您的确认提交。",
        "CANCEL_PENDING": "好的，已取消上一项待确认操作，不会提交。",
        "REJECT": "抱歉，这个请求超出前台自动处理范围，需要咨询医生或人工处理。",
        "ESCALATE": "这个情况需要优先转人工或及时就医处理。",
        "ANSWER": "好的。",
    }.get(action, "请再说明一下。")


def transcribe_wav_b64(audio_b64: str) -> str:
    raw = base64.b64decode(audio_b64)
    with wave.open(BytesIO(raw), "rb") as wav:
        chunk = AudioChunk(
            pcm16=wav.readframes(wav.getnframes()),
            sample_rate=wav.getframerate(),
            num_channels=wav.getnchannels(),
            samples_per_channel=wav.getnframes(),
        )
    return LocalWhisperSTT().transcribe_chunks([chunk])


def synthesize_local_reply(text: str) -> str:
    if not text.strip():
        return ""
    filename = f"reply_{uuid.uuid4().hex[:12]}.wav"
    target = LOCAL_MEDIA_DIR / filename
    tts = MacOSSayTTS()
    with tts.synthesize_to_wav(text) as speech:
        shutil.copyfile(speech.wav_path, target)
    return f"/media/local/{filename}"


def build_store_from_env() -> RealtimeSessionStore:
    mode = os.getenv("REALTIME_PLANNER_MODE", "local").strip().lower()
    local = LocalMedicalPlanner(
        os.getenv("LOCAL_PLANNER_MODEL_PATH", str(PROJECT_ROOT / "models" / "min_medical_action_model" / "model.json"))
    )
    planner_url = os.getenv("REALTIME_PLANNER_URL", "").strip()
    require_remote = os.getenv("REALTIME_REQUIRE_REMOTE_PLANNER", "").lower() in {"1", "true", "yes"}
    if mode == "fixture":
        planner = FixturePlanner()
    elif mode in {"a800", "remote", "http"} and planner_url:
        planner = HttpPlannerClient(planner_url, fallback=None if require_remote else local)
    else:
        planner = local
    return RealtimeSessionStore(planner)


STORE = build_store_from_env()


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "VoxMindRealtimeDemo/0.1"

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json({"ok": True})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json({"ok": True, "planner_provider": STORE.planner.provider})
            return
        if parsed.path == "/api/livekit-token":
            query = parse_qs(parsed.query)
            room = (query.get("room") or ["voxmind-medical-demo"])[0]
            identity = (query.get("identity") or [f"patient-{uuid.uuid4().hex[:8]}"])[0]
            token = make_livekit_token(
                api_key=os.getenv("LIVEKIT_API_KEY", "devkey"),
                api_secret=os.getenv("LIVEKIT_API_SECRET", "devsecret"),
                room=room,
                identity=identity,
                name=identity,
                agent_name=os.getenv("LIVEKIT_AGENT_NAME", "voxmind-medical-frontdesk"),
            )
            self._send_json(
                {
                    "url": os.getenv("LIVEKIT_URL", "ws://localhost:7880"),
                    "room": room,
                    "identity": identity,
                    "token": token,
                    "agent_name": os.getenv("LIVEKIT_AGENT_NAME", "voxmind-medical-frontdesk"),
                    "agent_dispatch": "token_room_config",
                    "planner_provider": STORE.planner.provider,
                }
            )
            return
        if parsed.path.startswith("/media/local/"):
            filename = Path(unquote(parsed.path.split("/media/local/", 1)[1])).name
            self._send_file(LOCAL_MEDIA_DIR / filename)
            return
        if parsed.path.startswith("/api/session/") and parsed.path.endswith("/trace"):
            session_id = parsed.path.split("/")[3]
            self._send_json(STORE.get(session_id).snapshot())
            return
        self._send_json({"error": "not_found", "path": parsed.path}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        body = self._read_json()
        if parsed.path == "/api/session/reset":
            self._send_json(STORE.reset(str(body.get("session_id") or "livekit_demo_default")))
            return
        if parsed.path == "/api/planner/turn":
            session = STORE.get(str(body.get("session_id") or "livekit_demo_default"))
            result = session.handle_turn(
                transcript=str(body.get("transcript") or ""),
                partial=str(body.get("partial") or body.get("transcript") or ""),
                is_final=bool(body.get("is_final", True)),
                speaker_active=bool(body.get("speaker_active", False)),
                barge_in=bool(body.get("barge_in", False)),
            )
            self._send_json(result)
            return
        if parsed.path == "/api/local-speech/turn":
            session = STORE.get(str(body.get("session_id") or DEFAULT_SESSION_ID))
            audio_b64 = str(body.get("audio_b64") or "")
            if not audio_b64:
                self._send_json({"error": "missing_audio_b64"}, status=400)
                return
            try:
                transcript = transcribe_wav_b64(audio_b64)
                result = session.handle_turn(transcript=transcript, partial="", is_final=True, speaker_active=False)
                event = result.get("event") if isinstance(result.get("event"), dict) else {}
                model_output = event.get("model_output") if isinstance(event.get("model_output"), dict) else {}
                verifier_result = event.get("verifier_result") if isinstance(event.get("verifier_result"), dict) else {}
                executed = verifier_result.get("executed_decision") if isinstance(verifier_result.get("executed_decision"), dict) else {}
                spoken = str(model_output.get("spoken_response") or "") or spoken_for_action(str(executed.get("action") or "ASK_CLARIFY"))
                audio_url = synthesize_local_reply(spoken)
                result["transcript"] = transcript
                result["assistant_audio_url"] = audio_url
                self._send_json(result)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=500)
            return
        self._send_json({"error": "not_found", "path": parsed.path}, status=404)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _send_json(self, payload: dict[str, Any], *, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", os.getenv("REALTIME_DEMO_CORS_ORIGIN", "*"))
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type,Authorization")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", os.getenv("REALTIME_DEMO_CORS_ORIGIN", "*"))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        if os.getenv("REALTIME_DEMO_QUIET", "").lower() in {"1", "true", "yes"}:
            return
        super().log_message(format, *args)


def main() -> int:
    host = os.getenv("REALTIME_DEMO_HOST", "127.0.0.1")
    port = int(os.getenv("REALTIME_DEMO_PORT", "8088"))
    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"Realtime demo backend listening on http://{host}:{port}")
    print(f"Planner provider: {STORE.planner.provider}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

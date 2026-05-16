#!/usr/bin/env python3
"""Local streaming backend for the realtime medical voice demo."""

from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import os
import shutil
import time
import uuid
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from demo.realtime_livekit.backend.session_runtime import (
    DEFAULT_SESSION_ID,
    FixturePlanner,
    HttpPlannerClient,
    LocalMedicalPlanner,
    RealtimeSessionStore,
)
from demo.realtime_livekit.backend.streaming_runtime import StreamingTurnAccumulator, StreamingVadConfig
from demo.realtime_livekit.local_stt import AudioChunk, LocalWhisperSTT
from demo.realtime_livekit.local_tts import MacOSSayTTS


DEMO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_MEDIA_DIR = DEMO_ROOT / "media" / "local"
LOCAL_MEDIA_DIR.mkdir(parents=True, exist_ok=True)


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


def build_store_from_env() -> RealtimeSessionStore:
    mode = os.getenv("REALTIME_PLANNER_MODE", "local").strip().lower()
    artifact_path = os.getenv(
        "LOCAL_PLANNER_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "min_medical_action_model" / "model.json"),
    )
    local = LocalMedicalPlanner(artifact_path)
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


def synthesize_local_reply(text: str, tts: MacOSSayTTS | None = None) -> str:
    if not text.strip():
        return ""
    filename = f"reply_{uuid.uuid4().hex[:12]}.wav"
    target = LOCAL_MEDIA_DIR / filename
    speech_tts = tts or MacOSSayTTS()
    with speech_tts.synthesize_to_wav(text) as speech:
        shutil.copyfile(speech.wav_path, target)
    return f"/media/local/{filename}"


async def health(_request: web.Request) -> web.Response:
    return json_response(
        {
            "ok": True,
            "transport": "local_websocket_pcm",
            "planner_provider": STORE.planner.provider,
            "stt_model": os.getenv("LOCAL_STT_MODEL", "mlx-community/whisper-large-v3-turbo"),
            "tts_voice": os.getenv("LOCAL_TTS_VOICE", "Tingting"),
        }
    )


async def reset_session(request: web.Request) -> web.Response:
    body = await read_json(request)
    return json_response(STORE.reset(str(body.get("session_id") or DEFAULT_SESSION_ID)))


async def trace_session(request: web.Request) -> web.Response:
    return json_response(STORE.get(request.match_info.get("session_id") or DEFAULT_SESSION_ID).snapshot())


async def planner_turn(request: web.Request) -> web.Response:
    body = await read_json(request)
    session = STORE.get(str(body.get("session_id") or DEFAULT_SESSION_ID))
    return json_response(
        session.handle_turn(
            transcript=str(body.get("transcript") or ""),
            partial=str(body.get("partial") or body.get("transcript") or ""),
            is_final=bool(body.get("is_final", True)),
            speaker_active=bool(body.get("speaker_active", False)),
            barge_in=bool(body.get("barge_in", False)),
        )
    )


async def local_speech_turn(request: web.Request) -> web.Response:
    body = await read_json(request)
    audio_b64 = str(body.get("audio_b64") or "")
    if not audio_b64:
        return json_response({"error": "missing_audio_b64"}, status=400)
    session = STORE.get(str(body.get("session_id") or DEFAULT_SESSION_ID))
    try:
        transcript = await asyncio.to_thread(transcribe_wav_b64, audio_b64)
        result = session.handle_turn(transcript=transcript, partial="", is_final=True, speaker_active=False)
        result["transcript"] = transcript
        result["assistant_audio_url"] = await reply_audio_url(result)
        return json_response(result)
    except Exception as exc:  # noqa: BLE001
        return json_response({"error": str(exc)}, status=500)


async def media_file(request: web.Request) -> web.StreamResponse:
    filename = Path(request.match_info.get("filename", "")).name
    path = LOCAL_MEDIA_DIR / filename
    if not path.exists() or not path.is_file():
        raise web.HTTPNotFound()
    content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    return web.FileResponse(path, headers={"Content-Type": content_type})


async def websocket_stream(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)

    session_id = request.query.get("session_id") or DEFAULT_SESSION_ID
    session = STORE.get(session_id)
    stt = LocalWhisperSTT()
    tts = MacOSSayTTS()
    vad = StreamingTurnAccumulator(
        StreamingVadConfig(
            rms_threshold=float(os.getenv("STREAM_VAD_START_RMS_THRESHOLD", os.getenv("STREAM_VAD_RMS_THRESHOLD", "1100"))),
            active_rms_threshold=float(os.getenv("STREAM_VAD_ACTIVE_RMS_THRESHOLD", "520")),
            end_silence_ms=float(os.getenv("STREAM_END_SILENCE_MS", "750")),
            min_speech_ms=float(os.getenv("STREAM_MIN_SPEECH_MS", "260")),
            min_start_ms=float(os.getenv("STREAM_MIN_START_MS", "140")),
            cooldown_ms=float(os.getenv("STREAM_VAD_COOLDOWN_MS", "220")),
        )
    )
    assistant_playing = False
    last_level_ms = 0.0

    await ws.send_json(
        {
            "type": "ready",
            "session_id": session_id,
            "planner_provider": session.planner_provider,
            "stt_model": stt.model,
            "tts_voice": tts.voice,
            "transport": "local_websocket_pcm",
        }
    )

    async for message in ws:
        if message.type == WSMsgType.ERROR:
            break
        if message.type != WSMsgType.TEXT:
            continue
        try:
            payload = json.loads(message.data)
        except json.JSONDecodeError:
            await ws.send_json({"type": "error", "message": "invalid_json"})
            continue
        if not isinstance(payload, dict):
            continue

        kind = str(payload.get("type") or "")
        if kind == "assistant_playing":
            assistant_playing = bool(payload.get("value"))
            continue
        if kind == "start":
            sample_rate = int(payload.get("sample_rate") or 48000)
            vad.config = StreamingVadConfig(
                sample_rate=sample_rate,
                rms_threshold=vad.config.rms_threshold,
                active_rms_threshold=vad.config.active_rms_threshold,
                end_silence_ms=vad.config.end_silence_ms,
                min_speech_ms=vad.config.min_speech_ms,
                min_start_ms=vad.config.min_start_ms,
                pre_speech_ms=vad.config.pre_speech_ms,
                cooldown_ms=vad.config.cooldown_ms,
                noise_floor_alpha=vad.config.noise_floor_alpha,
                start_noise_multiplier=vad.config.start_noise_multiplier,
                active_noise_multiplier=vad.config.active_noise_multiplier,
            )
            await ws.send_json({"type": "started", "session": session.snapshot()})
            continue
        if kind == "reset":
            vad.reset()
            await ws.send_json({"type": "reset", "session": STORE.reset(session_id)})
            continue
        if kind != "audio":
            continue

        try:
            pcm16 = base64.b64decode(str(payload.get("pcm16_b64") or ""))
            sample_rate = int(payload.get("sample_rate") or vad.config.sample_rate)
            samples = int(payload.get("samples") or (len(pcm16) // 2))
        except (ValueError, TypeError) as exc:
            await ws.send_json({"type": "error", "message": f"bad_audio_chunk:{exc}"})
            continue

        vad_result = vad.push_pcm16(pcm16, sample_rate=sample_rate, samples_per_channel=samples)
        now_ms = time.time() * 1000.0
        if now_ms - last_level_ms > 180:
            last_level_ms = now_ms
            await ws.send_json({"type": "level", "rms": round(vad_result.rms, 1), "voiced": vad_result.voiced})

        if vad_result.speech_started:
            cancelled = tts.cancel()
            barge_in = assistant_playing or cancelled
            assistant_playing = False
            wait_result = session.handle_turn(
                partial="正在说话",
                is_final=False,
                speaker_active=True,
                barge_in=barge_in,
            )
            await ws.send_json(
                {
                    "type": "speech_start",
                    "barge_in": barge_in,
                    "event": wait_result["event"],
                    "session": wait_result["session"],
                }
            )

        if vad_result.turn_ready:
            try:
                await handle_completed_turn(ws, session_id, session, stt, tts, list(vad_result.turn_chunks))
            except Exception as exc:  # noqa: BLE001
                print(f"stream_turn_failed:{exc}", flush=True)
                await ws.send_json({"type": "error", "message": f"stream_turn_failed:{exc}"})

    return ws


async def handle_completed_turn(
    ws: web.WebSocketResponse,
    session_id: str,
    session: Any,
    stt: LocalWhisperSTT,
    tts: MacOSSayTTS,
    chunks: list[AudioChunk],
) -> None:
    started = time.perf_counter()
    await ws.send_json({"type": "thinking", "stage": "transcribing"})
    try:
        transcript = await stt.transcribe_chunks_async(chunks)
    except Exception as exc:  # noqa: BLE001
        await ws.send_json({"type": "error", "message": f"local_stt_failed:{exc}"})
        return

    if not transcript.strip():
        await ws.send_json({"type": "no_speech", "session": session.snapshot()})
        return

    await ws.send_json({"type": "transcript_final", "transcript": transcript})
    result = session.handle_turn(transcript=transcript, partial="", is_final=True, speaker_active=False)
    result["transcript"] = transcript
    result["assistant_audio_url"] = await reply_audio_url(result, tts=tts)
    result["stream_latency_ms"] = int((time.perf_counter() - started) * 1000)
    await ws.send_json(
        {
            "type": "final",
            "session_id": session_id,
            "transcript": transcript,
            "event": result["event"],
            "session": result["session"],
            "assistant_audio_url": result["assistant_audio_url"],
            "latency_ms": result["stream_latency_ms"],
        }
    )


async def reply_audio_url(result: dict[str, Any], tts: MacOSSayTTS | None = None) -> str:
    event = result.get("event") if isinstance(result.get("event"), dict) else {}
    model_output = event.get("model_output") if isinstance(event.get("model_output"), dict) else {}
    verifier_result = event.get("verifier_result") if isinstance(event.get("verifier_result"), dict) else {}
    executed = verifier_result.get("executed_decision") if isinstance(verifier_result.get("executed_decision"), dict) else {}
    spoken = str(model_output.get("spoken_response") or "") or spoken_for_action(str(executed.get("action") or "ASK_CLARIFY"))
    if not spoken.strip():
        return ""
    return await asyncio.to_thread(synthesize_local_reply, spoken, tts)


async def read_json(request: web.Request) -> dict[str, Any]:
    try:
        payload = await request.json()
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def json_response(payload: dict[str, Any], *, status: int = 200) -> web.Response:
    return web.json_response(
        payload,
        status=status,
        dumps=lambda data: json.dumps(data, ensure_ascii=False, indent=2),
        headers={
            "Access-Control-Allow-Origin": os.getenv("REALTIME_DEMO_CORS_ORIGIN", "*"),
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type,Authorization",
        },
    )


async def options(_request: web.Request) -> web.Response:
    return json_response({"ok": True})


def create_app() -> web.Application:
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_route("OPTIONS", "/{tail:.*}", options)
    app.router.add_get("/health", health)
    app.router.add_post("/api/session/reset", reset_session)
    app.router.add_get("/api/session/{session_id}/trace", trace_session)
    app.router.add_post("/api/planner/turn", planner_turn)
    app.router.add_post("/api/local-speech/turn", local_speech_turn)
    app.router.add_get("/media/local/{filename}", media_file)
    app.router.add_get("/ws/stream", websocket_stream)
    return app


def main() -> int:
    host = os.getenv("REALTIME_DEMO_HOST", "127.0.0.1")
    port = int(os.getenv("REALTIME_DEMO_PORT", "8088"))
    web.run_app(create_app(), host=host, port=port, print=lambda text: print(text, flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

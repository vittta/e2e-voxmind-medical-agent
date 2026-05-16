#!/usr/bin/env python3
"""Tests for local speech adapters used by the realtime LiveKit demo."""

from __future__ import annotations

import array
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Any

from demo.realtime_livekit.backend.session_runtime import RealtimeSession
from demo.realtime_livekit.backend.streaming_runtime import StreamingTurnAccumulator, StreamingVadConfig, pcm16_rms
from demo.realtime_livekit.local_stt import AudioChunk, LocalTurnBuffer, LocalWhisperSTT, write_chunks_wav
from demo.realtime_livekit.local_tts import MacOSSayTTS
from src.e2e_model import ModelRuntimeInput


class FakeFrame:
    def __init__(self, samples: int = 480) -> None:
        pcm = array.array("h", [0] * samples)
        self.data = memoryview(pcm)
        self.sample_rate = 48000
        self.num_channels = 1
        self.samples_per_channel = samples


class NoCallPlanner:
    provider = "no_call_planner"

    def predict(self, fixture: dict[str, Any], runtime_input: ModelRuntimeInput) -> dict[str, Any]:
        raise AssertionError("planner must not be called while speech is active")


class LocalSpeechAdapterTests(unittest.TestCase):
    def test_local_turn_buffer_tracks_active_audio(self) -> None:
        buffer = LocalTurnBuffer()
        frame = FakeFrame(samples=960)
        buffer.append_frame(frame)
        self.assertTrue(buffer.speech_active)
        chunks = buffer.finish()
        self.assertFalse(buffer.speech_active)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].sample_rate, 48000)
        self.assertEqual(chunks[0].samples_per_channel, 960)

    def test_active_local_audio_turn_forces_wait_without_planner(self) -> None:
        buffer = LocalTurnBuffer()
        buffer.append_frame(FakeFrame())
        session = RealtimeSession("s-local", NoCallPlanner())
        result = session.handle_turn(partial="正在说话", is_final=False, speaker_active=buffer.speech_active)
        event = result["event"]
        self.assertEqual(event["model_output"]["action"], "WAIT")
        self.assertEqual(event["verifier_result"]["executed_decision"]["action"], "WAIT")
        self.assertEqual(result["session"]["state"]["commit_count"], 0)

    def test_streaming_vad_emits_start_then_final_turn(self) -> None:
        vad = StreamingTurnAccumulator(
            StreamingVadConfig(
                sample_rate=16000,
                rms_threshold=100,
                active_rms_threshold=80,
                end_silence_ms=120,
                min_speech_ms=40,
                min_start_ms=20,
                pre_speech_ms=20,
            )
        )
        silence = array.array("h", [0] * 160).tobytes()
        voice = array.array("h", [1000] * 160).tobytes()

        self.assertFalse(vad.push_pcm16(silence, sample_rate=16000, samples_per_channel=160).speech_started)
        started = vad.push_pcm16(voice, sample_rate=16000, samples_per_channel=160)
        self.assertFalse(started.speech_started)
        started = vad.push_pcm16(voice, sample_rate=16000, samples_per_channel=160)
        self.assertTrue(started.speech_started)
        self.assertGreater(pcm16_rms(voice), 100)
        for _ in range(4):
            vad.push_pcm16(voice, sample_rate=16000, samples_per_channel=160)

        ready = None
        for _ in range(14):
            ready = vad.push_pcm16(silence, sample_rate=16000, samples_per_channel=160)
            if ready.turn_ready:
                break
        self.assertIsNotNone(ready)
        self.assertTrue(ready.turn_ready)
        self.assertGreaterEqual(len(ready.turn_chunks), 2)

    def test_streaming_vad_ignores_single_noise_spike(self) -> None:
        vad = StreamingTurnAccumulator(
            StreamingVadConfig(sample_rate=16000, rms_threshold=500, active_rms_threshold=250, min_start_ms=60)
        )
        spike = array.array("h", [900] * 160).tobytes()
        silence = array.array("h", [0] * 160).tobytes()

        self.assertFalse(vad.push_pcm16(spike, sample_rate=16000, samples_per_channel=160).speech_started)
        for _ in range(8):
            result = vad.push_pcm16(silence, sample_rate=16000, samples_per_channel=160)
            self.assertFalse(result.speech_started)
            self.assertFalse(result.turn_ready)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is required for local STT WAV conversion")
    def test_local_stt_adapter_uses_configured_model_and_extracts_text(self) -> None:
        calls: list[tuple[Path, str, str]] = []

        def transcriber(path: Path, model: str, language: str) -> dict[str, str]:
            calls.append((path, model, language))
            self.assertTrue(path.exists())
            return {"text": "我想预约内分泌科"}

        chunk = AudioChunk(pcm16=b"\0" * 3200, sample_rate=16000, num_channels=1, samples_per_channel=1600)
        adapter = LocalWhisperSTT(model="test-model", language="zh", transcriber=transcriber)
        self.assertEqual(adapter.transcribe_chunks([chunk]), "我想预约内分泌科")
        self.assertEqual(calls[0][1:], ("test-model", "zh"))

    def test_write_chunks_wav_preserves_pcm_shape(self) -> None:
        chunk = AudioChunk(pcm16=b"\0" * 960, sample_rate=24000, num_channels=1, samples_per_channel=480)
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_path = write_chunks_wav([chunk], Path(temp_dir) / "audio.wav")
            with wave.open(str(wav_path), "rb") as wav:
                self.assertEqual(wav.getframerate(), 24000)
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getsampwidth(), 2)

    def test_local_tts_builds_tingting_say_command(self) -> None:
        tts = MacOSSayTTS(voice="Tingting", say_path="/usr/bin/say", ffmpeg_path="/opt/homebrew/bin/ffmpeg")
        command = tts.build_say_file_command("你好", "/tmp/out.aiff")
        self.assertEqual(command[:4], ["/usr/bin/say", "-v", "Tingting", "-o"])
        self.assertEqual(command[-1], "你好")

    def test_local_tts_cancel_terminates_active_process(self) -> None:
        process = subprocess.Popen(["/bin/sleep", "10"], text=True)
        tts = MacOSSayTTS()
        tts._set_active_process(process)
        try:
            self.assertTrue(tts.cancel())
            self.assertTrue(tts.cancelled)
            self.assertIsNotNone(process.poll())
        finally:
            if process.poll() is None:
                process.kill()

    @unittest.skipUnless(shutil.which("say") and shutil.which("ffmpeg"), "macOS say and ffmpeg are required")
    def test_local_tts_synthesizes_wav_without_cloud_keys(self) -> None:
        tts = MacOSSayTTS(voice="Tingting")
        with tts.synthesize_to_wav("你好") as speech:
            self.assertTrue(speech.wav_path.exists())
            with wave.open(str(speech.wav_path), "rb") as wav:
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getframerate(), tts.sample_rate)


if __name__ == "__main__":
    unittest.main()

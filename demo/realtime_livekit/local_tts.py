#!/usr/bin/env python3
"""Local macOS text-to-speech adapter for the realtime demo."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterable


DEFAULT_LOCAL_TTS_VOICE = "Tingting"
DEFAULT_LOCAL_TTS_SAMPLE_RATE = 24000


class SpeechCancelled(RuntimeError):
    """Raised when local speech generation/playback is interrupted."""


@dataclass
class SynthesizedSpeech:
    wav_path: Path
    source_path: Path
    _temp_dir: tempfile.TemporaryDirectory[str]

    def cleanup(self) -> None:
        self._temp_dir.cleanup()

    def __enter__(self) -> "SynthesizedSpeech":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.cleanup()


class MacOSSayTTS:
    """Wrap macOS `say` and expose cancellable local speech synthesis."""

    def __init__(
        self,
        *,
        voice: str | None = None,
        sample_rate: int | None = None,
        say_path: str | None = None,
        ffmpeg_path: str | None = None,
    ) -> None:
        self.voice = voice or os.getenv("LOCAL_TTS_VOICE", DEFAULT_LOCAL_TTS_VOICE)
        self.sample_rate = int(sample_rate or os.getenv("LOCAL_TTS_SAMPLE_RATE", DEFAULT_LOCAL_TTS_SAMPLE_RATE))
        self.say_path = say_path or shutil.which("say") or "say"
        self.ffmpeg_path = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
        self._active_process: subprocess.Popen[str] | None = None
        self._cancel_requested = threading.Event()
        self._lock = threading.Lock()

    @property
    def cancelled(self) -> bool:
        return self._cancel_requested.is_set()

    def build_say_file_command(self, text: str, output_path: str | Path) -> list[str]:
        return [self.say_path, "-v", self.voice, "-o", str(output_path), text]

    def build_say_direct_command(self, text: str) -> list[str]:
        return [self.say_path, "-v", self.voice, text]

    def synthesize_to_wav(self, text: str) -> SynthesizedSpeech:
        """Synthesize text to a temporary mono PCM WAV file."""

        self._cancel_requested.clear()
        temp_dir = tempfile.TemporaryDirectory(prefix="voxmind_local_tts_")
        temp_path = Path(temp_dir.name)
        source_path = temp_path / "speech.aiff"
        wav_path = temp_path / "speech.wav"
        try:
            self._run_say_file(text, source_path)
            if self.cancelled:
                raise SpeechCancelled("speech synthesis cancelled")
            self._convert_to_wav(source_path, wav_path)
            if self.cancelled:
                raise SpeechCancelled("speech synthesis cancelled")
            return SynthesizedSpeech(wav_path=wav_path, source_path=source_path, _temp_dir=temp_dir)
        except BaseException:
            temp_dir.cleanup()
            raise

    async def audio_frames_from_text(self, text: str) -> AsyncIterable[object]:
        """Yield LiveKit audio frames for synthesized local TTS audio."""

        speech = await asyncio.to_thread(self.synthesize_to_wav, text)
        try:
            from livekit.agents.utils.audio import audio_frames_from_file

            async for frame in audio_frames_from_file(
                str(speech.wav_path),
                sample_rate=self.sample_rate,
                num_channels=1,
            ):
                if self.cancelled:
                    break
                yield frame
        finally:
            speech.cleanup()

    def start_direct(self, text: str) -> subprocess.Popen[str]:
        """Start speaking through the Mac speaker, useful as a last-resort fallback."""

        self._cancel_requested.clear()
        process = subprocess.Popen(
            self.build_say_direct_command(text),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._set_active_process(process)
        return process

    def speak_direct(self, text: str) -> int:
        process = self.start_direct(text)
        try:
            return process.wait()
        finally:
            self._clear_active_process(process)

    def cancel(self) -> bool:
        """Terminate active local speech generation/playback, if any."""

        self._cancel_requested.set()
        with self._lock:
            process = self._active_process
        if not process or process.poll() is not None:
            return False
        process.terminate()
        try:
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1.0)
        return True

    def _run_say_file(self, text: str, output_path: Path) -> None:
        process = subprocess.Popen(
            self.build_say_file_command(text, output_path),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._set_active_process(process)
        try:
            _, stderr = process.communicate()
        finally:
            self._clear_active_process(process)
        if process.returncode != 0:
            if self.cancelled:
                raise SpeechCancelled("speech synthesis cancelled")
            raise RuntimeError(stderr.strip() or "macOS say failed")

    def _convert_to_wav(self, source_path: Path, wav_path: Path) -> None:
        command = [
            self.ffmpeg_path,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-ac",
            "1",
            "-ar",
            str(self.sample_rate),
            "-acodec",
            "pcm_s16le",
            str(wav_path),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "ffmpeg failed while converting TTS audio")

    def _set_active_process(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._active_process = process

    def _clear_active_process(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            if self._active_process is process:
                self._active_process = None


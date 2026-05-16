#!/usr/bin/env python3
"""Local Apple Silicon speech-to-text adapter for the realtime demo."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


DEFAULT_LOCAL_STT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_LOCAL_STT_LANGUAGE = "zh"

Transcriber = Callable[[Path, str, str], Any]


@dataclass(frozen=True)
class AudioChunk:
    """One chunk of signed 16-bit PCM audio from LiveKit."""

    pcm16: bytes
    sample_rate: int
    num_channels: int
    samples_per_channel: int

    @classmethod
    def from_frame(cls, frame: Any) -> "AudioChunk":
        raw = frame_pcm16_bytes(frame)
        sample_rate = int(getattr(frame, "sample_rate", 48000) or 48000)
        num_channels = int(getattr(frame, "num_channels", 1) or 1)
        samples = getattr(frame, "samples_per_channel", None)
        if samples is None:
            samples = len(raw) // max(num_channels * 2, 1)
        return cls(
            pcm16=raw,
            sample_rate=sample_rate,
            num_channels=num_channels,
            samples_per_channel=int(samples),
        )


def frame_pcm16_bytes(frame: Any) -> bytes:
    """Extract raw little-endian int16 PCM from a LiveKit-like audio frame."""

    data = getattr(frame, "data", frame)
    if callable(data):
        data = data()
    view = memoryview(data)
    if view.format != "B":
        view = view.cast("B")
    return view.tobytes()


def chunks_from_frames(frames: Iterable[Any]) -> list[AudioChunk]:
    return [AudioChunk.from_frame(frame) for frame in frames]


def chunks_from_livekit_buffer(buffer: Any) -> list[AudioChunk]:
    """Accept the common LiveKit AudioBuffer shapes used by offline STT."""

    if buffer is None:
        return []
    if isinstance(buffer, AudioChunk):
        return [buffer]
    if isinstance(buffer, Sequence) and not isinstance(buffer, (bytes, bytearray, memoryview)):
        return chunks_from_frames(buffer)
    frames = getattr(buffer, "frames", None)
    if frames is not None:
        return chunks_from_frames(frames)
    return [AudioChunk.from_frame(buffer)]


def write_chunks_wav(chunks: Sequence[AudioChunk], output_path: str | Path) -> Path:
    """Write PCM chunks to a WAV file using the first chunk's audio format."""

    if not chunks:
        raise ValueError("cannot write an empty audio buffer")
    path = Path(output_path)
    first = chunks[0]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(first.num_channels)
        wav.setsampwidth(2)
        wav.setframerate(first.sample_rate)
        for chunk in chunks:
            wav.writeframes(chunk.pcm16)
    return path


def resample_wav(
    input_path: str | Path,
    output_path: str | Path,
    *,
    sample_rate: int = 16000,
    ffmpeg_path: str | None = None,
) -> Path:
    """Convert audio to 16 kHz mono PCM WAV for Whisper."""

    ffmpeg = ffmpeg_path or shutil.which("ffmpeg") or "ffmpeg"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        str(output_path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "ffmpeg failed while resampling audio")
    return Path(output_path)


class LocalTurnBuffer:
    """Small helper that buffers one active speech turn."""

    def __init__(self) -> None:
        self._chunks: list[AudioChunk] = []
        self.speech_active = False

    def start(self) -> None:
        self._chunks = []
        self.speech_active = True

    def append_frame(self, frame: Any) -> None:
        if not self.speech_active:
            self.start()
        self._chunks.append(AudioChunk.from_frame(frame))

    def finish(self) -> list[AudioChunk]:
        chunks = self._chunks
        self._chunks = []
        self.speech_active = False
        return chunks

    def clear(self) -> None:
        self._chunks = []
        self.speech_active = False


class LocalWhisperSTT:
    """Batch local STT using mlx-whisper."""

    def __init__(
        self,
        *,
        model: str | None = None,
        language: str | None = None,
        transcriber: Transcriber | None = None,
        ffmpeg_path: str | None = None,
    ) -> None:
        self.model = model or os.getenv("LOCAL_STT_MODEL", DEFAULT_LOCAL_STT_MODEL)
        self.language = language or os.getenv("LOCAL_STT_LANGUAGE", DEFAULT_LOCAL_STT_LANGUAGE)
        self.transcriber = transcriber
        self.ffmpeg_path = ffmpeg_path

    async def transcribe_chunks_async(self, chunks: Sequence[AudioChunk]) -> str:
        return await asyncio.to_thread(self.transcribe_chunks, chunks)

    def transcribe_chunks(self, chunks: Sequence[AudioChunk]) -> str:
        if not chunks or not any(chunk.pcm16 for chunk in chunks):
            return ""
        with tempfile.TemporaryDirectory(prefix="voxmind_local_stt_") as temp_dir:
            temp_path = Path(temp_dir)
            raw_wav = write_chunks_wav(chunks, temp_path / "input.wav")
            whisper_wav = resample_wav(
                raw_wav,
                temp_path / "input_16k_mono.wav",
                sample_rate=16000,
                ffmpeg_path=self.ffmpeg_path,
            )
            if self.transcriber:
                result = self.transcriber(whisper_wav, self.model, self.language)
            else:
                result = self._transcribe_with_mlx(whisper_wav)
            return self._extract_text(result)

    def _transcribe_with_mlx(self, audio_path: Path) -> Any:
        try:
            import mlx_whisper
        except ImportError as exc:
            raise RuntimeError(
                "mlx-whisper is not installed. Install demo/realtime_livekit/requirements.txt "
                "to enable local STT."
            ) from exc

        kwargs = {"path_or_hf_repo": self.model}
        if self.language:
            kwargs["language"] = self.language
        try:
            return mlx_whisper.transcribe(str(audio_path), **kwargs)
        except TypeError:
            return mlx_whisper.transcribe(str(audio_path), path_or_hf_repo=self.model)

    @staticmethod
    def _extract_text(result: Any) -> str:
        if isinstance(result, dict):
            return str(result.get("text") or "").strip()
        text = getattr(result, "text", None)
        if text is not None:
            return str(text).strip()
        return str(result or "").strip()


#!/usr/bin/env python3
"""Small streaming VAD helpers for the local realtime demo."""

from __future__ import annotations

import array
import math
from collections import deque
from dataclasses import dataclass

from demo.realtime_livekit.local_stt import AudioChunk


@dataclass(frozen=True)
class StreamingVadConfig:
    sample_rate: int = 48000
    rms_threshold: float = 1100.0
    active_rms_threshold: float = 520.0
    end_silence_ms: float = 750.0
    min_speech_ms: float = 260.0
    min_start_ms: float = 140.0
    pre_speech_ms: float = 240.0
    cooldown_ms: float = 220.0
    noise_floor_alpha: float = 0.02
    start_noise_multiplier: float = 6.0
    active_noise_multiplier: float = 3.0


@dataclass(frozen=True)
class StreamingVadResult:
    rms: float
    voiced: bool
    speech_started: bool = False
    turn_ready: bool = False
    turn_chunks: tuple[AudioChunk, ...] = ()


def pcm16_rms(pcm16: bytes) -> float:
    if not pcm16:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm16)
    if not samples:
        return 0.0
    return math.sqrt(sum(float(sample) * float(sample) for sample in samples) / len(samples))


class StreamingTurnAccumulator:
    """RMS VAD with hysteresis, debounce, and silence-based turn end."""

    def __init__(self, config: StreamingVadConfig | None = None) -> None:
        self.config = config or StreamingVadConfig()
        self.active = False
        self._chunks: list[AudioChunk] = []
        self._pre_chunks: deque[AudioChunk] = deque()
        self._pre_ms = 0.0
        self._candidate_chunks: list[AudioChunk] = []
        self._candidate_voiced_ms = 0.0
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._cooldown_ms_left = 0.0
        self._noise_floor = 0.0

    def push_pcm16(self, pcm16: bytes, *, sample_rate: int, samples_per_channel: int) -> StreamingVadResult:
        chunk = AudioChunk(
            pcm16=pcm16,
            sample_rate=sample_rate,
            num_channels=1,
            samples_per_channel=samples_per_channel,
        )
        duration_ms = (samples_per_channel / max(sample_rate, 1)) * 1000.0
        rms = pcm16_rms(pcm16)
        start_threshold = self._start_threshold()
        active_threshold = self._active_threshold()

        if self._cooldown_ms_left > 0 and not self.active:
            self._cooldown_ms_left = max(0.0, self._cooldown_ms_left - duration_ms)
            self._append_pre_chunk(chunk, duration_ms)
            self._update_noise_floor(rms)
            return StreamingVadResult(rms=rms, voiced=False)

        if not self.active:
            self._append_pre_chunk(chunk, duration_ms)
            if rms >= start_threshold:
                if not self._candidate_chunks:
                    self._candidate_chunks = list(self._pre_chunks)
                    self._candidate_voiced_ms = 0.0
                self._candidate_chunks.append(chunk)
                self._candidate_voiced_ms += duration_ms
                if self._candidate_voiced_ms >= self.config.min_start_ms:
                    self.active = True
                    self._chunks = list(self._candidate_chunks)
                    self._pre_chunks.clear()
                    self._candidate_chunks = []
                    self._pre_ms = 0.0
                    self._speech_ms = self._candidate_voiced_ms
                    self._candidate_voiced_ms = 0.0
                    self._silence_ms = 0.0
                    return StreamingVadResult(rms=rms, voiced=True, speech_started=True)
                return StreamingVadResult(rms=rms, voiced=True)

            self._candidate_chunks = []
            self._candidate_voiced_ms = 0.0
            self._update_noise_floor(rms)
            return StreamingVadResult(rms=rms, voiced=False)

        voiced = rms >= active_threshold
        if voiced:
            self._chunks.append(chunk)
            self._speech_ms += duration_ms
            self._silence_ms = 0.0
            return StreamingVadResult(rms=rms, voiced=True)

        self._chunks.append(chunk)
        self._silence_ms += duration_ms
        if self._silence_ms < self.config.end_silence_ms:
            return StreamingVadResult(rms=rms, voiced=False)

        chunks = tuple(self._chunks)
        had_enough_speech = self._speech_ms >= self.config.min_speech_ms
        noise_floor = self._noise_floor
        self.reset()
        self._noise_floor = noise_floor
        self._cooldown_ms_left = self.config.cooldown_ms
        if not had_enough_speech:
            return StreamingVadResult(rms=rms, voiced=False)
        return StreamingVadResult(rms=rms, voiced=False, turn_ready=True, turn_chunks=chunks)

    def reset(self) -> None:
        self.active = False
        self._chunks = []
        self._pre_chunks.clear()
        self._pre_ms = 0.0
        self._candidate_chunks = []
        self._candidate_voiced_ms = 0.0
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._cooldown_ms_left = 0.0
        self._noise_floor = 0.0

    def _append_pre_chunk(self, chunk: AudioChunk, duration_ms: float) -> None:
        self._pre_chunks.append(chunk)
        self._pre_ms += duration_ms
        while self._pre_ms > self.config.pre_speech_ms and self._pre_chunks:
            removed = self._pre_chunks.popleft()
            self._pre_ms -= (removed.samples_per_channel / max(removed.sample_rate, 1)) * 1000.0

    def _update_noise_floor(self, rms: float) -> None:
        if self._noise_floor <= 0:
            self._noise_floor = rms
            return
        alpha = min(max(self.config.noise_floor_alpha, 0.0), 1.0)
        self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms

    def _start_threshold(self) -> float:
        adaptive = self._noise_floor * self.config.start_noise_multiplier + 180.0
        return max(self.config.rms_threshold, adaptive)

    def _active_threshold(self) -> float:
        adaptive = self._noise_floor * self.config.active_noise_multiplier + 120.0
        return max(self.config.active_rms_threshold, adaptive)

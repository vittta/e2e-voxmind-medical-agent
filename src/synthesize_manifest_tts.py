#!/usr/bin/env python3
"""Synthesize WAV audio for fixtures in a manifest."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

from .common import ROOT, RUNS


MACOS_VOICES = [
    "Tingting",
    "Meijia",
    "Sinji",
    "Eddy (中文（中国大陆）)",
    "Grandma (中文（中国大陆）)",
    "Grandpa (中文（中国大陆）)",
]

EDGE_VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
]


def add_white_noise(path: Path, noise_level: float) -> None:
    rng = random.Random(path.name)
    with wave.open(str(path), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(reader.getnframes())
    if params.sampwidth != 2 or not frames:
        return
    samples = list(struct.unpack("<" + "h" * (len(frames) // 2), frames))
    amplitude = int(32767 * noise_level)
    noisy = []
    for sample in samples:
        value = sample + rng.randint(-amplitude, amplitude)
        noisy.append(max(-32768, min(32767, value)))
    with wave.open(str(path), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(struct.pack("<" + "h" * len(noisy), *noisy))


def synthesize_macos(text: str, out_path: Path, *, voice: str, rate: int, force: bool) -> bool:
    if out_path.exists() and not force:
        return False
    if not shutil.which("say") or not shutil.which("afconvert"):
        raise RuntimeError("macOS backend requires say and afconvert")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(tmp), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(tmp), str(out_path)], check=True)
    tmp.unlink(missing_ok=True)
    return True


def synthesize_edge(text: str, out_path: Path, *, voice: str, rate: int, force: bool) -> bool:
    if out_path.exists() and not force:
        return False
    if not shutil.which("ffmpeg"):
        raise RuntimeError("edge backend requires ffmpeg for wav conversion")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp3 = out_path.with_suffix(".mp3")
    edge_rate = f"{rate:+d}%"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "edge_tts",
            "--voice",
            voice,
            f"--rate={edge_rate}",
            "--text",
            text,
            "--write-media",
            str(tmp_mp3),
        ],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(tmp_mp3), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out_path)],
        check=True,
    )
    tmp_mp3.unlink(missing_ok=True)
    return True


def synthesize_fixture(item: dict[str, Any], *, backend: str, index: int, force: bool) -> bool:
    text = str(item.get("runtime_transcript") or item.get("debug_transcript") or "")
    out_path = ROOT / str(item["audio_path"])
    noise_level = float(item.get("noise_level", 0.0) or 0.0)
    if backend == "macos":
        voice = str(item.get("voice") or MACOS_VOICES[index % len(MACOS_VOICES)])
        rate = int(item.get("rate") or 190)
        generated = synthesize_macos(text, out_path, voice=voice, rate=rate, force=force)
    elif backend == "edge":
        voice = str(item.get("server_tts_voice") or EDGE_VOICES[index % len(EDGE_VOICES)])
        rate = int(item.get("server_tts_rate") or 0)
        generated = synthesize_edge(text, out_path, voice=voice, rate=rate, force=force)
    else:
        raise ValueError(f"unsupported backend: {backend}")
    if generated and noise_level > 0:
        add_white_noise(out_path, noise_level)
    return generated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=["macos", "edge"], required=True)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--result-out", type=Path, default=RUNS / "manifest_tts_synthesis.json")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    fixtures = list(manifest.get("fixtures") or [])
    if args.limit:
        fixtures = fixtures[: args.limit]

    generated = 0
    reused = 0
    failures: list[dict[str, Any]] = []
    for index, item in enumerate(fixtures):
        item_generated = False
        last_error = ""
        attempts = max(1, args.retries)
        for attempt in range(attempts):
            try:
                if synthesize_fixture(item, backend=args.backend, index=index, force=args.force):
                    generated += 1
                else:
                    reused += 1
                item_generated = True
                break
            except Exception as exc:  # pragma: no cover - operational reporting
                last_error = repr(exc)
                if attempt + 1 < attempts:
                    time.sleep(args.retry_sleep)
        if not item_generated:
            failures.append({"fixture_id": item.get("fixture_id"), "error": last_error, "attempts": attempts})

    result = {
        "run_id": "manifest_tts_synthesis",
        "pass": not failures,
        "manifest": str(args.manifest),
        "backend": args.backend,
        "generated": generated,
        "reused": reused,
        "total": len(fixtures),
        "failures": failures,
    }
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

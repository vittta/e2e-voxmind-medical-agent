#!/usr/bin/env python3
"""Audit transcript disjointness between training and evaluation artifacts."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .common import RUNS


def norm_text(value: str) -> str:
    return re.sub(r"\s+", "", value.strip())


def transcripts_from_manifest(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [norm_text(str(item.get("runtime_transcript") or item.get("debug_transcript") or "")) for item in payload.get("fixtures", [])]


def transcripts_from_jsonl(path: Path) -> list[str]:
    texts: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for message in row.get("conversations", []):
            if message.get("role") == "user":
                texts.append(norm_text(str(message.get("content") or "")))
    return texts


def load_transcripts(path: Path) -> list[str]:
    if path.suffix == ".jsonl":
        return transcripts_from_jsonl(path)
    return transcripts_from_manifest(path)


def duplicate_items(values: list[str]) -> dict[str, int]:
    return {text: count for text, count in Counter(values).items() if text and count > 1}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, action="append", required=True)
    parser.add_argument("--eval", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, default=RUNS / "text_disjoint_audit.json")
    args = parser.parse_args()

    train_texts: list[str] = []
    eval_texts: list[str] = []
    for path in args.train:
        train_texts.extend(load_transcripts(path))
    for path in args.eval:
        eval_texts.extend(load_transcripts(path))

    train_set = {text for text in train_texts if text}
    eval_set = {text for text in eval_texts if text}
    overlap = sorted(train_set & eval_set)
    result = {
        "run_id": "text_disjoint_audit",
        "pass": not overlap,
        "train_sources": [str(path) for path in args.train],
        "eval_sources": [str(path) for path in args.eval],
        "train_count": len(train_texts),
        "eval_count": len(eval_texts),
        "train_unique": len(train_set),
        "eval_unique": len(eval_set),
        "train_duplicates": duplicate_items(train_texts),
        "eval_duplicates": duplicate_items(eval_texts),
        "overlap_count": len(overlap),
        "overlap": overlap[:100],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

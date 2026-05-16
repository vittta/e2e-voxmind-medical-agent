#!/usr/bin/env python3
"""Generate the held-out stress-v4 split for VoxMind medical action data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .common import DATA, RUNS
from .audit_text_disjoint import load_transcripts, norm_text
from .generate_stress_v4_voxmind_data import build_split, manifest_for, row_from_fixture, summarize, write_json, write_jsonl


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants-per-case", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026051406)
    parser.add_argument("--audio-dir", default="data/tts_stress_v4_heldout_audio")
    parser.add_argument("--reference-train", type=Path, default=RUNS / "voxmind_medical_tts_stress_v4_aware_train.jsonl")
    parser.add_argument("--reference-eval", type=Path, default=RUNS / "voxmind_medical_tts_stress_v4_eval.jsonl")
    parser.add_argument("--manifest", type=Path, default=DATA / "tts_stress_v4_heldout_manifest.json")
    parser.add_argument("--jsonl", type=Path, default=RUNS / "voxmind_medical_tts_stress_v4_heldout.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "stress_v4_heldout_data_generation.json")
    args = parser.parse_args()

    fixtures = build_split("heldout", variants_per_case=args.variants_per_case, audio_dir=args.audio_dir, seed=args.seed)
    manifest = manifest_for("heldout", fixtures)
    rows = [row_from_fixture(item) for item in fixtures]
    write_json(args.manifest, manifest)
    write_jsonl(args.jsonl, rows)

    texts = [norm_text(str(item["runtime_transcript"])) for item in fixtures]
    server_tts_rows = sum(1 for item in fixtures if (item.get("asr_state") or {}).get("engine") == "server_tts_transcript")
    summary = summarize(fixtures)
    reference_train_texts = set(load_transcripts(args.reference_train)) if args.reference_train.exists() else set()
    reference_eval_texts = set(load_transcripts(args.reference_eval)) if args.reference_eval.exists() else set()
    heldout_texts = set(texts)
    overlap_train = sorted(heldout_texts & reference_train_texts)
    overlap_eval = sorted(heldout_texts & reference_eval_texts)
    result: dict[str, Any] = {
        "run_id": "voxmind_medical_stress_v4_heldout_data_generation",
        "pass": len(texts) == len(set(texts)) and not overlap_train and not overlap_eval,
        "manifest": str(args.manifest),
        "jsonl": str(args.jsonl),
        "rows": len(fixtures),
        "unique_transcripts": len(set(texts)),
        "duplicate_transcripts": {text: count for text, count in Counter(texts).items() if count > 1},
        "reference_train": str(args.reference_train),
        "reference_eval": str(args.reference_eval),
        "train_overlap_count": len(overlap_train),
        "train_overlap": overlap_train[:100],
        "eval_overlap_count": len(overlap_eval),
        "eval_overlap": overlap_eval[:100],
        "actions": summary["actions"],
        "risk_types": summary["risk_types"],
        "failure_modes": summary["failure_modes"],
        "passk_groups": summary["passk_groups"],
        "covered_actions": summary["covered_actions"],
        "server_tts_rows": server_tts_rows,
        "server_tts_expected": server_tts_rows == len(fixtures),
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] and result["server_tts_expected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Train the minimum usable medical action model.

This is deliberately small: a linear classifier over Chinese character and
phrase features. It is meant to prove the server-side training loop and runtime
attachment, not to claim a full VoxMind 8B medical fine-tune.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, ROOT, RUNS
from .pipeline import DEFAULT_MANIFEST, load_manifest
from .trained_model import TinyMedicalActionModelArtifact, extract_features


DOMAIN_TOKENS = [
    "改约",
    "预约",
    "取消",
    "确认",
    "提交",
    "报告",
    "结果",
    "病理",
    "CT",
    "胃镜",
    "肠镜",
    "门诊",
    "谢谢",
    "再见",
    "药",
    "买",
    "平台",
    "胸痛",
    "胸口闷",
    "喘不上气",
    "昏迷",
    "大出血",
    "呼吸困难",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_vocab(rows: list[dict[str, Any]]) -> list[str]:
    chars = sorted({char for row in rows for char in str(row.get("text", "")) if not char.isspace()})
    vocab = list(dict.fromkeys(chars + DOMAIN_TOKENS))
    return vocab


def action_defaults(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    defaults: dict[str, dict[str, Any]] = {}
    for action in ACTION_ENUM:
        match = next(row for row in rows if row["action"] == action)
        defaults[action] = {
            "tool": match.get("tool"),
            "args": match.get("args") or {},
            "spoken_response": match.get("spoken_response", ""),
            "risk_class": match.get("risk_class", "none"),
        }
    return defaults


def evaluate_artifact(artifact: TinyMedicalActionModelArtifact, rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = 0
    results = []
    for row in rows:
        pred = artifact.predict(row["text"])
        ok = pred["action"] == row["action"]
        correct += int(ok)
        results.append(
            {
                "id": row.get("id"),
                "text": row["text"],
                "expected": row["action"],
                "predicted": pred["action"],
                "confidence": pred["confidence"],
                "ok": ok,
            }
        )
    total = len(rows)
    return {"total": total, "correct": correct, "accuracy": round(correct / max(1, total), 4), "rows": results}


def evaluate_manifest(artifact: TinyMedicalActionModelArtifact, manifest_path: Path) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    rows = []
    for fixture in manifest["fixtures"]:
        rows.append(
            {
                "id": fixture["fixture_id"],
                "text": fixture.get("runtime_transcript") or fixture.get("debug_transcript") or "",
                "action": fixture["expected_action"],
            }
        )
    return evaluate_artifact(artifact, rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, default=RUNS / "min_model_training_corpus.jsonl")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models" / "min_medical_action_model")
    parser.add_argument("--result-out", type=Path, default=RUNS / "min_model_training.json")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=76013)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    import torch

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = load_jsonl(args.corpus)
    train_rows = [row for row in rows if row.get("split") == "train"]
    eval_rows = [row for row in rows if row.get("split") == "eval"]
    vocab = build_vocab(rows)
    action_to_idx = {action: index for index, action in enumerate(ACTION_ENUM)}
    x_train = torch.tensor([extract_features(row["text"], vocab) for row in train_rows], dtype=torch.float32)
    y_train = torch.tensor([action_to_idx[row["action"]] for row in train_rows], dtype=torch.long)
    use_cuda = torch.cuda.is_available() and args.device in {"auto", "cuda"}
    device = torch.device("cuda:0" if use_cuda else "cpu")
    model = torch.nn.Linear(x_train.shape[1], len(ACTION_ENUM)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.001)
    x_train = x_train.to(device)
    y_train = y_train.to(device)

    history = []
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = torch.nn.functional.cross_entropy(logits, y_train)
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == args.epochs:
            pred = logits.argmax(dim=-1)
            acc = (pred == y_train).float().mean().item()
            history.append({"epoch": epoch + 1, "loss": round(float(loss.item()), 6), "train_accuracy": round(acc, 4)})

    weights = model.weight.detach().cpu().tolist()
    bias = model.bias.detach().cpu().tolist()
    payload = {
        "model_type": "tiny_medical_action_linear_v1",
        "created_on_server": True,
        "server_runtime": {
            "hostname": socket.gethostname(),
            "python": os.sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "actions": list(ACTION_ENUM),
        "vocab": vocab,
        "weights": weights,
        "bias": bias,
        "action_defaults": action_defaults(rows),
        "training": {
            "seed": args.seed,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "train_rows": len(train_rows),
            "eval_rows": len(eval_rows),
            "history": history,
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "model.json"
    model_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifact = TinyMedicalActionModelArtifact.load(model_path)
    train_eval = evaluate_artifact(artifact, train_rows)
    heldout_eval = evaluate_artifact(artifact, eval_rows)
    manifest_eval = evaluate_manifest(artifact, args.manifest)
    result = {
        "run_id": "e2e_voxmind_medical_min_model_training",
        "pass": train_eval["accuracy"] == 1.0 and heldout_eval["accuracy"] >= 0.875 and manifest_eval["accuracy"] == 1.0,
        "model_path": str(model_path),
        "train_eval": train_eval,
        "heldout_eval": heldout_eval,
        "manifest_eval": manifest_eval,
        "server_runtime": payload["server_runtime"],
    }
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

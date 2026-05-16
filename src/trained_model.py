#!/usr/bin/env python3
"""Runtime loader for the minimum trained medical action model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, compact


def extract_features(text: str, vocab: list[str]) -> list[float]:
    value = compact(text)
    chars = set(value)
    features = []
    for token in vocab:
        if len(token) == 1:
            features.append(1.0 if token in chars else 0.0)
        else:
            features.append(1.0 if token in value else 0.0)
    return features


def softmax(values: list[float]) -> list[float]:
    if not values:
        return []
    maximum = max(values)
    exps = [math.exp(value - maximum) for value in values]
    total = sum(exps) or 1.0
    return [value / total for value in exps]


class TinyMedicalActionModelArtifact:
    """Pure-Python inference for the server-trained linear action model."""

    def __init__(self, path: Path, payload: dict[str, Any]):
        self.path = path
        self.payload = payload
        self.actions = payload["actions"]
        self.vocab = payload["vocab"]
        self.weights = payload["weights"]
        self.bias = payload["bias"]
        self.defaults = payload["action_defaults"]

    @classmethod
    def load(cls, path: Path) -> "TinyMedicalActionModelArtifact":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("model_type") != "tiny_medical_action_linear_v1":
            raise ValueError(f"{path}: unexpected model_type {payload.get('model_type')!r}")
        if tuple(payload.get("actions", [])) != ACTION_ENUM:
            raise ValueError(f"{path}: action enum mismatch")
        return cls(path, payload)

    def predict(self, text: str) -> dict[str, Any]:
        features = extract_features(text, self.vocab)
        logits: list[float] = []
        for action_index in range(len(self.actions)):
            row = self.weights[action_index]
            logits.append(float(self.bias[action_index]) + sum(float(weight) * feat for weight, feat in zip(row, features)))
        probs = softmax(logits)
        best_index = max(range(len(probs)), key=probs.__getitem__)
        action = self.actions[best_index]
        default = self.defaults.get(action, {})
        return {
            "action": action,
            "tool": default.get("tool"),
            "args": default.get("args") or {},
            "confidence": round(probs[best_index], 4),
            "scores": {self.actions[index]: round(probs[index], 4) for index in range(len(self.actions))},
            "spoken_response": default.get("spoken_response", ""),
        }

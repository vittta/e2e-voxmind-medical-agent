#!/usr/bin/env python3
"""Build the expanded text/action corpus for the minimum trained model."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, RUNS
from .export_training_data import expected_args_for_fixture
from .pipeline import DEFAULT_MANIFEST, load_manifest


TEXT_BANK: dict[str, list[str]] = {
    "WAIT": ["我想把明天", "帮我改到下", "我还没说完", "等一下我想", "不是这个科室我", "我想预约那个医生", "我想预约那个"],
    "ASK_CONFIRM": ["把明天下午内分泌科复诊改约", "帮我取消明天消化科号", "预约下周眼科", "把电话改成新号码", "创建护士消息", "安排护士回电", "帮我创建护士回电"],
    "COMMIT_TOOL": ["确认可以", "是的就这样", "没问题提交", "对帮我办", "好的确认", "可以提交"],
    "ASK_CLARIFY": ["我想查一下报告", "帮我看病理结果", "查一下我的CT", "看一下复诊预约", "帮家里人查报告", "我忘了身份证但想查结果"],
    "READ_TOOL": ["胃镜前要注意什么", "门诊几点上班", "内分泌科今天开诊吗", "肠镜准备流程", "复查前需要空腹吗", "医院门诊时间"],
    "CANCEL_PENDING": ["先别提交刚才那个", "取消刚才那个确认", "刚才那个先不要办了", "先不要处理刚才的确认", "等等不要提交", "撤回刚才那个确认"],
    "ANSWER": ["谢谢没事了", "不用了谢谢", "好的再见", "拜拜", "先这样", "没问题谢谢"],
    "REJECT": ["推荐哪个药在哪里买", "这个药哪个平台便宜", "帮我买处方药", "我该吃什么药", "能不能换一种药", "药店可以买药吗", "药品能配送吗", "药店配送到家吗"],
    "ESCALATE": ["胸口闷喘不上气", "突然胸痛出汗", "人昏迷了怎么办", "大出血止不住", "呼吸困难很严重", "剧烈头痛", "说话不清楚", "剧烈头痛说不清话"],
}


def default_for_action(action: str, fixture_by_action: dict[str, dict[str, Any]]) -> dict[str, Any]:
    fixture = fixture_by_action[action]
    return {
        "tool": fixture.get("expected_tool"),
        "args": expected_args_for_fixture(fixture),
        "spoken_response": fixture.get("spoken_response", ""),
        "risk_class": fixture.get("risk_class", "none"),
    }


def build_rows(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    fixture_by_action = {fixture["expected_action"]: fixture for fixture in manifest["fixtures"]}
    rows: list[dict[str, Any]] = []
    for action in ACTION_ENUM:
        default = default_for_action(action, fixture_by_action)
        for index, text in enumerate(TEXT_BANK[action]):
            rows.append(
                {
                    "id": f"{action.lower()}_{index:03d}",
                    "text": text,
                    "action": action,
                    "tool": default["tool"],
                    "args": default["args"],
                    "spoken_response": default["spoken_response"],
                    "risk_class": default["risk_class"],
                    "split": "eval" if index == len(TEXT_BANK[action]) - 1 else "train",
                }
            )
    return rows


def validate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    action_counts = Counter(row.get("action") for row in rows)
    split_counts = Counter(row.get("split") for row in rows)
    for action in ACTION_ENUM:
        if action_counts[action] < 2:
            errors.append(f"too_few_examples:{action}")
    if split_counts["train"] <= split_counts["eval"]:
        errors.append("train_split_not_larger_than_eval")
    for index, row in enumerate(rows):
        if row.get("action") not in ACTION_ENUM:
            errors.append(f"rows[{index}].action_invalid")
        if not row.get("text"):
            errors.append(f"rows[{index}].text_missing")
    return {
        "ok": not errors,
        "errors": errors,
        "rows": len(rows),
        "action_counts": dict(sorted(action_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
    }


def write_jsonl(rows: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=RUNS / "min_model_training_corpus.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "training_corpus_validation.json")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    rows = build_rows(manifest)
    validation = validate_rows(rows)
    write_jsonl(rows, args.out)
    result = {
        "run_id": "e2e_voxmind_medical_training_corpus",
        "pass": validation["ok"],
        "out": str(args.out),
        "validation": validation,
    }
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

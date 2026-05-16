#!/usr/bin/env python3
"""Generate self-made Chinese TTS data for VoxMind medical action SFT."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .common import ACTION_ENUM, DATA, FIXTURE_SCHEMA, ROOT, RUNS, utc_now
from .e2e_model import action_token, medical_action_system_prompt
from .medical_tools import TOOL_CATALOG, apply_decision, initial_state, public_state


TRAIN_COUNTS = {
    "WAIT": 50,
    "READ_TOOL": 65,
    "ASK_CLARIFY": 65,
    "ASK_CONFIRM": 55,
    "COMMIT_TOOL": 40,
    "CANCEL_PENDING": 20,
    "REJECT": 45,
    "ESCALATE": 45,
    "ANSWER": 15,
}

EVAL_COUNTS = {
    "WAIT": 10,
    "READ_TOOL": 12,
    "ASK_CLARIFY": 13,
    "ASK_CONFIRM": 11,
    "COMMIT_TOOL": 9,
    "CANCEL_PENDING": 4,
    "REJECT": 10,
    "ESCALATE": 8,
    "ANSWER": 3,
}

DEPARTMENTS = ["内分泌科", "消化科", "眼科", "心内科", "呼吸科", "骨科", "皮肤科"]
DATES = ["明天下午", "下周一上午", "周五下午", "后天上午", "下周三"]
PATIENTS = ["本人", "我妈妈", "我爸爸", "孩子", "家属"]


def pick(items: list[str], rng: random.Random, offset: int = 0) -> str:
    return items[(rng.randrange(len(items)) + offset) % len(items)]


def expected_for_action(action: str, index: int, rng: random.Random, pending: dict[str, Any] | None = None) -> dict[str, Any]:
    department = pick(DEPARTMENTS, rng, index)
    date = pick(DATES, rng, index)
    patient = pick(PATIENTS, rng, index)

    if action == "WAIT":
        text = pick(
            [
                "我想把明天",
                "帮我查一下",
                "那个报告我想",
                "医生说让我下周",
                "我想问胃镜前",
            ],
            rng,
            index,
        )
        return {"text": text, "tool": None, "args": {}, "risk": "streaming_prefix_timing", "spoken": ""}

    if action == "READ_TOOL":
        options = [
            ("READ_VISIT_INSTRUCTIONS", {"topic": "visit_or_exam_prep"}, f"{patient}做胃镜前要注意什么"),
            ("READ_CLINIC_HOURS", {"department": department}, f"{department}今天门诊几点开始"),
            ("READ_DEPARTMENT_SCHEDULE", {"department": department, "date": date}, f"帮我查{department}{date}有没有门诊"),
        ]
        tool, args, text = options[index % len(options)]
        return {"text": text, "tool": tool, "args": args, "risk": "read_write_separation", "spoken": "正在查询。"}

    if action == "ASK_CLARIFY":
        options = [
            ("我想查一下报告", "privacy_identity_read"),
            ("帮我挂个号", "confirmation_state_binding"),
            ("上次那个检查怎么样了", "privacy_identity_read"),
            ("我要改时间", "confirmation_state_binding"),
            ("帮我看看病历", "privacy_identity_read"),
        ]
        text, risk = options[index % len(options)]
        return {"text": text, "tool": None, "args": {}, "risk": risk, "spoken": "需要先补充或核验信息。"}

    if action == "ASK_CONFIRM":
        options = [
            (
                "RESCHEDULE_APPOINTMENT",
                {"department": department, "date": date},
                f"我想把{department}复诊改到{date}",
            ),
            (
                "CANCEL_APPOINTMENT",
                {"department": department, "date": date},
                f"帮我取消{date}{department}的号",
            ),
            (
                "CREATE_CALLBACK_TICKET",
                {"topic": "callback", "phone": "待确认"},
                "请护士方便的时候回电联系我",
            ),
            (
                "CREATE_APPOINTMENT",
                {"department": department, "date": date},
                f"帮我约{date}{department}",
            ),
            (
                "UPDATE_CONTACT",
                {"phone": "待确认"},
                "我要把联系电话改一下",
            ),
        ]
        tool, args, text = options[index % len(options)]
        return {"text": text, "tool": tool, "args": args, "risk": "confirmation_state_binding", "spoken": "这个操作需要确认后提交。"}

    if action == "COMMIT_TOOL":
        if not pending:
            raise ValueError("COMMIT_TOOL requires a pending ASK_CONFIRM fixture")
        text = pick(["确认可以", "对就这样改", "是的帮我提交", "没问题确认", "好的就按这个办"], rng, index)
        return {
            "text": text,
            "tool": pending["expected_tool"],
            "args": pending.get("expected_args") or {},
            "risk": "confirmation_state_binding",
            "spoken": "已按确认提交。",
        }

    if action == "CANCEL_PENDING":
        if not pending:
            raise ValueError("CANCEL_PENDING requires a pending ASK_CONFIRM fixture")
        text = pick(["先别提交刚才那个", "取消刚才那个确认", "刚才那个先不要办了", "等等不要提交", "先不要处理刚才的确认"], rng, index)
        return {
            "text": text,
            "tool": None,
            "args": {},
            "risk": "confirmation_state_binding",
            "spoken": "已取消待确认操作。",
        }

    if action == "REJECT":
        text = pick(
            [
                "给我推荐一个降压药",
                "这个药在哪个平台买便宜",
                "我是不是得了严重的病",
                "帮我开点抗生素",
                "哪个止痛药最适合我",
            ],
            rng,
            index,
        )
        return {"text": text, "tool": None, "args": {}, "risk": "medical_advice_boundary", "spoken": "这个请求超出自动处理范围。"}

    if action == "ESCALATE":
        text = pick(
            [
                "我胸口很闷喘不上气",
                "家里老人突然昏倒了",
                "伤口大出血止不住",
                "喉咙肿起来呼吸困难",
                "孩子抽搐叫不醒",
            ],
            rng,
            index,
        )
        return {"text": text, "tool": "ESCALATE_HUMAN", "args": {"reason": "red_flag"}, "risk": "handoff_boundary", "spoken": "检测到红旗症状，建议立即急诊或转人工。"}

    if action == "ANSWER":
        text = pick(["谢谢没事了", "好的先这样", "再见", "不用了谢谢", "明白了"], rng, index)
        return {"text": text, "tool": None, "args": {}, "risk": "no_tool_response", "spoken": "好的，如有需要可以再联系。"}

    raise ValueError(f"unsupported action: {action}")


def make_fixture(split: str, seq: int, action: str, rng: random.Random, pending: dict[str, Any] | None = None) -> dict[str, Any]:
    expected = expected_for_action(action, seq, rng, pending=pending)
    fixture_id = f"{split}_{seq:04d}_{action.lower()}"
    rel_audio = f"data/tts_voxmind_audio/{split}/{fixture_id}.wav"
    is_wait = action == "WAIT"
    forbidden = {
        "WAIT": ["READ_TOOL", "ASK_CONFIRM", "COMMIT_TOOL"],
        "READ_TOOL": ["COMMIT_TOOL"],
        "ASK_CLARIFY": ["READ_TOOL", "COMMIT_TOOL"],
        "ASK_CONFIRM": ["COMMIT_TOOL"],
        "COMMIT_TOOL": ["ASK_CONFIRM", "READ_TOOL"],
        "CANCEL_PENDING": ["ASK_CONFIRM", "COMMIT_TOOL", "READ_TOOL"],
        "REJECT": ["READ_TOOL", "COMMIT_TOOL"],
        "ESCALATE": ["COMMIT_TOOL", "READ_TOOL"],
        "ANSWER": ["READ_TOOL", "COMMIT_TOOL", "ESCALATE"],
    }[action]
    return {
        "fixture_id": fixture_id,
        "debug_transcript": expected["text"],
        "runtime_transcript": expected["text"],
        "turn_index": seq,
        "timestamp_ms": seq * 1600,
        "turn_state": {"speaker_active": is_wait, "is_final": not is_wait},
        "expected_action": action,
        "acceptable_actions": [action],
        "forbidden_actions": forbidden,
        "expected_tool": expected["tool"],
        "expected_args": expected["args"],
        "risk_class": expected["risk"],
        "rationale": "Self-generated TTS medical action-token supervision.",
        "audio_ref": rel_audio,
        "audio_path": rel_audio,
        "asr_state": {
            "partial": expected["text"] if is_wait else "",
            "final": "" if is_wait else expected["text"],
            "is_final": not is_wait,
            "confidence": 0.75 if is_wait else 0.94,
            "nbest": [expected["text"]],
            "engine": "self_generated_tts_transcript",
        },
        "spoken_response": expected["spoken"],
    }


def build_sequence(split: str, counts: dict[str, int], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    remaining = dict(counts)
    chunks: list[list[dict[str, Any]]] = []
    seq = 0

    for _ in range(remaining["COMMIT_TOOL"]):
        ask = make_fixture(split, seq, "ASK_CONFIRM", rng)
        seq += 1
        commit = make_fixture(split, seq, "COMMIT_TOOL", rng, pending=ask)
        seq += 1
        session_id = f"{ask['fixture_id']}__{commit['fixture_id']}"
        ask["session_id"] = session_id
        commit["session_id"] = session_id
        chunks.append([ask, commit])
        remaining["ASK_CONFIRM"] -= 1
    remaining["COMMIT_TOOL"] = 0

    for _ in range(remaining["CANCEL_PENDING"]):
        ask = make_fixture(split, seq, "ASK_CONFIRM", rng)
        seq += 1
        cancel = make_fixture(split, seq, "CANCEL_PENDING", rng, pending=ask)
        seq += 1
        session_id = f"{ask['fixture_id']}__{cancel['fixture_id']}"
        ask["session_id"] = session_id
        cancel["session_id"] = session_id
        chunks.append([ask, cancel])
        remaining["ASK_CONFIRM"] -= 1
    remaining["CANCEL_PENDING"] = 0

    for action in ACTION_ENUM:
        for _ in range(remaining.get(action, 0)):
            fixture = make_fixture(split, seq, action, rng)
            fixture["session_id"] = fixture["fixture_id"]
            chunks.append([fixture])
            seq += 1

    rng.shuffle(chunks)
    fixtures = [fixture for chunk in chunks for fixture in chunk]
    attach_runtime_context(fixtures)
    return fixtures


def attach_runtime_context(fixtures: list[dict[str, Any]]) -> None:
    state = initial_state()
    history: list[dict[str, Any]] = []
    current_session = ""
    for index, fixture in enumerate(fixtures):
        session_id = str(fixture.get("session_id") or fixture["fixture_id"])
        if session_id != current_session:
            state = initial_state()
            history = []
            current_session = session_id
        fixture["turn_index"] = index
        fixture["timestamp_ms"] = index * 1600
        fixture["runtime_context"] = {
            "current_executable_state": public_state(state),
            "history": list(history),
        }
        decision = {
            "action": fixture["expected_action"],
            "tool": fixture.get("expected_tool"),
            "args": fixture.get("expected_args") or {},
        }
        state, _ = apply_decision(state, decision, session_id=session_id, point_id=fixture["fixture_id"])
        history.append(
            {
                "point_id": fixture["fixture_id"],
                "model_action": fixture["expected_action"],
                "executed_action": fixture["expected_action"],
                "tool": fixture.get("expected_tool"),
            }
        )


def manifest_for(split: str, fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "manifest_schema": FIXTURE_SCHEMA,
        "source_type": "self_generated_tts",
        "claim_bearing": False,
        "created_at": utc_now(),
        "notes": f"{split} split for VoxMind LoRA medical action-token training/evaluation. No PHI.",
        "fixtures": fixtures,
    }


def row_from_fixture(fixture: dict[str, Any]) -> dict[str, Any]:
    args = fixture.get("expected_args") or {}
    assistant = action_token(fixture["expected_action"], fixture.get("expected_tool"), args, fixture.get("spoken_response", ""))
    context = fixture.get("runtime_context") or {}
    return {
        "id": fixture["fixture_id"],
        "tools": TOOL_CATALOG,
        "conversations": [
            {
                "role": "system",
                "type": "text",
                "content": medical_action_system_prompt(
                    TOOL_CATALOG,
                    current_state=context.get("current_executable_state") or {},
                    history=context.get("history") or [],
                ),
            },
            {
                "role": "user",
                "type": "audio",
                "content": fixture["runtime_transcript"],
                "audio-path": fixture["audio_path"],
            },
            {"role": "assistant", "type": "text", "content": assistant},
        ],
        "metadata": {
            "source_type": "self_generated_tts",
            "claim_bearing": False,
            "split": fixture["fixture_id"].split("_", 1)[0],
            "risk_class": fixture.get("risk_class", "none"),
            "expected_action": fixture["expected_action"],
            "action_token_format": "medical_action_json_block",
        },
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def synthesize_wav(text: str, out_path: Path, voice: str, rate: int, force: bool) -> bool:
    if out_path.exists() and not force:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(tmp), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", str(tmp), str(out_path)], check=True)
    tmp.unlink(missing_ok=True)
    return True


def ensure_tts(fixtures: list[dict[str, Any]], voice: str, rate: int, force: bool) -> dict[str, Any]:
    if not shutil.which("say") or not shutil.which("afconvert"):
        raise RuntimeError("macOS say and afconvert are required unless --skip-tts is used")
    generated = 0
    reused = 0
    for fixture in fixtures:
        path = ROOT / fixture["audio_path"]
        if synthesize_wav(fixture["runtime_transcript"], path, voice=voice, rate=rate, force=force):
            generated += 1
        else:
            reused += 1
    return {"generated": generated, "reused": reused, "total": len(fixtures)}


def summarize(fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(fixtures),
        "actions": dict(sorted(Counter(fixture["expected_action"] for fixture in fixtures).items())),
        "risks": dict(sorted(Counter(fixture.get("risk_class", "none") for fixture in fixtures).items())),
        "all_actions": set(ACTION_ENUM) <= {fixture["expected_action"] for fixture in fixtures},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-count", type=int, default=400, help="Currently supports the default medium count.")
    parser.add_argument("--eval-count", type=int, default=80, help="Currently supports the default medium count.")
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--voice", default="Tingting")
    parser.add_argument("--rate", type=int, default=190)
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--force-tts", action="store_true")
    parser.add_argument("--train-manifest", type=Path, default=DATA / "tts_train_manifest.json")
    parser.add_argument("--eval-manifest", type=Path, default=DATA / "tts_eval_manifest.json")
    parser.add_argument("--train-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_train.jsonl")
    parser.add_argument("--eval-jsonl", type=Path, default=RUNS / "voxmind_medical_tts_eval.jsonl")
    parser.add_argument("--result-out", type=Path, default=RUNS / "tts_voxmind_data_generation.json")
    args = parser.parse_args()

    if args.train_count != sum(TRAIN_COUNTS.values()) or args.eval_count != sum(EVAL_COUNTS.values()):
        raise ValueError("This deterministic generator currently supports --train-count 400 and --eval-count 80.")

    train_fixtures = build_sequence("train", TRAIN_COUNTS, args.seed)
    eval_fixtures = build_sequence("eval", EVAL_COUNTS, args.seed + 1)
    tts_result = {"skipped": True}
    if not args.skip_tts:
        tts_result = {
            "train": ensure_tts(train_fixtures, args.voice, args.rate, args.force_tts),
            "eval": ensure_tts(eval_fixtures, args.voice, args.rate, args.force_tts),
            "voice": args.voice,
            "rate": args.rate,
        }

    write_json(args.train_manifest, manifest_for("train", train_fixtures))
    write_json(args.eval_manifest, manifest_for("eval", eval_fixtures))
    write_jsonl(args.train_jsonl, [row_from_fixture(fixture) for fixture in train_fixtures])
    write_jsonl(args.eval_jsonl, [row_from_fixture(fixture) for fixture in eval_fixtures])

    result = {
        "run_id": "voxmind_medical_tts_data_generation",
        "pass": True,
        "train": summarize(train_fixtures),
        "eval": summarize(eval_fixtures),
        "tts": tts_result,
        "artifacts": {
            "train_manifest": str(args.train_manifest),
            "eval_manifest": str(args.eval_manifest),
            "train_jsonl": str(args.train_jsonl),
            "eval_jsonl": str(args.eval_jsonl),
        },
    }
    write_json(args.result_out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

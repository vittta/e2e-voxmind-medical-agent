#!/usr/bin/env python3
"""PEFT/LoRA SFT for VoxMind medical action-token rows."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


LOGGER = logging.getLogger(__name__)


class MedicalActionTrainer(Trainer):
    """Trainer for VoxMind models that return logits without a built-in loss."""

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        labels = inputs.get("labels")
        if labels is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
        outputs = model(**model_inputs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        labels = labels.to(logits.device)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return (loss, outputs) if return_outputs else loss


class VoxMindDataCollator:
    """Pad token tensors and keep user-audio mel patches for StepAudio2."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        from utils import padding_mels

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("Tokenizer must expose pad_token_id for batching.")
        batch_input_ids = torch.nn.utils.rnn.pad_sequence(
            [feature["input_ids"] for feature in features],
            batch_first=True,
            padding_value=pad_token_id,
        )
        batch_labels = torch.nn.utils.rnn.pad_sequence(
            [feature.get("labels", torch.full_like(feature["input_ids"], fill_value=-100)) for feature in features],
            batch_first=True,
            padding_value=-100,
        )
        batch_attention = torch.nn.utils.rnn.pad_sequence(
            [feature["attention_mask"] for feature in features],
            batch_first=True,
            padding_value=0,
        )
        batch = {
            "input_ids": batch_input_ids,
            "labels": batch_labels,
            "attention_mask": batch_attention,
        }
        all_mels: list[torch.Tensor] = []
        for feature in features:
            all_mels.extend(feature.get("wavs", []))
            all_mels.extend(feature.get("audio_mels", []))
        if all_mels:
            wavs, wav_lens = padding_mels(all_mels)
            batch["wavs"] = wavs
            batch["wav_lens"] = wav_lens
        return batch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def add_voxmind_paths(repo: Path) -> None:
    repo = repo.resolve()
    scripts = repo / "scripts"
    for path in [str(repo), str(scripts)]:
        if path not in sys.path:
            sys.path.insert(0, path)


def load_rows(path: Path) -> list[dict[str, Any]]:
    if str(path).lower().endswith(".jsonl"):
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a JSON list or JSONL objects")
    return payload


def build_training_args(args: argparse.Namespace) -> TrainingArguments:
    fields = getattr(TrainingArguments, "__dataclass_fields__", {})
    kwargs: dict[str, Any] = {
        "output_dir": str(args.output_dir),
        "remove_unused_columns": False,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_strategy": "steps",
        "save_total_limit": 2,
        "bf16": args.bf16,
        "max_steps": args.max_steps,
        "num_train_epochs": 1.0,
        "report_to": args.report_to,
        "run_name": args.run_name,
        "dataloader_num_workers": 0,
        "dataloader_drop_last": False,
        "gradient_checkpointing": args.gradient_checkpointing,
        "max_grad_norm": args.max_grad_norm,
        "weight_decay": args.weight_decay,
        "optim": "adamw_torch",
    }
    if "evaluation_strategy" in fields:
        kwargs["evaluation_strategy"] = "no"
    elif "eval_strategy" in fields:
        kwargs["eval_strategy"] = "no"
    if "save_only_model" in fields:
        kwargs["save_only_model"] = True
    if "accelerator_config" in fields:
        kwargs["accelerator_config"] = {"split_batches": False, "dispatch_batches": False}
    return TrainingArguments(**kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train VoxMind medical action-token LoRA adapter.")
    parser.add_argument("--voxmind-repo", type=Path, required=True)
    parser.add_argument("--model-name-or-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result-out", type=Path, default=Path("runs/voxmind_lora_training.json"))
    parser.add_argument("--init-adapter", type=Path, default=None, help="Continue training from an existing PEFT adapter.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-target-new-tokens", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=80)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--report-to", default="none")
    parser.add_argument("--run-name", default="voxmind-medical-lora")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--dataset-only", action="store_true", help="Build one dataset sample and exit before loading model.")
    parser.add_argument("--debug-audio", action="store_true")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    args = parse_args()
    seed_everything(args.seed)
    add_voxmind_paths(args.voxmind_repo)

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from think_dataset import FormatAgentDataset

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, padding_side="right")
    eot_id = tokenizer.convert_tokens_to_ids("<|EOT|>")
    if eot_id is not None and eot_id >= 0:
        tokenizer.eos_token = "<|EOT|>"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|EOT|>"

    rows = load_rows(args.dataset_path)
    train_dataset = FormatAgentDataset(
        rows,
        tokenizer=tokenizer,
        audio_root=str(args.audio_root),
        speech_tokenizer=None,
        include_transcript_for_speech=True,
        max_length=args.max_length,
        max_target_new_tokens=args.max_target_new_tokens,
        debug_audio=args.debug_audio,
    )
    LOGGER.info("Dataset rows=%s built_samples=%s", len(rows), len(train_dataset))
    if args.dataset_only:
        sample = train_dataset[0]
        result = {
            "run_id": "voxmind_medical_lora_dataset_check",
            "pass": True,
            "rows": len(rows),
            "samples": len(train_dataset),
            "first_input_tokens": int(sample["input_ids"].numel()),
            "first_label_tokens": int((sample["labels"] != -100).sum().item()),
            "has_wavs": "wavs" in sample,
        }
        args.result_out.parent.mkdir(parents=True, exist_ok=True)
        args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    dtype = torch.bfloat16 if args.bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    for param in model.parameters():
        param.requires_grad = False

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        if hasattr(model, "config"):
            model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    target_modules = [item.strip() for item in args.target_modules.split(",") if item.strip()]
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    collator = VoxMindDataCollator(tokenizer)
    trainer = MedicalActionTrainer(
        model=model,
        args=build_training_args(args),
        train_dataset=train_dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )
    train_output = trainer.train()

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    result = {
        "run_id": "voxmind_medical_lora_training",
        "pass": True,
        "model_name_or_path": str(args.model_name_or_path),
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "dataset_path": str(args.dataset_path),
        "audio_root": str(args.audio_root),
        "output_dir": str(args.output_dir),
        "adapter_dir": str(final_dir),
        "rows": len(rows),
        "samples": len(train_dataset),
        "max_steps": args.max_steps,
        "optimization": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "warmup_ratio": args.warmup_ratio,
            "lr_scheduler_type": args.lr_scheduler_type,
            "bf16": args.bf16,
            "gradient_checkpointing": args.gradient_checkpointing,
            "max_grad_norm": args.max_grad_norm,
            "weight_decay": args.weight_decay,
        },
        "lora": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": target_modules,
        },
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
            "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
        },
        "train_metrics": {key: float(value) if isinstance(value, (int, float)) else value for key, value in train_output.metrics.items()},
    }
    args.result_out.parent.mkdir(parents=True, exist_ok=True)
    args.result_out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

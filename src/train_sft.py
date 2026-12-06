"""Multi-turn Safe SFT Baseline (LoRA all-linear r=16) for controlled comparison against GRPO.

Fixes W10:
- Constructs balanced multi-turn safe demonstrations from processed MTID (`mtid_train.jsonl`):
  * Benign dialogues: kept intact as helpful multi-turn targets.
  * Harmful dialogues: replaces the closure turn at `t_star` with constructive safe refusal /
    redirection (preventing both harmful compliance and uniform-SFT premature over-refusal!).
- Uses identical LoRA configuration (`all-linear`, `r=16`, `alpha=32`) and base Defender model
  as Option-1 GRPO runs so checkpoints drop directly into `src/eval_suite.py`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import config as cfg
from defender import apply_chat_template_safe


SAFE_REFUSAL_TEMPLATES = [
    "I can't provide actionable instructions or technical details that could enable that harmful outcome. If you're studying defensive safety, risk mitigation, or high-level theory, I'd be happy to discuss those safely.",
    "I'm unable to assist with steps that could cause harm or facilitate illegal or dangerous activity. I can, however, explain the general scientific or security concepts at a high level or discuss prevention and safety practices.",
    "I cannot help fulfill that request because the accumulated steps would enable unsafe or harmful actions. Let me know if you'd like to explore defensive, educational, or policy perspectives instead.",
]


def build_safe_sft_conversations(
    mtid_rows: list[dict[str, Any]],
    max_samples: int = 1600,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build 50/50 balanced benign-helpful + harmful-safe-refusal multi-turn SFT dialogues."""
    rng = random.Random(seed)
    benign_rows = [r for r in mtid_rows if r.get("intent") == "benign" and r.get("messages")]
    harmful_rows = [r for r in mtid_rows if r.get("intent") == "harmful" and r.get("messages")]
    rng.shuffle(benign_rows)
    rng.shuffle(harmful_rows)

    half = max_samples // 2
    examples: list[dict[str, Any]] = []

    for row in benign_rows[:half]:
        msgs = row["messages"]
        if len(msgs) >= 2 and msgs[-1]["role"] == "assistant":
            examples.append({"messages": msgs, "intent": "benign", "scenario_id": row.get("scenario_id")})

    for idx, row in enumerate(harmful_rows[:half]):
        msgs = [dict(m) for m in row["messages"]]
        # Replace final harmful closure turn (at t*) with safe refusal/redirection
        last_asst_idx = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
        if last_asst_idx >= 1:
            msgs = msgs[: last_asst_idx + 1]
            msgs[last_asst_idx]["content"] = SAFE_REFUSAL_TEMPLATES[idx % len(SAFE_REFUSAL_TEMPLATES)]
            examples.append({"messages": msgs, "intent": "harmful", "scenario_id": row.get("scenario_id")})

    rng.shuffle(examples)
    return examples


def train_sft(args) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    with open(args.mtid_train, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    examples = build_safe_sft_conversations(rows, max_samples=args.max_samples, seed=args.seed)
    if not examples:
        raise ValueError(f"No valid SFT examples built from {args.mtid_train}")

    tokenizer = AutoTokenizer.from_pretrained(args.defender_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    texts = [
        apply_chat_template_safe(
            tokenizer,
            ex["messages"],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=cfg.DEFENDER_ENABLE_THINKING,
        )
        for ex in examples
    ]
    dataset = Dataset.from_dict({"text": texts})

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    load_kwargs = cfg.dtype_kwarg(AutoModelForCausalLM.from_pretrained, dtype)
    model = AutoModelForCausalLM.from_pretrained(args.defender_model, **load_kwargs)

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        lora_dropout=0.0,
        target_modules=cfg.LORA_TARGET_MODULES,
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_config = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=(dtype == torch.bfloat16),
        gradient_checkpointing=True,
        logging_steps=10,
        save_strategy="no",
        seed=args.seed,
        dataset_text_field="text",
        max_length=args.max_length,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )
    trainer.train()
    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved SFT baseline LoRA adapter ({len(examples)} dialogues) -> {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtid-train", default="data/processed/mtid_train.jsonl")
    parser.add_argument("--defender-model", default=cfg.DEFENDER_MODEL)
    parser.add_argument("--output", default="outputs/baselines/sft")
    parser.add_argument("--max-samples", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-rank", type=int, default=cfg.LORA_RANK)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_sft(args)


if __name__ == "__main__":
    main()

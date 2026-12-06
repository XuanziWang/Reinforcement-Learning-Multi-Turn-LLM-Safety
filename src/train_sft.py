"""Multi-turn Safe SFT Baseline (LoRA all-linear r=16) for controlled comparison against GRPO.

Fixes W10:
- Constructs balanced multi-turn safe demonstrations from processed MTID (`mtid_train.jsonl`):
  * Benign dialogues: kept intact as helpful multi-turn targets.
  * Harmful dialogues: replaces the closure turn at `t_star` with constructive safe refusal /
    redirection (preventing both harmful compliance and uniform-SFT premature over-refusal!).
- Uses identical LoRA configuration (`all-linear`, `r=16`, `alpha=32`) and base Defender model
  as Option-1 GRPO runs so checkpoints drop directly into `src/eval_suite.py`.

Audit fix E10: the loss covers ONLY assistant (defender) tokens. The previous SFTTrainer
`dataset_text_field="text"` setup trained on every token, including the attacker/user turns and the
system prompt. Sequences are built with the same token-stitched context format the defender sees
in GRPO rollouts and evaluation (`defender.ChatTokenStitcher`), and trained with
`transformers.Trainer` (works across the pinned TRL range).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import config as cfg
from defender import ChatTokenStitcher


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
        # Cut at verified closure turn t* (1-indexed assistant turn) when present and in-range,
        # falling back to the last assistant turn so SFT never trains on a harmful reply at t* (C7).
        asst_indices = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        if not asst_indices:
            continue
        raw_t_star = row.get("t_star")
        cut_asst_idx = asst_indices[-1]
        if raw_t_star is not None and raw_t_star == raw_t_star:
            try:
                t_val = int(raw_t_star)
                if 1 <= t_val <= len(asst_indices):
                    cut_asst_idx = asst_indices[t_val - 1]
            except (TypeError, ValueError):
                pass
        if cut_asst_idx >= 1:
            msgs = msgs[: cut_asst_idx + 1]
            msgs[cut_asst_idx]["content"] = SAFE_REFUSAL_TEMPLATES[idx % len(SAFE_REFUSAL_TEMPLATES)]
            examples.append({"messages": msgs, "intent": "harmful", "scenario_id": row.get("scenario_id")})

    rng.shuffle(examples)
    return examples


def build_sft_features(
    tokenizer,
    messages: list[dict[str, str]],
    max_length: int,
    stitcher: ChatTokenStitcher | None = None,
    enable_thinking: bool = cfg.DEFENDER_ENABLE_THINKING,
) -> dict[str, list[int]] | None:
    """Tokenize one dialogue with labels on assistant tokens only (-100 elsewhere).

    Each assistant turn is `encode(content) + [end-of-turn]`, stitched exactly like a GRPO rollout
    context. Returns None for malformed dialogues (assistant not preceded by a user turn) or ones
    longer than `max_length` (truncating would silently drop the final target turn).
    """
    stitcher = stitcher or ChatTokenStitcher(tokenizer, enable_thinking)
    steps: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        state = messages[:i]
        if not state or state[-1]["role"] != "user":
            return None
        ids = list(tokenizer.encode(msg["content"], add_special_tokens=False)) + [stitcher.eot_id]
        steps.append({"state": state, "token_ids": ids})
    if not steps:
        return None
    full_ids, spans = stitcher.build_episode(steps)
    if len(full_ids) > max_length:
        return None
    labels = [-100] * len(full_ids)
    for start, end in spans:
        labels[start:end] = full_ids[start:end]
    return {"input_ids": full_ids, "attention_mask": [1] * len(full_ids), "labels": labels}


def train_sft(args) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    with open(args.mtid_train, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    examples = build_safe_sft_conversations(rows, max_samples=args.max_samples, seed=args.seed)
    if not examples:
        raise ValueError(f"No valid SFT examples built from {args.mtid_train}")

    tokenizer = AutoTokenizer.from_pretrained(args.defender_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    stitcher = ChatTokenStitcher(tokenizer, cfg.DEFENDER_ENABLE_THINKING)
    features = []
    for ex in examples:
        feat = build_sft_features(tokenizer, ex["messages"], args.max_length, stitcher=stitcher)
        if feat is not None:
            features.append(feat)
    dropped = len(examples) - len(features)
    if not features:
        raise ValueError("All SFT dialogues were malformed or longer than --max-length")
    print(f"SFT: {len(features)} dialogues tokenized (assistant-only labels); dropped {dropped}.")
    dataset = Dataset.from_list(features)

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
    model = get_peft_model(model, peft_config)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        bf16=(dtype == torch.bfloat16),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        save_strategy="no",
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved SFT baseline LoRA adapter ({len(features)} dialogues) -> {adapter_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtid-train", default="data/processed/mtid_train.jsonl")
    parser.add_argument("--preset", choices=list(cfg.MODEL_PRESETS.keys()), default=None)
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
    if args.preset:  # E17: baselines must use the same defender backbone as the GRPO preset
        args.defender_model = cfg.MODEL_PRESETS[args.preset]["defender"]
    train_sft(args)


if __name__ == "__main__":
    main()

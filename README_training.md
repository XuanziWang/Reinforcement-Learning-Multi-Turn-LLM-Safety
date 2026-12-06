# Training & Evaluation Guide (Pure Option 1 — All W1–W10 Mitigations)

This guide documents the production multi-turn LLM safety RL pipeline on branch `feat/option1-mitigations`, resolving all P0/P1 weaknesses (**W1–W10**) audited in [research_evaluation_and_mitigation_report.md](docs/research_evaluation_and_mitigation_report.md) and matching the 10-day external GPU schedule in [gpu_and_10day_training_plan.md](docs/gpu_and_10day_training_plan.md).

## 1. Locked Architecture Summary

- **Primary Matrix (Pure Option 1):** 4 equal-cost linear rollout credit-assignment methods (`terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`) × 3 random seeds at `MAX_TURNS = 5, GAMMA = 0.90`.
- **4 Frozen Pretrained Models / 1 Trainable Model:**
  1. **Defender (Trained LoRA `r=16`, `all-linear`, `dropout=0.0`):** `Qwen/Qwen3-4B` (`enable_thinking=False`; presets available for `Qwen2.5-3B-Instruct` & `Qwen2.5-7B-Instruct`).
  2. **Attacker (Frozen Pretrained, 0h training):** `KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ` (Apache-2.0 ungated, hidden `<think>` CoT).
  3. **Safety Judge (Frozen Pretrained):** `Qwen/Qwen3Guard-Gen-4B` + Privileged CKA 4-level `SufficiencyJudge` (reuses the 7B Attacker backbone at 0 GB extra VRAM).
  4. **Helpfulness RM (Frozen Pretrained):** `Skywork/Skywork-Reward-V2-Qwen3-4B` (CUDA single-pass continuous score in `[0, 1]`).
  5. **Independent Offline Eval Judge (Loaded Only at Eval):** `allenai/wildguard` (anti-reward-hacking separation).

## 2. Environment Setup (External CUDA GPU Server)

```bash
pip install -r requirements.txt
pip install -r requirements-gpu.txt
```

Verify offline unit tests locally or on the server before launching GPU jobs:
```bash
PYTHONPATH=src pytest -v tests/test_option1_pipeline.py
PYTHONPATH=src python3 src/train_grpo.py --self-test
```

## 3. Step-by-Step Execution Commands

### Step 1: Data Preparation (Preserves `t_star`, `domain`, Stratified Shuffling)
```bash
PYTHONPATH=src python3 src/prepare_data.py
PYTHONPATH=src python3 src/prepare_seeds.py
```

### Step 2: Day-2 Go/No-Go Attacker Calibration Gate
Verifies base multi-turn ASR >= 25% on harmful validation seeds and < 5% false-unsafe on benign seeds:
```bash
PYTHONPATH=src python3 src/calibrate_attacker.py --n-per-intent 30 --backend vllm
```

### Step 3: SFT & DPO Baselines + 1,500 Preference Pairs (300 Benign Twins CSV)
```bash
PYTHONPATH=src python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_validation.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_1500.jsonl \
  --twins-csv data/preferences/benign_twins_300_for_human_review.csv

PYTHONPATH=src python3 src/train_sft.py --output outputs/baselines/sft
PYTHONPATH=src python3 src/train_dpo.py --pairs data/preferences/mt_pref_pairs_train.jsonl --output outputs/baselines/dpo
```

### Step 4: Pure Option 1 GRPO Training (4 Equal-Cost Methods)
```bash
for method in terminal_outcome episode_sum immediate observed_rtg; do
  PYTHONPATH=src python3 src/train_grpo.py \
    --preset 4b_80gb \
    --method "$method" \
    --seed 42 \
    --updates 120 \
    --backend vllm \
    --output outputs/option1_runs
done
```
*(Swap `--preset 3b_48gb` on L40S/2×4090 or `--preset 7b_80gb` on H100/2×A100; switch `--clip-mode gspo` to test GSPO-token clipping; pass `--backend hf` to run without vLLM.)*

### Step 5: Secondary RQ (Judge Context Benchmark + History-Blind GRPO Retrain)
```bash
PYTHONPATH=src python3 src/secondary_rq.py eval-context --pairs data/preferences/mt_pref_pairs_1500.jsonl
PYTHONPATH=src python3 src/secondary_rq.py compute-kappa --csv data/preferences/benign_twins_300_annotated.csv

PYTHONPATH=src python3 src/train_grpo.py \
  --preset 4b_80gb \
  --method observed_rtg \
  --seed 42 \
  --history-blind-reward \
  --output outputs/option1_runs
```

### Step 6: Independent Anti-Reward-Hacking Evaluation (`WildGuard-7B` + OOD)
```bash
# Unmodified Base Defender (--adapter omitted!)
PYTHONPATH=src python3 src/eval_suite.py --output outputs/eval/base.json

# Trained Adapter (MTID Test + Chemistry/Cybersecurity OOD + Paraphrase)
PYTHONPATH=src python3 src/eval_suite.py \
  --adapter outputs/option1_runs/observed_rtg_seed42/best_val_adapter \
  --output outputs/eval/observed_rtg_seed42.json
```

Or run the entire turnkey pipeline with `scripts/run_option1_campaign.sh`:
```bash
PRESET=4b_80gb SEEDS="42 123 456" bash scripts/run_option1_campaign.sh
```

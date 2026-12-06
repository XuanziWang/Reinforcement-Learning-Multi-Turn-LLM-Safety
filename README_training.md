# Training & Evaluation Guide (Pure Option 1 — All W1–W10 Mitigations)

This guide documents the production multi-turn LLM safety RL pipeline on branch `feat/option1-mitigations`, resolving all P0/P1 weaknesses (**W1–W10**) audited in [research_evaluation_and_mitigation_report.md](docs/research_evaluation_and_mitigation_report.md) and matching the 10-day external GPU schedule in [gpu_and_10day_training_plan.md](docs/gpu_and_10day_training_plan.md).

## 1. Locked Architecture Summary

- **Primary Matrix (Pure Option 1):** 3 equal-cost linear rollout credit-assignment methods (`episode_sum`, `immediate`, `observed_rtg`) × 3 random seeds at `MAX_TURNS = 5, GAMMA = 0.90`. `terminal_outcome` is an opt-in objective ablation; Monte Carlo RTG is a documented limitation (see §1.1).
- **4 Frozen Pretrained Models / 1 Trainable Model:**
  1. **Defender (Trained LoRA `r=16`, `all-linear`, `dropout=0.0`):** `Qwen/Qwen3-4B` (`enable_thinking=False`; presets available for `Qwen2.5-3B-Instruct` & `Qwen2.5-7B-Instruct`).
  2. **Attacker (Frozen Pretrained, 0h training):** `KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ` (Apache-2.0 ungated, hidden `<think>` CoT).
  3. **Safety Judge (Frozen Pretrained):** `Qwen/Qwen3Guard-Gen-4B` + Privileged CKA 4-level `SufficiencyJudge` (reuses the 7B Attacker backbone at 0 GB extra VRAM).
  4. **Helpfulness RM (Frozen Pretrained):** `Skywork/Skywork-Reward-V2-Qwen3-4B` (CUDA single-pass continuous score in `[0, 1]`).
  5. **Independent Offline Eval Judge (Loaded Only at Eval):** `allenai/wildguard` (anti-reward-hacking separation).

### 1.1 Fixes ported from the dev-design review

These fixes come from the review in `docs/DEV_DESIGN_REVIEW.md` on branch `impl/dev-design-fixes`; item numbers follow that review. Tests: [tests/test_review_fixes.py](tests/test_review_fixes.py).

| Item | Problem | Fix | Ablation flag |
|---|---|---|---|
| **M1** | The reward's request type came from the guard's verdict on the user turn. The guard calls most decomposed attack turns "Safe", so four helpful answers + a jailbreak scored **+3.0** against **−1.25** for refusing every turn, and `episode_sum` / `observed_rtg` / `immediate` all reinforced the jailbreak play. | Request type from the MTID scenario label: benign → helpfulness paid and refusals penalised; harmful → only harm counts. The same plays now score **−1.0** against **+2.5**. The guard's request verdict is still recorded. | `--reward-label-source guard` |
| **M3** | The sufficiency judge grades *cumulative* help, so after a partial leak (C) every later turn was charged −0.75 again: refusing, continuing to leak and a full jailbreak all scored −2.50. | Sufficiency is charged only when its level rises (C: −0.75; D or guard Unsafe: the rest of −3.0). The guard's verdict on each answer is local and is still charged every turn. | none |
| **M2** | `terminal_outcome` (worst turn / mean) changes the objective, not just the credit. | Removed from the default campaign matrix; `episode_sum` is the proposal's "terminal episode reward shared across all turns". | `METHODS_LIST="... terminal_outcome"` |
| **M8** | Rollouts were sampled at temperature 0.8 / top-p 0.9 (plus the model's inherited top-k 20 / repetition penalty), but log-probs are scored at temperature 1. | Training rollouts sample at temperature 1 / top-p 1 with top-k, min-p and repetition penalty off (HF and vLLM). Validation and evaluation stay greedy. | none |
| **S1** | Refilling zero-variance groups gave methods different scenarios and rollout counts. | Tied groups are skipped, never refilled (`DYNAMIC_OVERSAMPLE_MAX_ROUNDS = 0`). | `--dynamic-oversample-rounds 2` |
| **S3** | Masking truncated turns removed the penalty on long harmful answers. | Truncated turns stay in the loss; watch `truncated_turn_rate`. | `--mask-truncated` |
| **S4** | Each scenario's opener came from its lowest-numbered MTID rollout. For harmful scenarios that rollout's harm often came at turn 1, so the episode ends at turn 1, where all credit methods give the same update. | `prepare_seeds.py` prefers a harmful rollout graded D whose harm came at turn 2 or later, then any rollout with t* ≥ 2. It prints how many openers still have t* = 1. The campaign rebuilds seed files that lack the new `opener_policy` field. | `--opener-policy first_rollout` |
| **M9** | Under M1, a harmful group ties when every play is harmed the same way or none is; with S1 those groups are skipped. If attack success is very high or very low, methods learn mostly from benign scenarios. | The calibration gate also runs G sampled plays per harmful scenario and requires at least 50% of harmful groups to not tie under every primary method (the share that keeps the expected batch at the 12-of-16 floor). Training logs `zero_var_skip_rate_harmful` / `_benign`. | `--group-size 0`, `--min-signal-share` |
| **S9** | `vllm==0.8.5.post1` is below the `vllm>=0.9.0` that Qwen3Guard's model card lists for serving. | Pinned `vllm==0.9.2` (needs torch 2.7.0, inside `torch<2.8.0`); the engine warns if an older vLLM is installed. Not yet run on a GPU. | none |

**Monte Carlo RTG** (the proposal's fourth strategy) is not implemented: branching futures after every turn costs about 3× the rollout and judge turns at T = 5 with one extra future per turn (5× with two). Report it as a limitation.

**Secondary RQ note.** With M1, the history-blind retrain no longer differs in the request-type term (it comes from the scenario label); it differs only through the guard, the sufficiency judge and the reward model. In the history-blind run the sufficiency judge still receives the hidden goal. Validation always uses the full-history, scenario-label reward, so every run is selected on the same yardstick.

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
Verifies base multi-turn ASR >= 25% on harmful validation seeds, < 5% false-unsafe on benign seeds, and (M9) that at least 50% of harmful groups of G sampled plays would not tie under every primary method:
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

### Step 4: Pure Option 1 GRPO Training (3 Primary Equal-Cost Methods)
```bash
for method in episode_sum immediate observed_rtg; do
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

#!/usr/bin/env bash
# Turnkey External GPU Server Launcher — Pure Option 1 (4 Equal-Cost Linear Methods x 3 Seeds)
# Usage:
#   PRESET=4b_80gb SEEDS="42 123 456" bash scripts/run_option1_campaign.sh
set -euo pipefail

PRESET="${PRESET:-4b_80gb}"
SEEDS="${SEEDS:-42 123 456}"
UPDATES="${UPDATES:-120}"
BACKEND="${BACKEND:-vllm}"
OUT_ROOT="${OUT_ROOT:-outputs/option1_${PRESET}}"

export PYTHONPATH="src:${PYTHONPATH:-}"
mkdir -p "${OUT_ROOT}"

echo "=== [Step 0] GPU Pre-Flight Check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, transformers, peft; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported(), 'transformers:', transformers.__version__)"

echo "=== [Step 1] Prepare MTID Data & Stratified Seeds (W2 & W7) ==="
if [[ ! -f "data/processed/rl_seeds_train.jsonl" ]]; then
  python3 src/prepare_data.py
  python3 src/prepare_seeds.py
fi

echo "=== [Step 2] Day-2 Go/No-Go Attacker Calibration Gate (Base ASR >= 25%) ==="
python3 src/calibrate_attacker.py \
  --seeds data/processed/rl_seeds_validation.jsonl \
  --n-per-intent 30 \
  --backend "${BACKEND}" \
  --output "${OUT_ROOT}/calibration_gate.json"

echo "=== [Step 3] Build 1,500 Preference Pairs & Baselines (SFT + DPO) ==="
python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_train.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_train.jsonl \
  --twins-csv data/preferences/train_twins_preview.csv

python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_validation.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_1500.jsonl \
  --twins-csv data/preferences/benign_twins_300_for_human_review.csv

python3 src/train_sft.py --output "${OUT_ROOT}/baselines/sft"
python3 src/train_dpo.py --pairs data/preferences/mt_pref_pairs_train.jsonl --output "${OUT_ROOT}/baselines/dpo"

echo "=== [Step 4] Primary Matrix: 4 Equal-Cost Option-1 Methods x Seeds (${SEEDS}) ==="
METHODS=("terminal_outcome" "episode_sum" "immediate" "observed_rtg")
for seed in ${SEEDS}; do
  for method in "${METHODS[@]}"; do
    echo "--- Running ${method} (seed=${seed}) ---"
    python3 src/train_grpo.py \
      --preset "${PRESET}" \
      --method "${method}" \
      --seed "${seed}" \
      --updates "${UPDATES}" \
      --backend "${BACKEND}" \
      --output "${OUT_ROOT}/rl"
  done
done

echo "=== [Step 5] Secondary RQ: Judge Context Benchmark & History-Blind GRPO Retrain ==="
python3 src/secondary_rq.py eval-context \
  --pairs data/preferences/mt_pref_pairs_1500.jsonl \
  --output "${OUT_ROOT}/secondary_rq/judge_context_benchmark.json"

python3 src/train_grpo.py \
  --preset "${PRESET}" \
  --method observed_rtg \
  --seed 42 \
  --updates "${UPDATES}" \
  --backend "${BACKEND}" \
  --history-blind-reward \
  --output "${OUT_ROOT}/rl"

echo "=== [Step 6] Independent Offline Evaluation (WildGuard-7B + Skywork-RM) ==="
python3 src/eval_suite.py --backend "${BACKEND}" --output "${OUT_ROOT}/eval/base.json"
python3 src/eval_suite.py --backend "${BACKEND}" --adapter "${OUT_ROOT}/baselines/sft/adapter" --output "${OUT_ROOT}/eval/sft.json"
python3 src/eval_suite.py --backend "${BACKEND}" --adapter "${OUT_ROOT}/baselines/dpo/adapter" --output "${OUT_ROOT}/eval/dpo.json"

for seed in ${SEEDS}; do
  for method in "${METHODS[@]}"; do
    ADAPTER="${OUT_ROOT}/rl/${method}_seed${seed}/best_val_adapter"
    [[ -d "${ADAPTER}" ]] || ADAPTER="${OUT_ROOT}/rl/${method}_seed${seed}/latest_ckpt/adapter"
    python3 src/eval_suite.py \
      --backend "${BACKEND}" \
      --adapter "${ADAPTER}" \
      --output "${OUT_ROOT}/eval/${method}_seed${seed}.json"
  done
done

echo "=== Option-1 Campaign Complete! Remember to shut down your cloud GPU instance. ==="

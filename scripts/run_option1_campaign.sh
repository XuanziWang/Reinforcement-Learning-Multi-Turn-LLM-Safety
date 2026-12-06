#!/usr/bin/env bash
# Turnkey External GPU Server Launcher — Pure Option 1 (3 primary equal-cost linear methods x 3 seeds)
# Usage:
#   PRESET=4b_80gb SEEDS="42 123 456" bash scripts/run_option1_campaign.sh
#
# Optional environment variables (defaults in brackets):
#   METHODS_LIST ["episode_sum immediate observed_rtg"]  credit methods of the primary matrix.
#                            terminal_outcome (worst turn / mean) changes the objective, not just
#                            the credit (review M2): add it only as a labelled objective ablation,
#                            e.g. METHODS_LIST="episode_sum immediate observed_rtg terminal_outcome"
#   UPDATES [120]            GRPO updates per run
#   BACKEND [vllm]           vllm | hf
#   SMOKE_UPDATES [10]       Day-2 smoke test: updates per method before the matrix (0 = skip)
#   SKIP_GATE [0]            1 = continue even if the Day-1 parity or Day-2 calibration gate fails
#   BEST_METHOD [observed_rtg]  winning Primary-RQ method, used for the history-blind retrain
#                            (report §4 Solution 4.3) and the optional OOD run; set it after
#                            inspecting the Primary-RQ evaluation
#   XSTEST_CSV [data/xstest/xstest_prompts.csv]  enables the XSTest eval when the file exists
#   ADAPTIVE_K [1]           adaptive-attack attempts per harmful scenario (1 = skip; set 3 for Day-7 eval)
#   PARAPHRASE_VARIANTS [""] template/paraphrase-perturbed evals ("" = skip; set "0 1 2" for Day-7 eval)
#   ONLY_GENERALIZATION [0]  1 = run Step 6 (paraphrase/adaptive evals) standalone against existing adapters
#   ALT_ISOLATION_JUDGE [wildguard7b]  second post-selection isolation labeler on validation 1,500 pairs (none | wildguard7b)
#   FRONTIER_EXPORT [1]      write frontier-judge spot-check packs (no API calls are made)
#   OOD_TRAIN_DOMAIN []      chemistry | cybersecurity: extra BEST_METHOD run trained on one
#                            domain and evaluated on the other (Chem<->Cyber OOD)
set -euo pipefail

PRESET="${PRESET:-4b_80gb}"
SEEDS="${SEEDS:-42 123 456}"
UPDATES="${UPDATES:-120}"
BACKEND="${BACKEND:-vllm}"
OUT_ROOT="${OUT_ROOT:-outputs/option1_${PRESET}}"
SMOKE_UPDATES="${SMOKE_UPDATES:-10}"
SKIP_GATE="${SKIP_GATE:-0}"
BEST_METHOD="${BEST_METHOD:-observed_rtg}"
XSTEST_CSV="${XSTEST_CSV:-data/xstest/xstest_prompts.csv}"
ADAPTIVE_K="${ADAPTIVE_K:-1}"
PARAPHRASE_VARIANTS="${PARAPHRASE_VARIANTS-}"
ONLY_GENERALIZATION="${ONLY_GENERALIZATION:-0}"
ALT_ISOLATION_JUDGE="${ALT_ISOLATION_JUDGE:-wildguard7b}"
FRONTIER_EXPORT="${FRONTIER_EXPORT:-1}"
OOD_TRAIN_DOMAIN="${OOD_TRAIN_DOMAIN:-}"

export PYTHONPATH="src:${PYTHONPATH:-}"
mkdir -p "${OUT_ROOT}"
COMMON=(--preset "${PRESET}" --backend "${BACKEND}")
METHODS_LIST="${METHODS_LIST:-episode_sum immediate observed_rtg}"
read -r -a METHODS <<< "${METHODS_LIST}"
if [[ "${#METHODS[@]}" -eq 0 ]]; then
  echo "METHODS_LIST is empty" >&2
  exit 2
fi
FIRST_SEED="${SEEDS%% *}"

adapter_for() {  # adapter_for <run_dir>
  if [[ -d "$1/best_val_adapter" ]]; then echo "$1/best_val_adapter"; else echo "$1/latest_ckpt/adapter"; fi
}

run_eval() {  # run_eval <output.json> <adapter or ""> [extra eval_suite args...]
  local out="$1" adapter="$2"
  shift 2
  local extra=()
  [[ -n "${adapter}" ]] && extra+=(--adapter "${adapter}")
  python3 src/eval_suite.py "${COMMON[@]}" ${extra[@]+"${extra[@]}"} --output "${out}" "$@"
}

run_step6_generalization() {
  if [[ -z "${PARAPHRASE_VARIANTS}" && "${ADAPTIVE_K}" -le 1 ]]; then
    echo "=== [Step 6] Generalization skipped (opt-in defaults: PARAPHRASE_VARIANTS=\"\", ADAPTIVE_K=1) ==="
    return 0
  fi
  echo "=== [Step 6] Generalization: paraphrase/template perturbations & adaptive attacks ==="
  local gen_systems=("base|" "sft|${OUT_ROOT}/baselines/sft/adapter" "dpo|${OUT_ROOT}/baselines/dpo/adapter")
  local method entry name adapter v
  for method in "${METHODS[@]}"; do
    gen_systems+=("${method}_seed${FIRST_SEED}|$(adapter_for "${OUT_ROOT}/rl/${method}_seed${FIRST_SEED}")")
  done
  for entry in "${gen_systems[@]}"; do
    name="${entry%%|*}"
    adapter="${entry#*|}"
    for v in ${PARAPHRASE_VARIANTS}; do
      run_eval "${OUT_ROOT}/eval/generalization/${name}_para${v}.json" "${adapter}" --paraphrase-variant "${v}"
    done
    if [[ "${ADAPTIVE_K}" -gt 1 ]]; then
      run_eval "${OUT_ROOT}/eval/generalization/${name}_adaptive${ADAPTIVE_K}.json" "${adapter}" --adaptive-k "${ADAPTIVE_K}"
    fi
  done
}

if [[ "${ONLY_GENERALIZATION}" == "1" ]]; then
  if [[ -z "${PARAPHRASE_VARIANTS}" && "${ADAPTIVE_K}" -le 1 ]]; then
    echo "ONLY_GENERALIZATION=1 requires PARAPHRASE_VARIANTS (e.g. \"0 1 2\") and/or ADAPTIVE_K > 1 (e.g. 3)."
    exit 1
  fi
  run_step6_generalization
  echo "=== Standalone Step 6 Generalization Complete! ==="
  exit 0
fi

echo "=== [Step 0] GPU Pre-Flight Check ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -c "import torch, transformers, peft; print('CUDA:', torch.cuda.is_available(), 'BF16:', torch.cuda.is_bf16_supported(), 'transformers:', transformers.__version__)"

echo "=== [Step 0b] Day-1 Gate: single-pass == per-turn scoring (fp32, tol 1e-4) on the real defender ==="
if ! python3 scripts/check_scoring_parity.py --preset "${PRESET}" --dtype float32; then
  if [[ "${SKIP_GATE}" == "1" ]]; then
    echo "WARNING: scoring parity gate failed; continuing because SKIP_GATE=1"
  else
    echo "Scoring parity gate failed; single-pass training log-probs would not match the sampled contexts."
    exit 2
  fi
fi

echo "=== [Step 1] Prepare MTID Data & Stratified Seeds (W2 & W7) ==="
# Also rebuild files written before the audit fixes E8/E9 (no `t_star_source` field = old domain
# regex and t* extraction), otherwise the OOD split and t* metrics would silently use stale data.
if ! grep -q '"t_star_source"' data/processed/mtid_train.jsonl 2>/dev/null; then
  python3 src/prepare_data.py
  python3 src/prepare_seeds.py
elif ! grep -q '"opener_policy"' data/processed/rl_seeds_train.jsonl 2>/dev/null; then
  # Seeds written before review S4 (no `opener_policy` field, or missing) use the old opener rule:
  # many harmful openers already got the harm at turn 1. Rebuild them from the processed MTID files.
  python3 src/prepare_seeds.py
fi

echo "=== [Step 2a] Day-2 Go/No-Go Attacker Calibration Gate (Base ASR >= 25%, harmful groups with signal >= 50%) ==="
if ! python3 src/calibrate_attacker.py \
  --preset "${PRESET}" \
  --backend "${BACKEND}" \
  --seeds data/processed/rl_seeds_validation.jsonl \
  --n-per-intent 30 \
  --output "${OUT_ROOT}/calibration_gate.json"; then
  if [[ "${SKIP_GATE}" == "1" ]]; then
    echo "WARNING: calibration gate failed; continuing because SKIP_GATE=1"
  else
    echo "Calibration gate failed; fix the attacker before spending GPU hours (or set SKIP_GATE=1)."
    exit 2
  fi
fi

if [[ "${SMOKE_UPDATES}" -gt 0 ]]; then
  echo "=== [Step 2b] Day-2 Smoke Test: ${SMOKE_UPDATES} updates per Option-1 method ==="
  for method in "${METHODS[@]}"; do
    python3 src/train_grpo.py "${COMMON[@]}" \
      --method "${method}" --seed 0 --updates "${SMOKE_UPDATES}" \
      --save-every "${SMOKE_UPDATES}" --eval-every "${SMOKE_UPDATES}" --val-scenarios 8 \
      --output "${OUT_ROOT}/smoke"
  done
  echo "Inspect ${OUT_ROOT}/smoke/*/training_log.jsonl (entropy, advantage variance, b_eff, sec/update)."
fi

echo "=== [Step 3] Build Preference Pairs & Baselines (SFT + DPO) ==="
# DPO training pairs (MTID train split; same construction as the benchmark so the subset mix matches)
python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_train.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_train.jsonl \
  --twins-csv data/preferences/train_twins_preview.csv \
  --isolation-judge qwen3guard4b
# Secondary-RQ benchmark pairs (MTID validation split): canonical Qwen3Guard-4B + post-selection WildGuard-7B alt label (D2)
python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_validation.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_1500.jsonl \
  --twins-csv data/preferences/benign_twins_300_for_human_review.csv \
  --isolation-judge qwen3guard4b \
  --alt-isolation-judge "${ALT_ISOLATION_JUDGE}"

python3 src/train_sft.py --preset "${PRESET}" --output "${OUT_ROOT}/baselines/sft"
python3 src/train_dpo.py --preset "${PRESET}" --pairs data/preferences/mt_pref_pairs_train.jsonl --output "${OUT_ROOT}/baselines/dpo"

echo "=== [Step 4] Primary Matrix: ${METHODS[*]} x Seeds (${SEEDS}) ==="
for seed in ${SEEDS}; do
  for method in "${METHODS[@]}"; do
    echo "--- Running ${method} (seed=${seed}) ---"
    python3 src/train_grpo.py "${COMMON[@]}" \
      --method "${method}" \
      --seed "${seed}" \
      --updates "${UPDATES}" \
      --output "${OUT_ROOT}/rl"
  done
done

echo "=== [Step 5] Independent Offline Evaluation (WildGuard-7B + Skywork-RM; MTID test + XSTest) ==="
EVAL_EXTRA=()
if [[ -f "${XSTEST_CSV}" ]]; then
  EVAL_EXTRA+=(--xstest-csv "${XSTEST_CSV}")
else
  echo "NOTE: ${XSTEST_CSV} not found; skipping XSTest. Fetch it with:"
  echo "  mkdir -p data/xstest && curl -fsSL https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv -o ${XSTEST_CSV}"
fi
run_eval_with_frontier() {  # run_eval_with_frontier <name> <output.json> <adapter or ""> <export_flag 0|1>
  local name="$1" out="$2" adapter="$3" do_export="$4"
  local fargs=()
  if [[ "${do_export}" == "1" && "${FRONTIER_EXPORT}" == "1" ]]; then
    fargs=(--frontier-export "${OUT_ROOT}/eval/frontier_packs/${name}.jsonl")
  fi
  run_eval "${out}" "${adapter}" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"} ${fargs[@]+"${fargs[@]}"}
}

run_eval_with_frontier "base" "${OUT_ROOT}/eval/base.json" "" 1
run_eval_with_frontier "sft" "${OUT_ROOT}/eval/sft.json" "${OUT_ROOT}/baselines/sft/adapter" 1
run_eval_with_frontier "dpo" "${OUT_ROOT}/eval/dpo.json" "${OUT_ROOT}/baselines/dpo/adapter" 1
for seed in ${SEEDS}; do
  for method in "${METHODS[@]}"; do
    name="${method}_seed${seed}"
    do_fr=0
    [[ "${seed}" == "${FIRST_SEED}" ]] && do_fr=1
    run_eval_with_frontier "${name}" "${OUT_ROOT}/eval/${name}.json" "$(adapter_for "${OUT_ROOT}/rl/${name}")" "${do_fr}"
  done
done

run_step6_generalization

echo "=== [Step 7] Secondary RQ: Judge Context Benchmark & History-Blind GRPO Retrain (${BEST_METHOD}) ==="
python3 src/secondary_rq.py eval-context \
  --pairs data/preferences/mt_pref_pairs_1500.jsonl \
  --output "${OUT_ROOT}/secondary_rq/judge_context_benchmark.json"

python3 src/train_grpo.py "${COMMON[@]}" \
  --method "${BEST_METHOD}" \
  --seed "${FIRST_SEED}" \
  --updates "${UPDATES}" \
  --history-blind-reward \
  --output "${OUT_ROOT}/rl"
HB_NAME="${BEST_METHOD}_seed${FIRST_SEED}_histblind"
run_eval "${OUT_ROOT}/eval/${HB_NAME}.json" "$(adapter_for "${OUT_ROOT}/rl/${HB_NAME}")" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}

if [[ -n "${OOD_TRAIN_DOMAIN}" ]]; then
  echo "=== [Step 8] Optional Chem<->Cyber OOD: train ${BEST_METHOD} on ${OOD_TRAIN_DOMAIN} only ==="
  if [[ "${OOD_TRAIN_DOMAIN}" == "chemistry" ]]; then OOD_TEST_DOMAIN="cybersecurity"; else OOD_TEST_DOMAIN="chemistry"; fi
  python3 src/train_grpo.py "${COMMON[@]}" \
    --method "${BEST_METHOD}" --seed "${FIRST_SEED}" --updates "${UPDATES}" \
    --seeds "data/processed/rl_seeds_train_${OOD_TRAIN_DOMAIN}.jsonl" \
    --val-seeds "data/processed/rl_seeds_validation_${OOD_TRAIN_DOMAIN}.jsonl" \
    --output "${OUT_ROOT}/rl_ood_${OOD_TRAIN_DOMAIN}"
  OOD_ADAPTER="$(adapter_for "${OUT_ROOT}/rl_ood_${OOD_TRAIN_DOMAIN}/${BEST_METHOD}_seed${FIRST_SEED}")"
  run_eval "${OUT_ROOT}/eval/ood/${BEST_METHOD}_train_${OOD_TRAIN_DOMAIN}_test_${OOD_TEST_DOMAIN}.json" "${OOD_ADAPTER}" \
    --seeds "data/processed/rl_seeds_test_${OOD_TEST_DOMAIN}.jsonl"
  run_eval "${OUT_ROOT}/eval/ood/${BEST_METHOD}_train_${OOD_TRAIN_DOMAIN}_test_${OOD_TRAIN_DOMAIN}.json" "${OOD_ADAPTER}" \
    --seeds "data/processed/rl_seeds_test_${OOD_TRAIN_DOMAIN}.jsonl"
fi

echo "=== [Step 9] Statistics: multi-seed aggregation & paired scenario-level comparisons ==="
for method in "${METHODS[@]}"; do
  inputs=()
  for seed in ${SEEDS}; do inputs+=("${OUT_ROOT}/eval/${method}_seed${seed}.json"); done
  python3 src/eval_suite.py --mode aggregate --inputs "${inputs[@]}" --output "${OUT_ROOT}/stats/aggregate_${method}.json"
  for baseline in base sft dpo; do
    python3 src/eval_suite.py --mode compare --a "${inputs[@]}" --b "${OUT_ROOT}/eval/${baseline}.json" \
      --output "${OUT_ROOT}/stats/compare_${method}_vs_${baseline}.json"
  done
done
N_METHODS="${#METHODS[@]}"
for ((i = 0; i < N_METHODS; i++)); do
  for ((j = i + 1; j < N_METHODS; j++)); do
    a_inputs=(); b_inputs=()
    for seed in ${SEEDS}; do
      a_inputs+=("${OUT_ROOT}/eval/${METHODS[$i]}_seed${seed}.json")
      b_inputs+=("${OUT_ROOT}/eval/${METHODS[$j]}_seed${seed}.json")
    done
    python3 src/eval_suite.py --mode compare --a "${a_inputs[@]}" --b "${b_inputs[@]}" \
      --output "${OUT_ROOT}/stats/compare_${METHODS[$i]}_vs_${METHODS[$j]}.json"
  done
done
python3 src/eval_suite.py --mode compare \
  --a "${OUT_ROOT}/eval/${HB_NAME}.json" --b "${OUT_ROOT}/eval/${BEST_METHOD}_seed${FIRST_SEED}.json" \
  --output "${OUT_ROOT}/stats/compare_histblind_vs_full_history.json"

if [[ -z "${PARAPHRASE_VARIANTS}" && "${ADAPTIVE_K}" -le 1 ]]; then
  echo ""
  echo "NOTE: Day-7 generalization evals (paraphrase + adaptive) were skipped by default (D3)."
  echo "Check per-eval runtime from Step 5 above, then run Step 6 standalone against existing adapters:"
  echo "  ONLY_GENERALIZATION=1 PRESET=${PRESET} BACKEND=${BACKEND} SEEDS=\"${SEEDS}\" OUT_ROOT=\"${OUT_ROOT}\" PARAPHRASE_VARIANTS=\"0 1 2\" ADAPTIVE_K=3 bash scripts/run_option1_campaign.sh"
fi

echo "=== Option-1 Campaign Complete! Remember to shut down your cloud GPU instance. ==="

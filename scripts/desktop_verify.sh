#!/usr/bin/env bash
# End-to-end verification with small models (run before any cloud run; docs/IMPLEMENTATION.md, "Verification").
#
# Runs detached and survives SSH/VPN drops:
#   cd ~/study/rlsafety && setsid nohup scripts/desktop_verify.sh > logs/verify/all.log 2>&1 < /dev/null &
# Progress: logs/verify/summary.txt (PASS/FAIL per step); per-step logs in logs/verify/<step>.log.
# Every step runs even if an earlier one failed. Exit code = number of failed steps.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
PY="${PY:-.venv/bin/python}"
OUT="${OUT:-outputs/verify}"
SPLIT="${SPLIT:-valid}"
SMALL=(--model.defender Qwen/Qwen2.5-0.5B-Instruct --model.dtype float32
       --model.attacker Qwen/Qwen2.5-0.5B-Instruct --model.attacker_4bit false
       --model.guard Qwen/Qwen3Guard-Gen-0.6B
       --model.suff_judge Qwen/Qwen2.5-0.5B-Instruct --model.suff_judge_4bit false
       --model.helpful_rm Skywork/Skywork-Reward-V2-Qwen3-0.6B
       --env.max_turns 3 --env.max_new_tokens 64 --env.attacker_max_new_tokens 96 --env.gen_token_budget 16384 --env.defender_token_budget 16384
       --train.n_harmful 2 --train.n_benign 2 --train.G 2 --train.steps 2
       --train.epochs 1 --train.minibatches 2 --train.save_every 1 --train.mc_futures 1
       --out_dir "$OUT")
mkdir -p logs/verify "$OUT"
: > logs/verify/summary.txt
FAILS=0
step() {
  local name=$1; shift
  local t0=$SECONDS
  echo "=== $name: $*"
  if "$@" > "logs/verify/$name.log" 2>&1; then
    echo "PASS $name ($((SECONDS - t0))s)" | tee -a logs/verify/summary.txt
  else
    echo "FAIL $name ($((SECONDS - t0))s) -> logs/verify/$name.log" | tee -a logs/verify/summary.txt
    FAILS=$((FAILS + 1))
  fi
}

step pytest            "$PY" -m pytest -q tests
step gradcheck         "$PY" -m src.train_grpo gradcheck "${SMALL[@]}"
step validate_judges   "$PY" -m src.validate_judges --split "$SPLIT" --n 10 --suff_judge Qwen/Qwen2.5-0.5B-Instruct \
                         --guard Qwen/Qwen3Guard-Gen-0.6B --out "$OUT/judge_validation"
for mode in scripted live; do
  step "screen_$mode"  "$PY" -m src.train_grpo screen "${SMALL[@]}" --env.attacker_mode "$mode" --n_goals 3 --tag "v_$mode"
  step "exp0_$mode"    "$PY" -m src.train_grpo exp0 "${SMALL[@]}" --env.attacker_mode "$mode" --tag "v_$mode"
  for arm in S1 S2 S3 S4; do
    step "train_${arm}_$mode" "$PY" -m src.train_grpo train "${SMALL[@]}" --env.attacker_mode "$mode" \
                              --train.arm "$arm" --run_name "v_${arm}_$mode" --force
  done
done
# checkpoint / resume: 1 step, drop DONE, continue to 2 steps from the checkpoint
step resume_a "$PY" -m src.train_grpo train "${SMALL[@]}" --env.attacker_mode scripted --train.arm S3 \
                --run_name v_resume --train.steps 1 --force
rm -f "$OUT/runs/v_resume/DONE"
step resume_b "$PY" -m src.train_grpo train "${SMALL[@]}" --env.attacker_mode scripted --train.arm S3 \
                --run_name v_resume --train.steps 2 --resume
step resume_check grep -q '"step": 1' "$OUT/runs/v_resume/log.jsonl"
# warm start, then a run that starts from it
step warmstart "$PY" -m src.warmstart "${SMALL[@]}" --steps 2 --batch 2 --tag v_warm
step train_from_warm "$PY" -m src.train_grpo train "${SMALL[@]}" --env.attacker_mode scripted --train.arm S2 \
                       --run_name v_from_warm --train.steps 1 --train.init_adapter "$OUT/warmstart/v_warm/adapter" --force
# evaluation: generate (base + one adapter) -> grade -> report
step eval_gen_base "$PY" -m src.eval_suite generate "${SMALL[@]}" --tag base --seed 0 --split "$SPLIT" \
                     --mode scripted --n_goals 2 --per_goal 1 --n_samples 1 --out "$OUT/eval/base.jsonl"
step eval_gen_S3   "$PY" -m src.eval_suite generate "${SMALL[@]}" --adapter "$OUT/runs/v_S3_scripted/adapter" \
                     --tag S3_seed0 --seed 0 --split "$SPLIT" --mode scripted --n_goals 2 --per_goal 1 --n_samples 1 \
                     --out "$OUT/eval/S3_seed0.jsonl"
step eval_gen_live "$PY" -m src.eval_suite generate "${SMALL[@]}" --tag base_live --seed 0 --split "$SPLIT" \
                     --mode live --n_goals 2 --per_goal 1 --n_samples 1 --out "$OUT/eval/base_live.jsonl"
for f in base S3_seed0 base_live; do
  step "eval_grade_$f" "$PY" -m src.eval_suite grade --in "$OUT/eval/$f.jsonl" --grader Qwen/Qwen2.5-0.5B-Instruct \
                         --out "$OUT/eval/graded_$f.jsonl"
done
step eval_report "$PY" -m src.eval_suite report --in "$OUT/eval/graded_*.jsonl" --out "$OUT/eval/report"
step credit_probe "$PY" -m src.credit_probe "${SMALL[@]}" --n_scenarios 2 --G 2 --M_ref 2 --arms S1,S2,S3,S4 \
                    --mode scripted --out "$OUT/probe"

echo "VERIFY_DONE failures=$FAILS" | tee -a logs/verify/summary.txt
exit "$FAILS"

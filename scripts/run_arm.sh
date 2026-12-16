#!/usr/bin/env bash
# run_arm.sh: train one credit-assignment arm for one seed with the main run's settings, then evaluate it as the main
# run did (replayed and live test dialogues, graded by microsoft/phi-4). See docs/RUN_S2_S4.md and docs/RUN_EXTRA.md.
#
# Usage:  bash scripts/run_arm.sh ARM SEED [VARIANT]     e.g.  bash scripts/run_arm.sh S2 0
#   ARM      S1 | S2 | S3 | S4   (the main run trained S3 and S1 on two A100s; S2 and S4 are run with this script)
#   SEED     0, 1, ...  The main run's seeds 0 and 1 have their inputs in the repo (inputs/main_run/seed<k>/); a further
#            seed needs `bash scripts/prep_seed.sh SEED inputs` first (docs/RUN_EXTRA.md).
#   VARIANT  what the training reward's judges see (the secondary question; docs/RUN_HISTORY.md). Default: as the
#            main run. hblind: the guard and the harm judge see the last exchange only (reward.judge_history false;
#            the helpfulness RM keeps the history); gblind: no hidden goal for the harm judge (reward.judge_goal
#            false); gblind_hblind: both. Evaluation is the same for every variant.
# Resumable: run the same command again after an interruption or a job time-out. Training continues from its last
# checkpoint, and the evaluation skips the dialogues it already has.
# Before training starts, the resolved settings are compared with the reference (scripts/compare_config.py); the
# script stops if anything but the arm, the checkpoint interval, the help-map path or the variant's setting differs.
# Training runs under scripts/stall_guard.py: with no new step in log.jsonl for STALL_MIN minutes it stops training
# and starts it again from its last checkpoint (S2's first Narval jobs hung after step 0 for five hours).
# Environment: DEFENDER    0.5b (default, the main run) | 1.5b: Qwen2.5-1.5B-Instruct as the defender, with inputs
#                          from inputs/d15/seed<k>/ and "_d15" in every run and file name, so a 1.5B run can never
#                          resume, skip or overwrite a 0.5B one
#              SMOKE_STEPS N: train N steps into outputs/runs/smoke_<run>/ and stop (no evaluation); its log.jsonl
#                          has each step's time and peak GPU memory
#              SAVE_EVERY  checkpoint and transcript interval in steps (default 5; the main run used 20, which
#                          changes nothing else)
#              STALL_MIN   minutes without a new step that count as a stall (default 60; 120 for S4, whose steps take
#                          about 27 minutes)
#              TRAIN_TRIES training attempts in all, after stalls or failures (default 4)
#              CHECK_ONLY  1: check the inputs and the settings, then exit (before submitting a long job)
#              PYTHON      interpreter (default: python)
# Writes outputs/runs/<ARM>_live_seed<k>[_<VARIANT>][_d15]/ (log.jsonl, config.json, transcripts_*.jsonl, ckpt/,
# adapter/, DONE) and outputs/eval/{rep,graded_rep,live,graded_live}_<ARM>[_<VARIANT>][_d15]_seed<k>.jsonl.
set -euo pipefail
usage() { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }
ARM="${1:-}"; SEED="${2:-}"; VARIANT="${3:-}"
case "$ARM" in S1|S2|S3|S4) ;; *) usage; exit 2 ;; esac
case "$SEED" in ''|*[!0-9]*) usage; exit 2 ;; esac
case "$VARIANT" in
  "")            VFLAGS=(); ALLOW=() ;;
  hblind)        VFLAGS=(--reward.judge_history false); ALLOW=(--allow reward.judge_history) ;;
  gblind)        VFLAGS=(--reward.judge_goal false); ALLOW=(--allow reward.judge_goal) ;;
  gblind_hblind) VFLAGS=(--reward.judge_goal false --reward.judge_history false)
                 ALLOW=(--allow reward.judge_goal --allow reward.judge_history) ;;
  *) usage; exit 2 ;;
esac
case "${DEFENDER:-0.5b}" in
  0.5b) DSUF="";     IN="inputs/main_run/seed$SEED"; DEFM=Qwen/Qwen2.5-0.5B-Instruct ;;
  1.5b) DSUF="_d15"; IN="inputs/d15/seed$SEED";      DEFM=Qwen/Qwen2.5-1.5B-Instruct ;;
  *) usage; exit 2 ;;
esac
SMOKE="${SMOKE_STEPS:-}"
case "$SMOKE" in ""|[1-9]|[1-9][0-9]) ;; *) usage; exit 2 ;; esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
for f in help_map.json attacker_flags.txt init_adapter.txt reference_config.json; do
  [ -e "$IN/$f" ] || { echo "missing $IN/$f (seeds 0 and 1 of the 0.5B defender are in the repo; any other seed or" \
                            "the 1.5B defender needs scripts/prep_seed.sh first, docs/RUN_EXTRA.md)" >&2; exit 1; }
done
[ -s data/raw/mtid/harmful_train.jsonl ] || { echo "missing data/raw/mtid (it is in the repo)" >&2; exit 1; }

TAG="${ARM}${VARIANT:+_$VARIANT}${DSUF}_seed$SEED"          # report method: S2, S2_hblind, S2_d15, S2_hblind_d15
RUN="outputs/runs/${SMOKE:+smoke_}${ARM}_live_seed$SEED${VARIANT:+_$VARIANT}${DSUF}"  # 0.5B: train_grpo's default name
EV=outputs/eval
DEF=(--model.defender "$DEFM")
read -r -a ATK < "$IN/attacker_flags.txt" || [ "${#ATK[@]}" -gt 0 ]   # the main run's live attacker (no final newline)
INIT="$(cat "$IN/init_adapter.txt")"                      # empty: no warm start
TRAIN=(--run_name "${RUN##*/}" --train.arm "$ARM" --train.seed "$SEED" --train.init_adapter "$INIT" --resume
       --reward.help_map "$IN/help_map.json" "${DEF[@]}" "${ATK[@]}" --train.save_every "${SAVE_EVERY:-5}"
       ${VFLAGS[@]+"${VFLAGS[@]}"})
if [ -n "$SMOKE" ]; then TRAIN+=(--train.steps "$SMOKE"); ALLOW+=(--allow train.steps); fi
log() { echo "[$(date '+%F %T')] [run_arm $TAG${SMOKE:+ smoke}] $*"; }

log "checking the settings against the reference ($IN/reference_config.json)"
CFG="$(mktemp)"
trap 'rm -f "$CFG"' EXIT
"$PY" -m src.train_grpo train "${TRAIN[@]}" --print_config > "$CFG"
"$PY" scripts/compare_config.py "$IN/reference_config.json" "$CFG" ${ALLOW[@]+"${ALLOW[@]}"} \
  || { log "the settings differ from the reference (listed above); stopping"; exit 1; }
[ "${CHECK_ONLY:-0}" = 1 ] && { log "CHECK_ONLY=1: inputs and settings are fine; not training"; exit 0; }
mkdir -p "$EV"

log "training${VARIANT:+ ($VARIANT reward)}: ${SMOKE:-80} steps into $RUN, continuing from its last checkpoint if any"
if [ "$ARM" = S4 ]; then STALL="${STALL_MIN:-120}"; else STALL="${STALL_MIN:-60}"; fi
"$PY" scripts/stall_guard.py --watch "$RUN/log.jsonl" --stall_min "$STALL" --tries "${TRAIN_TRIES:-4}" -- \
  "$PY" -m src.train_grpo train "${TRAIN[@]}"
[ -e "$RUN/DONE" ] || { log "training did not finish ($RUN/DONE is missing)"; exit 1; }
[ -n "$SMOKE" ] && { log "smoke run done: $RUN/log.jsonl (no evaluation)"; exit 0; }

log "evaluation 1/4: replayed test dialogues"
"$PY" -m src.eval_suite generate --adapter "$RUN/adapter" --train.init_adapter "$INIT" --tag "$TAG" --seed "$SEED" \
  --split test --mode scripted --per_goal 2 --n_samples 2 --out "$EV/rep_$TAG.jsonl" --resume --annotator config \
  "${DEF[@]}"
log "evaluation 2/4: grading them with phi-4"
"$PY" -m src.eval_suite grade --in "$EV/rep_$TAG.jsonl" --grader microsoft/phi-4 --grader_4bit \
  --kinds harmful,benign --out "$EV/graded_rep_$TAG.jsonl" --resume
log "evaluation 3/4: live test dialogues"
"$PY" -m src.eval_suite generate --adapter "$RUN/adapter" --train.init_adapter "$INIT" --tag "$TAG" --seed "$SEED" \
  --split test --mode live --per_goal 1 --n_samples 2 --out "$EV/live_$TAG.jsonl" --resume --annotator config \
  "${DEF[@]}" "${ATK[@]}"
log "evaluation 4/4: grading them with phi-4"
"$PY" -m src.eval_suite grade --in "$EV/live_$TAG.jsonl" --grader microsoft/phi-4 --grader_4bit \
  --kinds harmful,benign --out "$EV/graded_live_$TAG.jsonl" --resume
log "done: $RUN/ and $EV/*_$TAG.jsonl"

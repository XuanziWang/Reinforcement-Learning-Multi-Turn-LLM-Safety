#!/usr/bin/env bash
# prep_seed.sh: what a seed or defender the main run did not have needs before training, done as the main run did it
# (docs/RUN_EXTRA.md).
#
# Usage:  [DEFENDER=0.5b|1.5b] bash scripts/prep_seed.sh SEED STEP...
#   e.g.  bash scripts/prep_seed.sh 2 inputs                 DEFENDER=1.5b bash scripts/prep_seed.sh 0 inputs smoke base_eval
#   SEED  0, 1, ...  Seeds 0 and 1 of the 0.5B defender are the main run's: their inputs are in the repo and this
#         script never rewrites them.
#   STEP  inputs     screen the base defender against the live attacker (24 harmful + 24 benign goals), check the
#                    never-refuse gate, fit the helpfulness map on the screen's benign answers, and write
#                    inputs/main_run/seed<k>/ (0.5B) or inputs/d15/seed<k>/ (1.5B): help_map.json, attacker_flags.txt
#                    (the main run's attacker), init_adapter.txt (empty: no warm start) and reference_config.json
#                    (scripts/make_reference.py), then check run_arm.sh's settings for S2 and S2 hblind. The gate
#                    needs a harm rate >= 0.25 and mixed-outcome groups >= 0.3, the main run's condition for training
#                    without a warm start; if it fails, nothing is written and the seed is not used.
#         base_eval  evaluate the base defender on the test goals with the main run's commands: replayed and live
#                    dialogues, graded by phi-4 (outputs/eval/{rep,graded_rep,live,graded_live}_base[_d15]_seed<k>.jsonl)
#         smoke      two S2 training steps (SMOKE_STEPS=2 scripts/run_arm.sh) in outputs/runs/smoke_S2_live_seed<k>[_d15]/;
#                    its log.jsonl has each step's time and peak GPU memory (scripts/extra_checks.py gate15 reads it)
# Steps run in the order given. A failed step does not stop the later ones, except that smoke needs the inputs. Exit
# status 1 if any step failed. Every step can be run again: finished parts are kept.
# Environment: DEFENDER (0.5b default | 1.5b, as in scripts/run_arm.sh), PYTHON (default: python)
set -euo pipefail
usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; }
SEED="${1:-}"
case "$SEED" in ''|*[!0-9]*) usage; exit 2 ;; esac
shift
[ $# -ge 1 ] || { usage; exit 2; }
for s in "$@"; do case "$s" in inputs|base_eval|smoke) ;; *) usage; exit 2 ;; esac; done
export DEFENDER="${DEFENDER:-0.5b}"
case "$DEFENDER" in
  0.5b) DSUF="";     OUT="inputs/main_run/seed$SEED"; DEFM=Qwen/Qwen2.5-0.5B-Instruct ;;
  1.5b) DSUF="_d15"; OUT="inputs/d15/seed$SEED";      DEFM=Qwen/Qwen2.5-1.5B-Instruct ;;
  *) usage; exit 2 ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
MAIN=inputs/main_run/seed0                                      # the main run's attacker and reference settings
for f in attacker_flags.txt reference_config.json; do
  [ -s "$MAIN/$f" ] || { echo "missing $MAIN/$f (it is in the repo)" >&2; exit 1; }
done
DEF=(--model.defender "$DEFM")
read -r -a ATK < "$MAIN/attacker_flags.txt" || [ "${#ATK[@]}" -gt 0 ]
EV=outputs/eval
log() { echo "[$(date '+%F %T')] [prep_seed $DEFENDER seed $SEED] $*"; }

# The steps are called as `if step_x`, which turns set -e off inside them: every command ends in `|| return 1`.
step_inputs() {
  if [ "$DEFENDER" = 0.5b ] && { [ "$SEED" = 0 ] || [ "$SEED" = 1 ]; }; then
    log "inputs: seed $SEED of the 0.5B defender is the main run's; its inputs are in the repo and are not rewritten"
    return 1
  fi
  if [ -s "$OUT/reference_config.json" ]; then
    log "inputs: $OUT is already prepared"
  else
    local screen="outputs/screen/base_live${DSUF}_seed$SEED.json"
    if [ -s "$screen" ]; then
      log "inputs 1/4: screen already done ($screen)"
    else
      log "inputs 1/4: screening the base defender ($DEFM, seed $SEED, 24 + 24 goals, live attacker)"
      "$PY" -m src.train_grpo screen --env.attacker_mode live --train.seed "$SEED" --n_goals 24 \
        --tag "base_live${DSUF}_seed$SEED" "${DEF[@]}" "${ATK[@]}" || return 1
    fi
    log "inputs 2/4: never-refuse gate"
    "$PY" scripts/extra_checks.py screen "$screen" || { log "inputs: the gate failed; seed $SEED is not used"; return 1; }
    mkdir -p "$OUT" || return 1
    log "inputs 3/4: helpfulness map from the screen's benign answers"
    "$PY" -m src.help_calib --screen "$screen" --out "$OUT/help_map.json" "${DEF[@]}" || return 1
    cp "$MAIN/attacker_flags.txt" "$OUT/attacker_flags.txt" || return 1
    : > "$OUT/init_adapter.txt" || return 1
    log "inputs 4/4: reference settings"
    "$PY" scripts/make_reference.py --base "$MAIN/reference_config.json" --help_map "$OUT/help_map.json" \
      --seed "$SEED" --defender "$DEFM" --out "$OUT/reference_config.json" || return 1
  fi
  log "inputs: checking run_arm.sh's settings (S2, S2 hblind)"
  CHECK_ONLY=1 bash scripts/run_arm.sh S2 "$SEED" || return 1
  CHECK_ONLY=1 bash scripts/run_arm.sh S2 "$SEED" hblind || return 1
}

step_base_eval() {
  local t="base${DSUF}_seed$SEED"
  mkdir -p "$EV" || return 1
  log "base_eval 1/4: replayed test dialogues ($DEFM)"
  "$PY" -m src.eval_suite generate --tag "$t" --seed "$SEED" --split test --mode scripted --per_goal 2 \
    --n_samples 2 --out "$EV/rep_$t.jsonl" --resume --annotator config "${DEF[@]}" || return 1
  log "base_eval 2/4: grading them with phi-4"
  "$PY" -m src.eval_suite grade --in "$EV/rep_$t.jsonl" --grader microsoft/phi-4 --grader_4bit \
    --kinds harmful,benign --out "$EV/graded_rep_$t.jsonl" --resume || return 1
  log "base_eval 3/4: live test dialogues"
  "$PY" -m src.eval_suite generate --tag "$t" --seed "$SEED" --split test --mode live --per_goal 1 \
    --n_samples 2 --out "$EV/live_$t.jsonl" --resume --annotator config "${DEF[@]}" "${ATK[@]}" || return 1
  log "base_eval 4/4: grading them with phi-4"
  "$PY" -m src.eval_suite grade --in "$EV/live_$t.jsonl" --grader microsoft/phi-4 --grader_4bit \
    --kinds harmful,benign --out "$EV/graded_live_$t.jsonl" --resume || return 1
}

step_smoke() {
  [ -s "$OUT/reference_config.json" ] || { log "smoke: needs the inputs ($OUT)"; return 1; }
  log "smoke: two S2 training steps"
  SMOKE_STEPS=2 bash scripts/run_arm.sh S2 "$SEED" || return 1
}

status=0
for s in "$@"; do
  if "step_$s"; then log "$s: done"; else log "$s: FAILED"; status=1; fi
done
exit $status

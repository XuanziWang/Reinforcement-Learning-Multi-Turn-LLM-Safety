#!/usr/bin/env bash
# submit_extra.sh: submit every job of the extra runs (docs/RUN_EXTRA.md) with their dependencies, in one go.
#
# Usage:  ACCT=<allocation> bash scripts/submit_extra.sh           e.g.  ACCT=def-bereyhia bash scripts/submit_extra.sh
#         DRY_RUN=1 ACCT=<allocation> bash scripts/submit_extra.sh  print the sbatch commands, submit nothing
# Run it on a login node from the repo root, after `git pull` and the checks in docs/RUN_EXTRA.md step 2.
# Jobs (GPU jobs: one A100, 64 GB, expandable CUDA segments, the flags the Narval runs needed):
#   prep05-s2           0.5B seed 2 inputs (screen, never-refuse gate, help map, reference)            1.5 h
#   base05-s2           base 0.5B evaluated with seed 2                                                  2 h
#   prep15-s0           1.5B seed 0 inputs, 2-step smoke run, base 1.5B evaluation                       3 h
#   prep15-s1/-s2       1.5B seeds 1 and 2 inputs and base 1.5B evaluation                               3 h
#   gate15              1.5B go/no-go (CPU)                         after prep15-s0, -s1, -s2 succeed    30 min
#   S4-s2 S1-s2 S3-s2 S2-s2 S2-hblind-s2  0.5B seed 2               after prep05-s2 succeeds     30/16/16/12/12 h
#   S2-d15-s<k> S2-hblind-d15-s<k>, k = 0 1 2                       after gate15 succeeds              24 h
# A job whose dependency failed never starts (squeue shows DependencyNeverSatisfied): cancel it (docs step 4).
# The job ids are appended to outputs/extra_jobs.txt.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${ACCT:?set ACCT to your Slurm allocation, e.g. ACCT=def-bereyhia bash scripts/submit_extra.sh}"
DRY="${DRY_RUN:-0}"
GPU=(--account="$ACCT" --gpus-per-node=a100:1 --mem=64G)
ENV05="ALL,DEFENDER=0.5b,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
ENV15="ALL,DEFENDER=1.5b,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
LOG=outputs/extra_jobs.txt
[ "$DRY" = 1 ] || mkdir -p outputs
n=0

# sub NAME SBATCH-ARGS... : submit, print "NAME ID", and set JOB to the id
sub() {
  local name="$1"; shift
  if [ "$DRY" = 1 ]; then
    n=$((n + 1)); JOB="dry$n"
    echo "sbatch --parsable --job-name=$name $*"
  else
    JOB="$(sbatch --parsable --job-name="$name" "$@")"; JOB="${JOB%%;*}"
    echo "$(date '+%F %T') $name $JOB" >> "$LOG"
  fi
  printf '%-18s %s\n' "$name" "$JOB"
}

echo "== preparation (start now)"
sub prep05-s2 "${GPU[@]}" --time=1:30:00 --export="$ENV05" scripts/prep_seed.slurm 2 inputs;          P05="$JOB"
sub base05-s2 "${GPU[@]}" --time=2:00:00 --export="$ENV05" scripts/prep_seed.slurm 2 base_eval
sub prep15-s0 "${GPU[@]}" --time=3:00:00 --export="$ENV15" scripts/prep_seed.slurm 0 inputs smoke base_eval; P0="$JOB"
sub prep15-s1 "${GPU[@]}" --time=3:00:00 --export="$ENV15" scripts/prep_seed.slurm 1 inputs base_eval;     P1="$JOB"
sub prep15-s2 "${GPU[@]}" --time=3:00:00 --export="$ENV15" scripts/prep_seed.slurm 2 inputs base_eval;     P2="$JOB"
sub gate15 --account="$ACCT" --dependency="afterok:$P0:$P1:$P2" scripts/gate15.slurm;                       G="$JOB"

echo "== 0.5B seed 2 (after prep05-s2)"
D05="--dependency=afterok:$P05"
sub S4-s2        "${GPU[@]}" --time=30:00:00 --export="$ENV05" "$D05" scripts/run_arm.slurm S4 2
sub S1-s2        "${GPU[@]}" --time=16:00:00 --export="$ENV05" "$D05" scripts/run_arm.slurm S1 2
sub S3-s2        "${GPU[@]}" --time=16:00:00 --export="$ENV05" "$D05" scripts/run_arm.slurm S3 2
sub S2-s2        "${GPU[@]}" --time=12:00:00 --export="$ENV05" "$D05" scripts/run_arm.slurm S2 2
sub S2-hblind-s2 "${GPU[@]}" --time=12:00:00 --export="$ENV05" "$D05" scripts/run_arm.slurm S2 2 hblind

echo "== 1.5B defender (after gate15)"
for k in 0 1 2; do
  sub "S2-d15-s$k"        "${GPU[@]}" --time=24:00:00 --export="$ENV15" --dependency="afterok:$G" \
    scripts/run_arm.slurm S2 "$k"
  sub "S2-hblind-d15-s$k" "${GPU[@]}" --time=24:00:00 --export="$ENV15" --dependency="afterok:$G" \
    scripts/run_arm.slurm S2 "$k" hblind
done
[ "$DRY" = 1 ] && echo "(dry run: nothing submitted)" || echo "submitted; ids in $LOG"

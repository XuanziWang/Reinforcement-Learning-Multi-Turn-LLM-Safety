#!/bin/bash
# gate15.slurm: the 1.5B go/no-go (scripts/extra_checks.py gate15; docs/RUN_EXTRA.md) as a CPU job. It exits 1 on
# "no go", so the 1.5B training jobs that depend on it (--dependency=afterok) never start.
#SBATCH --job-name=rls-gate15
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
module load python/3.11.5 2>/dev/null || true
source .venv/bin/activate
export PYTHONUNBUFFERED=1
echo "=== job ${SLURM_JOB_ID:-?} on $(hostname): 1.5B go/no-go"
python scripts/extra_checks.py gate15 "$@"

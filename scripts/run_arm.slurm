#!/bin/bash
# run_arm.slurm: scripts/run_arm.sh as a Slurm job, one arm and one seed per job. See docs/RUN_S2_S4.md.
#   sbatch --account=<allocation> scripts/run_arm.slurm S2 0
#   sbatch --account=<allocation> scripts/run_arm.slurm S2 0 hblind     # history-blind reward (docs/RUN_HISTORY.md)
# After a time-out, submit the same command again: training continues from its last checkpoint (every 5 steps) and the
# evaluation skips what it already has. To queue the continuation in advance:
#   sbatch --account=<allocation> --dependency=afterany:<job id> scripts/run_arm.slurm S4 0
# The models must already be in HF_HOME (scripts/download_models.sh on a login node): jobs run offline.
# The module, venv and cache defaults follow smoke.slurm (branch infra/slurm-gpu-training); adjust them to your cluster.
#SBATCH --job-name=rls-arm
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: sbatch [options] scripts/run_arm.slurm ARM SEED [VARIANT]" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:-.}"

module load python/3.11.5 2>/dev/null || true
source .venv/bin/activate

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/huggingface-cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname): $1 seed $2${3:+ ($3)}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bash scripts/run_arm.sh "$@"

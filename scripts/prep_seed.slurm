#!/bin/bash
# prep_seed.slurm: scripts/prep_seed.sh as a Slurm job (docs/RUN_EXTRA.md). scripts/submit_extra.sh submits these.
#   sbatch --account=<allocation> --gpus-per-node=a100:1 --mem=64G \
#     --export=ALL,DEFENDER=1.5b,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/prep_seed.slurm 0 inputs smoke base_eval
# The models must already be in HF_HOME (scripts/download_models.sh on a login node): jobs run offline.
#SBATCH --job-name=rls-prep
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[ $# -ge 2 ] || { echo "usage: sbatch [options] scripts/prep_seed.slurm SEED STEP..." >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:-.}"

module load python/3.11.5 2>/dev/null || true
source .venv/bin/activate

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/huggingface-cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname): prep_seed ${DEFENDER:-0.5b} seed $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
bash scripts/prep_seed.sh "$@"

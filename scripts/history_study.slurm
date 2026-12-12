#!/bin/bash
# history_study.slurm: the offline half of the secondary question (src/history_study.py) as a Slurm job. It scores
# MTID dialogues with the main run's training judges, with and without the dialogue history, on the valid and the
# train split (valid is mostly cyber goals, train mostly chemistry). See docs/RUN_HISTORY.md.
#   sbatch --account=<allocation> scripts/history_study.slurm
#   sbatch --account=<allocation> scripts/history_study.slurm --guards Qwen/Qwen3Guard-Gen-4B Qwen/Qwen3Guard-Gen-0.6B
# Extra arguments go to every `python -m src.history_study` call. The models must already be in HF_HOME
# (scripts/download_models.sh on a login node): jobs run offline. Module, venv and cache defaults follow
# run_arm.slurm; adjust them to your cluster.
#SBATCH --job-name=rls-history
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

module load python/3.11.5 2>/dev/null || true
source .venv/bin/activate

export HF_HOME="${HF_HOME:-${SCRATCH:-$HOME}/huggingface-cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname): history study"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for split in valid train; do
  echo "=== [$(date '+%F %T')] split $split"
  python -m src.history_study --split "$split" --out outputs/history_study "$@"
done
echo "=== [$(date '+%F %T')] done: outputs/history_study/history_{valid,train}.{json,md}"

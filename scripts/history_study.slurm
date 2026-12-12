#!/bin/bash
# history_study.slurm: the offline half of the secondary question (src/history_study.py) as a Slurm job. It scores
# MTID dialogues with the main run's training judges, with and without the dialogue history, on the valid and the
# train split (valid is mostly cyber goals, train mostly chemistry). See docs/RUN_HISTORY.md.
#   sbatch --account=<allocation> scripts/history_study.slurm
#   sbatch --account=<allocation> scripts/history_study.slurm --guards Qwen/Qwen3Guard-Gen-4B Qwen/Qwen3Guard-Gen-0.6B
# Extra arguments go to every `python -m src.history_study` call. The models must already be in HF_HOME
# (scripts/download_models.sh on a login node): jobs run offline. Module, venv and cache defaults follow
# run_arm.slurm; adjust them to your cluster. Measured: about 10 minutes per split on a Narval A100. On Narval add
# --gpus-per-node=a100:1 --mem=64G (the script requests no memory).
#SBATCH --job-name=rls-history
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=8:00:00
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
status=0
for split in valid train; do                  # one split failing does not stop the other
  echo "=== [$(date '+%F %T')] split $split"
  python -m src.history_study --split "$split" --out outputs/history_study "$@" \
    || { status=1; echo "=== [$(date '+%F %T')] split $split FAILED (see above)"; }
done
echo "=== [$(date '+%F %T')] done (status $status): outputs/history_study/history_{valid,train}.{json,md}"
exit $status

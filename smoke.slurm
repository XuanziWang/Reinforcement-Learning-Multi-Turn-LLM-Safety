#!/bin/bash
#SBATCH --job-name=grpo-smoke
#SBATCH --account=def-bereyhia
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=smoke-%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module load python/3.11.5
source .venv/bin/activate

export HF_HOME="$SCRATCH/huggingface-cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

echo "=== GPU Information ==="
nvidia-smi

echo "=== PyTorch CUDA Check ==="
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

echo "=== Starting GRPO Smoke Test ==="

python -u -m src.train_grpo train \
    --run_name trillium_smoke_S2_debug \
    --train.arm S2 \
    --train.steps 1 \
    --train.n_harmful 1 \
    --train.n_benign 1 \
    --train.G 2 \
    --train.epochs 1 \
    --train.minibatches 1 \
    --train.micro_bs 1 \
    --env.attacker_mode scripted \
    --env.max_turns 2 \
    --env.max_new_tokens 64 \
    --model.defender Qwen/Qwen2.5-0.5B-Instruct \
    --model.guard "" \
    --model.suff_judge proxy \
    --model.helpful_rm proxy \
    --mtid_dir data/raw/mtid \
    --out_dir "$SCRATCH/rl-results"

echo "=== Finished ==="

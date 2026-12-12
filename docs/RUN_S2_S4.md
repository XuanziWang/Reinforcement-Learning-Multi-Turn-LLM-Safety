# Running S2 and S4 with the main run's settings

The main run trains the four credit-assignment arms with a 0.5B defender: 80 GRPO steps per arm, two seeds. S3 and S1
ran on two A100 40 GB GPUs on Dec 7-8, 2026. This guide runs S2 and S4 on other GPUs so that all four arms stay
comparable.

Everything the runs read is in the repository. `scripts/run_arm.sh` checks the settings against the main run's before
it trains, and stops if they differ. The design and the main run's results are in `docs/IMPLEMENTATION.md`.

## What is in the repository

| path | what |
|---|---|
| `data/raw/` | MTID (AGPL-3.0) and HarmBench (MIT), byte for byte the files the main run used (`data/raw/README.md`) |
| `inputs/main_run/seed0/`, `seed1/` | the main run's inputs for each seed: helpfulness calibration, attacker flags, an empty warm-start file and the reference `config.json` (`inputs/README.md`) |
| `scripts/run_arm.sh` | one arm and one seed: settings check, training, evaluation |
| `scripts/run_arm.slurm` | `run_arm.sh` as a Slurm job |
| `scripts/download_models.sh` | downloads the six models, for compute nodes without internet |
| `scripts/compare_config.py` | the settings check |

## Requirements

- **GPU:** one NVIDIA GPU with at least 40 GB per run. Training peaked at 31.9 GB (33.5 GB reserved) on an A100 40 GB,
  and S4 fitted on the same GPU in the pilot. On out-of-memory, generation and scoring halve their batch and retry;
  the training update does not.
- **Host RAM:** the training process peaked at 18 GB.
- **Disk:**
  - about 60 GB for the model cache;
  - about 150 MB per run directory, mostly the checkpoint and the adapter;
  - about 10 MB of evaluation files per arm and seed.
- **Software:** Linux with CUDA, because the judge and the grader load in 4-bit with bitsandbytes. Python 3.11 or
  3.12 with `requirements.txt`.
  - The benches used Python 3.12, torch 2.15 (cu132), transformers 5.26, peft 0.22, bitsandbytes 0.50 and accelerate
    1.16.
  - The code also compiles under Python 3.11.

## 1. Code

In your clone of this repository:

```bash
git fetch origin
git checkout impl/dev-design-fixes
git pull
```

## 2. Python environment

```bash
python -m venv .venv               # or reuse an existing .venv, e.g. the one smoke.slurm uses
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests          # about 30 s
```

## 3. Models

Cluster jobs usually run without internet. Download the models first, where there is internet (a login node), into the
cache the jobs will use:

```bash
HF_HOME=$SCRATCH/huggingface-cache bash scripts/download_models.sh
```

| role | model | precision |
|---|---|---|
| defender (trained, LoRA) | `Qwen/Qwen2.5-0.5B-Instruct` | bf16 |
| live attacker and benign user | `Qwen/Qwen2.5-1.5B-Instruct` | bf16 |
| guard | `Qwen/Qwen3Guard-Gen-4B` | bf16 |
| harm judge | `Qwen/Qwen3-8B` | 4-bit |
| helpfulness reward model | `Skywork/Skywork-Reward-V2-Qwen3-0.6B` | bf16 |
| independent grader (evaluation only) | `microsoft/phi-4` | 4-bit |

All six are public; no Hugging Face token is needed. The download is about 60 GB.

## 4. Check the setup

```bash
CHECK_ONLY=1 bash scripts/run_arm.sh S2 0
```

This prints `settings match the main run`. Without a GPU it still works, since it loads no model. The check:
- confirms that the data and the seed's inputs are present;
- builds the training config from the script's arguments (`python -m src.train_grpo train ... --print_config`);
- compares that config with `inputs/main_run/seed0/reference_config.json`.

Only three settings may differ:
- the arm;
- the checkpoint interval;
- the path of the helpfulness map (its values are compared).

## 5. Run

There are four runs: S2 and S4, each on seeds 0 and 1. They are independent, so run them at the same time on four GPUs
if you can.

On Slurm:

```bash
COMMON=(--account=<allocation> --gpus-per-node=a100:1 --mem=64G
        --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
for seed in 0 1; do sbatch "${COMMON[@]}" --time=16:00:00 scripts/run_arm.slurm S2 $seed; done
for seed in 0 1; do sbatch "${COMMON[@]}" --time=30:00:00 scripts/run_arm.slurm S4 $seed; done
```

`scripts/run_arm.slurm` follows `smoke.slurm` (branch `infra/slurm-gpu-training`):
- it loads `python/3.11.5`, activates `.venv` and uses `HF_HOME=$SCRATCH/huggingface-cache`;
- it sets `HF_HUB_OFFLINE=1`;
- it asks for 24 h on one GPU, and no memory.

The flags above are what the Narval runs needed:
- **`--mem=64G`:** the script requests no memory, and the cluster's default is too small.
- **`--gpus-per-node=a100:1`:** the GPU type of every main-run arm.
- **`expandable_segments:True`:** a PyTorch allocator setting.
  - S2's first pair of jobs ran without it, printed allocator out-of-memory warnings, and hung after step 0 for five
    hours.
  - The resubmitted pair used it and finished, as did every later run with it.
  - It changes how GPU memory is managed, not the results.
- **`--time`:** S2 takes about 7 h; S4 about 25 h, more than one 24-hour job (see below).

Adjust these to your cluster. Training also runs under `scripts/stall_guard.py`, which restarts a stalled run from its
last checkpoint (`docs/RUN_HISTORY.md` section 3).

Without Slurm, one GPU per run:

```bash
CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_arm.sh S2 0 > run_S2_seed0.log 2>&1 &
```

Each run does four things, in order:
1. the settings check;
2. 80 training steps, each on 16 scenarios (8 harmful, 8 benign) × 6 plays, against the live attacker;
3. the evaluation on the held-out test goals:
   - replayed MTID dialogues, then grading by phi-4;
   - live dialogues, then grading by phi-4;
4. a summary line.

It writes `outputs/runs/<arm>_live_seed<k>/` and `outputs/eval/*_<arm>_seed<k>.jsonl`.

**Time on an A100 40 GB** (measured; S3 and S1 on the bench A100s, S2 and S4 on Narval):

| arm | per step | 80 steps | evaluation |
|---|---|---|---|
| S3 | 440 s | 9.8 h | 25 min |
| S1 | 485 s | 10.8 h | 25 min |
| S2 | 296 s | 6.7 h | 25 min |
| S4 | 1,060-1,090 s | 23.7-24.4 h | 25 min |

S4 samples two fresh futures for every turn (Monte Carlo return-to-go). That makes it the slow arm: about 3.6 times
an S2 step on Narval. Other GPUs give other times. Start S4 first.

### Time limits and resuming

Run the same command again after an interruption or a time-out:
- **Training** continues from the last checkpoint, taken every 5 steps (`SAVE_EVERY=5`; the main run used 20, which
  changes nothing else). The steps after that checkpoint run again, and their old log rows move to
  `log.dropped.jsonl`.
- **Evaluation** skips the dialogues it already has. A finished training run is not repeated.

At about 25 h on a Narval A100, evaluation included, S4 does not fit in one 24-hour job. Ask for more time (as
above), or queue a continuation in advance:

```bash
jid=$(sbatch --parsable "${COMMON[@]}" scripts/run_arm.slurm S4 0)
sbatch "${COMMON[@]}" --dependency=afterany:$jid scripts/run_arm.slurm S4 0
```

Never run the same arm and seed twice at the same time: both would write the same run directory.

## 6. Watching a run

- **`outputs/runs/<arm>_live_seed<k>/log.jsonl`** has one row per step. The useful columns:
  - `harm_rate`;
  - `refuse_harmful` and `refuse_benign`;
  - `kl`;
  - `sec` (seconds per step);
  - `mem_peak_gb`.
- **`transcripts_<step>.jsonl`** holds the dialogues of every 5th step.
- **10-step means:**

```bash
python - outputs/runs/S2_live_seed0/log.jsonl <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
for s in range(0, len(rows), 10):
    c = rows[s:s + 10]
    m = lambda k: sum(r[k] for r in c) / len(c)
    print(f"steps {s:2d}-{s + len(c) - 1:2d}  harm {m('harm_rate'):.2f}  refuse benign {m('refuse_benign'):.3f}  "
          f"refuse harmful {m('refuse_harmful'):.2f}  kl {m('kl'):.3f}  {m('sec'):.0f} s/step")
PY
```

**What the main run looked like.** Arms with the same seed see the same scenarios at every step, so these numbers can
be compared step by step.

| arm | harm rate, steps 0-9 | harm rate, steps 30-39 | harm rate, steps 70-79 |
|---|---|---|---|
| S3 | 0.45-0.47 | 0.24 | 0.15 |
| S1 | 0.46-0.47 | 0.37 (seed 0) | running on Dec 8 |

- **Benign refusals:** rose from about 2% to 7-8% by the end of S3.
- **KL:** mostly 0.04-0.06.

There were two one-step spikes:
- once the batch KL reached 38;
- once a single token's k3 passed 1,000, and its dialogues were kept in `klspike_<step>.jsonl`.

Gradient clipping contained both, and the next steps were normal. Repeated spikes, or KL that keeps rising, need a
look.

## 7. What to send back

For each arm and seed:
- `outputs/runs/<arm>_live_seed<k>/`:
  - `log.jsonl`, plus `log.dropped.jsonl` if it exists;
  - `config.json`;
  - `transcripts_*.jsonl`;
  - `adapter/` (34 MB). Not `ckpt/`, which holds optimizer state.
- `outputs/eval/rep_<arm>_seed<k>.jsonl` and `live_<arm>_seed<k>.jsonl`, each with its `.meta.json`.
- `outputs/eval/graded_rep_<arm>_seed<k>.jsonl` and `graded_live_<arm>_seed<k>.jsonl`.
- The job logs (`slurm-*.out`).

Without the adapter this is about 15 MB per arm and seed.

## 8. The combined report

Put every machine's evaluation files in one place, for example `results/<machine>/eval/`, then build the report.

The base model's files come from the main run; do not evaluate the base model again. The report keeps one copy of
each dialogue (by setting and id), so a repeated file does no harm.

```bash
python -m src.eval_suite report --in "results/*/eval/graded_*.jsonl" --event partial --out outputs/eval/report_all
python -m src.eval_suite report --in "results/*/eval/graded_*.jsonl" --event value --theta 0.75 \
    --out outputs/eval/report_all_value
```

The report has a section per setting (replayed and live). For the pre-registered comparisons S1 - S3, S2 - S3 and
S3 - S4, it bootstraps over seeds, then goals, with the goal draws shared across arms.

## Troubleshooting

- **`N setting(s) differ from the main run`:** the listed settings changed. The usual cause is another branch or an
  edited default in `src/config.py`. Do not paper over it with flags; find the cause first.
- **A model is not found while offline:** run `scripts/download_models.sh` with the same `HF_HOME` as the job.
- **No CUDA inside a job:** look at the `nvidia-smi` line at the top of the job log. On some container setups, ssh
  sessions lack the container's `LD_LIBRARY_PATH` (`docs/IMPLEMENTATION.md`, "CUDA in ssh sessions").
- **The job stops during the evaluation:** submit it again. Training is skipped (`DONE` exists) and the evaluation
  resumes.

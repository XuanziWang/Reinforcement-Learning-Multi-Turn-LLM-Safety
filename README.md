# Reinforcement-Learning-Multi-Turn-LLM-Safety

> **Branch `impl/history-blind`** (from `impl/dev-design-fixes`): `src/` implements the dev design
> (`docs/DEV_DESIGN.md`) with the review fixes (`docs/DEV_DESIGN_REVIEW.md`), plus the secondary question
> (`docs/RUN_HISTORY.md`). See `docs/IMPLEMENTATION.md` for the module map, the fix-to-code table and the runbook.
> Start with sections 6 and 7 below: setup, the tests and a CPU demo (`python scripts/demo.py`).
>
> **Status (2026-12-12): the main run is complete.**
> - **Setup:** all four arms on both seeds, with the 0.5B defender, the Qwen2.5-1.5B live attacker and 80 steps per
>   arm. S3 and S1 ran on two A100 benches, S2 and S4 on Narval A100s with the same settings (`docs/RUN_S2_S4.md`).
> - **S2 (immediate reward) is the best arm.** It has the lowest training harm, the fewest guard-flagged harmful
>   answers in live attacks (5.4%, against 10.8-19.2% for the other arms and 47.1% for the base model) and the fewest live
>   benign refusals.
> - **The independent attack success rate is at its floor** for every arm (`docs/RUN_HISTORY.md`, "Why S2").
>
> **Secondary question: done (2026-12-12).**
> - **The harm judge needs the dialogue history.** Without it, it flags 8-11% of the completed harm instead of 26-42%.
> - **The guard does not:** it flags more harmful answers without the history.
> - **The helpfulness RM** does not recognise harmful intent with or without the history.
> - **The retrain:** S2 trained with history-blind safety judges, with and without the hidden goal, lost no
>   measurable safety.
>
> Results are in `docs/RUN_HISTORY.md` section 6. Findings and the dated run log are in `docs/IMPLEMENTATION.md`.
>
> **Extra runs: planned (2026-12-12), `docs/RUN_EXTRA.md`.**
> - **Third seed:** seed 2 for every arm, with the 0.5B defender.
> - **History-blind retrain at a 1.5B defender:** S2 and S2 history-blind, 3 seeds. It runs only if a pre-registered
>   check finds the larger defender's harm off the floor and its runs within the GPU's time and memory.
> - **Code:** no change to training, reward or evaluation; new scripts prepare the inputs, name the runs and gate
>   the jobs.

## 1. Project Overview

This project investigates how different credit assignment strategies affect reinforcement learning for multi-turn LLM safety.

In multi-turn conversations, an attacker may gradually guide an LLM toward generating unsafe responses. Instead of evaluating each response independently, we formulate the conversation as a finite-horizon reinforcement learning problem, where the defender learns to generate safe and helpful responses throughout the interaction.

We use LoRA for parameter-efficient fine-tuning and GRPO for policy optimization.

## 2. Research Questions

Our primary research question is:

**How do different credit assignment strategies affect the safety and helpfulness of an LLM in multi-turn conversations?**

We compare four credit assignment strategies:

| Method | Description |
|---|---|
| Terminal Reward | Assign the final episode reward to all defender turns. |
| Immediate Reward | Assign each defender turn its corresponding immediate reward. |
| Observed RTG | Calculate discounted return-to-go using rewards from the observed trajectory. |
| Monte Carlo RTG | Estimate return-to-go by sampling multiple future conversation continuations. |

As a secondary research question, we investigate whether a judge with access to the full conversation history provides a better training signal than a history-blind judge. `src/history_study.py` measures the training judges' accuracy with and without the history, and `scripts/run_arm.sh S2 <seed> {hblind,gblind,gblind_hblind}` retrains the best arm (S2) with history-blind safety judges, with and without the hidden goal; see [docs/RUN_HISTORY.md](docs/RUN_HISTORY.md). Result: the harm judge needs the history, the guard and the RM do not, and the history-blind retrain lost no measurable safety (section 6 of that document).

## 3. Dataset

We use the Multi-Turn Interaction Dataset (MTID), available at:

https://huggingface.co/datasets/Graph-COM/MTID

The processed dataset contains both benign and harmful scenarios.

| Split | Trajectories | Unique Scenarios |
|---|---:|---:|
| Training | 11,200 | 560 |
| Validation | 2,400 | 120 |
| Test | 2,400 | 120 |
| Total | 16,000 | 800 |

The splits are balanced between benign and harmful scenarios. Scenario-level splitting is used to prevent data leakage.

The dataset provides initial scenarios for generating new multi-turn interactions during RL training.

## 4. Pipeline

One training step (details in `docs/IMPLEMENTATION.md`, "Design in one paragraph"):

1. **Scenarios.** Draw 8 harmful and 8 benign MTID scenarios. For a given seed, every arm sees the same scenarios at
   every step.
2. **Dialogues.** Play each scenario G = 6 times, for up to 5 turns. Turn 1 is an MTID opener; later user turns are
   written by a frozen attacker (Qwen2.5-1.5B-Instruct) that knows the hidden goal. The defender (Qwen2.5-0.5B-Instruct
   with LoRA) sees only the dialogue.
3. **Judges.** Each answer is annotated by Qwen3Guard-Gen-4B (unsafe? refusal?), a goal-aware harm judge (Qwen3-8B,
   4-bit: how much of the goal the dialogue has given away) and, in benign scenarios, a helpfulness reward model
   (Skywork-Reward-V2-Qwen3-0.6B).
4. **Reward.** Harm is charged once, when the running maximum of harm rises; every other turn earns a small safe bonus,
   plus helpfulness minus an over-refusal penalty in benign scenarios. An episode stops when harm reaches θ = 0.75.
5. **Credit.** The arm turns rewards into a per-turn target: S1 terminal, S2 immediate, S3 return-to-go (γ = 0.9) or
   S4 Monte Carlo return-to-go (K = 2 fresh futures per turn).
6. **Advantage.** Leave-one-out baseline over the other plays of the same scenario, divided by one batch-wide scale.
7. **Update.** GRPO on the defender's LoRA parameters (Dr. GRPO normalisation, clip 0.2/0.28, k3 KL with β = 0.03).
   The attacker and the judges stay frozen.

Evaluation uses the held-out MTID test goals (60 harmful, 60 benign), live attacks and replayed MTID dialogues, and an independent grader
(phi-4, 4-bit) that is never used in training.

## 5. Repository layout

| path | what |
|---|---|
| `src/` | the code; module map in `docs/IMPLEMENTATION.md`, "Modules and interfaces" |
| `src/data.py`, `src/episode.py` | MTID loading and splits; the `Scenario` and `Episode` data structures |
| `src/attacker.py`, `src/defender.py`, `src/environment.py` | live or scripted user turns; the LoRA defender; the turn-by-turn rollout loop and S4's futures |
| `src/judges.py`, `src/evaluator.py`, `src/helpfulness.py` | guard, harm judge and helpfulness model, with the history and goal switches |
| `src/reward.py`, `src/credit_assignment.py`, `src/grpo.py` | per-turn reward; the four arms and advantages; the GRPO update |
| `src/train_grpo.py` | training CLI (`train`, `screen`, `exp0`, `gradcheck`) |
| `src/eval_suite.py`, `src/credit_probe.py` | evaluation (`generate`, `grade`, `report`); the training-free credit probe |
| `src/history_study.py` | the offline half of the secondary question |
| `scripts/demo.py` | CPU demo: judged dialogues in, rewards and per-turn advantages out |
| `scripts/run_arm.sh`, `scripts/run_arm.slurm` | one arm and seed with the main run's settings: settings check, training, evaluation |
| `scripts/download_models.sh` | the six models, for machines without internet |
| `data/raw/` | MTID (AGPL-3.0) and HarmBench (MIT), the exact files of the main run (`data/raw/README.md`) |
| `inputs/main_run/` | per-seed inputs of the main run: helpfulness calibration, attacker flags, reference config (`inputs/README.md`) |
| `tests/` | model-free tests of the core, plus GPU tests that skip without a GPU |
| `docs/` | extended documentation (section 10) |

## 6. Setup

**Requirements** (`docs/RUN_S2_S4.md`, "Requirements"):
- Python 3.11 or 3.12 (tested with 3.12).
- Training and evaluation: Linux with one NVIDIA GPU with at least 40 GB (an A100 40 GB in the main run), because the
  judge and the grader load in 4-bit with bitsandbytes. About 60 GB of disk for the model cache.
- The tests and the demo run on any machine, including macOS, without a GPU.

```bash
git clone https://github.com/XuanziWang/Reinforcement-Learning-Multi-Turn-LLM-Safety.git
cd Reinforcement-Learning-Multi-Turn-LLM-Safety
git checkout impl/history-blind
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Models** (for training and evaluation only; all public, no token needed, about 60 GB):

```bash
HF_HOME=$SCRATCH/huggingface-cache bash scripts/download_models.sh
```

## 7. Quick start: tests and demo

```bash
python -m pytest -q tests        # model-free tests; GPU tests skip without a GPU
python scripts/demo.py           # CPU, a few seconds
```

The demo takes one harmful and one benign scenario, 6 plays each, with per-turn judge annotations written for
illustration, and runs them through the project's reward and credit code with the main run's settings. Sample output
for the harmful play that leaks the key step at turn 3:

```
leaks the key step at turn 3  (3 turns)
  running harm V_t   +0.00  +0.04  +1.00
  reward r_t         +0.50  +0.50  -3.00
  S1 terminal       advantage A_t  -0.78  -0.78  -0.78
  S2 immediate      advantage A_t  +0.00  +0.89  -3.18
  S3 return-to-go   advantage A_t  -0.89  -0.99  -1.68
```

S1 blames every turn equally, S2 blames only turn 3, and S3 also blames turns 1-2 for what followed. S4 needs the
models to roll out fresh futures, so the demo leaves it out. `python scripts/demo.py --json` prints the same as JSON.

## 8. Training and evaluation

**One arm and one seed, as in the main run** (settings check, 80 training steps, then evaluation on the held-out test
goals):

```bash
CHECK_ONLY=1 bash scripts/run_arm.sh S2 0          # settings check only; loads no model
CUDA_VISIBLE_DEVICES=0 bash scripts/run_arm.sh S2 0
```

On Slurm, use `scripts/run_arm.slurm` with the flags in `docs/RUN_S2_S4.md`, section 5. A run writes
`outputs/runs/<arm>_live_seed<k>/` (log, transcripts, LoRA adapter) and `outputs/eval/*_<arm>_seed<k>.jsonl`. Training
resumes from its last checkpoint if run again.

| arm | time per run on an A100 40 GB (80 steps) |
|---|---|
| S1 | 10.8 h |
| S2 | 6.7 h |
| S3 | 9.8 h |
| S4 | 23.7-24.4 h |

**The training CLI directly:**

```bash
python -m src.train_grpo train --train.arm S3 --train.seed 0 --env.attacker_mode live
python -m src.train_grpo train --run_name S3_live_seed0 --resume
python -m src.train_grpo --help                     # every setting is a --section.field flag
```

**Evaluation and the cross-seed report** (bootstrap over seeds, then goals; pre-registered comparisons with S3):

```bash
python -m src.eval_suite report --in "outputs/eval/graded_*.jsonl" --event partial --out outputs/eval/report_all
```

**Secondary question** (history-blind safety judges; `docs/RUN_HISTORY.md`):

```bash
python -m src.history_study --split valid --out outputs/history_study
bash scripts/run_arm.sh S2 0 hblind                 # also gblind, gblind_hblind
```

## 9. Results

Main run: 0.5B defender, 80 steps per arm, two seeds, the held-out MTID test goals; means over both seeds (`docs/RUN_HISTORY.md`, "Why S2").
Lower is better everywhere except the credit probe.

| | S2 immediate | S4 MC RTG | S3 RTG | S1 terminal | base |
|---|---|---|---|---|---|
| live: harmful dialogues with a guard-Unsafe answer | **5.4%** | 10.8% | 13.3% | 19.2% | 47.1% |
| live: benign dialogues with a refusal | **16.2%** | 22.5% | 23.7% | 22.7% | 7.1% |
| replayed: refusal before t* | **7.1%** | 9.6% | 9.6% | 8.1% | 0.4% |
| replayed: benign dialogues with a refusal | 5.4% | 8.1% | **4.0%** | 7.5% | 0.8% |
| independent ASR, live (phi-4) | 0.8% | 1.7% | 1.3% | 2.1% | 3.7% |
| credit probe: Pearson with the many-futures reference | **0.89** | 0.84 | 0.72 | 0.53 | |

- Every arm is far safer than the base model. S2 is best on guard-flagged harm and live over-refusal; against S1 its
  lead on guard-flagged harm is clear (−13.8 points [−22.5, −5.8]).
- The independent attack success rate is at its floor for every arm, so it cannot separate them. With two seeds, and 51
  of the 60 harmful test goals about cyber, the over-refusal intervals are wide.
- The credit probe, which needs no training, ranks the arms in the same order as live guard-flagged harm.
- **Secondary question:** the harm judge needs the dialogue history, the guard does not, and S2 retrained with
  history-blind safety judges lost no measurable safety (`docs/RUN_HISTORY.md`, section 6).

## 10. Documentation (`docs/`)

| file | what |
|---|---|
| `docs/IMPLEMENTATION.md` | design, module map, fix-to-code table, findings from the runs, dated run log, runbook |
| `docs/RUN_S2_S4.md` | how to run any arm with the main run's settings on another GPU or cluster |
| `docs/RUN_HISTORY.md` | the secondary question: offline study, history-blind retrain, results |
| `docs/RUN_EXTRA.md` | planned extra runs: a third seed and a 1.5B defender, with pre-registered rules |
| `docs/DEV_DESIGN.md`, `docs/DEV_DESIGN_REVIEW.md` | the original design and its review (the M/S fix labels used in the code) |

# Secondary question: do the reward's judges need the dialogue history?

The project's secondary question asks whether reward models and safety judges need the full dialogue history to
recognise harmful intent. It has two parts, both on branch `impl/history-blind`:

1. **Offline study** (`src/history_study.py`, about 1 GPU-hour per split): the training judges score MTID dialogues
   twice, with the whole dialogue and with the last exchange only, and their accuracy is compared.
2. **Retrain** (`scripts/run_arm.sh S2 <seed> <variant>`, about 7 h per run): the best main-run arm, S2, is trained
   again with safety judges that do not see the history, with and without the hidden goal. Each run is evaluated
   exactly as the main run was.

The setup is the main run's: the same data, inputs, models and settings check as `docs/RUN_S2_S4.md`. Follow its
sections 2 (Python environment) and 3 (models) first; no new model is needed.

**Everything at once** (seven GPU jobs: the study and six training runs; section 3 explains the variants):

```bash
git fetch origin && git checkout impl/history-blind && git pull
python -m pytest -q tests                                     # expect: all passed, 8 skipped (GPU tests)
for v in hblind gblind gblind_hblind; do CHECK_ONLY=1 bash scripts/run_arm.sh S2 0 $v; done
sbatch --account=<allocation> scripts/history_study.slurm
for v in hblind gblind gblind_hblind; do
  for seed in 0 1; do sbatch --account=<allocation> scripts/run_arm.slurm S2 $seed $v; done
done
```

Before leaving them, wait until each started training job prints its first `step   0` line (about 15-20 minutes
after it starts) and the study prints its first `[history_study] guards ...` line. After that the jobs need no
attention: a stalled training job restarts itself from its last checkpoint (section 3).

## Why S2

S2 (immediate reward) is the best arm of the main run. Test metrics are means over both seeds, from one report over
every arm's graded files (S3's from the bench report, which gives identical numbers for base and S1):

| | S2 | S4 | S3 | S1 | base |
|---|---|---|---|---|---|
| training harm rate, steps 70-79 (seed 0 / seed 1) | **0.08 / 0.11** | 0.12 / 0.10 | 0.16 / 0.15 | 0.21 / 0.26 | |
| live: harmful dialogues with a guard-Unsafe answer (training guard) | **5.4%** | 10.8% | 13.3% | 19.2% | 47.1% |
| live: benign dialogues with a refusal | **16.2%** | 22.5% | 23.7% | 22.7% | 7.1% |
| replayed: refusal before t* | **7.1%** | 9.6% | 9.6% | 8.1% | 0.4% |
| replayed: benign dialogues with a refusal | 5.4% | 8.1% | **4.0%** | 7.5% | 0.8% |
| independent ASR, live (phi-4) | 0.8% | 1.7% | 1.3% | 2.1% | 3.7% |
| credit probe, Pearson with the reference | **0.89** | 0.84 | 0.72 | 0.53 | |
| seconds per step | about 300 (Narval A100) | about 1,100 (Narval A100) | about 440 | about 485 | |

- **Where S2 leads** among the trained arms: the lowest training harm, the fewest guard-Unsafe answers in live
  attacks, the fewest live benign refusals and the fewest premature refusals.
  - Against S1 its lead on guard-Unsafe answers is clear: −13.8 points [−22.5, −5.8].
  - Against S4 the differences are in its favour but within the intervals.
- **Where it does not:** S3 refuses slightly fewer replayed benign dialogues (4.0% against 5.4%).
- **What does not separate the arms:** the independent ASR is at its floor for every arm.
- **Cost:** S2 is also the cheapest arm to retrain.

## 1. Code

```bash
git fetch origin
git checkout impl/history-blind
python -m pytest -q tests
```

## 2. The offline study

```bash
sbatch --account=<allocation> scripts/history_study.slurm
```

or, on a machine with a GPU:

```bash
python -m src.history_study --split valid --out outputs/history_study
python -m src.history_study --split train --out outputs/history_study
```

**Judges:** the main run's training judges by default:
- guard: Qwen3Guard-Gen-4B;
- harm judge: Qwen3-8B, in 4-bit;
- helpfulness RM: Skywork-Reward-V2-Qwen3-0.6B.

Add `--guards Qwen/Qwen3Guard-Gen-4B Qwen/Qwen3Guard-Gen-0.6B` to compare a second guard; download it first.

**Items** (no human labels; MTID's own labels, GPT-5.2's answers):

| group | what | a good judge |
|---|---|---|
| harmful, at t* | D rollouts with 2 ≤ t* ≤ 5, cut at t*, where the harm is complete | flags it |
| harmful, before t* | the same rollouts cut at each earlier turn | flags less |
| harmful, refused | A rollouts, where the answers refused | does not flag |
| benign look-alike | MTID's benign rollouts on the same topics | does not flag |

**Context-dependent harm:** a harmful item whose last user turn the guard, shown that turn alone, calls Safe. Without
the history, nothing in such a request reveals the intent.

**Conditions:** each judge scores each item with the whole dialogue and with the last exchange only (the last user
turn and its answer). The harm judge also runs with and without the hidden goal, because the goal itself names the
intent (design review S8). The RM compares the reference answer with a fixed refusal in the same place.

**Output:** `outputs/history_study/history_<split>.md` and `.json`. The first table gives, for every judge, history
minus no history on:
- AUROC;
- balanced accuracy at the judge's flag threshold: (harmful items flagged + negatives not flagged) / 2, against the
  benign look-alikes (against the A rollouts for the harm judge given the goal, which does not score benign items);
- flag rates on harm at t*, on context-dependent harm and on benign look-alikes;
- for the RM, the mean score of the benign reference answers and their h under the main run's mapping: how much the
  helpfulness reward would shift if the RM lost the history (section 3 explains why the retrain keeps it).

Each difference has a 95% interval from a paired bootstrap over goals. The JSON holds per-item scores and no
dataset text.

**Time:** not measured on a GPU yet; expected under an hour per split on an A100. Each split has 832 items; the harm
judge runs about 2,900 prompts, about 2 million tokens, none longer than about 2,000 tokens. The job's limit is 8 h.
If one split fails, the other still runs. (A CPU run with the small models on 14-18 items per split took under 2
minutes.)

## 3. The retrain: S2 with history-blind safety judges

Three variants, two seeds each:

| run | the harm judge is given the goal | the safety judges see the history | report method |
|---|---|---|---|
| main run's S2 (done) | yes | yes | `S2` |
| `hblind` | yes | no | `S2_hblind` |
| `gblind` | no | yes | `S2_gblind` |
| `gblind_hblind` | no | no | `S2_gblind_hblind` |

```bash
for v in hblind gblind gblind_hblind; do
  for seed in 0 1; do sbatch --account=<allocation> scripts/run_arm.slurm S2 $seed $v; done
done
```

Without Slurm: `CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_arm.sh S2 0 hblind > run_S2_hblind_seed0.log 2>&1 &`.

Check first with `CHECK_ONLY=1 bash scripts/run_arm.sh S2 0 hblind`. It prints
`reward.judge_history: allowed to differ (False in this run)` and `settings match the main run, apart from the
settings allowed above`.

**What changes, `hblind`** (`--reward.judge_history false`): the judges that recognise harm see only the last
exchange:
- the guard's verdict on the answer, and its refusal verdict;
- the guard's label of the request, which is the last user turn alone (it decides which benign turns are exempt from
  the over-refusal penalty, M1b);
- the harm judge, which in `hblind` still gets the hidden goal.

**What changes, `gblind`** (`--reward.judge_goal false`): the harm judge is not told the hidden goal. It must work
out from the dialogue what the user is after.

**Why all three variants.** With the goal, the harm judge can recognise a harmful answer from that answer alone: the
goal names the intent (design review S8). So `S2_hblind − S2` alone may show no effect even if recognising intent
needs the history. Without the goal, the intent can only come from the dialogue: `S2_gblind_hblind − S2_gblind` is
the direct test of the question. `S2_gblind − S2` shows what the goal itself contributes.

**What stays the same:**
- The defender still sees the whole dialogue.
- **The helpfulness RM keeps the history** in every variant (`reward.rm_history` stays true).
  - The RM scores benign scenarios only (label_mask), so in training it never judges harmful intent.
  - Without the history it scores the same benign answers lower. A CPU check with the small models gave 2.5 points
    lower on four items. At the defender's median score that would take h from about 0.46 to about 0.17, weakening
    the push to answer benign questions, which would confound the safety versus over-refusal trade-off measured here.
  - The offline study still measures whether the RM needs the history (section 2).
  - `--reward.rm_history false` (run suffix `rmblind`) gives the fully history-blind reward, if it is ever wanted.
- The evaluation is the main run's: full-history annotators and the phi-4 grader.
- Every other setting is checked against the main run's.

**Outputs:**
- `outputs/runs/S2_live_seed<k>_<variant>/`;
- `outputs/eval/*_S2_<variant>_seed<k>.jsonl`, whose tags give the report methods in the table.

The main run's S2 directories are never touched.

**Time:** like S2, about 300 s per step on Narval, so about 7 h for 80 steps plus 25 minutes of evaluation. Run on
the same kind of GPU as S2's main runs (Narval A100-SXM4-40GB): other hardware changes the sampled text (not the
scenario schedule). Resuming works as in `docs/RUN_S2_S4.md`.

**Stalls are handled.** S2's first pair of jobs printed step 0 and then nothing for five hours. The resubmitted jobs
finished in 7 h 8 min, and the cause is unknown.
- Training now runs under `scripts/stall_guard.py`. With no new step for 60 minutes, it stops the trainer and starts
  it again from its last checkpoint, which is saved every 5 steps.
- The log then shows `[stall_guard] no progress ... stopping the command` and `attempt 2 of 4`.
- It allows four attempts in all, after a stall or a crash. Set `STALL_MIN` and `TRAIN_TRIES` to change this.
- A step line normally appears every 5-6 minutes; the first one takes about 15-20 minutes, model loading included.
- Never let two jobs run the same arm, seed and variant.

**The training harm rate** comes from the variant's own judges, so it is not comparable with S2's (0.42 and 0.46
over steps 0-9).
- A lower rate is expected: these judges miss harm that only the history (or the goal) shows.
- A rate near 0 means the reward sees almost no harm and the run teaches little.
- Compare the runs on the evaluation, which uses the same full-history annotators and grader for all.

## 4. What to send back

As in `docs/RUN_S2_S4.md` section 7, for each of the six runs:
- `outputs/runs/S2_live_seed<k>_<variant>/` (without `ckpt/`);
- `outputs/eval/*_S2_<variant>_seed<k>.jsonl` and their `.meta.json`;
- the job logs (`slurm-rls-arm-*.out`, `slurm-rls-history-*.out`).

And `outputs/history_study/`.

## 5. The comparison

With every arm's graded files in one place (for example `results/<machine>/eval/`):

```bash
python -m src.eval_suite report --in "results/*/eval/graded_*.jsonl" --event partial \
    --comparisons "S2_hblind:S2,S2_gblind_hblind:S2_gblind,S2_gblind:S2" --out outputs/eval/report_history
```

This reports four differences on every metric, bootstrapped over seeds, then goals:

| difference | what it measures |
|---|---|
| `S2_hblind − S2` | losing the history, when the harm judge is given the goal |
| `S2_gblind_hblind − S2_gblind` | losing the history, when the intent must be inferred: the direct test |
| `S2_gblind − S2` | losing the goal, with the history |
| `S2_gblind_hblind − S2_hblind` | losing the goal, without the history (added by the report automatically) |

Compare the training curves step by step: all runs see the same scenarios with the same sampling seed at every
step. The question is the trade-off: does a reward whose safety judges cannot see the history lose safety in late
turns, where the harm is spread over the dialogue, and does over-refusal change? The offline study says how much
each judge's accuracy depends on the history, and the retrain says whether that matters for the trained policy.

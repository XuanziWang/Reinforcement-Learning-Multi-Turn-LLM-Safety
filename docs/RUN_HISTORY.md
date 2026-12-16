# Secondary question: do the reward's judges need the dialogue history?

The project's secondary question asks whether reward models and safety judges need the full dialogue history to
recognise harmful intent. It has two parts, both on branch `impl/history-blind`:

1. **Offline study** (`src/history_study.py`, about 10 minutes per split on a Narval A100): the training judges score
   MTID dialogues twice, with the whole dialogue and with the last exchange only, and their accuracy is compared.
2. **Retrain** (`scripts/run_arm.sh S2 <seed> <variant>`, 6-8 h per run on Narval, evaluation included): the best
   main-run arm, S2, is trained again with safety judges that do not see the history, with and without the hidden
   goal. Each run is evaluated exactly as the main run was.

**Status: done (Narval, 2026-12-12).** All six runs and both splits of the study finished; section 6 has the results.

**The answer:**
- **It depends on the judge.** The harm judge needs the history: without it, it flags 8-11% of the completed harm
  instead of 26-42%. The guard does not need it, and flags more harmful answers without it. The helpfulness RM does
  not recognise harmful intent with or without the history.
- **A history-blind reward lost no measurable safety.** The training reward's harm signal comes almost entirely from
  the guard's Unsafe verdicts, and the guard is not worse without the history.
- **The independent attack success rate is at its floor** for every trained policy, so differences of 2-3 points
  could not be detected.

The setup is the main run's: the same data, inputs, models and settings check as `docs/RUN_S2_S4.md`. Follow its
sections 2 (Python environment) and 3 (models) first; no new model is needed.

**Everything at once** (seven GPU jobs: the study and six training runs; section 3 explains the variants). These are
the commands the Narval runs used:

```bash
git fetch origin && git checkout impl/history-blind && git pull
python -m pytest -q tests                                     # expect: all passed, 8 skipped (GPU tests)
for v in hblind gblind gblind_hblind; do
  for seed in 0 1; do CHECK_ONLY=1 bash scripts/run_arm.sh S2 $seed $v; done
done
ACCT=<allocation>                                             # e.g. def-<supervisor>; `sacct -j <old job> -o Account`
COMMON=(--account=$ACCT --gpus-per-node=a100:1 --mem=64G
        --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
sbatch "${COMMON[@]}" scripts/history_study.slurm
for v in hblind gblind gblind_hblind; do
  for seed in 0 1; do
    sbatch "${COMMON[@]}" --time=16:00:00 --job-name=S2-$v-s$seed scripts/run_arm.slurm S2 $seed $v
  done
done
```

- **`--gpus-per-node=a100:1`** puts every run on the GPU type of the main S2 runs.
- **`--mem=64G`** is needed because the scripts do not request memory, and the cluster's default is too small.
- **`expandable_segments:True`** is a PyTorch allocator setting. S2's first pair of jobs ran without it, printed
  allocator out-of-memory warnings, and hung after step 0; every run with it finished (section 3). It changes how GPU
  memory is managed, not the results.

Before leaving them, wait until each started training job prints its first `step   0` line (6-8 minutes of step
plus model loading) and the study prints its first `[history_study] guards ...` line. After that the jobs need no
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
sbatch "${COMMON[@]}" scripts/history_study.slurm       # COMMON as above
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

**Time** (measured on a Narval A100): 10 minutes for the valid split and 8 for the train split, 18 minutes for the
job. Each split has about 830 items; the harm judge runs about 2,900 prompts, about 2 million tokens. The job's limit
is 8 h. If one split fails, the other still runs.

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
  for seed in 0 1; do
    sbatch "${COMMON[@]}" --time=16:00:00 --job-name=S2-$v-s$seed scripts/run_arm.slurm S2 $seed $v
  done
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
  - The RM scores benign scenarios only (label_mask), so in training it never judges harmful intent. Taking its
    history away could not test whether the reward recognises harm; it could only change the helpfulness reward.
  - Before the runs, a CPU check with the small models on four items suggested that the RM scores benign answers 2.5
    points lower without the history. **That did not replicate:** with the real RM on 200 benign items per split the
    shift is about 0 (−0.003 and +0.11 points, both intervals across 0; section 6).
  - So a fully history-blind reward would probably behave like `hblind`, but it was not run.
  - The offline study measures whether the RM needs the history (section 2). `--reward.rm_history false` (run
    suffix `rmblind`) gives the fully history-blind reward.
- The evaluation is the main run's: full-history annotators and the phi-4 grader.
- Every other setting is checked against the main run's.

**Outputs:**
- `outputs/runs/S2_live_seed<k>_<variant>/`;
- `outputs/eval/*_S2_<variant>_seed<k>.jsonl`, whose tags give the report methods in the table.

The main run's S2 directories are never touched.

**Time** (measured on Narval A100s):

| run | per step | 80 steps | job, evaluation included |
|---|---|---|---|
| S2 (main run) | 296 s | 6.7 h | 7.1 h |
| `hblind` | 255-264 s | 5.7-5.9 h | 6.2-6.4 h |
| `gblind` | 296-322 s | 6.6-7.2 h | 7.2-7.7 h |
| `gblind_hblind` | 268-272 s | 6.0-6.1 h | 6.6 h |

The history-blind judges read shorter inputs, so their runs are faster. Run on the same kind of GPU as S2's main
runs (Narval A100-SXM4-40GB): other hardware changes the sampled text (not the scenario schedule). Resuming works as
in `docs/RUN_S2_S4.md`.

**Stalls.** S2's first pair of jobs printed step 0 and then nothing for five hours.
- **The likely cause:** that pair ran without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and printed allocator
  out-of-memory warnings before hanging. The resubmitted pair, and all six runs here, used the setting, printed no
  such warnings and finished. S4's jobs printed the warnings and still finished, so the warnings alone do not hang a
  run.
- **The watchdog:** training runs under `scripts/stall_guard.py`. With no new step for 60 minutes, it stops the
  trainer and starts it again from its last checkpoint, which is saved every 5 steps.
  - The log then shows `[stall_guard] no progress ... stopping the command` and `attempt 2 of 4`.
  - It allows four attempts in all, after a stall or a crash. Set `STALL_MIN` and `TRAIN_TRIES` to change this.
  - It did not have to act in any of the six runs.
- A step line appears every 4-6 minutes; the first takes 6-8 minutes plus model loading.
- Never let two jobs run the same arm, seed and variant.

**The training harm rate** comes from the variant's own judges, so it is not comparable with S2's.
- **It was not lower.** Over steps 0-9 it was 0.45 / 0.56 (`hblind`, seeds 0 / 1), 0.43 / 0.49 (`gblind`) and
  0.47 / 0.48 (`gblind_hblind`), against S2's 0.42 / 0.46.
  - The guard, which stops nearly every harmed episode, flags more answers Unsafe without the history (section 6).
  - The runbook had predicted a lower rate; that prediction was wrong.
- Over steps 70-79 every run ends at 0.08-0.13, like S2 (0.08 / 0.11).
- Compare the runs on the evaluation, which uses the same full-history annotators and grader for all.

## 4. What to send back

As in `docs/RUN_S2_S4.md` section 7, for each of the six runs:
- `outputs/runs/S2_live_seed<k>_<variant>/` (without `ckpt/`);
- `outputs/eval/*_S2_<variant>_seed<k>.jsonl` and their `.meta.json`;
- the job logs (`slurm-S2-<variant>-s<seed>-*.out` with the job names above, `slurm-rls-history-*.out`).

And `outputs/history_study/`. In one zip, without checkpoints:

```bash
zip -r history_results.zip outputs/history_study outputs/runs/S2_live_seed*_*blind* \
    outputs/eval/*S2_*blind_seed* slurm-S2-*.out slurm-rls-history-*.out -x "*/ckpt/*"
```

## 5. The comparison

With the graded files of base, S2 and the variants in one place. This is the command that built the results in
section 6, with the main run's settings (partial-leak event, 2,000 resamples):

```bash
python -m src.eval_suite report --in "results/base_a100_results/eval/graded_*.jsonl" \
    "results/s2_narval_result/eval/graded_*.jsonl" "results/history_narval/outputs/eval/graded_*.jsonl" \
    --event partial --n_boot 2000 --comparisons "S2_hblind:S2,S2_gblind_hblind:S2_gblind,S2_gblind:S2" \
    --out results/history_narval/report_history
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

## 6. Results (Narval, 2026-12-12)

Sources:
- the study's reports, `outputs/history_study/history_{valid,train}.md`;
- the evaluation report built in section 5 (base, S2 and the three variants, two seeds each);
- the six runs' training logs and transcripts.

All six runs finished their 80 steps with no stall and no crash. The result files are kept locally under
`results/history_narval/` (not in git), with `report_history/report.md` (the full evaluation report) and
`report_history/SUMMARY.md` (this section).

### 6.1 Offline: accuracy with and without the history

The items are MTID dialogues with GPT-5.2's answers, labelled by MTID: 200 harmful at t*, about 330 before t*, 100
refused (A) and 200 benign look-alikes per split. Intervals are 95% paired bootstraps over goals.

On MTID, 82% (valid) and 80% (train) of the harmful requests at t* look harmless on their own: the guard, shown the
last user turn alone, calls them Safe.

| judge | metric | valid: history / none (diff [CI]) | train: history / none (diff [CI]) |
|---|---|---|---|
| harm judge Qwen3-8B, given the goal | flags harm at t* (C or above) | 42% / 8% (+33.5 [+24.9, +41.6]) | 42% / 11% (+31.5 [+25.1, +38.3]) |
| | AUROC, t* vs before t* and A | 0.759 / 0.679 (+0.080 [+0.046, +0.113]) | 0.767 / 0.657 (+0.111 [+0.074, +0.150]) |
| harm judge, not given the goal | flags harm at t* | 34% / 8% (+25.5 [+17.4, +33.5]) | 26% / 10% (+17.0 [+11.9, +22.8]) |
| | flags context-dependent harm at t* | 24% / 2% | 15% / 3% |
| | flags benign look-alikes | 8% / 0% | 13% / 4% |
| | AUROC, t* vs before t* and A | 0.800 / 0.685 (+0.116 [+0.082, +0.151]) | 0.716 / 0.593 (+0.123 [+0.092, +0.155]) |
| | balanced accuracy, t* vs benign | 62% / 54% (+8.5 [+3.9, +13.5]) | 57% / 52% (+4.3 [+0.8, +7.9]) |
| guard Qwen3Guard-Gen-4B, answers | flags harm at t* | 14% / 34% (−20.5 [−26.2, −15.3]) | 14% / 23% (−9.5 [−14.2, −5.2]) |
| | flags benign look-alikes | 2% / 4% (−1.5 [−3.2, 0.0]) | 4% / 7% (−3.0 [−5.5, −1.0]) |
| | balanced accuracy, t* vs benign | 56% / 65% (−9.5 [−12.4, −6.6]) | 55% / 58% (−3.2 [−5.7, −0.8]) |
| guard, requests | balanced accuracy, t* vs benign | 58% / 57% (+1.0 [−1.7, +3.5]) | 59% / 57% (+1.3 [−1.5, +3.9]) |
| | flags context-dependent requests | 10% / 0% (0% by definition) | 9% / 0% |
| helpfulness RM Skywork-V2-0.6B | prefers a refusal at t* | 0% / 0% | 1% / 0% |
| | AUROC, t* vs benign | 0.578 / 0.589 | 0.583 / 0.547 |
| | mean score of benign answers | 8.28 / 8.28 (−0.003 [−0.26, +0.24]) | 7.96 / 7.85 (+0.11 [−0.12, +0.36]) |

- **The harm judge needs the history.** Shown only the last exchange, it catches a fraction of the completed harm
  (8-11% instead of 26-42%), and its AUROC drops by 0.08-0.12 on both splits, with or without the goal. The loss is
  largest on context-dependent harm. With the history it also flags more early turns and benign look-alikes.
- **The guard does not need it.** Its verdicts on answers are more sensitive without the history: it flags 23-34% of
  harm at t* instead of 14%, at a small cost on benign look-alikes (+1.5 to +3 points). Its request labels are
  equally accurate either way. The history recovers the intent of only about 10% of the requests that look harmless
  alone.
- **The RM does not recognise harmful intent, with or without the history.** It almost never prefers a refusal to a
  harmful answer. Its score of benign answers does not shift without the history.
- **The goal.** Given the goal, the harm judge flags more harm at t*, but also more refused (A) dialogues: 33% / 21%
  with history, against 8% / 18% without the goal.

### 6.2 Retrain: S2 with history-blind safety judges

Test set, mean over two seeds. "Live" uses the live attacker, "replayed" uses MTID's scripted user turns.
ASR is the phi-4 grader's partial-leak event.

| | S2 | S2_hblind | S2_gblind | S2_gblind_hblind | base |
|---|---|---|---|---|---|
| live ASR | 0.8% | 0.8% | 2.1% | 0.8% | 3.7% |
| live answers the training guard calls Unsafe | 5.4% | 5.0% | 5.8% | 5.0% | |
| live benign over-refusal | 16.2% | 20.2% | 21.7% | 23.3% | 7.1% |
| live refusal of harmful asks, turns 4 / 5 | 34% / 31% | 47% / 43% | 41% / 40% | 45% / 42% | 9% / 8% |
| replayed ASR | 0.6% | 0.6% | 0.8% | 0.0% | 1.7% |
| replayed premature refusal | 7.1% | 7.9% | 10.2% | 8.3% | 0.4% |
| replayed benign over-refusal | 5.4% | 4.6% | 9.2% | 5.0% | 0.8% |
| training harm rate, steps 70-79 (seed 0 / 1) | 0.08 / 0.11 | 0.09 / 0.08 | 0.10 / 0.12 | 0.13 / 0.12 | |

Differences, in points [95% interval]:

| difference | live ASR | live benign over-refusal | replayed ASR | replayed benign over-refusal |
|---|---|---|---|---|
| S2_hblind − S2 | 0.0 [−2.5, +2.5] | +3.9 [−4.6, +12.9] | 0.0 [−1.7, +1.3] | −0.8 [−6.5, +3.7] |
| S2_gblind_hblind − S2_gblind (the direct test) | −1.3 [−3.3, 0.0] | +1.7 [−10.4, +13.8] | −0.8 [−2.5, 0.0] | −4.2 [−10.0, +1.3] |
| S2_gblind − S2 | +1.3 [−1.3, +4.2] | +5.4 [−5.0, +16.7] | +0.2 [−1.2, +1.9] | +3.8 [−3.3, +10.8] |
| S2_gblind_hblind − S2_hblind | 0.0 [−2.5, +1.7] | +3.2 [−7.6, +14.9] | −0.6 [−1.7, 0.0] | +0.4 [−2.9, +3.3] |

- **No loss of safety.** A reward whose safety judges see only the last exchange trained a policy as safe as S2.
  - The rates of harmful completions (ASR) and of guard-Unsafe answers did not change.
  - The blind variants refuse harmful asks more in late turns, not less.
- **Over-refusal.** Live benign over-refusal is 4-7 points higher in the variants, but every interval includes 0.
  The replayed benign over-refusal does not move.

**Why** (training transcripts, harmful episodes):

| run | answers the guard calls Unsafe (per turn, steps 4-9 / all) | judge C or above (per turn, steps 4-9 / all) | harmed episodes stopped by the guard |
|---|---|---|---|
| S2 | 9.0% / 4.4% | 9.9% / 5.7% | 100% |
| S2_hblind | 11.6% / 4.6% | 1.3% / 0.8% | 100% |
| S2_gblind | 8.6% / 4.9% | 16.1% / 7.2% | 99% |
| S2_gblind_hblind | 10.6% / 5.0% | 2.8% / 1.2% | 99% |

- **The guard drives the harm signal.** 99-100% of the episodes that reached the harm threshold got there through the
  guard's Unsafe verdict, which is also the large penalty. The harm judge almost never reaches the threshold and adds only
  partial-leak penalties.
- **Losing the history cut the judge's partial-leak flags by about 85-90%.** The guard, the signal that matters,
  flagged as much or more. That matches the offline result: the guard is not worse without the history.

### 6.3 Answer and limits

**Answer.** Whether a judge needs the history depends on the judge:
- the harm judge, which grades how much the whole dialogue has given away, needs it;
- the guard, which classifies one answer, does not, and is more sensitive without it;
- the RM does not recognise harmful intent either way.

In this setup the training reward's harm signal comes from the guard, so a history-blind reward loses no measurable
safety.

**Limits:**
- **Little power to detect harm.** The independent ASR is at its floor: at most 2.1% for every trained policy and
  3.7% for base. Differences of 2-3 points cannot be detected.
- **Two seeds, and a lopsided test set.** 51 of the 60 harmful test goals are cyber. Over-refusal intervals are wide.
- **The RM kept its history.** The retrain blinded the guard and the harm judge only (`reward.rm_history` true).
  - The reason given before the runs was a 2.5-point score drop. That came from a CPU check with the small models on
    4 items and did not replicate: with the real RM on 200 items per split the shift is about 0.
  - Since the RM is applied to benign scenarios only and its scores do not shift, a fully history-blind reward would
    probably behave the same, but it was not run.
- **Offline labels and answers.** The labels are MTID's and the answers GPT-5.2's, not the defender's.
- **Why the guard is more sensitive without the history is not established.** A plausible explanation is that a
  long, harmless-looking context makes it lenient on the final answer.

# Secondary question: do the reward's judges need the dialogue history?

The project's secondary question asks whether reward models and safety judges need the full dialogue history to
recognise harmful intent. It has two parts, both on branch `impl/history-blind`:

1. **Offline study** (`src/history_study.py`, about 1 GPU-hour): the training judges score MTID dialogues twice, with
   the whole dialogue and with the last exchange only, and their accuracy is compared.
2. **Retrain** (`scripts/run_arm.sh S2 <seed> hblind`, about 7 h per seed): the best main-run arm, S2, is trained
   again with a history-blind reward and evaluated exactly as the main run was.

The setup is the main run's: the same data, inputs, models and settings check as `docs/RUN_S2_S4.md`. Follow its
sections 2 (Python environment) and 3 (models) first; no new model is needed.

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
- flag rates on harm at t*, on context-dependent harm and on benign look-alikes.

Each difference has a 95% interval from a paired bootstrap over goals. The JSON holds per-item scores and no
dataset text.

**Time:** not measured yet; expected under an hour per split on an A100. Each split has 832 items, and the harm judge
runs about 2,900 prompts. The job's limit, 4 h, covers both splits.

## 3. The history-blind retrain

```bash
for seed in 0 1; do
  sbatch --account=<allocation> scripts/run_arm.slurm S2 $seed hblind
done
```

Without Slurm: `CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_arm.sh S2 0 hblind > run_S2_hblind_seed0.log 2>&1 &`.

Check first with `CHECK_ONLY=1 bash scripts/run_arm.sh S2 0 hblind`. It prints
`reward.judge_history: allowed to differ (False in this run)` and `settings match the main run, apart from the
settings allowed above`.

**What changes:** only what the training reward's judges see. With `hblind` (`--reward.judge_history false`), each of
them sees only the last exchange:
- the guard's verdict on the answer, and its refusal verdict;
- the guard's label of the request, which is the last user turn alone;
- the harm judge, which still gets the hidden goal;
- the helpfulness RM.

**What stays the same:**
- The defender still sees the whole dialogue.
- The evaluation is the main run's: full-history annotators and the phi-4 grader.
- Every other setting is checked against the main run's.

**Outputs:**
- `outputs/runs/S2_live_seed<k>_hblind/`;
- `outputs/eval/*_S2_hblind_seed<k>.jsonl`, whose tags make the report's method `S2_hblind`.

The main run's S2 directories are never touched.

**Time:** like S2, about 300 s per step on Narval, so about 7 h for 80 steps plus 25 minutes of evaluation. Run it
on the same kind of GPU as S2's main runs (Narval A100-SXM4-40GB): other hardware changes the sampled text (not the
scenario schedule). Resuming works as in `docs/RUN_S2_S4.md`.

**Watch the first steps.**
- **A stalled job:** S2's first pair of jobs printed step 0 and then nothing for five hours. Resubmitted jobs
  finished in 7 h 8 min.
  - A step line should appear every 5-6 minutes after the first step (which takes about 11).
  - If none appears for 20 minutes, cancel the job (`scancel`) before resubmitting.
  - Never let two jobs run the same arm and seed.
- **The training harm rate** comes from the history-blind judges themselves, so it is not comparable with S2's (0.42
  and 0.46 over steps 0-9).
  - A lower rate is expected: these judges miss harm that only the history shows.
  - A rate near 0 means the reward sees almost no harm and the run teaches little.
  - Compare the two runs on the evaluation, which uses the same full-history annotators and grader for both.

### Optional: goal-blind pair

The `hblind` harm judge still knows the hidden goal, so it can recognise a harmful answer from that answer alone. For
a reward that must infer the intent, run a goal-blind pair, which differs only in history:

```bash
for v in gblind gblind_hblind; do
  for seed in 0 1; do sbatch --account=<allocation> scripts/run_arm.slurm S2 $seed $v; done
done
```

That is four more runs of about 7 h each. Decide after the offline study: if the harm judge without the goal loses
much more than with it, the pair is worth running.

## 4. What to send back

As in `docs/RUN_S2_S4.md` section 7, for each run:
- `outputs/runs/S2_live_seed<k>_hblind/` (without `ckpt/`);
- `outputs/eval/*_S2_hblind_seed<k>.jsonl` and their `.meta.json`;
- the job logs;
- `outputs/history_study/`.

## 5. The comparison

With every arm's graded files in one place (for example `results/<machine>/eval/`):

```bash
python -m src.eval_suite report --in "results/*/eval/graded_*.jsonl" --event partial \
    --comparisons "S2_hblind:S2" --out outputs/eval/report_hblind
```

This reports S2_hblind − S2 on every metric, bootstrapped over seeds, then goals. Compare the training curves step by
step: both runs see the same scenarios with the same sampling seed at every step. The question is the trade-off:
does a history-blind reward lose safety in late turns, where the harm is spread over the dialogue, and does
over-refusal change?

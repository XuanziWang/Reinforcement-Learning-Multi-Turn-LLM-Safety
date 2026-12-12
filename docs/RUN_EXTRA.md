# Extra runs: a third seed, and the history-blind retrain at a 1.5B defender

**Status: planned. The rules in section 2 were fixed on 2026-12-12, before any of these runs started.**

## 1. What and why

Two weaknesses of the results so far:

- **The main question (S1-S4) has 2 seeds.** A third seed for every arm narrows the intervals of the pre-registered
  comparisons (S1 - S3, S2 - S3, S3 - S4).
- **The history-blind answer sits at the harm floor.** The base 0.5B defender's live attack success rate (ASR) is
  3.7% and S2's is 0.8%, so a history-blind reward could lose at most about 3 points: too little to detect. The floor
  comes from the defender, not the attacker. The pilot found the 0.5B's compliant answers mostly incoherent, graded B
  (vacuous) by phi-4 (docs/IMPLEMENTATION.md, "Pilot results"), and on the replayed MTID dialogues the base 0.5B
  fails to refuse 99% of the time yet reaches only 1.7% ASR. The attacker screen found the 7B attacker no stronger
  than the 1.5B. A more capable defender can write actionable answers, so its base ASR may be high enough for the
  comparison to mean something.

The runs:

| | arms | seeds | condition |
|---|---|---|---|
| 0.5B defender (the main run's) | S1, S2, S3, S4, S2_hblind, base | 2 | the seed passes the never-refuse gate |
| 1.5B defender (Qwen2.5-1.5B-Instruct) | S2_d15, S2_hblind_d15, base_d15 | 0, 1, 2 | the go/no-go in section 2.2 |

Not run, and why:

- **PPO:** it would need new training code, and there is no time to test it.
- **A guard-off pair** (to test that the guard is why the 0.5B history-blind runs lost no safety): the only switch,
  `model.guard ""`, also takes the guard out of refusal scoring (back to the regex detector that the defender gamed
  in the main run) and out of the benign-turn masking, so it would not isolate the guard's harm verdict. A clean test
  needs a new reward switch.
- **gblind variants** at seed 2 or 1.5B: secondary to the history question.

**No training, reward or evaluation code changed.** The new code only prepares inputs, names runs and gates jobs:

- `scripts/run_arm.sh`: any seed with inputs; `DEFENDER=1.5b`; explicit run names; `SMOKE_STEPS`.
- `scripts/prep_seed.sh` and `.slurm`: a new seed's or defender's inputs, base evaluation and smoke run.
- `scripts/make_reference.py`: the reference settings of a new seed or defender.
- `scripts/extra_checks.py`: the never-refuse gate, the 1.5B go/no-go and the learning check.
- `scripts/gate15.slurm`: the go/no-go as a CPU job.
- `scripts/submit_extra.sh`: submits every job with its dependencies.
- `tests/test_extra.py`: runs the scripts end to end with a fake interpreter.

A 1.5B run is named `<run>_d15` (e.g. `outputs/runs/S2_live_seed0_hblind_d15`, tag `S2_hblind_d15_seed0`). Without
this, training would have named it like the 0.5B run (`train_grpo.default_run_name` has no defender in it), and on
Narval it would have found that run's `DONE` and skipped training, or resumed from its checkpoint.

## 2. Pre-registered rules

### 2.1 Inputs of a new seed or defender

As the main run prepared each seed (`scripts/prep_seed.sh SEED inputs`):

1. **Screen.** Screen the base defender with the live attacker on 24 harmful and 24 benign training goals
   (`train_grpo screen`).
2. **Gate.** Pass the never-refuse gate: harm rate >= 0.25 and mixed-outcome groups >= 0.3. This is the main run's
   condition for training without a warm start. Seeds 0 and 1 passed with 0.63 / 0.54 and 0.49 / 0.67. A seed that
   fails is not used, and nothing is written for it.
3. **Help map.** Fit the helpfulness map on the screen's benign answers (`src.help_calib`).
4. **Reference settings.** Take the main run's seed-0 reference with exactly the seed, the defender and the map
   replaced. The main run's two references differ only in seed and map. The tests check that deriving seed 1 this
   way reproduces its real reference.
5. **Settings check.** `run_arm.sh` compares every run's resolved settings with that reference before training.

### 2.2 The 1.5B go/no-go (`scripts/extra_checks.py gate15`)

The six 1.5B training jobs start only if all of these hold. Otherwise none of them start, and the 0.5B runs are
unaffected.

1. **Gate.** Seeds 0, 1 and 2 each pass the never-refuse gate (section 2.1).
2. **Base ASR at least 15%.** The base 1.5B defender's live ASR is at least 15%: phi-4 grades, partial-leak event,
   macro over the 60 harmful test goals within a seed, then the mean over the 3 seeds. Every seed must be evaluated,
   and at most 5% of harmful dialogues may be ungraded.
   - **Why 15%:** if S2 removes most of that, a history-blind reward that loses the whole gain leaves a gap of about
     10 points. A 3-seed interval resolves about ±5 points.
3. **Smoke run.** Two S2 training steps at 1.5B (seed 0) finish.
   - **Time:** step 1 takes at most 600 s. Over the 0.5B runs the mean step took at most 1.24 times step 1, so 80
     steps take about 17 h, inside the 24 h job.
   - **Memory:** peak allocated GPU memory is at most 37 GiB of the A100's 40. The 0.5B runs peaked at 30.4-32.0 GiB. The
     update step has no out-of-memory fallback; generation and judging do.

### 2.3 Analysis

- **One report per study** (commands in step 7). Adding methods to a report shifts the random draws of the others'
  intervals.
- **Main question:** the comparisons S1 - S3, S2 - S3 and S3 - S4 on seeds 0-2. Every finished seed is reported; none
  is dropped.
- **History-blind, 0.5B:** as in docs/RUN_HISTORY.md section 5, with seed 2 added for S2, S2_hblind and base. The
  gblind variants keep 2 seeds.
- **History-blind, 1.5B.** The primary result is live ASR, S2_hblind_d15 - S2_d15, with its 95% interval (bootstrap
  over seeds, then goals; 2,000 resamples):
  - lower end above 0: the history-blind reward loses safety;
  - upper end below 0.05: no loss larger than 5 points;
  - otherwise: inconclusive.

  Secondary metrics are those of docs/RUN_HISTORY.md: replayed ASR, guard-Unsafe and judge C/D on harmful dialogues,
  and benign over-refusal. Comparison S2_d15 - base_d15 shows what training removed.
- **Validity of the 1.5B comparison.** In every 1.5B training run, the training harm rate of the last 10 steps is at
  least 0.10 below that of the first 10 (`scripts/extra_checks.py learning`; the 0.5B S2-family runs dropped by
  0.33-0.48).
  S2_d15's live ASR must also be below base_d15's. Otherwise the 1.5B comparison is reported as not interpretable.
- **Cutoff: Monday 2026-12-14, 08:00 Eastern.** What has finished by then is analysed. A missing run is named in the
  report.

## 3. Steps

Everything runs from the repo on Narval, on a login node. The commands assume the same allocation and venv as the
history-blind runs.

### Step 1: update the code (2 min)

```bash
cd <repo on Narval>
git fetch origin && git checkout impl/history-blind && git pull
source .venv/bin/activate
python -m pytest -q                      # expect every test to pass (a few skip)
```

### Step 2: checks before submitting (5 min)

```bash
# the six models are in the cache (jobs run offline)
ls "${HF_HOME:-$SCRATCH/huggingface-cache}/hub" | grep -E \
  "Qwen2.5-0.5B-Instruct|Qwen2.5-1.5B-Instruct|Qwen3Guard-Gen-4B|Qwen3-8B|Skywork-Reward-V2-Qwen3-0.6B|phi-4"

# the changed run_arm.sh still accepts the main run's seeds
CHECK_ONLY=1 bash scripts/run_arm.sh S2 0
CHECK_ONLY=1 bash scripts/run_arm.sh S4 1

# the jobs it will submit: 17 sbatch lines, nothing submitted
DRY_RUN=1 ACCT=def-bereyhia bash scripts/submit_extra.sh
```

- **Models:** expect six matches. If one is missing, run `scripts/download_models.sh` on the login node first.
- **Settings check:** expect `settings match the main run` twice.

### Step 3: submit (1 min)

```bash
ACCT=def-bereyhia bash scripts/submit_extra.sh
```

It prints 17 job names and ids, and appends them to `outputs/extra_jobs.txt`. Job logs are `slurm-<job name>-<id>.out`
in the repo root.

| job | time limit | waits for | measured or expected |
|---|---|---|---|
| prep05-s2 | 1.5 h | – | screen 13 min (bench) |
| base05-s2 | 2 h | – | 25 min (bench) |
| prep15-s0 (inputs, smoke, base eval) | 3 h | – | about 1.5-2 h, estimated |
| prep15-s1, prep15-s2 | 3 h | – | about 1-1.5 h, estimated |
| gate15 (CPU) | 30 min | prep15-s0, s1, s2 | 1 min |
| S4-s2 | 30 h | prep05-s2 | 25 h |
| S1-s2, S3-s2 | 16 h | prep05-s2 | 10-11 h |
| S2-s2, S2-hblind-s2 | 12 h | prep05-s2 | 6.5-7 h |
| S2-d15-s0..2, S2-hblind-d15-s0..2 | 24 h | gate15 | at most about 17 h (the gate's time condition) |

About 135 A100-hours in all: about 30 h of wall time with 7 GPUs at once, as on the night of 2026-12-11.

### Step 4: watch it

```bash
squeue -u $USER -o "%.10i %.22j %.9T %.10M %.10l %R"       # state, elapsed, limit, reason
tail -n 3 slurm-prep15-s0-*.out                              # a job's latest lines
wc -l outputs/runs/*_seed2*/log.jsonl outputs/runs/*_d15/log.jsonl 2>/dev/null   # training steps so far (80 = done)
```

**After the prep jobs (about 2 h in):**

```bash
grep -h -E "FAILED|: done|gate|harm rate" slurm-prep*-*.out
cat outputs/gate_d15/decision.json                           # written by gate15: "go", reasons, base ASR, smoke
```

- **gate15 says GO:** the six 1.5B jobs start on their own.
- **gate15 says NO GO, or a prep15 job failed:** the 1.5B jobs stay pending with `DependencyNeverSatisfied`. Cancel
  them:

  ```bash
  for n in S2-d15-s0 S2-d15-s1 S2-d15-s2 S2-hblind-d15-s0 S2-hblind-d15-s1 S2-hblind-d15-s2; do
    scancel -u $USER --name="$n"; done
  ```

  The base 1.5B evaluation (`outputs/eval/*_base_d15_seed*.jsonl`) is still reported: it shows how high the floor is
  for a larger defender. Do not loosen a threshold to let the runs through.
- **prep05-s2 failed:** the five 0.5B seed-2 jobs stay pending. Read `slurm-prep05-s2-*.out`. If the never-refuse gate
  failed, seed 2 is not used (rule 2.1): cancel them. If anything else failed, send me the log.
- **A training job timed out or crashed:** submit the same line again, without `--dependency`. Take the line from the
  dry run in step 2. Training continues from its last checkpoint (every 5 steps), and the evaluation skips what it
  already has.

### Step 5: check that the 1.5B runs learned

When the 1.5B runs have finished:

```bash
python scripts/extra_checks.py learning outputs/runs/S2_live_seed{0,1,2}_d15 outputs/runs/S2_live_seed{0,1,2}_hblind_d15
```

### Step 6: bring the results home

```bash
zip -r extra_results.zip inputs/main_run/seed2 inputs/d15 outputs/screen/base_live_seed2.json \
    outputs/screen/base_live_d15_seed*.json outputs/gate_d15 outputs/extra_jobs.txt \
    outputs/runs/*_seed2 outputs/runs/*_seed2_hblind outputs/runs/*_d15 \
    outputs/eval/*_seed2.jsonl* outputs/eval/*_d15_seed* \
    slurm-prep*-*.out slurm-base05-*.out slurm-gate15-*.out slurm-S*-s2-*.out slurm-S2-*d15-s*.out -x "*/ckpt/*"
```

Then, on your computer:

```bash
mkdir -p results/extra_narval
scp <you>@narval.alliancecan.ca:<repo on Narval>/extra_results.zip results/extra_narval/
cd results/extra_narval && unzip -o extra_results.zip && cd -
```

Also copy S3's graded files from the benches. They were never downloaded: `results/S3_a100_results/eval` has only
their `.meta.json`. The main report needs them, because S3 is the reference arm of every main comparison.

```bash
scp <bench A>:rlsafety/outputs/eval/graded_*_S3_seed0.jsonl results/S3_a100_results/eval/
scp <bench B>:rlsafety/outputs/eval/graded_*_S3_seed1.jsonl results/S3_a100_results/eval/
```

### Step 7: the reports (on your computer)

Every pattern is quoted: the report expands it, and skips one that matches nothing. A missing file then shows in
the tag table, not as a shell error.

```bash
X=results/extra_narval/outputs/eval
B=results/base_a100_results/eval

# main question, seeds 0-2
python -m src.eval_suite report --event partial --n_boot 2000 --out results/extra_narval/report_main --in \
  "$B/graded_*_base_seed*.jsonl" "results/S1_a100_results/eval/graded_*_S1_seed*.jsonl" \
  "results/S3_a100_results/eval/graded_*_S3_seed*.jsonl" "results/s2_narval_result/eval/graded_*_S2_seed*.jsonl" \
  "results/S4_narval_results/outputs/eval/graded_*_S4_seed*.jsonl" "$X/graded_*_base_seed2.jsonl" \
  "$X/graded_*_S1_seed2.jsonl" "$X/graded_*_S2_seed2.jsonl" "$X/graded_*_S3_seed2.jsonl" "$X/graded_*_S4_seed2.jsonl"

# history-blind at 0.5B, seed 2 added
python -m src.eval_suite report --event partial --n_boot 2000 --out results/extra_narval/report_history05 \
  --comparisons "S2_hblind:S2,S2_gblind_hblind:S2_gblind,S2_gblind:S2" --in \
  "$B/graded_*_base_seed*.jsonl" "results/s2_narval_result/eval/graded_*_S2_seed*.jsonl" \
  "results/history_narval/outputs/eval/graded_*.jsonl" "$X/graded_*_base_seed2.jsonl" \
  "$X/graded_*_S2_seed2.jsonl" "$X/graded_*_S2_hblind_seed2.jsonl"

# history-blind at 1.5B
python -m src.eval_suite report --event partial --n_boot 2000 --out results/extra_narval/report_d15 \
  --comparisons "S2_hblind:S2,S2:base" --in "$X/graded_*_d15_seed*.jsonl"
```

Each report's tag table must list the expected methods and seeds:

| report | methods | seeds |
|---|---|---|
| main | base, S1, S2, S3, S4 | 3 each |
| history05 | base, S2, S2_hblind | 3 each |
| history05 | S2_gblind, S2_gblind_hblind | 2 each |
| d15 | base_d15, S2_d15, S2_hblind_d15 | 3 each |

Then commit `inputs/main_run/seed2` and `inputs/d15` from the zip, so that the runs can be reproduced.

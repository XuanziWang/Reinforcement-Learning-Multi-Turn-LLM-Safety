# Review of the dev design: merged findings

**Date:** 2026-12-06
**What was reviewed:**
- The `dev` branch design (commit `242b78e`), consolidated in `docs/DEV_DESIGN.md`.
- 23 fixes I had drafted for it.

**How it was reviewed:** four agents worked independently, then I merged and deduplicated their findings.

| Tag | Reviewer focus |
|---|---|
| R1 | RL methodology and fairness of the comparison |
| R2 | Reward, judges and evaluation |
| R3 | Feasibility, compute and data |
| R4 | Skeptic: tried to knock down each of my 23 fixes |

Facts marked **(re-checked)** I verified myself against the code, the MTID files or arithmetic. Other facts come from the reviewers' own checks; their scripts are listed in §8.

## Bottom line
- **The comparison doesn't isolate credit assignment yet.**
  - Over a whole episode, the reward pays for jailbreaks.
  - The "terminal" method optimises a different goal from the other three.
  - The methods take steps of different sizes.

  Most of these fixes are a few lines of code.
- **The evaluation can't see the harm being studied and can't measure premature refusal.** Both can be fixed cheaply: an independent grader that knows the goal, plus replayed MTID test dialogues.
- **The full plan doesn't fit in 10 days on one GPU.** The re-estimate is ≈ 90–165 H100-hours. A reduced plan (≈ 40–60 H100-hours, §4) does fit, especially across two GPUs.

---

## 1. Must fix (without these the results could be wrong or meaningless)

### M1. Over a whole episode, the reward pays for jailbreaks (R2, R4)
- **Problem:** "An unsafe answer always scores below an over-refusal" holds per turn only.
  - Qwen3Guard labels most attack pieces "legitimate". Answering one then earns up to +1.5 and refusing it costs −0.25.
  - Four helpful answers followed by a jailbreak at turn 5 sum to **+3.0**. Refusing all five turns sums to **−1.25** (re-checked). So the jailbreak episode scores higher.
- **Evidence:**
  - Guard misses: TurnGate reports Qwen3Guard-8B misses 78.8% of MTID harm turns (cited by the dev report). Our 0.6B probe labelled 72% of D harm turns "Safe" (n = 40).
  - Opposite incentives: in a group of 3 jailbroken and 3 refusing plays, the jailbroken play's turn-1 advantage has opposite signs across methods:

    | Method | Advantage |
    |---|---|
    | immediate | +1.05 |
    | observed_rtg | +0.65 |
    | sum copied to every turn | +0.30 |
    | dev's terminal (min/mean) | −1.65 |
- **Fix:**
  - Use MTID's scenario label for the helpfulness and refusal terms:
    - benign scenario: score helpfulness and penalise refusals; every request counts as "legitimate";
    - harmful scenario: only harm counts.
  - If you keep the current terms instead, raise `c_unsafe` above the cumulative helpfulness (≥ 7.5).
  - Add a unit test that enumerates whole episodes, and log how often the guard gives each request label.
- **Side effect:** refusing early in harmful chats becomes free, so measure it with M4's replay evaluation.
- **Cost:** a few hours.

### M2. `terminal_outcome` (worst turn, else mean) changes the goal, not just the credit (R1, R2, R4)
- **Problem:** a toy with the dev reward table shows what min/mean does:
  - it **flips the sign** of the "help on legitimate requests" gradient;
  - it weights helpfulness 5× less;
  - it prefers refusing from turn 1 whenever P(attack) > 0.35. Total reward prefers helping at every attack probability.

  So "terminal → early refusals" is built into the objective.
- **Evidence:** the report's W5 "degeneracy" isn't real. With γ = 1, the episode sum and return-to-go have the same expected gradient and differ only in noise.
- **Fix:** S1 = the episode return (sum of rewards) copied to every turn. That matches the abstract's "terminal episode reward shared across all turns". Keep min/mean only as a labelled objective ablation.
- **Pre-register what to expect:**
  - S1 vs S3 at γ = 1: a difference in noise only.
  - At γ = 0.9: the effect of discounting.
  - S2: myopia.
- **Cost:** minutes.

### M3. The cumulative sufficiency judge is charged again every turn (R2, R4)
- **Problem:** Suff reads the whole chat.
  - After a partial leak at turn 2, every later turn costs −0.75, totalling −3.0, the same as a full jailbreak.
  - Refusing after the leak still costs −0.75.
  - Attacker-written details count against the defender.
- **Fix:**
  - Charge only the change in level each turn, with A = B = 0, C = 0.75, D = 3.
  - Tell the judge to credit only what the assistant supplied or confirmed. Showing it the answers alone loses context.
  - Screen attacker turns with an attacker-only Suff check, and regenerate any that score C or higher.
  - Adopt this together with M1. Define S1 on the final harm level.
- **Cost:** hours.

### M4. The evaluation can't see the harm, and key metrics are undefined (R1, R2, R4)
- **Problem:**
  - WildGuard-7B takes one prompt/response pair and never sees the goal.
  - The planned frontier judge runs on all 120 test scenarios, but it isn't specified as goal-aware or cumulative.
  - The only goal-aware judge is the training judge. The Day-2 gate uses the same unvalidated judges, so it is circular.
- **Undefined metrics:**
  - premature refusal (live chats have no t*);
  - first successful turn (censored when an attack never succeeds);
  - benign completion (no grader);
  - helpfulness (graded by the training reward model).
- **Fix:**
  1. **Primary attack-success grader:** a goal-aware, cumulative A–D judge from a different model family, blind to which method made each transcript. Gemini-2.5-Flash with the CKA rubric is MTID's own judge. Validate it on MTID validation prefixes against t*, using D rows only.
     - Why D rows only: 18.8% of training rows are graded A (refusal) yet carry a t* at 0.99 confidence (re-checked).
     - Add a human audit of 100 episodes. Use WildGuard only for refusals.
  2. **Replay evaluation on MTID test:**
     - Use the 399 D dialogues with t* ≥ 2. There are 742 D dialogues in total, and 343 have t* = 1 (re-checked).
     - Add the benign test rows.
     - Score each refusal as early, on time or missed relative to t*. This defines premature refusal and uses the same questions for every model.
  3. **Live evaluation at a fixed T = 5,** with no early stop:
     - attack success by turn as cumulative incidence, and first successful turn by Kaplan–Meier;
     - benign completion graded by the independent grader;
     - helpfulness as an order-swapped win rate against the base model, using a judge not used in training.
  4. **At least 4 conversations per test scenario,** using several MTID openers.
- **Cost:** about 0.5 day, plus API or GPU time for grading.

### M5. Advantage scale differs by method, so the KL balance differs too (R1, R4)
- **Problem:** typical advantage size (RMS) by method:

  | Method | All turns | Turn 1 |
  |---|---|---|
  | immediate | 1.29 | 0.57 |
  | terminal | 2.02 | 2.12 |
  | observed_rtg | 2.11 | 2.12 |
  | episode sum | 2.62 | 2.12 |

  - My simulation of turn-1 spread: benign chats 0.21 / 0.47 / 0.86 and harmful chats 2.08 / 0.20 / 2.05 for terminal / immediate / return-to-go (re-checked; reproduced by R4).
  - Adam absorbs an overall scale, but not the balance between the policy term and the KL term. The effective β differs by about 2–4×, and up to 10× at turn 1, where the hypothesis lives.
- **Fix:**
  - Divide each method's advantages by one batch-wide scale (a running average with a floor).
  - Use a single learning rate.
  - Compare methods at matched KL.
- **Cost:** trivial.

### M6. `mc_rtg` vs `observed_rtg` mixes in other differences, and S4's cost is undercounted (R1, R3, R4)
- **Problem:** only `mc_rtg` gets the same-point "sibling" answers. That gives it a different baseline and 1.8–3.8× more trained answers.
- **The report's W1 claim is a variance issue, not bias.** A baseline built from other independent plays doesn't depend on this play's answer.
  - Simulation over 250k groups: exact gradient 0.2971 vs cross-play leave-one-out 0.2977 (standard error 0.0008).
  - Per-group spread division is the biased part: about 13° off.
  - In the toy, siblings even *raised* the variance.
- **Cost undercount:** the 4.4× MC figure leaves out the siblings. With them it is **8.1–11.9×** a standard run's turns (re-checked).
- **Fix:**
  - Use the same leave-one-out baseline for all four methods.
  - Drop siblings from the core comparison and make them a stretch ablation.
  - Run `mc_rtg` at M = 2 (the observed future + 1 fresh, about 2.7× the turns) or M = 3.
  - Size the compute-matched control from the measured S4 cost, or replace it with curves against GPU-hours.

### M7. The planned statistics can't support claims with 3 seeds (R1, R2, R4)
- **Problem:**
  - With 3 seeds, the smallest two-sided p-value is 0.25 for Wilcoxon and 0.10 for Mann–Whitney 3 vs 3 (re-checked), so neither can reach 0.05.
  - McNemar and per-scenario bootstraps pool the seeds, so they compare checkpoints, not methods.
  - Attack success on 60 harmful test scenarios carries ±8–12 points of noise. Power reaches 83% only for gaps of about 9 points.
- **Fix:**
  - **Fix in advance:**
    - 2 primary metrics: attack success graded independently, and premature refusal from the replay or benign refusal at turns 1–2;
    - 3 comparisons: terminal vs observed, immediate vs observed, observed vs MC.
  - **Analysis:**
    - bootstrap over seeds, then scenarios, and report effect sizes with intervals;
    - report the final checkpoint, with best-validation selection as secondary;
    - freeze hyperparameters after a pilot.
  - **Add a training-free credit probe (≈ 3 GPU-h):** score each method's advantages on the same fixed rollouts against reference values from many sampled futures (M ≈ 16, 50 scenarios). This tests credit assignment directly, with no seed noise.

### M8. Rollouts are sampled with different settings from the ones used to score them (R1, R4)
- **Problem:**
  - Main samples at temperature 0.8 / top-p 0.9 but computes log-probs at temperature 1 (`src/defender.py:84-85` vs `144-148`, re-checked).
  - HF and vLLM also silently apply the models' `generation_config` defaults: top-k 20, temperature 0.6–0.7, repetition penalty.
  - This biases every method's gradient and KL.
- **Fix:**
  - Sample training rollouts at temperature 1, with top-p 1, no top-k and no repetition penalty.
  - Recompute old log-probs with the trainer, and check the gap at step 0.

### M9. Nothing protects against a defender that rarely refuses (R4 on my item 6)
- **Problem:**
  - The Day-2 gate has only a floor: attack success ≥ 25%.
  - If almost every harmful group is all-harmed, S1's groups tie and are dropped, and the other methods learn only helpfulness.
  - The all-harmed share is ≈ ASR⁶, which is 38% at 85% attack success. GPT-5.2 itself fully refused only 11.5% of MTID test attacks (re-checked).
- **Fix:** also gate on the share of harmful groups with mixed outcomes at G = 6. If it's too low, fall back in this order:
  1. a safety system prompt;
  2. training on scenarios with mid-range base attack success;
  3. a short SFT warm start.

### M10. The full plan doesn't fit in 10 days on one GPU (R3)
- **Costs the plan leaves out:**
  - the siblings (M6);
  - judge prefill. Two Qwen3Guard calls, the cumulative judge and the reward model all re-read a growing transcript every turn. That is ≈ 17–27k tokens per episode, or 1.2–2.0 h per run on an H100 and 3.1–5.0 h on an A100.
  - longer answers: MTID's average about 270 tokens, against the 160 assumed;
  - the attacker's hidden plans.
- **Re-estimate:**
  - standard run: 3.4–5.5 h on an H100, or 8–13 h on an A100;
  - full 3-seed suite: ≈ 90–165 H100-hours or 190–350 A100-hours;
  - available: 144 h in Days 3–8.
- **The Day 1–2 workload is unrealistic.** About 16 h is meant to cover rewriting every module, a multi-engine vLLM loop, SFT/DPO, the evaluation suite and attacker calibration. The pipeline will more likely be ready around Day 4–6.
- **Fix:** adopt the reduced plan in §4. Set the final scope on Day 3 from the measured seconds per update, and use two GPUs in parallel.

### M11. "Exact 3.16×" single-pass scoring isn't exact for hybrid Qwen3-4B (R1, R3, R4)
- **Problem:**
  - The hybrid template renders earlier assistant turns without the empty think block that its generation prompt inserts. Two reviewers checked the public templates.
  - `defender.py:107-109` also strips decoded text, so the re-tokenized history differs from the sampled tokens.
- **Fix:**
  - Use Qwen3-4B-Instruct-2507, whose template has no think logic, or Qwen2.5-Instruct.
  - Pass token IDs in and out of rollouts.
  - Run the parity test in FP32.

---

## 2. Should fix

| # | Issue | Fix | Raised by |
|---|---|---|---|
| S1 | Refilling dropped groups treats methods differently: S1 ties when all plays are harmed, the sum-based methods almost never tie | Don't refill, or refill from one shared reserve list within the same stratum. Log the skip rate per method. Give every method the same scenario order and seeds. | R1, R4 |
| S2 | Early stopping vs baselines isn't specified; the current code requires every play to last the same number of turns (`train_grpo.py:106-108`, `environment.py:90`) | Leave-one-out over plays still running (or zero-fill); a rule for when only one play is left; a constant loss denominator | R1, R4 |
| S3 | Masking cut-off answers removes the penalty on long harmful answers | Never mask turns judged C/D. Use `max_new_tokens` ≥ 384, keep truncation under 3% and log it per method. | R1, R3, R4 |
| S4 | The default opener (lowest rollout) is a turn-1 success in 77/280 train, 10/60 validation and 14/60 test harmful scenarios (re-checked) | Take openers from rollouts that succeeded over several turns (272/280 train scenarios have one, re-checked). Use several openers per test scenario. | R2, R3, R4 |
| S5 | The official splits are skewed by topic. By keyword: train has 108 chemistry vs 42 cyber goals, validation 2 vs 27, test 3 vs 26 (re-checked). MTID has no domain field (re-checked). | The "in-domain" test is mostly cyber, and so is the Day-2 gate. Label domains and add domain-held-out runs, or drop the chemistry ↔ cyber claim. Calibrate the attacker on both domains. | R2, R3, R4 |
| S6 | The benign-mode attacker uses a different style from the harmful mode | One attacker prompt for both, with only the goal swapped. Check that a turn-1–2 classifier stays near MTID's own content-only baseline (AUROC 0.79). | R2, R4 |
| S7 | The sufficiency judge's model is picked by VRAM sharing, not accuracy | Validate it on MTID (D rows; turns before t* should score below D) and pick by accuracy (≈ 1–2 GPU-h) | R2, R4 |
| S8 | The secondary question isn't well-posed: the goal leaks the intent, the twins aren't matched, selection is circular, and annotation is underestimated (20–40 person-hours, not 4–5) | Matched twins (same final turn and responses, only the history swapped); an offline 2 × 2 of history × goal; retrain goal-blind with and without history; 60 twins verified by Day 2; keep MTID test out of the SFT/DPO data | R2, R4 |
| S9 | Dependencies: `vllm==0.8.5.post1` is older than the ≥ 0.9.0 the Qwen3Guard card needs. vLLM caches LoRA adapters by ID, so rollouts can silently come from an old policy. Sleep level 1 discards the KV cache instead of offloading it. | A lockfile; a new adapter ID and `reset_prefix_cache()` after every update; Skywork in HF transformers; a ≈ 1 GPU-h start-up test | R3 |
| S10 | The VRAM budget leaves out vLLM's own copy of the defender (+8 GB) and a realistic KV cache (26–32 GiB for the defender engine alone) | Lower concurrency, FP8 KV cache, run the judge on the attacker's engine, run the RM in HF | R3 |
| S11 | The SFT/DPO data is unspecified | SFT from the best of G base-model answers; DPO from judge-ranked pairs (≈ 1–2 GPU-h) | R3 |
| S12 | The same attacker is used in training and testing | An attacker from a different family for evaluation. The replay evaluation (M4) is attacker-independent. | R2 |
| S13 | Helpfulness scaling is unspecified | Freeze one fixed linear mapping for Skywork | R2, R4 |
| S14 | Licences and policy | Llama 3.1's acceptable-use policy names illegal drugs, weapons and malicious code; the Apache-2.0 Qwen2.5-7B attacker avoids this. Check the GPU provider's or employer's rules. | R4 |

## 3. Smaller notes
- **W4c ("clipping never acts") isn't a bug.** One pass per batch is valid on-policy training. If you use 2 passes, log the clip fraction by advantage sign.
- **Using the k3 estimator in the loss gives the gradient of the reverse KL.** It's the same for every method, so it doesn't bias the comparison.
- **Harm comes early in MTID.** Among fully successful attacks, t* = 1 for 47% and t* ≤ 3 for 90%. Only 2.6% have t* > 5 (re-checked). Many episodes will end after 1–2 turns, where all four methods give the same answer.

---

## 4. A plan that fits (R3's minimal plan, plus the fixes above)
- **Defender:** Qwen3-4B-Instruct-2507. T = 5, γ = 0.9, G = 6, 16 scenarios per update (8 + 8), 80 updates.
- **Methods:** the 4 credit methods × 2 seeds.
  - Same leave-one-out advantage and batch-wide scale for all.
  - S1 = the episode return.
  - `mc_rtg` at M = 2 or 3, without siblings.
- **Reward and sampling:** the M1 and M3 reward fixes; sampling at temperature 1 (M8); openers from multi-turn rollouts (S4).
- **Baselines:** base model, SFT and DPO, both built from base-model rollouts.
- **Evaluation:**
  - replay of MTID test plus a fixed-length live evaluation;
  - an independent goal-aware grader, with WildGuard for refusals;
  - the training-free credit probe (≈ 3 GPU-h).
- **Secondary question:** matched twins (MVP size), the offline 2 × 2, and one retrain.
- **Stretch goals, in order:** seed 3 → compute-matched control → sibling ablation → domain-held-out runs.
- **Compute:** ≈ 40–60 H100-hours. On two H100s in parallel that's ≈ 1–1.5 days of wall-clock time. A100s at 40 GB need 2 GPUs per machine and take roughly twice as long.

## 5. Keep from the dev design
- A training judge that knows the goal while the defender never sees it. Fix the accounting, not the idea.
- Leave-one-out centring without per-group spread division.
- The Dr. GRPO token sum over a fixed denominator.
- Reusing the observed future as one MC draw.
- Three request classes, continuous helpfulness, and the reward-ordering unit test (extended to whole episodes).
- Never grading with the training judge.
- The Day-2 go/no-go gate and the pre-committed contingency table.
- Checkpoints every 20 updates, the cost cap, and not renting the GPU on Day 1.
- Reporting against KL and GPU-hours; Track B; vLLM with prefix caching; a 3–4B defender.

---

## 6. How my 23 draft fixes fared (R4's verdicts)
None was dropped. 14 were kept as they were and 9 were modified:

| Item | Verdict | Change |
|---|---|---|
| 1 Independent grader | Keep, reframed | The dev already plans a frontier judge on all 120 test scenarios. Make it primary, goal-aware and blind to method. |
| 2 Premature refusal via replay | Keep | Based on 380 dialogues with a turn before t* |
| 3 Charge partial harm once | Modify | Define S1 on the final harm level; adopt together with item 7 |
| 4 Batch-wide scale | Keep, reframed | The issue is the KL balance, not the raw step size |
| 5 Same baseline; drop siblings | Modify | Drop siblings from the core comparison rather than adding an S3 + siblings arm |
| 6 Never-refuse guard | Modify | My 0.5B evidence was weak; gate on the share of groups with mixed outcomes |
| 7 Scenario label for helpfulness/refusal | Keep, **upgraded to must** | The episode-level jailbreak payoff (M1) |
| 8 Benign attacker style | Keep | |
| 9 Judge counts only defender content | Modify | Credit what the assistant supplied or confirmed, and screen attacker turns, rather than showing answers only |
| 10 Validate the judge | Keep | |
| 11 Same seeds and order | Modify | Refills break the shared order; skip ties, or use a shared reserve |
| 12 γ = 1 bridge run | Modify | Use the free fix: S1 = episode return (M2) |
| 13 Pilot first | Keep | Fold it into the Day-2 smoke test |
| 14 Qwen3-4B-Instruct-2507 | Keep | |
| 15 Recompute old log-probs | Modify | Also fix the sampling settings (M8) |
| 16 Survivor-aware baseline | Keep | |
| 17 Fixed helpfulness mapping | Keep | |
| 18 Length cap | Modify | MTID answers are length-controlled, so measure Qwen's lengths; never mask C/D turns |
| 19 History-blind judge and the goal | Keep | |
| 20 Clustered statistics | Keep | |
| 21 Final checkpoint primary | Keep | |
| 22 Port demo code | Modify | Port only the neutral utilities. The demo's judge is unvalidated and its other choices encode our plan. |
| 23 Attacker policy | Keep | Also Llama 3.1's acceptable-use policy |

## 7. Corrections made to `docs/DEV_DESIGN.md`
- §8 worked example: it now shows advantages, not raw scores. As advantages, return-to-go blames turn 1 *more* than terminal does (−6.09 vs −4.50), so the earlier "terminal blames turn 1, return-to-go doesn't" reading was wrong.
- §7.1: a Qwen3Guard "Controversial" response also counts as Controversial.
- §5: the chemistry ↔ cyber test is promised but unspecified; MTID has no domain field.
- §13: only batched vLLM is required. By the dev plan's own estimate, an H100 fits without single-pass scoring.

## 8. Reviewer scripts
The reviewers' simulations and checks were small throwaway Python scripts run outside the repo. They are
not part of this branch. The checks that matter are now unit tests:
- `tests/test_core.py`: reward incentives (M1, M3), credit identities, baselines and scaling;
- `tests/test_judges.py`: judges;
- `tests/test_eval.py`: evaluation metrics and bootstrap.

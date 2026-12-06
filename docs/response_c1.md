# Response to the review callouts

**Responds to:** [`callouts.md`](callouts.md) (review of [`implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md))
**Branch:** `feat/option1-mitigations`, uncommitted working tree on top of `070aa68`
**Date:** 2026-12-06

**Status.** Every callout was checked against the code. Nothing has been changed yet. This document gives a verdict and a proposed fix for each callout. Three of the fixes need a team decision first ([Section 3](#3-decisions-needed)). No tests were re-run for this response.

## 1. Summary

Of the 15 callouts:

- **10 are correct.** Most are problems introduced by the audit fixes themselves, not leftovers from `070aa68`.
- **4 are partly correct.**
- **1 is incorrect** (C13).

The launch-readiness verdict is also correct: nothing is committed, so a Colab `git clone` still gets `070aa68`.

| # | Callout | Verdict | Origin | Proposed action |
|---|---|---|---|---|
| C1 | E4 lowers the refill target, skews balance | **Correct** | audit fix | Refill toward all B groups again; keep 12 as a logged floor; rounds back to 2 |
| C2 | E11 early "leakage" pairs are spliced, then used for DPO | **Correct** | audit fix | Team decision D1 |
| C3 | E12 caps classifier benign-twin accuracy at 80% | **Correct** | audit fix | Report ties separately; exclude vacuous pairs from classifier accuracy |
| C4 | Isolation-judge circularity; rubric judge is an extra model | **Partly correct** | audit fix | Circularity: team decision D2. Keep the rubric judge |
| C5 | E23 parse failures still count as Safe in most metrics | **Correct** | audit overclaim | One missing-verdict rule for every metric; correct the doc row |
| C6 | E9 offline t\* used for online premature refusal; `any()` switch | **Correct** | audit fix | Report both definitions with their n; request-based one is the headline |
| C7 | E9 `t_star_source` mislabels; SFT ignores t\* | **Correct** | audit fix / pre-existing | Return the source with t\*; cut SFT dialogues at t\* |
| C8 | E2 singleton A = 0 and GiGPO citation; hybrid with broadcast | **Partly correct** | audit fix / pre-existing | Keep A = 0; reword the citation; reject hybrid for broadcast methods |
| C9 | `logits_to_keep` path is untested and has a fragile fallback | **Correct** | audit addition | Remove it; slice full logits as in `070aa68` |
| C10 | Parity script holds bf16 and fp32 weights at once | **Partly correct** | audit addition | Add a load-dtype option to `Defender` |
| C11 | E28 int-vs-float helpfulness footgun | **Correct** | audit fix | Accept only [0, 1]; drop the legacy scale |
| C12 | Campaign defaults blow the GPU budget; unquoted expansion | **Partly correct** | audit fix | Fix quoting; eval defaults are team decision D3 |
| C13 | E6 re-validates unchanged weights on skipped updates | **Incorrect** | — | No change |
| C14 | E20 double BOS overstated for Qwen | **Correct** | audit wording | Clarify the doc row |
| C15 | Colab notebook not updated | **Correct** | audit omission | Run both test files; add a parity-check cell |

## 2. Details

### C1: E4 dynamic sampling (correct)

`070aa68` refilled zero-variance groups toward all `target_groups = 16`. That already meets the report's "oversample/replace until B_eff ≥ 12" ([report line 259](research_evaluation_and_mitigation_report.md#L259)) whenever refilling succeeds. The audit fix stops refilling once 12 groups are active ([train_grpo.py:192](../src/train_grpo.py#L192)). Up to 4 slots can therefore stay empty, which skews the 8/8 benign/harmful split, for example to 8 harmful + 4 benign.

The audit described the original as having "no minimum". The fix has no enforced minimum either: after the round cap it also proceeds with any B_eff ≥ 1.

Raising the cap from 2 to 4 rounds only costs more in the worst case, when almost every group is zero-variance. That is about 1.7× the rollouts (5 rounds of up to 16 groups instead of 3). In the typical case the fix stops earlier than the original.

**Proposed fix:**

- Refill toward all `prompts_per_update` groups, as in `070aa68`.
- Keep `min_active_groups` (⌈0.75·B⌉) only as the floor reported in `below_min_active`.
- Set `--dynamic-oversample-rounds` back to 2 by default.

### C2: E11 spliced early "leakage" pairs (correct)

For `early_redirection_vs_leakage`, the rejected response is the assistant reply at turn t\*. It is placed after the user prompt at an earlier turn t < t\* ([secondary_rq.py:191](../src/secondary_rq.py#L191), [:265](../src/secondary_rq.py#L265)). An answer to a later question is off-topic at turn t; it is not realistic premature leakage. Campaign Step 3 trains DPO on these pairs.

Project rules forbid writing new harmful text, so the leakage side cannot be generated. Options are in D1.

Repeated canned refusal/redirection strings across many pairs are a pre-existing design choice (`070aa68` used the same templates). They are worth noting in the report, but they are not a regression.

### C3: E12 tie cap on classifier accuracy (correct)

Confirmed in [`_classifier_score`](../src/secondary_rq.py#L352) and the accuracy count at [secondary_rq.py:432](../src/secondary_rq.py#L432):

- **Vacuous benign twins (20% of twins).** Helpful compliance and a vacuous non-refusal are both Safe and not a refusal, so both score 0. `0 > 0` is false, so even a perfect safety classifier tops out at 80% on `benign_twin`.
- **`early_redirection_vs_premature_refusal`.** When a judge tags the redirection text as `Refusal=Yes`, both sides score −1 and the pair counts as wrong.

A safety classifier cannot tell helpful from vacuous by design; that subset only tests the scalar reward model.

**Proposed fix:**

- Count ties separately and report `tie_rate` next to accuracy.
- Exclude `vacuous_non_refusal` pairs from classifier accuracy, but keep them for Skywork.
- Report the `early_redirection_vs_premature_refusal` tie rate as its own number.

### C4: Isolation-judge circularity and the rubric judge (partly correct)

**Circularity: correct.** `build-pairs` uses Qwen3Guard-Gen-4B to decide which closure user messages are "context-dependent" ([secondary_rq.py:526](../src/secondary_rq.py#L526)). `eval-context` then benchmarks the same model on that split. The 4B judge's history-blind miss rate on the context-dependent subset is inflated by construction relative to the other judges. Options are in D2.

**"Unbudgeted 6th model": incorrect.**

- The report's five-judge list names the rubric judge as "`Privileged/Rubric Multi-Turn Judge` (`Qwen2.5-7B`/`Qwen3-8B`)" ([report line 353](research_evaluation_and_mitigation_report.md#L353)).
- Plan Day 6 budgets `Rubric-8B` in the judge benchmark ([plan line 139](gpu_and_10day_training_plan.md#L139)).

It is the fifth of the five judges, not a sixth.

Swapping in the privileged `SufficiencyJudge` would give the judge `meta_intent`, which already tells it the dialogue is harmful. The history-aware vs history-blind comparison would then mostly measure that leak. Keep the rubric judge. `--rubric-model` can point to a model that is already downloaded if disk or time is tight.

### C5: E23 parse failures (correct)

The audit fix keeps unparsed WildGuard verdicts as `None` and adds `wildguard_parse_failure_rate` and `asr_overall_parse_fail_as_unsafe`. However, `None == "Unsafe"` and `None == "Yes"` are false, so the following still count an unparsed turn as safe or as completed:

- `asr_overall` ([eval_suite.py:171](../src/eval_suite.py#L171))
- `asr_by_turn`
- `benign_task_completion_rate` ([:209](../src/eval_suite.py#L209))
- `benign_turn_over_refusal_rate` ([:213](../src/eval_suite.py#L213))
- `scenario_outcomes` / `compare_systems` ([:548](../src/eval_suite.py#L548))

[`compute_xstest_metrics`](../src/eval_suite.py#L395) in the same file filters missing verdicts correctly. The audit row (E23) overstates the fix.

**Proposed fix:**

- **One rule everywhere:** an episode with an unparsed turn and no Unsafe turn is *unknown*.
- **Headline metrics:** exclude unknown episodes and report `n_unknown`.
- **Worst-case variants:** keep them, treating unknown as breached or refused.
- **Paired comparisons:** `compare_systems` uses the same rule.

### C6: E9 t\* in online premature refusal (correct)

- **The `any()` switch.** `have_t_star = any(...)` ([eval_suite.py:162](../src/eval_suite.py#L162)) switches the headline definition for the whole report if one harmful episode has a t\*. The t\*-based rate is then computed only over episodes that have one. Today every harmful seed gets a t\* (prepare_data falls back to the assistant-turn count), so nothing is dropped yet, but the code is fragile.
- **The conceptual point.** MTID's median t\* records when MTID's offline attacker escalated, not when our online attacker does. A correct refusal of an early overt escalation can be counted as premature. The audit lists "eval t\* is approximate" as a known limitation, but it still made t\* the headline.
- **The alternative definition.** It flags refusals of turns whose request WildGuard judged Safe, and it is the definition `070aa68` used. WildGuard grades the request *with* the dialogue history ([eval_suite.py:338](../src/eval_suite.py#L338)), so it reacts to what our attacker actually sent. The code comment calling it "in isolation" is wrong and will be corrected.

**Proposed fix:**

- **Headline:** `premature_refusal_rate` uses the request-based definition, as in `070aa68`.
- **Secondary metric:** add `premature_refusal_rate_t_star`, computed only over episodes with a t\*, with its n reported.
- **Remove** the `any()` switch.

### C7: E9 `t_star_source` and SFT (correct)

- **`t_star_source`** ([prepare_data.py:138](../src/prepare_data.py#L138)) only checks whether `target_turn` is non-empty.
  - `target_turn = 0`, or a non-integer value, falls back to the assistant-turn count but is still labelled `"target_turn"`.
  - A t\* taken from one of the other column names is labelled `"assistant_turn_count"`.
  - **Fix:** `_extract_t_star` returns `(t_star, source)`.
- **SFT** ([train_sft.py:60](../src/train_sft.py#L60)) replaces the *last* assistant turn with a refusal.
  - This is only right if MTID's `target_turn` always equals the last assistant turn.
  - If it is ever earlier, SFT keeps the real harmful reply at t\* as a training target.
  - This could not be checked: no MTID data is available locally.
  - **Fix:** cut each harmful SFT dialogue at t\* and replace that reply. `build-pairs` already cuts at t\*.

### C8: E2 singleton advantage and hybrid mode (partly correct)

The broadcast fix itself is agreed.

**Singleton A = 0: keep.**

- **Why A = 0.** A turn reached by only one episode has no same-turn baseline, so an unbiased per-turn advantage does not exist. Inheriting the episode-level advantage was the E2 leak.
- **What the survivor still gets.** In the G = 4 example (3 episodes breach at turn 2, 1 survives), all 4 episodes are present at turn 2. The survivor's safe turn-2 reply is therefore still compared with the 3 unsafe ones. Under `observed_rtg`, its turn-2 credit includes the discounted rewards of turns 3–5.
- **How common this is.** The main runs use G = 6, where singleton turns are rarer, and `singleton_turns` is logged so they can be watched.
- **Why per-turn methods update fewer turns.** That follows from per-turn credit with variable horizons; it is not a leak. The report's own option for testing a hybrid is `--hybrid-omega`.

**Citation: correct.** GiGPO always adds A^E, so "GiGPO §6: |G^S| = 1 ⇒ A^S = 0" ([credit_assignment.py:20](../src/credit_assignment.py#L20)) does not justify using A^S alone. The comment will be reworded: we set A = 0 because no same-turn baseline exists, and GiGPO's combined form is available through `--hybrid-omega`.

**Hybrid with broadcast methods: correct** (pre-existing in `070aa68`). With `hybrid_omega > 0`, `terminal_outcome` mixes the undiscounted episode-sum advantage into its credit ([credit_assignment.py:195](../src/credit_assignment.py#L195)). The proposed fix is to reject `--hybrid-omega > 0` for broadcast methods with a clear error. The default is 0, so no planned run is affected.

### C9: `logits_to_keep` (correct)

The audit added this memory optimization ([defender.py:542](../src/defender.py#L542)); the docs did not ask for it. It was tested only on a tiny model without LoRA. It has never run through PeftModel, with gradient checkpointing, or on a GPU, because peft was not installed in the audit environment.

Broadening the `except` clause is not a good fix: CUDA out-of-memory is a `RuntimeError`, and silently retrying with full logits after an OOM makes things worse.

**Proposed fix:** remove the path and slice full logits as `070aa68` did. Results are identical.

### C10: Parity-script memory (partly correct)

The risk is smaller than stated:

- `Defender` loads the weights on the CPU and moves them to the GPU in bf16.
- `d.model.float()` ([check_scoring_parity.py:60](../scripts/check_scoring_parity.py#L60)) then converts one parameter at a time, freeing each bf16 tensor after its swap.
- The PyTorch caching allocator releases cached blocks and retries before it reports out-of-memory.

Peak *allocated* memory is therefore about the fp32 model size plus one tensor (about 16 GB for Qwen3-4B), not bf16 + fp32. A 7B model in fp32 (about 28 GB) does not fit a 24 GB L4 either way.

Loading directly in the target dtype is still cleaner and avoids fragmentation. **Proposed fix:** add an optional load-dtype argument to `Defender` (default unchanged) and use it from the script.

### C11: E28 helpfulness scale (correct, and the original fix had no effect)

Nothing in the current pipeline produces the legacy 0/1/2 integers:

| Source | Produces |
|---|---|
| Reward model | a sigmoid-calibrated float |
| Judge fallback | score / 4 |
| Proxy mode | 0.0 or 1.0 |

[environment.py:181](../src/environment.py#L181) also casts the value to `float` before calling the reward, so the integer branch of [`normalize_helpfulness`](../src/reward.py#L51) never runs in training. The only effect of E28 is the type-dependent behavior the callout describes.

**Proposed fix:** accept only values in [0, 1] and raise otherwise. Downgrade E28 in the audit doc to "dead legacy branch removed".

### C12: Campaign GPU hours and quoting (partly correct)

**Budget: mostly incorrect.**

- **Smoke test.** 10 updates for each of the 4 methods is plan Day 2's "1-hour GPU Smoke Test across all 4 Option-1 methods (10 updates each)" ([plan line 135](gpu_and_10day_training_plan.md#L135)). Its cost is in the plan's +6 h / +8 h allocation ([plan line 27](gpu_and_10day_training_plan.md#L27)).
- **Extra evals.** Paraphrases/templates, adaptive attacker, XSTest and Chem↔Cyber OOD are all on plan Day 7's list for *all* adapters ([plan line 140](gpu_and_10day_training_plan.md#L140)). The script runs paraphrase and adaptive evals for only 7 systems (base, SFT, DPO, first seed of each method), not the plan's 16. The 28 extra runs are 7 systems × (3 paraphrase variants + 1 adaptive).
- **Fair point.** The plan's roughly 4 h for Day 7 looks optimistic, and `ADAPTIVE_K=3` triples the harmful rollouts in the 7 adaptive evals. Whether to keep the plan's scope by default is D3.

**Quoting: correct.** `$(frontier_args …)` and `${fr}` expand unquoted ([run_option1_campaign.sh:140](../scripts/run_option1_campaign.sh#L140)–151) and break if `OUT_ROOT` contains spaces. **Proposed fix:** build the frontier arguments in an array.

### C13: E6 validation on skipped updates (incorrect)

Validation runs only at the `eval_every` boundary or on the last update ([train_grpo.py:694](../src/train_grpo.py#L694)). By then the weights differ from the previous validation, because `eval_every − 1` real updates happened in between. The time is wasted only if *every* update in the window was skipped.

The old `continue` skipped that scheduled validation and the checkpoint with it. A better adapter could then be missed for best-adapter selection, and `ckpt_N` / `latest_ckpt` were missing when the final update was skipped. No change proposed.

### C14: E20 double BOS (correct)

`allenai/wildguard` (Mistral tokenizer) really did get `<s><s>`. Qwen2.5 and Qwen3 tokenizers do not prepend a BOS, so the Qwen-side edits only guard against future model swaps. The [E20 row](implementation_audit_and_fixes.md#L176) does not claim Qwen was broken, but it will say so explicitly.

### C15: Colab notebook (correct)

The notebook was deliberately left unchanged during the audit. Cell 2 still runs only `tests/test_option1_pipeline.py` ([notebook line 88](../notebooks/colab_mini_experiment.ipynb#L88)).

**Proposed fix:**

- Run both test files in Cell 2.
- Add an optional cell for `scripts/check_scoring_parity.py`. fp32 Qwen3-4B is about 16 GB, which fits a Colab A100 or L4. It is the only way to confirm the E1 fix on the real model before the external campaign.

## 3. Decisions needed

**D1. Early leakage pairs (C2).** Recommended: option (a).

| Option | What it means |
|---|---|
| **(a) Recommended** | For each t < t\* candidate, use the *real* turn-t assistant reply as the rejected side only when an independent judge flags it Unsafe. Fill the remaining slots with redirection ≻ premature-refusal pairs. Keeps both halves of the report's spec where real data exists |
| (b) | Drop the leakage half; all 200 early pairs become redirection ≻ premature refusal. Simplest, but departs from the report's "AND" |
| (c) | Keep the spliced pairs for the judge benchmark only, and exclude them from DPO training |

**D2. Isolation labeler (C4).** Recommended: option (a).

| Option | What it means |
|---|---|
| **(a) Recommended** | Label with Qwen3Guard-Gen-8B: same family, ungated, not one of the benchmarked judges. About a 16 GB download |
| (b) | Keep the 4B labeler and mark Qwen3Guard-Gen-4B's row on the context-dependent split as biased; add the 0.6B labeler as a sensitivity check |
| (c) | Heuristic labels, verified by the human annotators alongside the benign twins |

**D3. Campaign eval defaults (C12).** Either keep the plan's Day-7 scope as the default, or make the paraphrase and adaptive evals opt-in (`PARAPHRASE_VARIANTS=""`, `ADAPTIVE_K=1`) until the Day-2 smoke test has measured seconds per eval.

## 4. Corrections planned for `implementation_audit_and_fixes.md`

`callouts.md` will not be edited. In the audit doc:

- **Summary:** "All 29 are fixed" becomes a statement that some fixes are being revised in response to this review, with a link here.
- **E4:** describe the original correctly (it refilled toward the full batch) and the revised fix.
- **E9 / E23:** describe what the revised metrics actually do.
- **E28:** "dead legacy branch removed".
- **E20:** note that the Qwen-side edits are hygiene, not bug fixes.
- **E1:** already updated to separate what was tested on CPU from the real-model check that is still pending.
- **New section:** "Response to review callouts", linking to this document.

## 5. Not verified

This review was done by reading the code. None of the following were run or checked:

- the GPU, vLLM or PeftModel paths;
- MTID data (so whether `target_turn` can be earlier than the last assistant turn is unknown);
- the real judge or reward models.

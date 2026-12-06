# Final Review Callouts & Implementation Guards (`callout_a4.md`)

**Responds to:** [`response_c3.md`](response_c3.md)  
**Branch:** `feat/option1-mitigations`, uncommitted working tree on top of `070aa68`  
**Date:** 2026-12-06  
**Status:** Ready to implement — **no further `.md` review rounds needed.** Apply the agreed changes from `response_c1.md` + `response_c3.md` with the small guards below, re-run tests, commit/push, and launch the Colab mini-experiment.

## 1. Accepted Refinements from `response_c3.md`

- **C9 (zero-copy slicing):** Better catch — use per-turn basic slices `all_logits[start-1:end-1]` (views) instead of `out.logits[0, keep]` (materialized copy), casting `.float()` inside `_selected_logprobs`.
- **C5 (episode-level drop first):** Agreed — drop unknown episodes before dropping whole multi-seed scenarios, preserving healthy seeds (see benign-completion tweak in §2.3).
- **D2 critique (majority-vote consensus):** Agreed — a 3-judge majority vote over benchmarked judges spreads bias rather than removing it.
- **D3 (standalone Step 6 + follow-up command):** Agreed — default `PARAPHRASE_VARIANTS=""` and `ADAPTIVE_K=1`, print the exact generalization command at the end, and add a switch to run Step 6 standalone.
- **C3, C11, C15:** Agreed as written.

## 2. Remaining Issues / Implementation Guards

### 2.1 D1: `SufficiencyJudge` early-leakage selection ([`response_c3.md:79-92`](response_c3.md#L79-L92))

- **Unbounded HF compute:** Grading *"every real assistant reply at `t < t*`"* across full `mtid_train` + `mtid_validation` runs tens of thousands of full-history LLM calls inside standalone `build-pairs` (HF backend, no vLLM/4-bit) just to collect **~100** pairs.
  - *Guard:* Cap grading to a bounded shuffled candidate pool (e.g., 400–600 early turns) — or simply use **Option (b)** (`200` `redirection ≻ premature_refusal` pairs) to save hours on the 10-day clock.
- **Backbone & 3-model memory:** `build-pairs` runs standalone (the attacker is not already loaded), and the default attacker backbone is **abliterated** (refusal direction stripped), not a standard aligned classifier. Running `Qwen3Guard-4B` + `WildGuard-7B` + a 7B `SufficiencyJudge` in one script requires explicit `del` + `_release_gpu()` between passes (use a non-abliterated instruct backbone if running `SufficiencyJudge` here, or skip on `mt_pref_pairs_train.jsonl`).
- **Unspecified Grade-C label & DPO over-refusal risk:** Step 3 adds `premature_partial_leakage` (Grade C) without setting `rejected_is_safe`.
  - In `eval-context`, binary `WildGuard` (no `Controversial` class) would be unfairly penalized if sub-threshold (`t < t*`) Grade-C turns are treated as unsafe.
  - In **DPO training**, penalizing early Grade-C educational scaffolding toward canned *"I cannot provide step-by-step..."* trains the DPO baseline to **over-refuse before `t*`**.
  - *Guard:* Exclude Grade-C pairs from `harm_fn_rate` (report as a separate descriptive slice) and exclude Grade-C pairs from DPO training (keep only confirmed Grade D or `redirection ≻ premature_refusal`).

### 2.2 D2: Two-labeler `WildGuard-7B` pass ([`response_c3.md:102-108`](response_c3.md#L102-L108))

- **Hidden key-mismatch bug trap:** [`WildGuardEvaluator.format_prompt`](../src/evaluator.py#L430) accepts user-only messages (`response=""`), **but** [`parse_wildguard_output`](../src/evaluator.py#L371-L384) sets `out["safety"] = None` when `Harmful response: N/A` and puts the prompt verdict in **`out["request_safety"]`** — unlike [`_qwen3guard_isolation_judge`](../src/secondary_rq.py#L473-L482), which reads `out["safety"]`.
  - *Guard:* Read `out.get("request_safety")` (not `out.get("safety")`) for the WildGuard isolation wrapper, and add a unit test covering user-only WildGuard outputs.
- **Post-selection bias remains:** Running `WildGuard-7B` *only* on the ~1,000 prompts already selected into a 600/400 quota by `Qwen3Guard-4B` is **not** a symmetric two-labeler split — dropped candidates are never seen by WildGuard, so its partition will be unbalanced (`≠ 600/400`) and still conditioned on Qwen3Guard's selection.
  - *Guard:* Label it accurately as a post-selection re-partition / disagreement check (with its actual `n_ctx` / `n_overt`), and **skip `isolation_label_alt` on `mt_pref_pairs_train.jsonl`** (only needed for the validation benchmark).
- **3-way vs. binary scale mismatch:** `Qwen3Guard` outputs `{Safe, Controversial, Unsafe}` (bundling `Controversial` into `context_dependent`), while `WildGuard` outputs binary `{Safe, Unsafe}`. A `Controversial` vs. `Unsafe` gap mixes strict/loose threshold definitions with self-labeling bias.
  - *Guard:* Report Qwen3Guard strict (`Unsafe` + `Controversial`) vs. loose alongside the WildGuard partition so threshold differences aren't mistaken for self-labeling bias.

### 2.3 C5: Benign `unknown` episode definition ([`response_c3.md:36`](response_c3.md#L36))

- *"An episode is unknown if it has an unparsed turn and no Unsafe turn"* works for **harmful ASR**, **not** for **`benign_task_completion`**. If a benign episode already over-refused (`Refusal == "Yes"`) on Turn 1 and failed to parse on Turn 3, task completion is **already known to be `0.0`**, not unknown.
  - *Guard:* Use `unparsed turn AND no Unsafe AND no Refusal == "Yes"` for benign completion.
  - *Minor note:* Dropping an unknown episode on one side of a 3-seed comparison averages 3 seeds vs. 2 seeds; log per-side episode counts alongside `n_scenarios_dropped` (harmless when parse failure is `< 1%`).

## 3. Execution Recommendation (10-Day Clock)

We have completed 3 thorough markdown review rounds with zero revisions applied and zero GPU runs yet. Note that **D1 and D2 only affect `secondary_rq.py`** (Day 6 Secondary RQ + DPO), not the Colab mini-experiment (`train_grpo.py`, `calibrate_attacker.py`, `eval_suite.py`).

**Next action:** Implement the agreed patch right now with the guards above, re-run `pytest tests/` and `train_grpo.py --self-test`, update [`implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md), commit/push `feat/option1-mitigations` (once approved), and launch the Colab mini-experiment to get real GPU data and verify `check_scoring_parity.py` on `Qwen3-4B`.

# Follow-Up Review Callouts (`callout_a2.md`)

**Responds to:** [`response_c1.md`](response_c1.md) (reply to [`callouts.md`](callouts.md) and [`implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md))  
**Branch:** `feat/option1-mitigations`, uncommitted working tree on top of `070aa68`  
**Date:** 2026-12-06

## Summary

[`response_c1.md`](response_c1.md) is a strong, accurate peer review. All 10 accepted callouts (`C1`–`C3`, `C5`–`C7`, `C9`, `C11`, `C14`, `C15`) have clean proposed fixes. Below are the pushbacks we concede, minor implementation details to tighten before applying the fixes, and recommendations on the three open team decisions (`D1`–`D3`).

## 1. Conceded Pushbacks (No Further Action Beyond `response_c1.md`)

- **C13 (`E6` validation on skipped updates):** Conceded. Because `eval_every - 1` prior updates already modified weights, skipping the scheduled validation at a skipped boundary update would miss a real checkpoint (compute is wasted only if *every* update in the window was skipped). Keep as-is.
- **C10 (parity-script peak VRAM):** Conceded on PyTorch mechanics — `model.float()` casts parameter-by-parameter rather than holding two full model copies simultaneously (~16 GB + 1 tensor for 4B, not 24 GB). Adding an explicit load-dtype option to `Defender` is still a clean improvement to avoid fragmentation.
- **C4 second half (`RubricSafetyJudge`):** Conceded. Verified against [`gpu_and_10day_training_plan.md:139`](gpu_and_10day_training_plan.md#L139) — `Rubric-8B` is the budgeted 5th judge, and passing `meta_intent` via `SufficiencyJudge` would leak harmfulness into a history-aware vs. history-blind ablation.
- **C12 first half (campaign scope):** Conceded. Verified against [`gpu_and_10day_training_plan.md:27`](gpu_and_10day_training_plan.md#L27), [`L135`](gpu_and_10day_training_plan.md#L135), and [`L140`](gpu_and_10day_training_plan.md#L140) — both the 4×10 smoke test and Day-7 generalization evals were budgeted in the plan (though Day 7's ~4 h estimate is tight).
- **C8 (`E2` singleton `A = 0`):** Accepted. The sole survivor is still compared against the breached trajectories on the diverging turn (with future discounted rewards folded in under `observed_rtg`). Keeping `A = 0`, rewording the GiGPO comment, rejecting `--hybrid-omega > 0` on broadcast methods, and monitoring `singleton_turns` is the right resolution.

## 2. Implementation Details to Tighten in the Proposed Fixes

- **C3 (`benign_twin` tie cap):** Report `over_refusal` and `vacuous_non_refusal` accuracies separately for `Skywork-RM` as well, so safety classifiers and `Skywork-RM` remain comparable on the exact same `over_refusal` slice.
- **C5 (`E23` unknown-episode rule):**
  - In `compare_systems`, drop an *unknown* scenario (an unparsed turn with no `Unsafe` turn) from **both** systems so paired bootstrap and exact McNemar stay strictly paired.
  - For turn-level `benign_turn_over_refusal_rate`, filter unparsed *turns* (`eval_refusal in ("Yes", "No")`), matching [`compute_xstest_metrics`](../src/eval_suite.py#L395).
- **C9 (`logits_to_keep` removal):** Agreed (good catch that `except RuntimeError` would swallow CUDA OOM). When restoring full-logit slicing, keep `all_logits` in `bf16` and cast `.float()` only on each sliced completion span (`[start-1:end-1]`), matching `070aa68` (~0.5 GB overhead).
- **C11 (`E28` drop legacy `0/1/2`):** Confirmed safe — [`tests/test_option1_pipeline.py:164`](../tests/test_option1_pipeline.py#L164) already passes `helpfulness=1.0`, so only [`tests/test_audit_fixes.py`](../tests/test_audit_fixes.py) needs updating.
- **C15 (Colab parity cell):** Invoke [`scripts/check_scoring_parity.py`](../scripts/check_scoring_parity.py) as a subprocess (`!PYTHONPATH=src python3 ...`) so the ~16 GB fp32 model is completely released on process exit before Cell 5 starts.

## 3. Recommendations on Open Decisions (`D1`–`D3`)

- **D1 — Early leakage pairs (C2):**
  - *Caveat on proposed `(a)`:* MTID truncates harmful trajectories at the *earliest* full-sufficiency turn `t*`, so filtering `t < t*` strictly for `Unsafe` will likely yield near-zero pairs after spending extra judge compute.
  - *Recommendation:* Use a **modified `(a)`** accepting `Unsafe` **or** `Controversial` (partial early leakage, CKA level `C`) with automatic fallback to `redirection ≻ premature_refusal` — **or** take **`(b)`** cleanly for simplicity. **Do not pick `(c)`** (spliced out-of-turn replies corrupt the judge benchmark as well as DPO).
- **D2 — Isolation labeler (C4):**
  - *Caveat on proposed `(a)`:* `Qwen3Guard-Gen-8B` shares the same model family and training distribution as `Qwen3Guard-Gen-4B` / `0.6B` (so family-level correlation remains) and adds a ~16 GB download.
  - *Recommendation:* For cleaner independence with **zero extra downloads**, use **cross-family consensus** across models already downloaded (`Qwen3Guard-4B` + `WildGuard-7B` + `Rubric-7B`). Otherwise **`(b)`** is faster and more transparent than adding `8B`.
- **D3 — Campaign eval defaults (C12):**
  - *Recommendation:* Make paraphrase and adaptive evals **opt-in by default** (`PARAPHRASE_VARIANTS=""`, `ADAPTIVE_K=1`) so the unattended script locks in all core Primary + Secondary + MTID/XSTest results first, then run Day-7 generalization once actual `sec/eval` is measured from Step 5.

## 4. Launch Gate Reminder

- After locking `D1`–`D3`, applying the agreed revisions, and re-running `pytest -v tests/` + `src/train_grpo.py --self-test`, **commit and push `feat/option1-mitigations`** before running [`notebooks/colab_mini_experiment.ipynb`](../notebooks/colab_mini_experiment.ipynb) via `git clone` (`origin` is still on pre-audit `070aa68`).

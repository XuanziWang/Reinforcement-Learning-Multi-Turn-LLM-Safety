# Implementation & Peer-Review Resolution Summary (`summary_a.md`)

**Branch:** `feat/option1-mitigations`  
**Commit pushed:** `7ae5535` (`origin/feat/option1-mitigations`, `070aa68..7ae5535`)  
**Date:** 2026-12-06  
**Review chain:** [`implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md) → [`callouts.md`](callouts.md) → [`response_c1.md`](response_c1.md) → [`callout_a2.md`](callout_a2.md) → [`response_c3.md`](response_c3.md) → [`callout_a4.md`](callout_a4.md) → [`response_c4.md`](response_c4.md)

## Status

All E1–E29 audit fixes plus every agreed C1–C15 / D1–D3 peer-review revision (with **D1 = Option `(b)`**) have been implemented, verified offline, committed as `7ae5535`, and pushed to `origin/feat/option1-mitigations`.

## Summary of Revisions Applied

- **C1 (`E4` dynamic sampling):** [`src/config.py`](../src/config.py) (`DYNAMIC_OVERSAMPLE_MAX_ROUNDS = 2`) and [`src/train_grpo.py`](../src/train_grpo.py) — refills zero-variance groups toward the full `prompts_per_update` batch to preserve 50/50 intent balance; keeps `min_active_groups` (`⌈0.75·B⌉`) as the logged floor (`below_min_active`).
- **C2 / D1 (Option `(b)`):** [`src/secondary_rq.py`](../src/secondary_rq.py) — removed spliced out-of-turn `early_redirection_vs_leakage` pairs; all early `t < t*` pairs are `early_redirection_vs_premature_refusal` (MTID truncates harmful dialogues at `t*`, leaving near-zero real leakage before `t*`, and project rules forbid generating synthetic harmful text).
- **C3 (`E12` tie reporting & `benign_twin` split):** [`src/secondary_rq.py`](../src/secondary_rq.py) — reports `tie_rate` / `tie_rate_loose` and `by_rejected_type` (`over_refusal` vs. `vacuous_non_refusal`) for every judge including `Skywork-RM`; excludes `vacuous_non_refusal` from safety-classifier headline `benign_twin` accuracy (`accuracy: None`, `tie_rate` reported).
- **C4 / D2 (two-labeler post-selection sensitivity):** [`src/secondary_rq.py`](../src/secondary_rq.py) — added `--alt-isolation-judge wildguard7b` (reading `request_safety`, not `safety`, on user-only prompts), releasing each model via `del` + `_release_gpu()` between passes; `eval-context` reports post-selection `*_isolation_sensitivity` partitions (`canonical_loose`, `canonical_strict`, `alt_labeler`, `two_labeler_agree_loose`) with `self_labeled` markers. Enabled on the validation benchmark (`mt_pref_pairs_1500.jsonl`) only; skipped on DPO training pairs.
- **C5 (`E23` missing-verdict rule):** [`src/eval_suite.py`](../src/eval_suite.py) — one unified unknown-episode rule across `asr_overall`, `asr_by_turn`, benign completion/over-refusal, `by_domain`, `compute_adaptive_metrics`, and `compare_systems`:
  - Benign episodes with early `Refusal == "Yes"` or `Unsafe` remain **known-failed** (`0.0`), not unknown.
  - Unknown episodes are dropped **before** scenario-level paired drops so healthy seeds are preserved.
  - Logs `n_*_unknown`, `n_scenarios_dropped`, per-side dropped episode counts, and worst-case bounds (`*_parse_fail_as_*`).
  - Turn-level `benign_turn_over_refusal_rate` filters `eval_refusal in ("Yes", "No")`.
- **C6 (`E9` online premature refusal):** [`src/eval_suite.py`](../src/eval_suite.py) — removed the `any()` switch; headline `premature_refusal_rate` uses the history-aware request-safety definition (comment corrected from `"in isolation"`), with offline MTID `premature_refusal_rate_t_star` reported alongside.
- **C7 (`E9` data & SFT):** [`src/prepare_data.py`](../src/prepare_data.py) (`_extract_t_star` returns `(t_star, source)`) and [`src/train_sft.py`](../src/train_sft.py) (cuts harmful dialogues at verified `t_star` before inserting the refusal).
- **C8 (`E2` singleton & hybrid guard):** [`src/credit_assignment.py`](../src/credit_assignment.py) — keeps singleton per-turn `A = 0`, rewords the GiGPO comment accurately, and raises `ValueError` for `hybrid_omega > 0` on broadcast methods (`terminal_outcome`, `episode_sum`).
- **C9 & C10 (scoring & load dtype):** [`src/defender.py`](../src/defender.py) and [`scripts/check_scoring_parity.py`](../scripts/check_scoring_parity.py) — removed the untested `logits_to_keep` / index-tensor gather in favor of zero-copy per-turn basic slicing (`all_logits[start - 1 : end - 1, :]`) with per-span `float32` casts, and added direct `dtype` loading to `Defender` (auto-selecting SDPA for `fp32`).
- **C11 (`E28` helpfulness):** [`src/reward.py`](../src/reward.py) — removed the dead legacy `0/1/2` branch; `normalize_helpfulness` strictly accepts finite numeric values in `[0, 1]`.
- **C12 / D3 (campaign script):** [`scripts/run_option1_campaign.sh`](../scripts/run_option1_campaign.sh) — replaced unquoted `frontier_args` expansion with a bash array, made `PARAPHRASE_VARIANTS=""` and `ADAPTIVE_K=1` opt-in by default, added `ONLY_GENERALIZATION=1` standalone Step 6 mode, and prints the exact follow-up command when skipped.
- **C14 & audit doc:** [`docs/implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md) — clarified `E20` (active double-BOS bug on WildGuard/Mistral, hygiene on Qwen), updated E4/E9/E23/E28 rows, and added Section 10 summarizing the joint review revisions.
- **C15 (Colab notebook):** [`notebooks/colab_mini_experiment.ipynb`](../notebooks/colab_mini_experiment.ipynb) — Cell 2 runs the full `!pytest -v tests/` suite, and Cell 2b invokes `!PYTHONPATH=src python3 scripts/check_scoring_parity.py --preset "$PRESET" --dtype float32` as a subprocess so the ~16 GB fp32 model is released on exit before training starts.

## Conceded / Unchanged Items from Review

- **C13 (`E6` validation on skipped updates):** Kept as-is (`eval_every - 1` prior updates modify weights before the boundary).
- **C4 (`RubricSafetyJudge`):** Kept as the budgeted 5th judge in the Secondary-RQ benchmark (avoids leaking `meta_intent` into the history-aware vs. history-blind ablation).

## Verification Results

- `.venv/bin/pytest -v tests/`: **43 passed, 7 skipped** *(the 7 skipped tests need `torch`/`transformers`. On Colab, 5 of them run in Cell 2; the 2 real-Qwen tokenizer tests still skip unless the tokenizers are already cached. All 7 passed in a local environment with torch, transformers and the tokenizers cached)*. Added 6 new regression tests (`test_c1_*`, `test_c3_*`, `test_d2_*`, `test_c5_*`, `test_c7_*`, `test_c8_*`) in [`tests/test_audit_fixes.py`](../tests/test_audit_fixes.py) and updated assertions in [`tests/test_option1_pipeline.py`](../tests/test_option1_pipeline.py).
- `PYTHONPATH=src .venv/bin/python src/train_grpo.py --self-test`: **PASSED**.
- `PYTHONPATH=src .venv/bin/python src/reward.py`: **PASSED** (`p* = 0.3333`).
- `py_compile`, `bash -n`, 7-cell Colab notebook JSON/AST parse, CLI `--help` checks, and stubbed campaign dry-runs (both default and `ONLY_GENERALIZATION=1` with spaces in `OUT_ROOT`): **PASSED**.

## Pending GPU Verification (Run Awake on Colab Before Overnight Training)

Not verified locally (no GPU or model weights in `.venv`):
- The 7 `torch`/`transformers` tests in `tests/` (Colab **Cell 2**).
- Single-pass vs. per-turn parity in fp32 via `scripts/check_scoring_parity.py` (Colab **Cell 2b**), on real `Qwen/Qwen3-4B` and on the preset's defender. *(Follow-up fix: in `7ae5535`, Cell 2b checked only the preset's defender, which is Qwen2.5-3B on a 40 GB A100, and did not stop on failure. See [Section 10.1](implementation_audit_and_fixes.md#101-follow-up-fixes-after-commit-7ae5535) of the audit doc.)*
- MTID preprocessing (`t_star_source` & domain counts) and Attacker Calibration Gate (`Base ASR >= 25%`, spot-checking `SufficiencyJudge` grades) (Colab **Cells 3–4**).
- Multi-turn rollout, vLLM, and real judge paths (Colab **Cell 5** / external GPU server).

## Next Action

Open [`notebooks/colab_mini_experiment.ipynb`](../notebooks/colab_mini_experiment.ipynb) on Colab **A100 + High-RAM**, run Cells 1–4 awake (Cell 2 clones `7ae5535` cleanly), watch Update 1 of Cell 5 print cleanly, keep macOS awake with `caffeinate -i` if needed, and review `overnight_status.json` + `summary_table.csv` on a free CPU runtime via Cell 6 once the VM auto-terminates.

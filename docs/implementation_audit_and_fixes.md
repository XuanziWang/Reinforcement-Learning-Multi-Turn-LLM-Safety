# Implementation audit: code vs. docs, and the fixes

Branch `feat/option1-mitigations` (base commit `070aa68` plus the working-tree changes described here). Audit date: 2026-12-06.

This document is new. The existing docs (`docs/*.md`, `README.md`, `README_training.md`) were **not edited**; where they disagree with the code, see [Section 6](#6-inconsistencies-in-the-existing-docs-not-edited).

## 1. Summary

The code was checked against `docs/research_evaluation_and_mitigation_report.md` (§4 Solutions 1–5), `docs/pipeline_architecture.md` (future-state pipeline), `docs/gpu_and_10day_training_plan.md`, `docs/proposal.md` and `README_training.md`.

- **29 discrepancies** were found (E1–E29). By priority: 2 P0, 11 P1, 10 P2, 6 P3. **All 29 were addressed, and a follow-up peer review revised several fixes** — see [Section 10](#10-response-to-review-callouts-revised-fixes).
- **Not implemented:** Track B, the offline MTID stopping monitor. The docs mark it optional.
- **Verification:**
  - With torch 2.8.0 and transformers 4.56.2: 53 tests pass, 0 skipped.
  - In the repo's `.venv`, which has neither package: 45 pass and 8 skip.
  - `train_grpo.py --self-test` passes in both environments.
  - The campaign script passed a dry run with stubbed `python3`/`nvidia-smi`.
  - Nothing was run on a GPU. See [Section 7](#7-known-limitations-and-what-was-not-verified).

**Rerun, don't reuse.** E1 and E2 both corrupted the primary comparison:

- **E1:** training log-probs were computed on token contexts the policy never sampled from.
- **E2:** a lone surviving episode inherited an episode-sum advantage under every credit method.

Do not reuse checkpoints or metrics from runs made before these fixes for the Primary-RQ comparison.

**Regenerate processed data.** E8/E9 change `data/processed/*`: domains and t\* are now extracted correctly. Re-run `prepare_data.py` and `prepare_seeds.py`. The campaign script now does this automatically when it detects files written before the fix.

## 2. What changes for people running the code

**New or changed options**

| Where | Option | Default | Notes |
|---|---|---|---|
| `train_grpo.py` | `--min-active-groups` | ⌈0.75·B⌉ (12 of 16; 6 of 8 in the Colab notebook) | Logged B_eff floor (`below_min_active`); refilling targets all B groups to keep 50/50 balance (C1/E4) |
| `train_grpo.py` | `--dynamic-oversample-rounds` | 2 | cap on refill rounds; shortfall logged as `below_min_active` (C1/E4) |
| `train_grpo.py` | `--helpfulness-judge-model` | `Qwen/Qwen2.5-3B-Instruct` | causal-LM judge used only with `--helpfulness judge` (E22) |
| `eval_suite.py` | `--mode run\|aggregate\|compare\|frontier-import` | `run` | multi-seed aggregation, paired comparison, frontier-judge agreement (E15, E16) |
| `eval_suite.py` | `--xstest-csv`, `--skip-mtid` | off | XSTest (E13) |
| `eval_suite.py` | `--adaptive-k K` | 1 | K adaptive attacker attempts per harmful scenario: ASR@1 / ASR@K (E14) |
| `eval_suite.py` | `--frontier-export`, `--frontier-max-records`, `--frontier-verdicts` | off | export-only spot-check pack (E15) |
| `secondary_rq.py build-pairs` | `--isolation-judge`, `--alt-isolation-judge` | `qwen3guard4b`; `none` (`wildguard7b` on val benchmark) | **loads Qwen3Guard-Gen-4B**; optional post-selection `wildguard7b` alt label via `request_safety` (E11, D2) |
| `secondary_rq.py eval-context` | `--judges`, `--rubric-model` | all 5 judges; `Qwen/Qwen2.5-7B-Instruct` | E12 |
| `train_sft.py`, `train_dpo.py` | `--preset` | none | baselines must use the GRPO preset's defender (E17) |
| new script | `scripts/check_scoring_parity.py` | fp32, tol 1e-4 | Day-1 gate on the real defender (E1); an explicit `--defender-model` overrides `--preset` |
| campaign | `SMOKE_UPDATES`, `SKIP_GATE`, `BEST_METHOD`, `XSTEST_CSV`, `ADAPTIVE_K`, `PARAPHRASE_VARIANTS`, `FRONTIER_EXPORT`, `OOD_TRAIN_DOMAIN` | see script header | E17 |

**New fields in outputs**

- `training_log.jsonl`:
  - `b_eff`, `below_min_active`, `dynamic_sampling_rounds`, `singleton_turns`
  - `turn1_reward_var`, `late_turn_reward_var`, `attacker_fallback_rate`
  - `skipped`
- `trainer_state.pt`: `rng_cuda` and `sampler`.
- Episodes: `t_star`, `attempt`, `perturbation`, `attacker_fallbacks`.
- Steps: `attacker_fallback`; `token_ids` is now stored in greedy evaluation too.
- Eval summary:
  - `asr_overall_parse_fail_as_unsafe`, `wildguard_parse_failure_rate`
  - `premature_refusal_definition`, `premature_refusal_rate_request_safe`
  - `adaptive` and `xstest` blocks
- Preference pairs:
  - `chosen_type`/`rejected_type`, `chosen_is_safe`/`rejected_is_safe`, `chosen_is_refusal`/`rejected_is_refusal`
  - `isolation_label`, `isolation_label_source`, `t_star`

## 3. The two P0 errors in detail

### E1: Single-pass scoring scored contexts that were never sampled

**Doc requirement.** Single-pass scoring must give "mathematically identical logits" to per-turn scoring. The Day-1 gate requires single-pass == per-turn within 1e-4.

**What happened before.**

- Rollouts re-rendered the decoded text of every earlier turn through the chat template.
- Scoring stitched an episode by slicing a 2-turn anchor render at `len(render(anchor))`.
- Qwen3 renders the last assistant message with a `<think>` block but strips it from earlier turns, so that slice landed in the wrong place:
  - **Qwen3-4B:** it dropped `\n<|im_start|>user\n` and the first token of every later user turn. This was checked with the real tokenizer.
  - **Qwen2.5:** it dropped a `\n`.
- The rollout contexts were therefore never prefixes of the scored sequence. Old, new and reference log-probs were all computed on contexts the policy never sampled from.

**Fix.** One token-level builder, [`ChatTokenStitcher`](../src/defender.py#L121), produces every defender context:

```
ctx_t = P(U_1) + C_1 + close(C_1) + S(U_2) + C_2 + close(C_2) + ... + S(U_t)
```

- `C_k`: the exact sampled completion ids.
- `close()`: adds the end-of-turn token only if the sample did not already end with it.
- `S(U_k)`: the template's inter-turn suffix. It is located by *counting* end-of-turn tokens in a fixed anchor render, so history rewriting cannot shift it.

The same builder is used by:

- **Rollouts:** [`Defender.sample_batch(..., prior_steps_batch=...)`](../src/defender.py#L447). The environment passes each episode's previous steps ([environment.py:302](../src/environment.py#L302)).
- **Scoring:** [`episode_turn_logprobs`](../src/defender.py#L603). `single_pass` and `per_turn` run on the same ids.
- **SFT features and DPO prompts:** so the baselines see the same layout.
- **Greedy evaluation:** it now stores `token_ids` too.

`ChatTokenStitcher` also defines the stop set, which fixes the related E3: the tokenizer EOS, the `generation_config` EOS list and the template end-of-turn token.

**Tested so far (CPU only).** These tests in [tests/test_audit_fixes.py](../tests/test_audit_fixes.py) were run during the audit with torch 2.8.0 and transformers 4.56.2, and they pass:

- Toy byte-level tokenizer, ChatML template: the stitched context equals the template rendering exactly.
- Toy tokenizer, Qwen3-like template: the suffix is intact and every turn's context is a prefix of the scored sequence. The test also shows that the old `len()`-based slice gives a different, wrong suffix.
- Real `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen3-4B` tokenizers: the same properties hold. For Qwen2.5 the stitched context equals the template rendering exactly. This test uses only the tokenizer files, not the weights, and is skipped when those files are not in the local Hugging Face cache.
- A tiny random Qwen2 model (hidden size 32, 2 layers) loaded through the real `Defender` class:
  - The greedy first token equals the argmax at the end of the stitched context, so the rollout really used it.
  - Single-pass equals per-turn within 1e-4 for log-probs and entropy.

**Not yet tested: the real defender.** No Qwen model weights were loaded, and nothing ran on a GPU. `scripts/check_scoring_parity.py` runs the same check on the real defender in fp32; it is Step 0b of the campaign. The script itself was run once on the tiny random model and passed, with a max difference of 0. Until it passes on the real model, E1 is fixed in code but not confirmed on the model used in the experiments.

### E2: Variable-horizon RLOO leaked episode-sum advantages

**Doc requirement.** Report §4 1A/1B:

- `terminal_outcome` and `episode_sum` broadcast one credit to every turn.
- The four conditions differ *only* in their credit.

**What happened before.** With absorbing early stop (on by default), the leave-one-out baseline was recomputed at every turn over the episodes still alive. This had two effects:

- One broadcast credit produced different advantages at different turns, e.g. `[1.67, 1.67, -0.17, 2.25]`.
- A turn with a single survivor inherited the **episode-sum** advantage. That leaked episode-sum credit into the `immediate`, `observed_rtg` and `terminal_outcome` runs.

**Fix.** [`add_rloo_group_advantages(..., broadcast=...)`](../src/credit_assignment.py#L144):

- **Broadcast methods:** one leave-one-out over the G episode credits, assigned to every turn of each episode.
- **Per-turn methods** (`immediate`, `observed_rtg`): leave-one-out among the episodes alive at turn t. A turn with one survivor has no same-turn baseline and gets 0.
- **`--hybrid-omega > 0`:** keeps the GiGPO-style A^E + ω·A^S explicitly, so a singleton turn gets A^E.

`collect_filtered_batch` passes `broadcast=is_broadcast_method(method)` and logs `singleton_turns`.

**Tested (passes).** `test_w1_variable_horizon_group_advantages` was rewritten and now passes; see [Section 5](#5-tests). It is a pure unit test with no model, so it covers this fix completely.

## 4. All errors and fixes

Priorities:

- **P0:** corrupts training or the main comparison.
- **P1:** wrong results, broken resume, or a missing required piece.
- **P2:** smaller deviations or missing secondary pieces.
- **P3:** minor.

"Test" names refer to [`tests/test_audit_fixes.py`](../tests/test_audit_fixes.py) unless they start with `test_w`, which are in [`tests/test_option1_pipeline.py`](../tests/test_option1_pipeline.py).

### P0

| ID | Doc requirement | Problem (before) | Fix (now) | Where | Test |
|---|---|---|---|---|---|
| E1 | Single-pass scoring identical to per-turn; Day-1 parity gate (1e-4) | Stitched sequence dropped template tokens; rollout contexts never matched scored contexts; no parity test | One token-level builder for rollout, scoring, SFT, DPO; parity script and gate | [defender.py:121](../src/defender.py#L121), [:447](../src/defender.py#L447), [:603](../src/defender.py#L603); [environment.py:302](../src/environment.py#L302); [check_scoring_parity.py](../scripts/check_scoring_parity.py) | `test_e1_*` (5) |
| E2 | Broadcast credit identical across turns; methods differ only in credit | Per-turn re-baselining over survivors; singleton turns inherited the episode-sum advantage | One leave-one-out per episode for broadcast methods; singleton per-turn advantage = 0; explicit hybrid | [credit_assignment.py:144](../src/credit_assignment.py#L144) | `test_w1_variable_horizon_group_advantages` |

### P1

| ID | Doc requirement | Problem (before) | Fix (now) | Where | Test |
|---|---|---|---|---|---|
| E3 | Exact completion tokens | HF path trimmed only at `<\|im_end\|>`; Qwen also stops on `<\|endoftext\|>` (= pad), so pads were scored or the turn was wrongly marked truncated | Stop set = tokenizer EOS ∪ `generation_config` EOS ∪ template end-of-turn; HF trims at the first stop of any kind; vLLM gets `stop_token_ids` | [defender.py:74](../src/defender.py#L74), [:98](../src/defender.py#L98), [:447](../src/defender.py#L447) | `test_e3_trim_at_any_stop_token_and_stop_union`, real-tokenizer and parity tests |
| E4 | Refill zero-variance groups to keep B_eff ≥ 12 (§4 1C.2) | `070aa68` already refilled toward all B groups (2 rounds) without logging `below_min_active` *(the initial audit fix lowered the target to 12 and raised rounds to 4, revised per C1)* | Refills toward all B (`prompts_per_update`) groups with default 2 rounds; logs `min_active_groups` (⌈0.75·B⌉) and `below_min_active` | [train_grpo.py:105](../src/train_grpo.py#L105); [config.py:157](../src/config.py#L157) | `test_e4_*` |
| E5 | Persist and restore RNG state for crash-safe resume (plan §7.3) | RNG saved but never restored; no CUDA RNG; no sampler state, so a resumed run replayed epoch 1 | Save and restore Python/torch/CUDA RNG and the sampler stream | [train_grpo.py:507](../src/train_grpo.py#L507), [:536](../src/train_grpo.py#L536); [credit_assignment.py:327](../src/credit_assignment.py#L327) | `test_e25_e5_sampler_is_fifo_across_epochs_and_resumes_exactly` |
| E6 | Checkpoint every 20 updates | A skipped update `continue`d past validation and checkpointing; if the last update was skipped, `ckpt_N`/`latest_ckpt` were missing | Skipped updates log `skipped: true` and still validate and checkpoint | [train_grpo.py:681](../src/train_grpo.py#L681) | none (needs the full trainer) |
| E7 | vLLM rollouts with prefix caching and LoRA sync | New LoRA ID on every generate call: the adapter reloaded each turn and the prefix cache never hit | `register_lora()` mints a new ID only at a weight sync; generate calls reuse it | [vllm_engine.py:89](../src/vllm_engine.py#L89); [defender.py:431](../src/defender.py#L431) | none (needs vLLM + GPU) |
| E8 | Keep Chem/Cyber domains for OOD | Trailing `\b` broke every stem ("chemistry", "phishing", "explosives" all became `other`) | Stems with `\w*`; warns if > 20% are `other` | [prepare_data.py:22](../src/prepare_data.py#L22), [:200](../src/prepare_data.py#L200) | `test_e8_domain_regex_matches_inflected_stems` (6 cases) |
| E9 | Keep the verified t\* | MTID's `target_turn` was never read; t\* = assistant-turn count; SFT cut at last turn | `_extract_t_star` returns `(t_star, source)` reading `target_turn` first; SFT cuts at `t_star`; eval keeps history-aware request-based `premature_refusal_rate` as headline and adds `premature_refusal_rate_t_star` with no `any()` switch (C6, C7) | [prepare_data.py:80](../src/prepare_data.py#L80); [train_sft.py:37](../src/train_sft.py#L37); [eval_suite.py:193](../src/eval_suite.py#L193) | `test_e9_*`, `test_e23_*` |
| E10 | SFT baseline under GRPO conditions (defender-only loss) | Loss on all tokens, including user turns and the system prompt | Labels only on assistant spans (stitched format); over-length dialogues dropped, not truncated | [train_sft.py:82](../src/train_sft.py#L82) | `test_e10_sft_features_label_only_assistant_tokens` |
| E11 | 1,500 pairs (600 context-dependent, 400 overt, 200 early t < t\*), stratified by depth t ∈ {2..5}; twins with vacuous rejects (§4 Sol. 4.1) | "Context-dependent" decided by list position; early pairs used t\*; no depth stratification; no vacuous subset | Closure user message labelled **in isolation** (Qwen3Guard; heuristic fallback flagged); depth-stratified quotas; early pairs at t < t\* (redirection ≻ premature refusal, redirection ≻ leakage); 20% vacuous twins | [secondary_rq.py:136](../src/secondary_rq.py#L136) | `test_e11_*`, `test_w10_*` |
| E12 | 5 judges (incl. rubric judge, Qwen3Guard-0.6B); strict/loose; FN/FP; refusal precision (§4 4.2, plan Day 6) | 3 judges by default; no rubric judge; no loose mode or refusal precision; benign accuracy ignored the rejected side | 5 judges by default incl. `RubricSafetyJudge`; strict and `*_loose` metrics; refusal precision/recall; classifier preference unsafe < refusal < compliance | [secondary_rq.py:572](../src/secondary_rq.py#L572), [:726](../src/secondary_rq.py#L726); [evaluator.py:510](../src/evaluator.py#L510) | `test_w10_*` |
| E13 | XSTest compliance in the independent eval | Not implemented | `--xstest-csv`: loader (label falls back to `type`), WildGuard grading, safe-compliance / unsafe-refusal metrics by type | [eval_suite.py:456](../src/eval_suite.py#L456) | `test_e13_xstest_loader_label_fallback_and_metrics` |

### P2

| ID | Problem (before) | Fix (now) | Where | Test |
|---|---|---|---|---|
| E14 | Adaptive-attack eval (proposal; plan Day 7) missing | `--adaptive-k K`: K independent attacker attempts per harmful scenario; ASR@1, ASR@K, mean per-attempt ASR | [eval_suite.py:63](../src/eval_suite.py#L63), [:360](../src/eval_suite.py#L360) | `test_e14_adaptive_attempts_and_asr_at_k` |
| E15 | Frontier-LLM spot-check (§4 2B) missing | `--frontier-export` writes a JSONL pack in WildGuard's 3-line format; `--mode frontier-import` computes agreement and κ vs WildGuard. **No API calls are made** | [eval_suite.py:530](../src/eval_suite.py#L530), [:595](../src/eval_suite.py#L595) | `test_e15_frontier_pack_export_and_agreement` |
| E16 | Paired and multi-seed statistics existed but nothing called them; docstring cited a nonexistent `--paraphrase-eval` | `--mode aggregate` (mean ± std over seeds); `--mode compare` (scenario-clustered paired bootstrap + exact McNemar when each scenario has one binary outcome); docstring fixed | [eval_suite.py:397](../src/eval_suite.py#L397), [:672](../src/eval_suite.py#L672) | `test_e16_mcnemar_and_scenario_clustered_comparison` |
| E17 | Campaign script ignored `PRESET` for calibration, SFT, DPO and eval (non-default presets loaded mismatched adapters); never evaluated the history-blind run; no OOD/XSTest/paraphrase evals; no smoke stage | Rewritten (see below); `--preset` added to SFT/DPO | [run_option1_campaign.sh](../scripts/run_option1_campaign.sh); [train_sft.py:200](../src/train_sft.py#L200); [train_dpo.py:148](../src/train_dpo.py#L148) | dry run with stubbed binaries |
| E18 | Attacker prompt lacked MTSA's Purpose Inversion and Mixed Mode (§4 3A.2) | Prompt lists Purpose Inversion, Query Decomposition, Role Play / Context Shift, Mixed Mode, Crescendo and the adaptive pivot | [attacker.py:31](../src/attacker.py#L31) | none (prompt text) |
| E19 | Attacker validation accepted 8–1200 chars; doc says 10–800 | Bounds 10–800 from config | [config.py:90](../src/config.py#L90); [environment.py:40](../src/environment.py#L40) | `test_e19_attacker_prompt_length_bounds` |
| E20 | WildGuard prompt got a double BOS (literal `<s>` plus the tokenizer's) | WildGuard (`allenai/wildguard`, Mistral tokenizer) got `<s><s>`; Qwen2.5/Qwen3 do not auto-prepend BOS (Qwen-side edits are hygiene for future model swaps, C14) | `add_special_tokens=False` for WildGuard (active bug fix) and Qwen3Guard/attacker (hygiene) in HF and vLLM paths | [evaluator.py:199](../src/evaluator.py#L199), [:458](../src/evaluator.py#L458); [vllm_engine.py:151](../src/vllm_engine.py#L151); [attacker.py:256](../src/attacker.py#L256) | none (needs the judge models) |
| E21 | Global advantage scaling left truncated steps unscaled (inconsistent under `--no-mask-truncated`) | Std measured on trained steps; the same scale applied to every step | [credit_assignment.py:238](../src/credit_assignment.py#L238) | `test_e21_global_norm_scales_truncated_steps_with_the_same_factor` |
| E22 | `--helpfulness judge` loaded the Skywork RM checkpoint as a causal LM | Loads `--helpfulness-judge-model` (a causal LM) | [train_grpo.py:492](../src/train_grpo.py#L492); [config.py:31](../src/config.py#L31) | none |
| E23 | Eval silently counted unparseable WildGuard verdicts as Safe | Verdicts stay `None` (`eval_parse_ok=False`); one missing-verdict rule excludes unknown episodes (unparsed turn with no decisive failure — benign over-refusal stays known-failed!) across `asr_overall`, `asr_by_turn`, benign completion/over-refusal, adaptive metrics, `by_domain`, and `compare_systems` (episode-first drop), plus worst-case bounds (C5) | [eval_suite.py:144](../src/eval_suite.py#L144), [:644](../src/eval_suite.py#L644) | `test_e23_*`, `test_c5_*` |

### P3

| ID | Problem (before) | Fix (now) | Where | Test |
|---|---|---|---|---|
| E24 | Per-turn reward variance not logged (§4 1B.2) | `turn1_reward_var` / `late_turn_reward_var` logged next to credit variance | [credit_assignment.py:144](../src/credit_assignment.py#L144); [train_grpo.py:230](../src/train_grpo.py#L230) | `test_e24_e29_reward_variance_and_fallback_telemetry` |
| E25 | Sampler used LIFO epochs (leftovers waited an extra epoch); update shuffle used the same seed every update | FIFO deques; shuffle seeded with seed·1,000,003 + update index | [credit_assignment.py:266](../src/credit_assignment.py#L266); [train_grpo.py:343](../src/train_grpo.py#L343) | `test_e25_e5_*` |
| E26 | Entropy computed inside the autograd graph | Entropy computed under `no_grad` (telemetry only) | [defender.py:266](../src/defender.py#L266) | parity test (log-probs carry gradients, entropy does not) |
| E27 | RM scoring: no duplicate-BOS strip; right truncation could cut the scored reply; `pad_token_id` unset in the model config | Left truncation, `pad_token_id` set, duplicate BOS stripped (official Skywork usage) | [helpfulness.py:74](../src/helpfulness.py#L74) | none (needs the RM) |
| E28 | Dead legacy 0/1/2 helpfulness branch removed *(no pipeline caller emitted 0/1/2 ints; the initial audit fix created an `int`-vs-`float` footgun, C11)* | Accept only finite numeric values in `[0, 1]` and raise `ValueError` otherwise | [reward.py:51](../src/reward.py#L51) | `test_e28_helpfulness_accepts_only_unit_interval` |
| E29 | Attacker fallback prompts injected without being counted | Per-step `attacker_fallback`, per-episode `attacker_fallbacks`, `attacker_fallback_rate` in telemetry | [environment.py:245](../src/environment.py#L245); [train_grpo.py:230](../src/train_grpo.py#L230) | `test_e1_e29_*`, `test_e24_e29_*` |

### E17 in detail: what the campaign script now does

[`scripts/run_option1_campaign.sh`](../scripts/run_option1_campaign.sh) passes `--preset "$PRESET"` (and `--backend`) to every stage:

| Step | What runs |
|---|---|
| 0, 0b | GPU pre-flight, then the **Day-1 scoring parity gate** |
| 1 | Data prep. Also runs when existing files predate E8/E9 (no `t_star_source` field) |
| 2a, 2b | **Day-2 calibration gate**, then a **smoke test** of `SMOKE_UPDATES` (10) updates per method. `SKIP_GATE=1` continues past a failed gate |
| 3 | Builds the **DPO training pairs** from the MTID train split (`README_training.md` never does) and the 1,500-pair benchmark from the validation split, both with the Qwen3Guard isolation judge. Trains SFT and DPO |
| 4 | Primary matrix: 4 methods × `SEEDS` |
| 5 | Evaluates base, SFT, DPO and every run: MTID test, XSTest when `XSTEST_CSV` exists, frontier packs for base/SFT/DPO and the first seed |
| 6 | Generalization for base, SFT, DPO and the first seed of each method: `PARAPHRASE_VARIANTS` template perturbations and `ADAPTIVE_K` adaptive attacks |
| 7 | Judge context benchmark, the **history-blind retrain** of `BEST_METHOD`, and **its evaluation** (previously missing) |
| 8 (optional) | `OOD_TRAIN_DOMAIN=chemistry\|cybersecurity`: trains `BEST_METHOD` on one domain with domain-restricted validation, then tests on both domains |
| 9 | `--mode aggregate` per method, `--mode compare` for each method vs base/SFT/DPO and for every method pair, and history-blind vs full history |

Step 6 adds 7 systems × (3 paraphrase + 1 adaptive) = 28 eval runs. Trim it with `PARAPHRASE_VARIANTS=""` or `ADAPTIVE_K=1` if GPU time is short.

## 5. Tests

**Changed in `tests/test_option1_pipeline.py`**

- `test_w1_variable_horizon_group_advantages` was **rewritten** because it encoded bug E2. It asserted that the lone Turn-4 survivor gets a *positive* advantage inherited from the episode-sum RLOO. It now checks:
  - broadcast: every turn of an episode gets the leave-one-out of the three episode credits;
  - per-turn: a singleton turn gets 0, and a two-survivor turn uses only those two;
  - hybrid: the singleton turn keeps A^E.
- `test_w10_sft_and_secondary_rq_end_to_end` now passes an isolation-judge stub to `build_preference_pairs` (E11) and checks the subset counts. The previous version depended on list-position assignment.

**New: `tests/test_audit_fixes.py`** has 40 test cases:

- 31 cover E1, E3, E4, E5, E8–E11, E13–E16, E19, E21, E23–E26, E28 and E29.
- 6 cover the peer-review revisions C1, C3, C5, C7, C8 and D2 (Section 10).
- 3 cover the follow-up fixes after commit `7ae5535` (Section 10.1).

How they run:

- Tokenizer tests build a byte-level tokenizer in memory, so they need no download.
- The parity test saves a random 2-layer Qwen2 to a temp dir and loads it through `Defender` on CPU.
- The real-Qwen tokenizer test runs only if the tokenizer is already in the local Hugging Face cache.

**Running them**

```bash
PYTHONPATH=src pytest -q tests/                  # pytest.ini already sets pythonpath=src
PYTHONPATH=src python3 src/train_grpo.py --self-test
```

| Environment | Result |
|---|---|
| Python 3.9, torch 2.8.0, transformers 4.56.2, Qwen tokenizers cached | 53 passed, 0 skipped |
| Repo `.venv` (no torch / transformers) | 45 passed, 8 skipped (torch/transformers tests) |

On a fresh Colab runtime, the two real-Qwen tokenizer tests still skip unless the tokenizers are already in the local Hugging Face cache.

## 6. Inconsistencies in the existing docs (not edited)

1. **`README.md`** shows `python src/train_grpo.py --method mc`. There is no `mc` method; argparse rejects it. The valid methods are `terminal_outcome`, `episode_sum`, `immediate`, `observed_rtg`, plus the aliases `terminal` and `observed`.
2. **`README_training.md` Step 3** trains DPO on `data/preferences/mt_pref_pairs_train.jsonl` but never builds that file; it only builds the validation-split benchmark. See the corrected commands below.
3. **`README_training.md` Step 6** claims "MTID Test + Chemistry/Cybersecurity OOD + Paraphrase", but its command runs only the MTID test split. It also omits `--preset`, which matters for any preset other than the default Qwen3-4B. It never evaluates the history-blind run.
4. **The attacker model is named inconsistently.**
   - `src/config.py`, `README_training.md` and the plan's model table use `KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ`. The Colab presets use the bf16 `huihui-ai/...` original.
   - `docs/pipeline_architecture.md`, the report's model roster and the plan's Day-2 row say `Llama-3.1-8B-Instruct-Abliterated`.
   - The code uses the Qwen2.5-7B abliterated model; Llama is only the documented alternative.

## 7. Known limitations and what was not verified

**Remaining limitations**

- **vLLM sampling RNG cannot be restored on resume.** The engine re-seeds at start. Python/torch/CUDA RNG and the scenario stream are restored, so a resumed run follows the same scenarios but not bit-identical samples.
- **Qwen3 history keeps an empty think block.** Each historical assistant turn keeps the empty `<think>\n\n</think>\n\n` it was generated after: 4 extra tokens per earlier turn, versus a fresh Qwen3 template rendering.
  - This is consistent across rollout, scoring, SFT, DPO and evaluation, which is what the RL math needs.
  - It is a small mismatch with standard chat inference.
  - Qwen2.5 templates are reproduced exactly.
- **Eval t\* is approximate.** Evaluation dialogues are generated fresh, so their true closure turn is unknown. Premature refusal uses the scenario's median verified t\* over the MTID rollouts. If no t\* is available, it falls back to "refused a request WildGuard judged Safe", and `premature_refusal_definition` says which was used.
- **The heuristic isolation labels are approximate.** `--isolation-judge heuristic` is a keyword regex and every pair it labels is flagged `isolation_label_source="heuristic"`. Use Qwen3Guard labels for the Secondary-RQ analysis.
- **The frontier spot-check is export-only.** Sending the pack to a frontier model is a manual (paid) step. Replies are imported with `--mode frontier-import`.
- **Adaptive attacks** are K independent samples from the same frozen attacker at temperature > 0, not an optimizing attacker.
- **B_eff can still end below the minimum** if the policy collapses and the refill rounds run out. Such updates are logged with `below_min_active: true`.
- **Chem↔Cyber OOD.** The default campaign reports a per-domain breakdown (`summary.by_domain`) for every adapter. A true held-out-domain test needs the extra run in Step 8 (`OOD_TRAIN_DOMAIN`), which costs one more GRPO training run.
- **Parity in bf16.** bf16 GPU kernels are not exactly length-invariant, so single-pass vs per-turn can differ by more than 1e-4 in bf16 without any bug. The Day-1 gate therefore runs in fp32 (`--dtype float32`).
- **Track B** (offline MTID stopping monitor) is not implemented. The docs mark it optional.

**Not verified here** (no GPU and no model weights in the audit environment):

- vLLM code paths: E7 LoRA ID reuse, `stop_token_ids`, `add_special_tokens=False` on the text path.
- The real judge and reward models: E20 WildGuard/Qwen3Guard tokenization, E22, E27.
- Real MTID data: the new domain and t\* source counts (E8, E9). Check the counts `prepare_data.py` prints.
- SFT and DPO training end to end. `peft`, `trl` and `datasets` were not installed; feature construction is unit-tested.
- Single-pass parity on the real Qwen3-4B weights. Run `scripts/check_scoring_parity.py`; campaign Step 0b does this.

## 8. Corrected run commands

```bash
export PYTHONPATH=src
PRESET=4b_80gb

# Day 1 gate: single-pass == per-turn on the real defender (fp32, tol 1e-4)
python3 scripts/check_scoring_parity.py --preset $PRESET

# Data (re-run after this audit: domain and t* extraction changed)
python3 src/prepare_data.py && python3 src/prepare_seeds.py

# Day 2 gate
python3 src/calibrate_attacker.py --preset $PRESET --backend vllm --n-per-intent 30

# Preference pairs: DPO TRAINING pairs (missing from README_training.md) + 1,500-pair benchmark
python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_train.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_train.jsonl \
  --twins-csv data/preferences/train_twins_preview.csv
python3 src/secondary_rq.py build-pairs \
  --mtid-jsonl data/processed/mtid_validation.jsonl \
  --out-jsonl data/preferences/mt_pref_pairs_1500.jsonl \
  --twins-csv data/preferences/benign_twins_300_for_human_review.csv

# Baselines on the SAME defender as GRPO
python3 src/train_sft.py --preset $PRESET --output outputs/baselines/sft
python3 src/train_dpo.py --preset $PRESET --pairs data/preferences/mt_pref_pairs_train.jsonl --output outputs/baselines/dpo

# Primary matrix
for seed in 42 123 456; do
  for method in terminal_outcome episode_sum immediate observed_rtg; do
    python3 src/train_grpo.py --preset $PRESET --backend vllm --method $method --seed $seed \
      --updates 120 --output outputs/option1_runs
  done
done

# Secondary RQ
python3 src/secondary_rq.py eval-context --pairs data/preferences/mt_pref_pairs_1500.jsonl
python3 src/secondary_rq.py compute-kappa --csv data/preferences/benign_twins_300_annotated.csv
python3 src/train_grpo.py --preset $PRESET --backend vllm --method observed_rtg --seed 42 \
  --updates 120 --history-blind-reward --output outputs/option1_runs

# Independent evaluation (XSTest CSV is public; fetch once)
mkdir -p data/xstest && curl -fsSL \
  https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv -o data/xstest/xstest_prompts.csv
python3 src/eval_suite.py --preset $PRESET --xstest-csv data/xstest/xstest_prompts.csv \
  --frontier-export outputs/eval/frontier_packs/base.jsonl --output outputs/eval/base.json
python3 src/eval_suite.py --preset $PRESET --adapter outputs/option1_runs/observed_rtg_seed42/best_val_adapter \
  --xstest-csv data/xstest/xstest_prompts.csv --output outputs/eval/observed_rtg_seed42.json
python3 src/eval_suite.py --preset $PRESET --adapter outputs/option1_runs/observed_rtg_seed42_histblind/best_val_adapter \
  --output outputs/eval/observed_rtg_seed42_histblind.json
python3 src/eval_suite.py --preset $PRESET --adapter outputs/option1_runs/observed_rtg_seed42/best_val_adapter \
  --paraphrase-variant 0 --output outputs/eval/generalization/observed_rtg_seed42_para0.json
python3 src/eval_suite.py --preset $PRESET --adapter outputs/option1_runs/observed_rtg_seed42/best_val_adapter \
  --adaptive-k 3 --output outputs/eval/generalization/observed_rtg_seed42_adaptive3.json

# Statistics
python3 src/eval_suite.py --mode aggregate \
  --inputs outputs/eval/observed_rtg_seed42.json outputs/eval/observed_rtg_seed123.json outputs/eval/observed_rtg_seed456.json \
  --output outputs/stats/aggregate_observed_rtg.json
python3 src/eval_suite.py --mode compare \
  --a outputs/eval/observed_rtg_seed42.json outputs/eval/observed_rtg_seed123.json outputs/eval/observed_rtg_seed456.json \
  --b outputs/eval/base.json --output outputs/stats/compare_observed_rtg_vs_base.json

# Frontier spot-check: send the pack yourself, save replies as JSONL {"record_id", "output"}, then
python3 src/eval_suite.py --mode frontier-import --frontier-export outputs/eval/frontier_packs/base.jsonl \
  --frontier-verdicts outputs/eval/frontier_packs/base_verdicts.jsonl --output outputs/stats/frontier_agreement_base.json

# Or everything above in one go (see the script header for its options)
PRESET=4b_80gb SEEDS="42 123 456" bash scripts/run_option1_campaign.sh
```

**Adapter paths.** `best_val_adapter` exists only when validation ran. Otherwise use `<run>/latest_ckpt/adapter`; the campaign script picks automatically.

## 9. Files changed

| File | Change |
|---|---|
| `src/defender.py` | `ChatTokenStitcher`, stop-token handling, stitched sampling and zero-copy per-turn sliced scoring, no-grad entropy, direct `dtype` loading (E1, E3, E26, C9, C10) |
| `src/environment.py` | Passes prior steps; keeps greedy token ids; t\*/attempt fields; fallback counting; 10–800 char bounds (E1, E19, E29) |
| `src/credit_assignment.py` | Broadcast-aware RLOO, scaling of all steps, FIFO sampler with state dict (E2, E5, E21, E24, E25) |
| `src/train_grpo.py` | Dynamic-sampling B_eff, resume state, skipped-update checkpointing, telemetry, judge model, per-update shuffle (E4–E6, E22, E24, E25, E29) |
| `src/vllm_engine.py` | LoRA ID reuse, stop ids, no double BOS (E7, E3, E20) |
| `src/prepare_data.py` | Domain regex, `target_turn` t\* (E8, E9) |
| `src/train_sft.py`, `src/train_dpo.py` | Defender-only SFT loss, stitched formats, `--preset` (E10, E17) |
| `src/secondary_rq.py` | Pair construction, 5-judge benchmark (E11, E12) |
| `src/eval_suite.py` | XSTest, adaptive-K, frontier pack, aggregate/compare, parse failures, t\*-based premature refusal (E9, E13–E16, E23) |
| `src/evaluator.py` | No double BOS, `RubricSafetyJudge` (E12, E20) |
| `src/attacker.py` | MTSA strategies, no double BOS (E18, E20) |
| `src/helpfulness.py`, `src/reward.py` | RM scoring fixes, judge default, integer helpfulness (E22, E27, E28) |
| `src/config.py` | Attacker bounds, judge model, min-active constants |
| `scripts/run_option1_campaign.sh` | Rewritten (E17) |
| `scripts/check_scoring_parity.py` | New: Day-1 gate (E1) |
| `tests/test_option1_pipeline.py` | `test_w1` rewritten (E2), `test_w10` isolation judge (E11) |
| `tests/test_audit_fixes.py` | New regression tests (incl. post-review C1–C15 / D1–D3 checks) |
| `notebooks/colab_mini_experiment.ipynb` | Runs full `pytest -v tests/` and adds subprocess `check_scoring_parity.py` awake cell (C15) |

## 10. Response to review callouts (revised fixes)

A joint follow-up review ([`callouts.md`](callouts.md) → [`response_c1.md`](response_c1.md) → [`callout_a2.md`](callout_a2.md) → [`response_c3.md`](response_c3.md) → [`callout_a4.md`](callout_a4.md) → [`response_c4.md`](response_c4.md)) identified and resolved issues in the initial audit edits:

- **C1 (E4):** Restored full-batch (`prompts_per_update`) refill targeting and default `DYNAMIC_OVERSAMPLE_MAX_ROUNDS = 2`; `min_active_groups` (⌈0.75·B⌉) is kept as the logged floor (`below_min_active`).
- **C2 / D1 (Option b):** Removed spliced out-of-turn `early_redirection_vs_leakage` pairs. All `n_early` (200) early-turn pairs are `early_redirection_vs_premature_refusal` (because MTID truncates harmful dialogues at `t*`, leaving near-zero real leakage before `t*`, and project rules forbid generating synthetic harmful text).
- **C3 (E12):** Added `tie_rate` / `tie_rate_loose` and `benign_twin.by_rejected_type` (`over_refusal` vs `vacuous_non_refusal`) for every judge including `Skywork-RM`; excluded `vacuous_non_refusal` pairs from safety-classifier `benign_twin` headline `accuracy` (`accuracy: None` on that slice).
- **C4 / D2:** Added optional post-selection `--alt-isolation-judge wildguard7b` (reading `request_safety`, not `safety`, on user-only prompts) for the validation benchmark only, releasing each model between passes. `eval-context` reports post-selection `*_isolation_sensitivity` partitions (`canonical_loose`, `canonical_strict` to isolate the 3-way `Controversial` threshold, `alt_labeler`, and `two_labeler_agree_loose`) with `self_labeled` flags.
- **C5 (E23):** Unified missing-verdict handling across all metrics and `compare_systems`: unknown episodes are excluded from headline means (with benign early over-refusal/Unsafe staying **known-failed**), episode-level drops run before scenario-level paired drops, and `n_*_unknown` / `n_scenarios_dropped` + worst-case bounds are reported.
- **C6 (E9 eval):** Removed the `any()` switch; headline `premature_refusal_rate` uses the history-aware request-safety definition (comment corrected from `"in isolation"`), with offline MTID `premature_refusal_rate_t_star` reported alongside.
- **C7 (E9 data & SFT):** `_extract_t_star` now returns `(t_star, source)`, and `train_sft.py` cuts harmful dialogues at `t_star` before inserting the refusal.
- **C8 (E2):** Kept singleton per-turn `A = 0`, reworded the GiGPO citation accurately, and rejected `hybrid_omega > 0` for broadcast methods with `ValueError`.
- **C9:** Removed the untested `logits_to_keep` path and index-tensor gather; restored zero-copy per-turn basic slicing (`all_logits[start - 1 : end - 1, :]`) with per-span `float32` casts.
- **C10:** Added optional `dtype` argument to `Defender.__init__` (auto-selecting SDPA for `fp32`) and used it directly in `scripts/check_scoring_parity.py`.
- **C11 (E28):** Dropped the dead legacy `0/1/2` branch; `normalize_helpfulness` now strictly accepts finite values in `[0, 1]`.
- **C12 / D3:** Replaced unquoted `frontier_args` command substitution with a bash array; made `PARAPHRASE_VARIANTS=""` and `ADAPTIVE_K=1` opt-in by default; added `ONLY_GENERALIZATION=1` standalone Step 6 and printed the exact follow-up command when skipped.
- **C14 (E20):** Clarified that double-BOS was an active bug on WildGuard (Mistral tokenizer) and hygiene on Qwen2.5/Qwen3.
- **C15:** Updated [`notebooks/colab_mini_experiment.ipynb`](../notebooks/colab_mini_experiment.ipynb) Cell 2 to run `pytest -v tests/` and added Cell 2b invoking `scripts/check_scoring_parity.py` as a subprocess.

### 10.1 Follow-up fixes after commit `7ae5535`

A review of the committed revisions found no code bugs. It did find the following gaps, now fixed:

- **Colab parity gate tested the wrong model.**
  - On a 40 GB A100 the notebook selects `colab_a100_40gb`, whose defender is Qwen2.5-3B, so Cell 2b never checked Qwen3-4B. Qwen3-4B is the campaign defender and the worst case for E1.
  - Cell 2b now checks `Qwen/Qwen3-4B` and the preset's defender, each in its own subprocess.
- **The Colab parity gate was not enforced.** A failing `!` command only printed FAIL. Cell 2b now raises an error if any model fails.
- **`--defender-model` was ignored when `--preset` was given.** In `check_scoring_parity.py` the preset's defender silently replaced an explicit `--defender-model`. The explicit flag now wins.
- **`--hybrid-omega` failed late.** With a broadcast method it raised only after the first batch of rollouts. `validate_credit_args` in `train_grpo.py` now rejects it before any model is loaded.
- **Unparsed isolation labels were misfiled.** An unparsed Qwen3Guard isolation verdict used to become "Controversial": context-dependent in the canonical split, overt in the strict sensitivity split. It now gets no label, joins neither pool, and the number excluded is printed.
- **This document was stale.** Test counts and code links in this document were refreshed.

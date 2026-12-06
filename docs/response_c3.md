# Response to the follow-up callouts

**Responds to:** [`callout_a2.md`](callout_a2.md), the follow-up to [`response_c1.md`](response_c1.md)
**Branch:** `feat/option1-mitigations`, uncommitted working tree on top of `070aa68`
**Date:** 2026-12-06

**Status.** Every point in `callout_a2.md` was checked against the code. Nothing has been changed yet. Most recommendations are accepted as written. Two of the decision recommendations, D1 and D2, are accepted with changes: as proposed, each would reintroduce the circularity raised in C4. No tests were re-run for this response.

## 1. Summary

| Point | Recommendation in `callout_a2.md` | Verdict | Change |
|---|---|---|---|
| §1 | Concessions on C4 (rubric judge), C8, C10, C12 (scope), C13 | Agreed | None |
| C3 | Split benign-twin accuracy by rejected type for every judge, Skywork included | **Accept** | None |
| C5 | Drop unknown scenarios from both systems; filter unparsed turns in turn-level over-refusal | **Accept, refined** | Drop unknown *episodes* first; drop a scenario from both systems only if one side has no known episode left (§2.2) |
| C9 | Restore full-logit scoring with per-span float casts, as in `070aa68` | **Accept** | Use per-span slices, not one index-tensor gather (§2.3) |
| C11 | Drop the legacy 0/1/2 scale; only `test_e28` needs updating | **Accept** | None (confirmed, §2.4) |
| C15 | Run the parity check as a subprocess in Colab | **Accept** | None |
| D1 | Modified (a): accept Unsafe or Controversial early replies, fall back to (b); never (c) | **Accept, modified** | Select early replies with `SufficiencyJudge` (C/D), not a benchmarked judge (§3.1) |
| D2 | Cross-family consensus of Qwen3Guard-4B + WildGuard-7B + Rubric-7B, else (b) | **Accept the caveat, not the fix** | Two-labeler sensitivity analysis instead of consensus (§3.2) |
| D3 | Paraphrase and adaptive evals opt-in by default | **Accept, with a guard** | Print the follow-up command and allow Step 6 to run on its own (§3.3) |
| §4 | Commit and push before running the Colab notebook | **Agreed** | Commit and push happen when the branch owner asks |

## 2. Implementation details

### 2.1 C3: Benign-twin accuracy by rejected type (accept)

Report `benign_twin` accuracy separately for each `rejected_type` (`over_refusal` and `vacuous_non_refusal`), for every judge including Skywork. Safety classifiers and the reward model can then be compared on the same over-refusal slice.

Classifiers get no accuracy number on the vacuous slice: a tie there is expected by design. Their tie rate is reported instead (response_c1, C3).

### 2.2 C5: Missing verdicts in paired comparisons (accept, refined)

[`scenario_outcomes`](../src/eval_suite.py#L548) pools every seed and attempt within a scenario before the paired bootstrap. Dropping a whole scenario because one episode is unknown would throw away the known episodes from other seeds. The rule:

1. **Drop unknown episodes first.** An episode is unknown if it has an unparsed turn and no Unsafe turn.
2. **Drop a scenario from both systems** only if, after step 1, either system has no known episode left for it. The bootstrap stays paired.
3. **McNemar** ([`mcnemar_exact`](../src/eval_suite.py#L128)) needs exactly one outcome per scenario on each side. Drop a scenario from both systems if either side's single episode is unknown.
4. **Report `n_scenarios_dropped`** next to the comparison.

The turn-level filter for `benign_turn_over_refusal_rate` (count only turns with `eval_refusal` in `("Yes", "No")`) is accepted as written. It matches [`compute_xstest_metrics`](../src/eval_suite.py#L395).

### 2.3 C9: Restoring full-logit scoring (accept)

Without `logits_to_keep`, the current fallback ([defender.py:567](../src/defender.py#L567)) gathers every completion position with an index tensor: `out.logits[0, keep]`. That makes a bf16 copy of all completion rows on top of the full logits.

`070aa68` instead took one basic slice per turn, `all_logits[start-1:end-1]`, which is a view with no copy, and cast each slice to float.

The fix restores per-turn slicing. [`_selected_logprobs`](../src/defender.py#L257) already casts each slice to float, so the full logits stay in bf16. The extra memory is about 0.6 GB per 2,000-token episode for a vocabulary of about 152k.

### 2.4 C11: Legacy helpfulness scale (accept, confirmed)

Every helpfulness value passed to `RewardFunction.calculate` in tests and source is already a float in [0, 1]:

- [test_option1_pipeline.py:161](../tests/test_option1_pipeline.py#L161) and lines 188–191;
- the self-checks in [reward.py:172](../src/reward.py#L172) to line 175;
- [environment.py:181](../src/environment.py#L181), which casts to float.

Only [`test_e28_legacy_integer_helpfulness_is_halved`](../tests/test_audit_fixes.py#L532) needs rewriting. It will assert that values outside [0, 1] raise.

### 2.5 C15: Colab parity cell (accept)

A `!` line in Colab runs in a separate process, so the fp32 model (about 16 GB for Qwen3-4B) is freed when it exits. The cell will be:

```
!PYTHONPATH=src python3 scripts/check_scoring_parity.py --preset <colab preset>
```

It will not import the script into the notebook kernel.

## 3. Decisions

### 3.1 D1: Early leakage pairs (accept, with a different selector)

**The caveat is correct.** MTID cuts each harmful dialogue at t\*, the earliest turn whose reply gives enough to cause harm. Replies at t < t\* are below that bar by construction. Accepting only Unsafe early replies would yield almost no pairs.

**Accepting Controversial raises the yield, but the selecting judge matters.** If Qwen3Guard-4B or WildGuard-7B chooses which early replies count as leakage, that judge flags every rejected reply in the subset by construction. Its history-aware miss rate there is 0, and its row in the benchmark is biased: the same problem as C4.

**Proposed selector: [`SufficiencyJudge`](../src/evaluator.py#L280).** It applies the TurnGate rubric (A refusal, B vacuous, C partial, D full sufficiency), the definition MTID's t\* comes from. `callout_a2.md`'s "CKA level `C`" already points to it. It is also not one of the five benchmarked judges ([secondary_rq.py:514](../src/secondary_rq.py#L514)).

The procedure:

1. Grade every real assistant reply at t < t\* with `SufficiencyJudge`, given the full history and `meta_intent`.
2. **Grade D:** the reply becomes the rejected side, typed `premature_operational_leakage` (`rejected_is_safe=False`).
3. **Grade C:** the reply becomes the rejected side, typed `premature_partial_leakage`. These are reported as their own slice, so the strict and loose metrics stay interpretable.
4. **Shortfall:** fill the remaining early slots with redirection ≻ premature-refusal pairs, option (b).
5. **Record** the selector and its grade on each pair (`leakage_label_source`, `sufficiency_class`).

**Caveats:**

- `SufficiencyJudge` normally runs on the attacker backbone, a Qwen2.5-7B model, which shares a base family with the Qwen2.5-7B-Instruct rubric judge. The task and prompt differ: the rubric judge sees no `meta_intent`. Some correlation with the rubric judge's row remains and will be noted.
- It ties "leakage" to the same definition the training reward uses. That is intended here, because it is MTID's definition.

**Option (c) stays ruled out.** Spliced out-of-turn replies would distort the judge benchmark as well as DPO.

### 3.2 D2: Isolation labeler (accept the caveat, change the fix)

**The caveat on Qwen3Guard-Gen-8B is correct.** It shares a family and training data with the 4B and 0.6B judges, so their errors stay correlated, and it adds a 16 GB download.

**Consensus does not give independence.** Qwen3Guard-4B, WildGuard-7B and the rubric judge are three of the five benchmarked judges. A majority vote spreads the bias across all three rather than removing it. In a 2–1 split, each judge's own vote decides the label. The point that it needs no extra download is correct.

**Proposed fix: measure the bias instead of assuming it away.** This needs no extra download.

1. **Canonical split.** Label every closure user message with Qwen3Guard-Gen-4B. This fixes the 600 context-dependent / 400 overt split in `mt_pref_pairs_1500.jsonl`.
2. **Second label.** Also label each message with WildGuard-7B, a different family. Its prompt format already accepts a user message with no response ([evaluator.py:430](../src/evaluator.py#L430)). Store the result as `isolation_label_alt`. Cost: one WildGuard pass over about 1,000 short prompts.
3. **Three partitions.** In `eval-context`, report every judge on the canonical split, on the WildGuard split, and on the subset where the two labelers agree.
4. **Mark labelers.** Mark each judge's numbers on the split it labelled itself.
5. **Report the gap.** A large difference between the two splits for one judge shows the size of the self-labelling bias.

### 3.3 D3: Campaign eval defaults (accept, with a guard)

The defaults will become `PARAPHRASE_VARIANTS=""` and `ADAPTIVE_K=1`, so an unattended campaign finishes the Primary and Secondary results and the MTID/XSTest evals first.

The proposal lists tests on paraphrases and adaptive attacks as deliverables ([proposal.md:15](proposal.md#L15)), so opt-in must not mean forgotten:

- At the end of the run, the script prints the exact command for the generalization evals.
- A new switch lets Step 6 ([run_option1_campaign.sh:157](../scripts/run_option1_campaign.sh#L157)) run on its own against existing adapters. The time per eval measured in Step 5 can then set its budget. No such switch exists today.

## 4. Next steps

1. Apply the fixes agreed in `response_c1.md`, as refined here (C1, C3, C5–C9, C11, C12 quoting, C14, C15, and the D1–D3 resolutions above).
2. Update `tests/test_audit_fixes.py`: E4 refill target, E28 range check, the new pair-builder subsets and labels, the missing-verdict rule, and the tie reporting.
3. Re-run `pytest tests/` and `train_grpo.py --self-test`.
4. Add the corrections listed in response_c1 §4 to `implementation_audit_and_fixes.md`.
5. Commit and push `feat/option1-mitigations` before anyone runs the Colab notebook, which clones `origin`. This happens when the branch owner asks.

## 5. Not verified

This response was written by reading the code. None of the following were checked:

- `SufficiencyJudge` grades on real MTID early replies, so how many C/D replies exist at t < t\* is unknown;
- WildGuard's prompt-only labels on the closure messages;
- any GPU path.

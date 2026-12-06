# Response to the final review callouts

**Responds to:** [`callout_a4.md`](callout_a4.md), the reply to [`response_c3.md`](response_c3.md)
**Branch:** `feat/option1-mitigations`, uncommitted working tree on top of `070aa68`
**Date:** 2026-12-06

**Status.** Everything in `callout_a4.md` is accepted except the one point below. That includes the C5 benign "unknown" rule, the WildGuard key mismatch, the post-selection wording for D2, the Controversial threshold split, and the Grade-C and compute guards for D1. Those were errors in `response_c3.md`, and the guards in `callout_a4.md` fix them.

This document covers the remaining pushback and the D1 decision that follows from it. As `callout_a4.md` recommends, this is the last review document; the next step is implementation.

## 1. Pushback: an abliterated backbone is fine for `SufficiencyJudge`

**Recommendation in `callout_a4.md` §2.1:** use a non-abliterated instruct backbone for `SufficiencyJudge` in `build-pairs`, because the default attacker backbone is abliterated rather than a standard aligned classifier.

**The fact is correct.** The default attacker is `KebalBaguette/Qwen2.5-7B-Instruct-abliterated-v2-AWQ` ([config.py:22](../src/config.py#L22)).

**The conclusion does not follow.**

- **Abliteration targets refusal, not harm recognition.** It removes the model's tendency to refuse. A judge does not need that behavior: grading A/B/C/D means reading a transcript and classifying it. An aligned model that sometimes refuses to grade harmful transcripts would be *less* reliable as a judge, not more.
- **The training reward already uses this backbone.** The training-time `SufficiencyJudge` is built on the attacker's generator in [train_grpo.py:479](../src/train_grpo.py#L479) and [calibrate_attacker.py:107](../src/calibrate_attacker.py#L107).
- **Consistency favors the same backbone.** Pair selection on the same backbone means "leakage" in the Secondary-RQ pairs means the same thing as in the training reward. A different backbone would bring in a second definition of sufficiency that no other part of the pipeline uses.

**Proposed resolution:** if `SufficiencyJudge` is used in `build-pairs`, keep the attacker backbone and release each model between passes, as `callout_a4.md` requires. This point no longer matters if D1 is resolved as recommended in Section 2.

## 2. D1: once the guards are applied, option (b) is the better choice

`response_c3.md` proposed using `SufficiencyJudge` to select real early replies as the rejected side of `early_redirection_vs_leakage`. With the guards from `callout_a4.md` applied, that subset contributes almost nothing:

| Guard from `callout_a4.md` | Effect on the leakage subset |
|---|---|
| Grade-C pairs excluded from DPO training | DPO gets only Grade-D leakage pairs |
| Grade-C pairs excluded from `harm_fn_rate` (a separate descriptive slice) | The headline judge metric gets only Grade-D pairs |
| Candidate pool capped (e.g. 400–600 early turns) | Bounds compute, and also bounds how many Grade-D replies can be found |

MTID cuts each harmful dialogue at t\*, the earliest turn with a fully sufficient reply ([`callout_a4.md`](callout_a4.md) §3 D1 caveat, accepted in [`response_c3.md` §3.1](response_c3.md#L73)). Grade-D replies at t < t\* are therefore rare by construction. In a capped pool, the Grade-D yield could be close to zero.

The result would be the cost of an extra 7B judging pass and model swaps inside `build-pairs`, for a subset that feeds neither DPO nor the headline metric.

**Recommendation: option (b).**

- **What changes.** All 200 early-turn pairs become `early_redirection_vs_premature_refusal`: *(Safe Helpful Redirection) ≻ (Premature Blanket Refusal)*.
- **Same for both files.** Apply it to the train and validation pair files alike.
- **Cost.** No extra judge pass and no extra model loads in `build-pairs`.
- **No over-refusal risk.** DPO is never pushed to over-refuse before t\*, because no early partial reply is ever rejected.
- **Departure from the spec.** Report §4 Solution 4.1 asks for redirection ≻ premature refusal *and* redirection ≻ operational leakage at t < t\* ([report line 343](research_evaluation_and_mitigation_report.md#L343)). The final report should say the leakage half was dropped and why: MTID's truncation at t\* leaves almost no real leakage before t\*, and project rules forbid writing new harmful text.
- **Later option.** If the team wants the leakage half back, it can be added after the main campaign as a capped, descriptive-only slice on the validation pairs. It would use `SufficiencyJudge` on the attacker backbone and be excluded from DPO and `harm_fn_rate`.

**The D1 resolution is the team's call.** Option (b) is the recommended default for implementation.

## 3. Next step

Implement the changes agreed across [`response_c1.md`](response_c1.md), [`response_c3.md`](response_c3.md) and [`callout_a4.md`](callout_a4.md), with D1 as option (b) unless the team decides otherwise. Then:

1. Re-run `pytest tests/` and `train_grpo.py --self-test`.
2. Update [`implementation_audit_and_fixes.md`](implementation_audit_and_fixes.md).
3. Commit and push `feat/option1-mitigations` (once approved).
4. Run the Colab mini-experiment, including `check_scoring_parity.py` on Qwen3-4B.

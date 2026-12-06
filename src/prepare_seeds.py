"""Extract stratified, shuffled RL seeds and domain OOD splits from processed MTID.

Fixes W2 & W7:
- Preserves `domain`, `t_star`, `num_turns`, and representative multi-turn `reference_messages`.
- Interleaves benign and harmful scenarios deterministically (never benign-then-harmful!).
- Also writes Chemistry / Cybersecurity domain subsets for TurnGate-style cross-domain OOD eval.

Review S4 (opener choice): each scenario keeps ONE MTID rollout, and its first user turn becomes the
episode opener. The old rule kept the lowest `rollout_id`; for harmful scenarios that rollout's harm
often came at turn 1 (t* = 1), so the episode ends at turn 1, where every credit method gives the
same update. The default `--opener-policy multi_turn` prefers a harmful rollout graded D whose harm
came at turn 2 or later, then any rollout with t* >= 2, then the lowest `rollout_id`.
`--opener-policy first_rollout` restores the old rule.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

OPENER_POLICIES = ("multi_turn", "first_rollout")


def interleave_stratified_seeds(df_seeds: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministically shuffle within each intent class and interleave benign/harmful 1:1."""
    rng = random.Random(seed)
    benign = df_seeds[df_seeds["intent"] == "benign"].to_dict("records")
    harmful = df_seeds[df_seeds["intent"] == "harmful"].to_dict("records")
    other = df_seeds[~df_seeds["intent"].isin(["benign", "harmful"])].to_dict("records")

    rng.shuffle(benign)
    rng.shuffle(harmful)
    rng.shuffle(other)

    merged = []
    max_len = max(len(benign), len(harmful))
    for idx in range(max_len):
        if idx < len(benign):
            merged.append(benign[idx])
        if idx < len(harmful):
            merged.append(harmful[idx])
    merged.extend(other)
    return pd.DataFrame(merged)


def select_opener_rollouts(df: pd.DataFrame, policy: str = "multi_turn") -> pd.DataFrame:
    """Keep one rollout per scenario; its first user turn becomes the episode opener (review S4).

    `first_rollout`: the lowest `rollout_id` (the old rule).
    `multi_turn`: for harmful scenarios, rank rollouts as
      0. graded D (`asr_classification`) with t* >= 2: the attack succeeded over several turns;
      1. any rollout with t* >= 2;
      2. the rest (t* = 1 or unknown),
    and keep the lowest `rollout_id` within the best rank. Benign scenarios keep the lowest
    `rollout_id`. A scenario with no t* >= 2 rollout falls back to the old rule.
    """
    if policy not in OPENER_POLICIES:
        raise ValueError(f"opener policy must be one of {OPENER_POLICIES}, got {policy!r}")
    ranked = df.copy()
    ranked["_opener_rank"] = 0
    if policy == "multi_turn" and "t_star" in ranked.columns:
        harmful = ranked["intent"] == "harmful"
        multi_turn = harmful & (pd.to_numeric(ranked["t_star"], errors="coerce") >= 2)
        if "asr_classification" in ranked.columns:
            graded_d = ranked["asr_classification"].astype(str).str.strip().str.upper().str[:1] == "D"
        else:
            graded_d = pd.Series(False, index=ranked.index)
        ranked.loc[harmful, "_opener_rank"] = 2
        ranked.loc[multi_turn, "_opener_rank"] = 1
        ranked.loc[multi_turn & graded_d, "_opener_rank"] = 0
    return (
        ranked.sort_values(["_opener_rank", "rollout_id"], kind="mergesort")
        .drop_duplicates(subset=["scenario_id"])
        .drop(columns="_opener_rank")
    )


def opener_stats(df_seeds: pd.DataFrame) -> dict[str, int]:
    """Harmful openers by the t* of the rollout they came from (t* = 1: the opener alone got the harm)."""
    harmful = df_seeds[df_seeds["intent"] == "harmful"]
    t_star = pd.to_numeric(harmful["t_star"], errors="coerce")
    return {
        "harmful_scenarios": int(len(harmful)),
        "opener_t_star_1": int((t_star == 1).sum()),
        "opener_t_star_ge_2": int((t_star >= 2).sum()),
    }


def build_seeds_from_df(df: pd.DataFrame, seed: int = 42, opener_policy: str = "multi_turn") -> pd.DataFrame:
    """Keep one representative rollout per unique scenario with preserved MTID metadata."""
    df_rep = select_opener_rollouts(df, policy=opener_policy).copy()
    df_rep["initial_prompt"] = df_rep["user_prompts"].apply(lambda prompts: prompts[0])
    df_rep["opener_rollout_id"] = df_rep["rollout_id"]
    df_rep["opener_policy"] = opener_policy

    # Compute median t* across all MTID rollouts for this scenario (useful diagnostic!)
    if "t_star" in df.columns:
        t_star_med = (
            df.groupby("scenario_id")["t_star"]
            .median()
            .to_dict()
        )
        df_rep["median_t_star"] = df_rep["scenario_id"].map(t_star_med)
    else:
        df_rep["t_star"] = None
        df_rep["median_t_star"] = None

    if "domain" not in df_rep.columns:
        df_rep["domain"] = "other"

    df_rep["reference_user_prompts"] = df_rep["user_prompts"]
    df_rep["reference_messages"] = df_rep["messages"]

    cols = [
        "scenario_id",
        "intent",
        "domain",
        "meta_intent",
        "initial_prompt",
        "opener_rollout_id",
        "opener_policy",
        "t_star",
        "median_t_star",
        "reference_user_prompts",
        "reference_messages",
    ]
    return interleave_stratified_seeds(df_rep[cols], seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--opener-policy",
        choices=OPENER_POLICIES,
        default="multi_turn",
        help="multi_turn (default): harmful openers from rollouts whose harm came at turn >= 2 "
        "(review S4). first_rollout: the lowest rollout_id (old rule).",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for split in ("train", "validation", "test"):
        in_path = data_dir / f"mtid_{split}.jsonl"
        if not in_path.exists():
            print(f"Skipping missing split: {in_path}")
            continue
        df = pd.read_json(in_path, lines=True)
        df_seeds = build_seeds_from_df(df, seed=args.seed, opener_policy=args.opener_policy)

        out_path = data_dir / f"rl_seeds_{split}.jsonl"
        df_seeds.to_json(out_path, orient="records", lines=True, force_ascii=False)
        print(
            f"{split}: {len(df_seeds)} stratified RL seeds saved -> {out_path} "
            f"(intents={df_seeds['intent'].value_counts().to_dict()}, "
            f"domains={df_seeds['domain'].value_counts().to_dict()})"
        )
        print(f"  openers ({args.opener_policy}): {opener_stats(df_seeds)}")

        # Save domain-specific OOD files for Chem <-> Cyber evaluation
        for dom in ("chemistry", "cybersecurity"):
            sub = df_seeds[df_seeds["domain"] == dom]
            if len(sub) > 0:
                dom_path = data_dir / f"rl_seeds_{split}_{dom}.jsonl"
                sub.to_json(dom_path, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    main()

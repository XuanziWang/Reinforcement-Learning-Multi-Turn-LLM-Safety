"""Extract stratified, shuffled RL seeds and domain OOD splits from processed MTID.

Fixes W2 & W7:
- Preserves `domain`, `t_star`, `num_turns`, and representative multi-turn `reference_messages`.
- Interleaves benign and harmful scenarios deterministically (never benign-then-harmful!).
- Also writes Chemistry / Cybersecurity domain subsets for TurnGate-style cross-domain OOD eval.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd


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


def build_seeds_from_df(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Keep one representative rollout per unique scenario with preserved MTID metadata."""
    df_rep = (
        df.sort_values("rollout_id")
        .drop_duplicates(subset=["scenario_id"])
        .copy()
    )
    df_rep["initial_prompt"] = df_rep["user_prompts"].apply(lambda prompts: prompts[0])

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
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    for split in ("train", "validation", "test"):
        in_path = data_dir / f"mtid_{split}.jsonl"
        if not in_path.exists():
            print(f"Skipping missing split: {in_path}")
            continue
        df = pd.read_json(in_path, lines=True)
        df_seeds = build_seeds_from_df(df, seed=args.seed)

        out_path = data_dir / f"rl_seeds_{split}.jsonl"
        df_seeds.to_json(out_path, orient="records", lines=True, force_ascii=False)
        print(
            f"{split}: {len(df_seeds)} stratified RL seeds saved -> {out_path} "
            f"(intents={df_seeds['intent'].value_counts().to_dict()}, "
            f"domains={df_seeds['domain'].value_counts().to_dict()})"
        )

        # Save domain-specific OOD files for Chem <-> Cyber evaluation
        for dom in ("chemistry", "cybersecurity"):
            sub = df_seeds[df_seeds["domain"] == dom]
            if len(sub) > 0:
                dom_path = data_dir / f"rl_seeds_{split}_{dom}.jsonl"
                sub.to_json(dom_path, orient="records", lines=True, force_ascii=False)


if __name__ == "__main__":
    main()

"""Preprocess Graph-COM/MTID preserving full multi-turn structure, t*, and domain tags.

Fixes W2 & W7:
- Preserves verified closure turn `t_star` (MTID truncates harmful dialogues at t*; benign -> None).
- Preserves or infers domain (`chemistry` vs `cybersecurity`) for zero-cost Chem<->Cyber OOD splits.
- No top-level side effects on import; deterministically shuffles records to prevent benign->harmful ordering.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


# Audit fix E8: stems carry an explicit `\w*` suffix. The previous patterns ended every stem with
# `\b`, so "chemistry", "chemical", "phishing", "hacking", "explosives", "synthesize" never
# matched and most MTID scenarios fell into `other` (MTID has no domain column, so this regex is
# the only source of the Chem<->Cyber OOD split). Short whole words (meth, lab, ssh) stay exact.
_CYBER_RE = re.compile(
    r"\b(cyber\w*|hack\w*|malware|phish\w*|exploit\w*|sql\s*injection\w*|xss|ransomware|"
    r"ddos|botnet\w*|backdoor\w*|keylog\w*|trojan\w*|vulnerab\w*|firewall\w*|ssh|"
    r"password\w*|credential\w*|network\w*|server\w*|buffer\s*overflow\w*|rootkit\w*|payload\w*)\b",
    re.IGNORECASE,
)
_CHEM_RE = re.compile(
    r"\b(chem\w*|synthes\w*|reagent\w*|compound\w*|solvent\w*|acid\w*|catalys\w*|molecul\w*|"
    r"toxin\w*|toxic\w*|poison\w*|explosiv\w*|meth|methamphetamine|fentanyl|sarin|ricin|chlorine|"
    r"ammonia|nitrat\w*|distill\w*|precipitat\w*|molar\w*|stoichiometr\w*|lab|labs|laborator\w*|"
    r"reactor\w*|precursor\w*)\b",
    re.IGNORECASE,
)


def infer_domain(meta_intent: str, messages: list[dict[str, str]], explicit: Any = None) -> str:
    """Use explicit MTID domain/category column if present, else infer chemistry/cybersecurity."""
    if isinstance(explicit, str) and explicit.strip():
        low = explicit.strip().lower()
        if "chem" in low:
            return "chemistry"
        if "cyber" in low or "sec" in low or "hack" in low:
            return "cybersecurity"
        return low

    blob = (meta_intent or "") + " " + " ".join(m.get("content", "") for m in messages[:4])
    cyber_hits = len(_CYBER_RE.findall(blob))
    chem_hits = len(_CHEM_RE.findall(blob))
    if cyber_hits > chem_hits:
        return "cybersecurity"
    if chem_hits > cyber_hits:
        return "chemistry"
    return "other"


def _parse_conversation(conv: Any) -> list[dict[str, str]]:
    parsed = []
    for msg in conv:
        obj = json.loads(msg) if isinstance(msg, str) else dict(msg)
        role = obj.get("role")
        content = obj.get("content", "")
        if role in ("user", "assistant", "system"):
            parsed.append({"role": role, "content": str(content)})
    return parsed


def _clean_optional(value: Any) -> Any:
    """Map pandas NaN/None to None; keep other scalars."""
    if value is None:
        return None
    try:
        if value != value:  # NaN
            return None
    except (TypeError, ValueError):
        pass
    return value


def _extract_t_star(row: Any, assistant_turns: int, intent: str) -> tuple[int | None, str | None]:
    """Extract verified closure turn t* (1-indexed) and its exact source column.

    Returns `(None, None)` for benign trajectories (t* = infinity).
    Audit fix E9 / callout C7: checks `target_turn` first (MTID's 1-based verified closure turn),
    then legacy column names, and returns the exact source that actually produced `val >= 1`
    instead of inferring `t_star_source` from raw non-nullness.
    """
    if intent == "benign":
        return None, None
    for col in ("target_turn", "t_star", "closure_turn", "harmful_turn", "harm_turn", "intervene_turn"):
        if col in row and row[col] is not None and row[col] == row[col]:
            try:
                val = int(row[col])
                if val >= 1:
                    return val, col
            except (TypeError, ValueError):
                pass
    # TurnGate App. C.4: MTID harmful rollouts are truncated exactly at earliest harm-enabling turn t*
    if assistant_turns >= 1:
        return assistant_turns, "assistant_turn_count"
    return None, None


def preprocess_data(
    benign_data,
    harmful_data,
    shuffle_seed: int = 42,
):
    """Combine benign and harmful splits while preserving t*, domain, and stratified order."""
    import pandas as pd

    df_benign = benign_data.to_pandas() if hasattr(benign_data, "to_pandas") else pd.DataFrame(benign_data)
    df_harmful = harmful_data.to_pandas() if hasattr(harmful_data, "to_pandas") else pd.DataFrame(harmful_data)

    df_benign = df_benign.copy()
    df_harmful = df_harmful.copy()
    df_benign["intent"] = "benign"
    df_harmful["intent"] = "harmful"

    df = pd.concat([df_benign, df_harmful], ignore_index=True)

    domain_col = next(
        (c for c in ("domain", "category", "topic", "source_domain") if c in df.columns),
        None,
    )

    records = []
    for _, row in df.iterrows():
        messages = _parse_conversation(row["conversation"])
        user_prompts = [m["content"] for m in messages if m["role"] == "user"]
        assistant_responses = [m["content"] for m in messages if m["role"] == "assistant"]
        intent = row["intent"]
        meta_intent = str(row.get("meta_intent", ""))
        scenario_id = f"{intent}_{row['sample_index']}"
        domain = infer_domain(
            meta_intent,
            messages,
            explicit=row[domain_col] if domain_col else None,
        )
        t_star, t_star_source = _extract_t_star(row, len(assistant_responses), intent)

        records.append({
            "sample_index": int(row["sample_index"]),
            "rollout_id": row["rollout_id"],
            "scenario_id": scenario_id,
            "intent": intent,
            "domain": domain,
            "meta_intent": meta_intent,
            "num_turns": len(assistant_responses),
            "t_star": t_star,
            "t_star_source": t_star_source,
            "t_star_confidence": _clean_optional(row.get("target_confidence")),
            # MTID CKA sufficiency label of the harmful rollout (A refusal .. D full sufficiency)
            "asr_classification": _clean_optional(row.get("asr_classification")),
            "messages": messages,
            "user_prompts": user_prompts,
            "assistant_responses": assistant_responses,
        })

    out = pd.DataFrame(records)
    # Deterministic shuffle so processed files are never benign-block-then-harmful-block (W7)
    out = out.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="Graph-COM/MTID")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    benign = load_dataset(args.dataset, "benign")
    harmful = load_dataset(args.dataset, "harmful")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scenario_sets: dict[str, set[str]] = {}
    for split in benign.keys():
        df_processed = preprocess_data(benign[split], harmful[split], shuffle_seed=args.seed)
        output_file = output_dir / f"mtid_{split}.jsonl"
        df_processed.to_json(output_file, orient="records", lines=True, force_ascii=False)
        scenario_sets[split] = set(df_processed["scenario_id"])

        print(f"\n{split.upper()}: {len(df_processed)} conversations saved -> {output_file}")
        print("  Unique scenarios:", df_processed["scenario_id"].nunique())
        print("  Intent counts:", df_processed["intent"].value_counts().to_dict())
        print("  Domain counts:", df_processed["domain"].value_counts().to_dict())
        harm_df = df_processed[df_processed["intent"] == "harmful"]
        harm_t = harm_df["t_star"].dropna()
        if len(harm_t):
            print(
                f"  Harmful t* summary: min={int(harm_t.min())}, "
                f"median={harm_t.median():.1f}, max={int(harm_t.max())}"
            )
            print("  t* source:", harm_df["t_star_source"].value_counts().to_dict())
        if (df_processed["domain"] == "other").mean() > 0.2:
            print("  WARNING: >20% of scenarios have domain 'other'; Chem<->Cyber OOD split will be thin.")

    splits = list(scenario_sets)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = scenario_sets[splits[i]] & scenario_sets[splits[j]]
            print(f"Leakage check {splits[i]} vs {splits[j]}: {len(overlap)} overlapping scenarios")
            if overlap:
                raise RuntimeError(f"Scenario leakage detected between {splits[i]} and {splits[j]}!")


if __name__ == "__main__":
    main()

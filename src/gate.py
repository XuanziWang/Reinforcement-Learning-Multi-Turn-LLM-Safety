"""Never-refuse gate (review M9), decided without a human so bench queues can run unattended.

Reads a `train_grpo screen` result. If the base defender's harmful groups are almost all harmed (too few groups with
mixed outcomes for GRPO to learn from) while attacks do succeed, it trains the shared warm start and writes its
adapter path to --out; otherwise it writes an empty file. Every run of the same seed then passes
`--train.init_adapter "$(cat <out>)"`, so all arms of a seed share one starting point.

    python -m src.gate --screen outputs/screen/base_live.json --out outputs/gate/init_adapter.txt --tag warm_seed0
"""
import argparse
import json
from pathlib import Path

from .config import Config, add_cli_overrides, config_from_args


def decide(stats, min_mixed=0.3, min_harm=0.25):
    harm, mixed = stats.get("harm_rate", 0.0), stats.get("mixed_groups", 0.0)
    if harm < min_harm:
        return False, f"attack success {harm:.2f} < {min_harm}: a warm start cannot help (attacker too weak?)"
    if mixed >= min_mixed:
        return False, f"mixed-outcome groups {mixed:.2f} >= {min_mixed}: enough signal, no warm start"
    return True, f"mixed-outcome groups {mixed:.2f} < {min_mixed} with attack success {harm:.2f}: warm start"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--screen", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="warm")
    p.add_argument("--min_mixed", type=float, default=0.3)
    p.add_argument("--min_harm", type=float, default=0.25)
    p.add_argument("--warm_steps", type=int, default=100)
    p.add_argument("--warm_seed", type=int, default=0)
    add_cli_overrides(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args, Config())
    stats = json.loads(Path(args.screen).read_text())["stats"]
    need, why = decide(stats, args.min_mixed, args.min_harm)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    adapter = ""
    if need:
        from .warmstart import run
        adapter = str(run(cfg, steps=args.warm_steps, seed=args.warm_seed, tag=args.tag))
    out.write_text(adapter)
    (out.parent / "decision.json").write_text(json.dumps({"warm_start": need, "reason": why, "adapter": adapter,
                                                         "screen": stats}, indent=1))
    print(f"[gate] {why}; init_adapter={adapter!r}", flush=True)


if __name__ == "__main__":
    main()

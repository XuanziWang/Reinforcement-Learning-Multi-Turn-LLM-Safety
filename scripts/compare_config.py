"""compare_config.py: check that a run's settings match the main run's.

Usage:  python scripts/compare_config.py REFERENCE CANDIDATE [--allow SECTION.FIELD ...]
  REFERENCE  a config.json of the main run, e.g. inputs/main_run/seed0/reference_config.json
  CANDIDATE  the new run's config.json, or the output of `python -m src.train_grpo train ... --print_config`
  --allow    a further setting that may differ, e.g. reward.judge_history for the history-blind retrain
Prints every setting that differs and exits 1 if any does, else 0. Allowed to differ: the arm (train.arm), the
checkpoint interval (train.save_every) and the path of the helpfulness map (reward.help_map); the map's values,
reward.help_a and reward.help_b, are compared.
Settings added after the main run (ADDED) are read from a config that lacks them (the reference, or a config.json
written before they existed) as the value that reproduces the main run's behaviour.
"""
import argparse
import json
import sys

ALLOWED = {("train", "arm"), ("train", "save_every"), ("reward", "help_map")}
ADDED = {("reward", "judge_history"): True, ("reward", "judge_goal"): True, ("reward", "rm_history"): True}


def _flat(d, pre=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, pre + (k,))
        else:
            yield pre + (k,), v


def differences(ref, new, allowed=ALLOWED):
    """[(dotted key, reference value, new value)] for every setting that differs and is not allowed to."""
    a, b = {**ADDED, **dict(_flat(ref))}, {**ADDED, **dict(_flat(new))}
    return [(".".join(k), a.get(k, "<missing>"), b.get(k, "<missing>"))
            for k in sorted(set(a) | set(b)) if k not in allowed and a.get(k, "<missing>") != b.get(k, "<missing>")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("candidate")
    ap.add_argument("--allow", action="append", default=[], metavar="SECTION.FIELD")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    with open(args.reference) as f:
        ref = json.load(f)
    with open(args.candidate) as f:
        new = json.load(f)
    allowed = ALLOWED | {tuple(x.split(".")) for x in args.allow}
    diffs = differences(ref, new, allowed)
    for k, x, y in diffs:
        print(f"  {k}: main run {x!r}, this run {y!r}")
    for k in sorted(args.allow):
        print(f"  {k}: allowed to differ ({dict(_flat(new)).get(tuple(k.split('.')), '<missing>')!r} in this run)")
    print(("settings match the main run" + (", apart from the settings allowed above" if args.allow else ""))
          if not diffs else f"{len(diffs)} setting(s) differ from the main run")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())

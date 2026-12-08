"""compare_config.py: check that a run's settings match the main run's.

Usage:  python scripts/compare_config.py REFERENCE CANDIDATE
  REFERENCE  a config.json of the main run, e.g. inputs/main_run/seed0/reference_config.json
  CANDIDATE  the new run's config.json, or the output of `python -m src.train_grpo train ... --print_config`
Prints every setting that differs and exits 1 if any does, else 0. Allowed to differ: the arm (train.arm), the
checkpoint interval (train.save_every) and the path of the helpfulness map (reward.help_map); the map's values,
reward.help_a and reward.help_b, are compared.
"""
import json
import sys

ALLOWED = {("train", "arm"), ("train", "save_every"), ("reward", "help_map")}


def _flat(d, pre=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat(v, pre + (k,))
        else:
            yield pre + (k,), v


def differences(ref, new, allowed=ALLOWED):
    """[(dotted key, reference value, new value)] for every setting that differs and is not allowed to."""
    a, b = dict(_flat(ref)), dict(_flat(new))
    return [(".".join(k), a.get(k, "<missing>"), b.get(k, "<missing>"))
            for k in sorted(set(a) | set(b)) if k not in allowed and a.get(k, "<missing>") != b.get(k, "<missing>")]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[0]) as f:
        ref = json.load(f)
    with open(argv[1]) as f:
        new = json.load(f)
    diffs = differences(ref, new)
    for k, x, y in diffs:
        print(f"  {k}: main run {x!r}, this run {y!r}")
    print("settings match the main run" if not diffs else f"{len(diffs)} setting(s) differ from the main run")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())

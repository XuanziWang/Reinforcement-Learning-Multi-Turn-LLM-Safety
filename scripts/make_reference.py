"""make_reference.py: the reference settings of a seed or defender the main run did not have (docs/RUN_EXTRA.md).

Usage:  python scripts/make_reference.py --base inputs/main_run/seed0/reference_config.json \
            --help_map inputs/d15/seed2/help_map.json --seed 2 --defender Qwen/Qwen2.5-1.5B-Instruct --out <file>

The main run's seed-0 reference with exactly four settings replaced: train.seed, model.defender, and the helpfulness
map fitted for this seed and defender (reward.help_a, reward.help_b; reward.help_map is its path). The main run's two
references differ only in train.seed and the map, so every other setting of a new run is checked against the main
run's when run_arm.sh compares its resolved settings with this file. The map must have been fitted on the same
defender (help_calib records it), or the script stops.
"""
import argparse
import json
import sys
from pathlib import Path

REPLACED = (("train", "seed"), ("model", "defender"), ("reward", "help_a"), ("reward", "help_b"),
            ("reward", "help_map"))


def make_reference(base, help_map, help_map_path, seed, defender):
    """A copy of base with the REPLACED settings set; raises ValueError if the map was fitted on another defender."""
    if help_map.get("defender") != defender:
        raise ValueError(f"the help map was fitted on {help_map.get('defender')!r}, not on {defender!r}")
    a, b = float(help_map["help_a"]), float(help_map["help_b"])
    if not b > 0:
        raise ValueError(f"bad help map: help_b = {b}")
    ref = json.loads(json.dumps(base))
    for sec, key in REPLACED:
        if key not in ref.get(sec, {}):
            raise ValueError(f"the base reference has no {sec}.{key}")
    ref["train"]["seed"] = int(seed)
    ref["model"]["defender"] = defender
    ref["reward"]["help_a"], ref["reward"]["help_b"] = a, b
    ref["reward"]["help_map"] = str(help_map_path)
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--help_map", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--defender", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    base = json.loads(Path(args.base).read_text())
    hm = json.loads(Path(args.help_map).read_text())
    try:
        ref = make_reference(base, hm, args.help_map, args.seed, args.defender)
    except ValueError as e:
        print(f"make_reference: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(ref, indent=1))
    print(f"make_reference: wrote {args.out} (seed {args.seed}, {args.defender}, help_a {ref['reward']['help_a']}, "
          f"help_b {ref['reward']['help_b']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

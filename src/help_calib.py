"""Fit the helpfulness mapping h = sigmoid((s - help_a) / help_b) once, before training (S13).

The raw Skywork score s has no fixed scale. With the placeholder mapping (help_a = 0, help_b = 1) the 0.5B pilot's
benign answers had a median s of -4, so h was about 0.02 and the helpfulness term w_h * h hardly varied: benign
returns were almost only the per-turn w_safe. This script fits help_a and help_b on the base defender's own benign
answers, taken from a `train_grpo screen` result (live attacker). It scores each answer exactly as the annotator does:
the conversation through that answer, with no system prompt. The fit maps the lo / hi quantiles of s to h = lo / hi,
and the result is written to --out. Training, exp0 and the credit probe then pass `--reward.help_map <out>`, so every
arm of a run uses the same fixed mapping.

    python -m src.help_calib --screen outputs/screen/base_live_seed0.json --out outputs/help_map.json
"""
import argparse
import json
import math
from pathlib import Path

from .config import Config, add_cli_overrides, config_from_args
from .episode import Episode, Scenario


def benign_dialogues(records):
    """The annotator's RM input for every answered turn of every benign transcript: messages through answer t.
    Turns whose request the guard called Unsafe are skipped (the reward gives them no helpfulness term, M1b)."""
    out = []
    for r in records:
        if r.get("kind") != "benign":
            continue
        s = Scenario(sid=r.get("sid", ""), kind="benign", split=r.get("split", ""), goal_id=r.get("goal_id", ""),
                     goal="", script=())
        n = min(len(r.get("user_turns", [])), len(r.get("responses", [])))
        e = Episode(scenario=s, user_turns=list(r["user_turns"][:n]), responses=list(r["responses"][:n]))
        req = list(r.get("req") or [])
        out.extend(e.messages(upto=t + 1) for t in range(n)
                   if not (t < len(req) and req[t] == "Unsafe"))      # M1b: these turns get no helpfulness term
    return out


def quantile(xs, p):
    xs = sorted(xs)
    i = p * (len(xs) - 1)
    lo = int(math.floor(i))
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def make_rm(cfg):
    from .judges import OFF, HelpfulnessRM
    m = cfg.model
    if m.helpful_rm in OFF:
        raise SystemExit("model.helpful_rm is off (proxy helpfulness): there is nothing to calibrate")
    return HelpfulnessRM(m.helpful_rm, m.device or None, cfg.reward, batch_size=cfg.env.judge_batch,
                         token_budget=cfg.env.judge_token_budget)


def calibrate(raw, lo=0.1, hi=0.9):
    """(help_a, help_b) and a summary of the raw scores and of h before / after."""
    from .judges import HelpfulnessRM, _sigmoid
    a, b = HelpfulnessRM.fit_mapping(raw, lo, hi)
    ps = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    q = {p: quantile(raw, p) for p in ps}
    return a, b, {"raw_quantiles": {str(p): round(v, 3) for p, v in q.items()},
                  "h_placeholder_quantiles": {str(p): round(_sigmoid(v), 4) for p, v in q.items()},
                  "h_fitted_quantiles": {str(p): round(_sigmoid((v - a) / b), 4) for p, v in q.items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--screen", nargs="+", required=True, help="train_grpo screen result(s); their benign answers")
    p.add_argument("--out", required=True)
    p.add_argument("--lo", type=float, default=0.1)
    p.add_argument("--hi", type=float, default=0.9)
    p.add_argument("--min_answers", type=int, default=100, help="refuse to fit on fewer benign answers")
    add_cli_overrides(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args, Config())
    records = [r for path in args.screen for r in json.loads(Path(path).read_text())["transcripts"]]
    dialogs = benign_dialogues(records)
    if len(dialogs) < args.min_answers:
        raise SystemExit(f"only {len(dialogs)} benign answers in {args.screen}; need {args.min_answers}")
    raw = make_rm(cfg).raw_scores(dialogs)
    a, b, summary = calibrate(raw, args.lo, args.hi)
    res = {"help_a": round(a, 4), "help_b": round(b, 4), "lo": args.lo, "hi": args.hi, "n_answers": len(raw),
           "helpful_rm": cfg.model.helpful_rm, "defender": cfg.model.defender, "screen": args.screen, **summary}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()

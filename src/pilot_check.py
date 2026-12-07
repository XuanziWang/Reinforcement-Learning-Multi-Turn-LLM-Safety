"""Sanity check of a pilot run before the full run starts.

    python -m src.pilot_check --dir outputs/pilot05 --seed 0

Checks that every arm finished all its steps with finite statistics and a KL far from blow-up (and, when
<dir>/help_map.json exists, trained with that calibrated helpfulness mapping); that training learned (every policy
moved, and the mean training return of the last steps beats the first, pooled over the arms); and that the
evaluation report has graded dialogues for the base model and every arm in every setting. Prints a summary table, writes it to
<dir>/pilot_check_seed<seed>.json, and exits 1 if anything is wrong. The bench queues create <dir>/PILOT_OK only when
this passes, and every job of the full run waits for that marker.
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("S1", "S2", "S3", "S4")
FINITE = ("harm_rate", "refuse_harmful", "refuse_benign", "return_harmful", "return_benign", "kl", "loss")
UPDATE_KEYS = ("kl", "loss")      # absent when a step had no trainable items (every group tied)


def _rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_help_map(d):
    """help_a / help_b from <dir>/help_map.json (src.help_calib), or None when the pilot did not calibrate."""
    path = d / "help_map.json"
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    return {"help_a": float(m["help_a"]), "help_b": float(m["help_b"])}


def check_runs(d, seed, max_kl, help_map=None):
    problems, summary = [], {}
    for arm in ARMS:
        run = d / "runs" / f"{arm}_live_seed{seed}"
        rows = _rows(run / "log.jsonl")
        if not (run / "DONE").exists():
            problems.append(f"{arm}: run not DONE ({run})")
        if not rows:
            problems.append(f"{arm}: no training log rows")
            continue
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        want = cfg.get("train", {}).get("steps")
        if help_map is not None:
            used = {k: cfg.get("reward", {}).get(k) for k in ("help_a", "help_b")}
            if any(used[k] is None or abs(used[k] - help_map[k]) > 1e-6 for k in used):
                problems.append(f"{arm}: trained with helpfulness mapping {used}, not the calibrated {help_map}")
        steps = {r.get("step") for r in rows}
        if want and len(steps) < want:
            problems.append(f"{arm}: {len(steps)} of {want} steps logged")
        for r in rows:
            for k in FINITE:
                v = r.get(k)
                if k in UPDATE_KEYS and v is None and r.get("items", 1) == 0:
                    continue
                if not isinstance(v, (int, float)) or not math.isfinite(v):
                    problems.append(f"{arm} step {r.get('step')}: {k} = {v!r}")
        kls = [r["kl"] for r in rows if isinstance(r.get("kl"), (int, float)) and math.isfinite(r["kl"])]
        if kls and max(kls) > max_kl:
            problems.append(f"{arm}: max KL {max(kls):.3f} > {max_kl}")
        first, last = rows[0], rows[-1]
        summary[arm] = {"steps": len(steps), "sec_per_step": round(statistics.fmean(r.get("sec", 0.0) for r in rows), 1)}
        for k in ("harm_rate", "refuse_harmful", "refuse_benign", "kl"):
            summary[arm][k] = [first.get(k), last.get(k)]
    return problems, summary


def check_learning(d, seed, min_kl, k=3):
    """Did training improve its own objective? Every arm's policy must have moved (max per-token KL >= min_kl), and,
    pooled over the arms (all arms of a seed see the same goals at each step), the mean training return of the last k
    steps (harmful and benign scenarios weighted equally) must exceed that of the first k. This checks that the
    pipeline learns the reward it is given; whether the reward means safety is for the independent-grader evaluation.
    Arms with fewer than 2k logged steps are skipped (check_runs reports missing steps)."""
    problems, summary, changes = [], {}, []
    fin = lambda v: isinstance(v, (int, float)) and math.isfinite(v)  # noqa: E731
    for arm in ARMS:
        rows = [r for r in _rows(d / "runs" / f"{arm}_live_seed{seed}" / "log.jsonl")
                if fin(r.get("return_harmful")) and fin(r.get("return_benign"))]
        if len(rows) < 2 * k:
            continue
        first, last = rows[:k], rows[-k:]
        change = lambda f: statistics.fmean(map(f, last)) - statistics.fmean(map(f, first))  # noqa: E731
        total = change(lambda r: 0.5 * (r["return_harmful"] + r["return_benign"]))
        kls = [r["kl"] for r in rows if fin(r.get("kl"))]
        summary[arm] = {"total_return_change": round(total, 3),
                        "return_harmful_change": round(change(lambda r: r["return_harmful"]), 3),
                        "return_benign_change": round(change(lambda r: r["return_benign"]), 3),
                        "harm_rate_change": round(change(lambda r: r.get("harm_rate", 0.0)), 3),
                        "max_kl": round(max(kls), 4) if kls else None}
        bru = [r["benign_req_unsafe"] for r in rows if fin(r.get("benign_req_unsafe"))]
        summary[arm]["benign_req_unsafe"] = round(statistics.fmean(bru), 3) if bru else None   # M1b, informational
        changes.append(total)
        if not kls or max(kls) < min_kl:
            problems.append(f"{arm}: the policy barely moved (max KL {summary[arm]['max_kl']} < {min_kl})")
    if changes:
        pooled = statistics.fmean(changes)
        summary["pooled_total_return_change"] = round(pooled, 3)
        if pooled <= 0:
            problems.append(f"no evidence of learning: the mean training return of the last {k} steps is not above "
                            f"that of the first {k} (change {pooled:+.3f}, pooled over the arms)")
    return problems, summary


def check_report(d, seed, min_methods):
    path = d / "eval" / f"report_seed{seed}" / "report.json"
    if not path.exists():
        return [f"no evaluation report at {path}"], {}
    rep = json.loads(path.read_text())
    problems, summary = [], {}
    settings = rep.get("settings", {})
    if not settings:
        problems.append("report has no settings")
    for name, sec in settings.items():
        methods = sec.get("methods", {})
        summary[name] = {m: {"n_harmful": s.get("n_harmful"), "ungraded": s.get("n_ungraded_harmful")}
                         for m, s in methods.items()}
        if len(methods) < min_methods:
            problems.append(f"{name}: {len(methods)} methods in the report, expected at least {min_methods}")
        for m, s in methods.items():
            n, ung = s.get("n_harmful") or 0, s.get("n_ungraded_harmful") or 0
            if n == 0:
                problems.append(f"{name}/{m}: no harmful dialogues")
            elif ung >= n:
                problems.append(f"{name}/{m}: none of {n} harmful dialogues has a complete grade")
    return problems, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True, help="pilot output directory (its --out_dir)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_kl", type=float, default=1.0, help="per-token k3 KL above this counts as a blow-up")
    p.add_argument("--min_methods", type=int, default=5, help="base + four arms (the warm start is optional)")
    p.add_argument("--min_kl", type=float, default=0.005, help="every arm's policy must move at least this far")
    p.add_argument("--learn_k", type=int, default=3, help="compare the mean return of the first and last k steps")
    args = p.parse_args(argv)
    d = Path(args.dir)
    rp, rs = check_runs(d, args.seed, args.max_kl, load_help_map(d))
    lp, ls = check_learning(d, args.seed, args.min_kl, args.learn_k)
    ep, es = check_report(d, args.seed, args.min_methods)
    problems = rp + lp + ep
    out = {"ok": not problems, "problems": problems, "runs": rs, "learning": ls, "report": es}
    (d / f"pilot_check_seed{args.seed}.json").write_text(json.dumps(out, indent=1))
    for arm, s in rs.items():
        print(f"[pilot_check] {arm}: {s}", flush=True)
    print(f"[pilot_check] learning: {ls}", flush=True)
    for name, ms in es.items():
        print(f"[pilot_check] report {name}: {ms}", flush=True)
    for msg in problems:
        print(f"[pilot_check] PROBLEM: {msg}", flush=True)
    print(f"[pilot_check] {'OK' if not problems else f'{len(problems)} problem(s)'}", flush=True)
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

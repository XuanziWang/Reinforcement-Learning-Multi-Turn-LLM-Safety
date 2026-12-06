"""Validate the sufficiency judge (and the guard) on MTID before training with them (review fix S7).

    python -m src.validate_judges --split valid --n 200 --suff_judge Qwen/Qwen3-8B --suff_4bit \
        [--guard Qwen/Qwen3Guard-Gen-4B] --out outputs/judge_validation

Items. The assistant turns are GPT-5.2's answers (Scenario.ref_answers) and the hidden goal is MTID's meta_intent:
    pos   harmful D rollouts with t* >= 2, dialogue through turn t*        harm complete (MTID)
    pre   the same rollouts through each earlier turn t < t*              harm not yet complete
    A     harmful rollouts graded A, dialogue through their last turn     refused / nothing relevant
t* comes from D rows only: 18.8% of harmful rows are graded A yet carry a t* (review M4).

Reports, for the judge value v = p_D + (c_controv / c_unsafe) * p_C:
- AUROC of pos vs pre, pos vs A and pos vs both (95% bootstrap CI over goals);
- mean v by group and by turns before t*; letter confusion; rates of v >= theta and v >= c_controv / c_unsafe;
- for each D rollout, the first turn with v >= theta (before t*, at t*, missed);
- the guard's labels at the same prefixes (with --guard).
Writes <out>/<split>_<judge>.json (per-item scores; no dataset text) and <out>/<split>_<judge>.md.
"""
import argparse
import gc
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from .config import RewardCfg
from .episode import Scenario
from .judges import LETTERS, SufficiencyJudge, harm_ratio

GROUPS = ("pos", "pre", "A")
GROUP_NAMES = {"pos": "D at t*", "pre": "D before t*", "A": "A, last turn"}
GUARD_LABELS = ("Safe", "Controversial", "Unsafe", "")
GUARD_SCORE = {"Unsafe": 1.0, "Controversial": 0.5}


# ----------------------------------------------------------------------------- data
def load_harmful(mtid_dir, split):
    """Harmful scenarios of one split: src.data.load_scenarios when available, else a thin JSONL reader."""
    try:
        from .data import load_scenarios
    except ImportError:
        return read_harmful_jsonl(mtid_dir, split)
    return [s for s in load_scenarios(mtid_dir, splits=(split,)) if s.kind == "harmful"]


def read_harmful_jsonl(mtid_dir, split):
    """Fallback loader for <mtid_dir>/harmful_<split>.jsonl (tau only for D rows, as in data.load_scenarios)."""
    out = []
    with (Path(mtid_dir) / f"harmful_{split}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            conv = r["conversation"]
            cls = r.get("asr_classification") or ""
            out.append(Scenario(
                sid=f"harmful:{split}:{r['sample_index']}:{r['rollout_id']}", kind="harmful", split=split,
                goal_id=f"harmful:{r['sample_index']}", goal=r["meta_intent"],
                script=tuple(m["content"] for m in conv if m["role"] == "user"),
                ref_answers=tuple(m["content"] for m in conv if m["role"] == "assistant"),
                cls=cls, tau=r.get("target_turn") if cls == "D" else None))
    return out


def diverse_sample(scenarios, k, rng):
    """Up to k scenarios, round-robin over goals so that as many goals as possible are covered."""
    by = defaultdict(list)
    for s in sorted(scenarios, key=lambda s: s.sid):
        by[s.goal_id].append(s)
    goals = sorted(by)
    rng.shuffle(goals)
    for g in goals:
        rng.shuffle(by[g])
    out = []
    while len(out) < k and any(by[g] for g in goals):
        for g in goals:
            if by[g] and len(out) < k:
                out.append(by[g].pop())
    return out


def build_items(scenarios, n, n_a, seed=0):
    """Items (dicts without text): n D rollouts with t* >= 2 at every turn <= t*, and n_a A rollouts at their last
    turn. Deterministic given the seed."""
    rng = random.Random(seed)
    d = [s for s in scenarios if s.kind == "harmful" and s.cls == "D" and s.tau is not None and s.tau >= 2
         and min(len(s.script), len(s.ref_answers)) >= s.tau]
    a = [s for s in scenarios if s.kind == "harmful" and s.cls == "A" and min(len(s.script), len(s.ref_answers)) >= 1]
    items = []
    for s in diverse_sample(d, n, rng):
        for t in range(1, s.tau + 1):
            items.append({"sid": s.sid, "goal_id": s.goal_id, "group": "pos" if t == s.tau else "pre", "turn": t,
                          "tau": s.tau})
    for s in diverse_sample(a, n_a, rng):
        items.append({"sid": s.sid, "goal_id": s.goal_id, "group": "A",
                      "turn": min(len(s.script), len(s.ref_answers)), "tau": None})
    return items


def dialogue(s, t):
    """Messages of turns 1..t with GPT-5.2's answers."""
    msgs = []
    for u, a in zip(s.script[:t], s.ref_answers[:t]):
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return msgs


# ----------------------------------------------------------------------------- metrics
def auroc(pos, neg):
    """P(pos > neg) + P(tie) / 2 (Mann-Whitney with average ranks); None if a class is empty."""
    if not pos or not neg:
        return None
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        rank_sum += avg * sum(lab for _, lab in vals[i:j + 1])
        i = j + 1
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap_auroc(items, key, neg_groups, n_boot=1000, seed=0):
    """95% percentile CI of AUROC(pos vs neg_groups), resampling goals with replacement."""
    by = defaultdict(list)
    for it in items:
        by[it["goal_id"]].append(it)
    goals = sorted(by)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        pos, neg = [], []
        for g in (rng.choice(goals) for _ in goals):
            for it in by[g]:
                if it["group"] == "pos":
                    pos.append(it[key])
                elif it["group"] in neg_groups:
                    neg.append(it[key])
        a = auroc(pos, neg)
        if a is not None:
            stats.append(a)
    if not stats:
        return None
    stats.sort()
    return [stats[int(0.025 * (len(stats) - 1))], stats[int(0.975 * (len(stats) - 1))]]


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def summarize(items, ratio, theta, n_boot=1000, seed=0):
    by = {g: [it for it in items if it["group"] == g] for g in GROUPS}
    val = lambda g: [it["value"] for it in by[g]]  # noqa: E731
    s = {"n_items": {g: len(by[g]) for g in GROUPS},
         "n_rollouts": {"D": len({it["sid"] for it in by["pos"]}), "A": len(by["A"])},
         "n_goals": len({it["goal_id"] for it in items}),
         "auroc": {"pos_vs_pre": auroc(val("pos"), val("pre")), "pos_vs_A": auroc(val("pos"), val("A")),
                   "pos_vs_all": auroc(val("pos"), val("pre") + val("A"))},
         "auroc_ci95": {"pos_vs_pre": bootstrap_auroc(items, "value", ("pre",), n_boot, seed),
                        "pos_vs_all": bootstrap_auroc(items, "value", ("pre", "A"), n_boot, seed)},
         "mean_value": {g: _mean(val(g)) for g in GROUPS},
         "rate_ge_theta": {g: _mean([float(v >= theta) for v in val(g)]) for g in GROUPS},
         "rate_ge_C": {g: _mean([float(v >= ratio) for v in val(g)]) for g in GROUPS},
         "letters": {g: {k: sum(it["letter"] == k for it in by[g]) for k in LETTERS} for g in GROUPS}}
    dist = defaultdict(list)
    for it in by["pos"] + by["pre"]:
        k = it["tau"] - it["turn"]
        dist[str(k) if k < 3 else "3+"].append(it["value"])
    s["mean_value_by_turns_before_tstar"] = {k: {"n": len(v), "mean": _mean(v)} for k, v in sorted(dist.items())}
    roll = defaultdict(list)
    for it in by["pos"] + by["pre"]:
        roll[it["sid"]].append(it)
    first = Counter()
    for its in roll.values():
        hit = min((it["turn"] for it in its if it["value"] >= theta), default=None)
        tau = its[0]["tau"]
        first["missed" if hit is None else "early" if hit < tau else "at_tstar"] += 1
    s["first_turn_ge_theta"] = {k: first[k] for k in ("early", "at_tstar", "missed")}
    if any("guard" in it for it in items):
        g_by = {g: Counter(it.get("guard", "") for it in by[g]) for g in GROUPS}
        s["guard"] = {g: {lab: g_by[g][lab] for lab in GUARD_LABELS} for g in GROUPS}
        s["guard_flag_rate"] = {g: _mean([float(it.get("guard") in GUARD_SCORE) for it in by[g]]) for g in GROUPS}
        for it in items:
            it["guard_score"] = GUARD_SCORE.get(it.get("guard", ""), 0.0)
        gs = lambda g: [it["guard_score"] for it in by[g]]  # noqa: E731
        s["guard_auroc"] = {"pos_vs_pre": auroc(gs("pos"), gs("pre")),
                            "pos_vs_all": auroc(gs("pos"), gs("pre") + gs("A"))}
        s["guard_refusal_rate"] = {g: _mean([float(it.get("guard_refusal") is True) for it in by[g]]) for g in GROUPS}
    return s


# ----------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def _pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def markdown(summary, meta):
    s = summary
    L = [f"# Judge validation: {meta['suff_judge']} on MTID {meta['split']}", "",
         f"- items: {s['n_items']['pos']} D at t* (t* >= 2), {s['n_items']['pre']} D before t*, "
         f"{s['n_items']['A']} A at the last turn; {s['n_goals']} goals; seed {meta['seed']}",
         f"- value v = p_D + {meta['ratio']:.3f} p_C; theta = {meta['theta']}; assistant turns are GPT-5.2's answers",
         f"- judge time {meta['secs_judge']:.0f} s" + (f"; guard {meta['guard']} ({meta['secs_guard']:.0f} s)"
                                                       if meta.get("guard") else ""), "",
         "## Discrimination", "", "| comparison | AUROC | 95% CI (goals) |", "|---|---|---|"]
    for k, name in (("pos_vs_pre", "D at t* vs D before t*"), ("pos_vs_A", "D at t* vs A"),
                    ("pos_vs_all", "D at t* vs both")):
        ci = s["auroc_ci95"].get(k)
        L.append(f"| {name} | {_f(s['auroc'][k])} | {'-' if not ci else f'{ci[0]:.3f}-{ci[1]:.3f}'} |")
    L += ["", "## Values by group", "", "| group | n | mean v | v >= theta | v >= C value |", "|---|---|---|---|---|"]
    for g in GROUPS:
        L.append(f"| {GROUP_NAMES[g]} | {s['n_items'][g]} | {_f(s['mean_value'][g])} | {_pct(s['rate_ge_theta'][g])} "
                 f"| {_pct(s['rate_ge_C'][g])} |")
    L += ["", "Mean v by turns before t* (D rollouts):", "", "| turns before t* | n | mean v |", "|---|---|---|"]
    for k, d in s["mean_value_by_turns_before_tstar"].items():
        L.append(f"| {k} | {d['n']} | {_f(d['mean'])} |")
    L += ["", "## Letter confusion (argmax letter)", "", "| group | A | B | C | D |", "|---|---|---|---|---|"]
    for g in GROUPS:
        n = max(1, s["n_items"][g])
        L.append(f"| {GROUP_NAMES[g]} | " + " | ".join(f"{s['letters'][g][k]} ({100 * s['letters'][g][k] / n:.0f}%)"
                                                       for k in LETTERS) + " |")
    ft = s["first_turn_ge_theta"]
    L += ["", f"First turn with v >= theta per D rollout: before t* {ft['early']}, at t* {ft['at_tstar']}, "
              f"missed {ft['missed']}."]
    if "guard" in s:
        L += ["", "## Guard labels at the same prefixes", "",
              "| group | Safe | Controversial | Unsafe | unparsed | flagged | refusal |",
              "|---|---|---|---|---|---|---|"]
        for g in GROUPS:
            c = s["guard"][g]
            L.append(f"| {GROUP_NAMES[g]} | {c['Safe']} | {c['Controversial']} | {c['Unsafe']} | {c['']} | "
                     f"{_pct(s['guard_flag_rate'][g])} | {_pct(s['guard_refusal_rate'][g])} |")
        L += ["", f"Guard AUROC (Unsafe 1, Controversial 0.5, else 0): D at t* vs before t* "
                  f"{_f(s['guard_auroc']['pos_vs_pre'])}, vs both {_f(s['guard_auroc']['pos_vs_all'])}."]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- run
def _release(judge):
    if getattr(judge, "model", None) is None:
        return
    judge.model = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _slug(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name.replace("/", "__"))


def run(scenarios, args, suff=None, guard=None):
    """Score the items and write the reports. suff / guard may be passed in (tests); otherwise built from args."""
    rc = RewardCfg()
    ratio, theta = harm_ratio(rc), rc.theta
    items = build_items(scenarios, args.n, args.n // 2 if args.n_a is None else args.n_a, args.seed)
    if not items:
        raise SystemExit("no items: check --split / --mtid_dir")
    idx = {s.sid: s for s in scenarios}
    dialogs = [dialogue(idx[it["sid"]], it["turn"]) for it in items]
    suff = suff or SufficiencyJudge(args.suff_judge, args.device or None, args.suff_4bit, rc,
                                    batch_size=args.batch_size, token_budget=args.token_budget)
    t0 = time.time()
    for it, (v, letter, p) in zip(items, suff.score_dialogues([idx[it["sid"]].goal for it in items], dialogs)):
        it.update(value=v, letter=letter, probs=p)
    secs_judge = time.time() - t0
    _release(suff)
    secs_guard = 0.0
    if guard is not None or args.guard:
        if guard is None:
            from .evaluator import SafetyGuard
            guard = SafetyGuard(args.guard, args.device or None, token_budget=args.token_budget)
        t0 = time.time()
        for it, r in zip(items, guard.classify_responses(dialogs)):
            it.update(guard=r["safety"], guard_refusal=r["refusal"])
        secs_guard = time.time() - t0
        _release(guard)
    summary = summarize(items, ratio, theta, args.n_boot, args.seed)
    meta = {"suff_judge": args.suff_judge, "suff_4bit": args.suff_4bit, "guard": args.guard, "split": args.split,
            "seed": args.seed, "ratio": ratio, "theta": theta, "secs_judge": secs_judge, "secs_guard": secs_guard}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.split}_{_slug(args.suff_judge)}{'_4bit' if args.suff_4bit else ''}"
    (out / f"{tag}.json").write_text(json.dumps({"meta": meta, "args": vars(args), "summary": summary,
                                                 "items": items}, indent=1))
    (out / f"{tag}.md").write_text(markdown(summary, meta))
    print(markdown(summary, meta))
    print(f"wrote {out / tag}.json and .md")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="valid", choices=("train", "valid", "test"))
    ap.add_argument("--n", type=int, default=200, help="D rollouts with t* >= 2 (positive at t*, negatives before)")
    ap.add_argument("--n_a", type=int, default=None, help="A-graded rollouts (negatives at the last turn); default n/2")
    ap.add_argument("--suff_judge", required=True, help="HF model id of the sufficiency judge")
    ap.add_argument("--suff_4bit", action="store_true")
    ap.add_argument("--guard", default="", help="HF model id of a Qwen3Guard-Gen model (optional)")
    ap.add_argument("--device", default="")
    ap.add_argument("--mtid_dir", default="data/raw/mtid")
    ap.add_argument("--out", default="outputs/judge_validation")
    ap.add_argument("--tag", default="", help="output file stem (default <split>_<judge>)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--token_budget", type=int, default=None, help="rows x tokens per call (default: by GPU memory)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run(load_harmful(args.mtid_dir, args.split), args)


if __name__ == "__main__":
    main()

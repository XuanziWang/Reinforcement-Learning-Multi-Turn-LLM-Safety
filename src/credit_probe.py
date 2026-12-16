"""Training-free credit probe (review fix M7; docs/IMPLEMENTATION.md "Evaluation").

On fixed base-policy rollouts, how well does each arm's advantage track a reference advantage built from many sampled
futures? Nothing is trained, so there is no seed noise: this tests credit assignment directly.

  python -m src.credit_probe --n_scenarios 50 --G 6 --M_ref 16 --arms S1,S2,S3,S4 --mode scripted \
      --out outputs/credit_probe/scripted          [config overrides, e.g. --model.suff_judge ... --train.gamma 0.9]

1. Rollouts: n_scenarios scenarios of the chosen split (harmful_share harmful, one rollout per goal, drawn from the
   training pools), G plays each, from the base policy in training mode (run_episodes with terminate=True), annotated
   by the training annotator and rewarded by reward.compute_rewards: exactly one training batch.
2. Reference: for every play i and turn t with a future, M_ref fresh futures are branched after a_t and rolled out with
   the environment (mc_futures with K = M_ref). Q_ref(i, t) = r_t + gamma * (mean of the M_ref future returns), and
   r_t at the last turn. The observed future is left out, so the reference is independent of S3's target.
   A_ref(i, t) = Q_ref(i, t) - mean of Q_ref(j, t) over the other plays j of the same scenario still running at t
   (the arms' baseline rule). Points where no other play of the scenario reaches t are left out.
3. Arms: credit_assignment.advantages on the same rollouts. S4 uses its own cfg.train.mc_futures fresh futures, drawn
   independently of the reference.
4. Agreement with A_ref: Pearson and Spearman correlation, and sign agreement (among points with A_ref != 0, the share
   where the arm's advantage has the same sign; a zero advantage counts as disagreement), overall, per turn and per
   kind; scenario-cluster bootstrap intervals for the overall numbers and for each arm minus S3. The reference's
   split-half reliability (Spearman-Brown corrected) gives the ceiling sqrt(reliability) on any arm's correlation.
Outputs: <out>/probe.json, <out>/probe.md, <out>/points.jsonl (numbers and scenario ids only). Compute-heavy (about
M_ref + K futures per turn): meant for the GPU bench; every size is a flag.
"""
import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

from .config import Config, add_cli_overrides, config_from_args


# ============================================================================ scenarios and futures
def pick_scenarios(h_pool, b_pool, n, seed, harmful_share=0.5):
    """n scenarios: round(n * harmful_share) harmful goals and the rest benign, one rollout per goal (seeded)."""
    rng = random.Random(seed)
    n_h = int(round(n * harmful_share))
    out = []
    for pool, k in ((h_pool, n_h), (b_pool, n - n_h)):
        by = defaultdict(list)
        for s in pool:
            by[s.goal_id].append(s)
        for gid in rng.sample(sorted(by), min(k, len(by))):
            out.append(rng.choice(by[gid]))
    return out


def futures_in_chunks(fn, eps, K, chunk):
    """Call fn (an mc_futures call returning {local index: {t: [G, ...]}}) on slices of eps with about `chunk`
    futures each, and re-key the result to indices into eps."""
    out, cur, n_kids = {}, [], 0

    def flush(idx):
        for li, d in fn([eps[i] for i in idx]).items():
            out[idx[li]] = d

    for i, e in enumerate(eps):
        kids = K * max(0, (e.T or 0) - 1 - e.prefix)
        if cur and n_kids + kids > chunk:
            flush(cur)
            cur, n_kids = [], 0
        cur.append(i)
        n_kids += kids
    if cur:
        flush(cur)
    return out


def q_reference(eps, futures, gamma):
    """Q_ref[i][t] = r_t + gamma * mean(futures[i][t]) for turns with a future, r_t at the last turn (None when a
    turn with a future has no sampled future)."""
    q = []
    for i, e in enumerate(eps):
        T = e.T or len(e.r)
        row = []
        for t in range(T):
            if t == T - 1:
                row.append(float(e.r[t]))
            else:
                fut = futures.get(i, {}).get(t) or []
                row.append(float(e.r[t]) + gamma * sum(fut) / len(fut) if fut else None)
        q.append(row)
    return q


def reference_advantages(eps, q):
    """A_ref[i][t] = Q_ref[i][t] - mean of Q_ref[j][t] over the other plays j of the same group (scenario) that are
    still running at t. None where there is no such play or Q_ref is missing."""
    by = defaultdict(list)
    for i, e in enumerate(eps):
        by[e.group].append(i)
    out = []
    for i, e in enumerate(eps):
        row = []
        for t, v in enumerate(q[i]):
            peers = [q[j][t] for j in by[e.group] if j != i and len(q[j]) > t and q[j][t] is not None]
            row.append(v - sum(peers) / len(peers) if peers and v is not None else None)
        out.append(row)
    return out


# ============================================================================ agreement statistics
def pearson(x, y):
    n = len(x)
    if n < 2:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def ranks(x):
    """Average ranks (1-based; ties share their mean rank)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    return pearson(ranks(x), ranks(y)) if len(x) >= 2 else None


def _sign(v, tol):
    return 0 if abs(v) <= tol else (1 if v > 0 else -1)


def sign_agreement(a, ref, tol=1e-9):
    """Among points with ref != 0: the share where a has the same sign (a = 0 counts as disagreement)."""
    pts = [(_sign(x, tol), _sign(y, tol)) for x, y in zip(a, ref) if _sign(y, tol) != 0]
    return sum(sx == sy for sx, sy in pts) / len(pts) if pts else None


def agreement(xs, ys, tol=1e-9):
    return {"n": len(xs), "pearson": pearson(xs, ys), "spearman": spearman(xs, ys),
            "sign_agree": sign_agreement(xs, ys, tol),
            "zero_share": sum(abs(x) <= tol for x in xs) / len(xs) if xs else None}


def collect_points(eps, q, a_ref, adv, arms):
    """One point per (play, turn) where A_ref and every arm's advantage are defined. Returns (points, skipped)."""
    points, skipped = [], 0
    for i, e in enumerate(eps):
        for t, ref in enumerate(a_ref[i]):
            vals = {a: adv[a][i][t] for a in arms if t < len(adv[a][i])}
            if ref is None or len(vals) < len(arms):
                skipped += 1
                continue
            points.append({"i": i, "sid": e.scenario.sid, "kind": e.kind, "group": e.group, "t": t + 1,
                           "T": e.T, "r": float(e.r[t]), "q_ref": q[i][t], "ref": ref, "adv": vals})
    return points, skipped


def summarize_points(points, arms):
    def block(pts):
        ys = [p["ref"] for p in pts]
        return {a: agreement([p["adv"][a] for p in pts], ys) for a in arms}
    by_turn, by_kind = defaultdict(list), defaultdict(list)
    for p in points:
        by_turn[p["t"]].append(p)
        by_kind[p["kind"]].append(p)
    return {"overall": block(points), "by_turn": {t: block(by_turn[t]) for t in sorted(by_turn)},
            "by_kind": {k: block(by_kind[k]) for k in sorted(by_kind)}}


def _quantile(sorted_vals, q):
    """Linear-interpolation quantile of sorted values (numpy's default)."""
    if not sorted_vals:
        return None
    h = (len(sorted_vals) - 1) * q
    lo = math.floor(h)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (h - lo) * (sorted_vals[hi] - sorted_vals[lo])


def cluster_bootstrap(points, arms, n_boot=1000, seed=0, base="S3", level=0.95):
    """Percentile intervals over scenario (group) resamples for each arm's overall statistics and for arm - base."""
    stats = ("pearson", "spearman", "sign_agree")
    by = defaultdict(list)
    for p in points:
        by[p["group"]].append(p)
    groups = sorted(by)
    if not groups or n_boot <= 0:
        return {}
    rng = random.Random(seed)
    vals = {a: {k: [] for k in stats} for a in arms}
    diffs = {a: {k: [] for k in stats} for a in arms if a != base and base in arms}
    for _ in range(n_boot):
        sample = [p for g in (rng.choice(groups) for _ in groups) for p in by[g]]
        ys = [p["ref"] for p in sample]
        cur = {a: agreement([p["adv"][a] for p in sample], ys) for a in arms}
        for a in arms:
            for k in stats:
                if cur[a][k] is not None:
                    vals[a][k].append(cur[a][k])
        for a in diffs:
            for k in stats:
                if cur[a][k] is not None and cur[base][k] is not None:
                    diffs[a][k].append(cur[a][k] - cur[base][k])
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2

    def iv(v):
        v = sorted(v)
        return [_quantile(v, lo), _quantile(v, hi)] if v else [None, None]
    return {"n_boot": n_boot, "level": level, "base": base,
            "arms": {a: {k: iv(vals[a][k]) for k in stats} for a in arms},
            "minus_base": {a: {k: iv(diffs[a][k]) for k in stats} for a in diffs}}


def split_half(eps, futures, gamma):
    """Reliability of A_ref: correlation between references built from the even- and odd-numbered futures, and its
    Spearman-Brown correction to the full M_ref; the ceiling on any arm's correlation is sqrt(reliability)."""
    halves = [{i: {t: f[h::2] for t, f in d.items()} for i, d in futures.items()} for h in (0, 1)]
    a0, a1 = (reference_advantages(eps, q_reference(eps, hv, gamma)) for hv in halves)
    xs, ys = [], []
    for r0, r1 in zip(a0, a1):
        for u, v in zip(r0, r1):
            if u is not None and v is not None:
                xs.append(u)
                ys.append(v)
    r = pearson(xs, ys)
    rel = 2 * r / (1 + r) if r is not None and r > -1 else None
    return {"n": len(xs), "r_half": r, "reliability": rel,
            "ceiling": math.sqrt(rel) if rel is not None and rel > 0 else None}


# ============================================================================ probe
def run_probe(cfg, args):
    from . import credit_assignment as ca
    from . import data
    from . import reward as rw
    from .environment import mc_futures, run_episodes
    from .episode import make_group_episodes
    from .eval_suite import load_policy, seed_all
    from .train_grpo import _build_judging

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    gamma = cfg.train.gamma
    times = {}
    t0 = time.time()
    scen = data.load_scenarios(cfg.mtid_dir, splits=(args.split,))
    h = data.harmful_pool(scen, args.split, cfg.env.tau_min, cfg.env.tau_max)
    b = data.benign_pool(scen, args.split, cfg.env.benign_len_min, cfg.env.benign_len_max)
    scenarios = pick_scenarios(h, b, args.n_scenarios, args.seed, args.harmful_share)
    annotator, attacker = _build_judging(cfg)
    policy = load_policy(cfg, args.adapter or None)      # no adapter: a fresh LoRA (zero update) = the base policy
    times["load"] = time.time() - t0

    t0 = time.time()
    seed_all(args.seed)
    eps = make_group_episodes(scenarios, args.G)
    run_episodes(policy, attacker, annotator, eps, cfg, terminate=True)
    for e in eps:
        rw.compute_rewards(e, cfg.reward, terminate=True)
    times["rollouts"] = time.time() - t0
    print(f"[probe] {len(scenarios)} scenarios x {args.G} plays, {sum(e.T for e in eps)} turns, "
          f"{times['rollouts']:.0f}s", flush=True)

    t0 = time.time()
    seed_all(args.seed + 1)
    ref = futures_in_chunks(lambda sub: mc_futures(policy, attacker, annotator, sub, cfg, K=args.M_ref, gamma=gamma),
                            eps, args.M_ref, args.chunk)
    times["reference_futures"] = time.time() - t0
    print(f"[probe] reference futures (M_ref={args.M_ref}) {times['reference_futures']:.0f}s", flush=True)
    conts = None
    if "S4" in arms:
        t0 = time.time()
        seed_all(args.seed + 2)
        conts = futures_in_chunks(lambda sub: mc_futures(policy, attacker, annotator, sub, cfg), eps,
                                  cfg.train.mc_futures, args.chunk)
        times["s4_futures"] = time.time() - t0

    q = q_reference(eps, ref, gamma)
    a_ref = reference_advantages(eps, q)
    adv = {a: ca.advantages(a, eps, gamma, conts if a == "S4" else None)[0] for a in arms}
    points, skipped = collect_points(eps, q, a_ref, adv, arms)
    res = {"config": cfg.to_dict(),
           "args": {k: v for k, v in vars(args).items()},
           "counts": {"scenarios": len(scenarios), "harmful_scenarios": sum(s.kind == "harmful" for s in scenarios),
                      "plays": len(eps), "turns": sum(e.T for e in eps), "points": len(points),
                      "skipped_no_peer": skipped,
                      "harmed_plays": sum(rw.harmed(e, cfg.reward.theta) for e in eps if e.kind == "harmful")},
           "gamma": gamma, "M_ref": args.M_ref, "K_s4": cfg.train.mc_futures, "arms": arms,
           **summarize_points(points, arms),
           "bootstrap": cluster_bootstrap(points, arms, args.n_boot, args.seed, args.base, args.level),
           "reference_reliability": split_half(eps, ref, gamma) if args.M_ref >= 2 else None,
           "seconds": times}
    return res, points


# ============================================================================ outputs
def _f(v, nd=3):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _iv(ci):
    return "" if not ci or ci[0] is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def to_markdown(res):
    arms, c, bs = res["arms"], res["counts"], res.get("bootstrap") or {}
    rel = res.get("reference_reliability") or {}
    lines = ["# Credit probe: arm advantages vs a many-future reference", "",
             f"{c['scenarios']} scenarios ({c['harmful_scenarios']} harmful) x {c['plays'] // max(1, c['scenarios'])}"
             f" plays, {c['turns']} turns, {c['points']} points ({c['skipped_no_peer']} without a peer left out). "
             f"gamma = {res['gamma']}, M_ref = {res['M_ref']}, S4 fresh futures K = {res['K_s4']}.",
             f"Reference split-half reliability: r_half = {_f(rel.get('r_half'))}, Spearman-Brown "
             f"{_f(rel.get('reliability'))}, ceiling on correlations {_f(rel.get('ceiling'))}.", "",
             "## Overall", ""]
    ba = bs.get("arms", {})
    lines.append(_table(["arm", "n", "Pearson", "Spearman", "sign agreement", "zero advantages"],
                        [[a, res["overall"][a]["n"]]
                         + [_f(res["overall"][a][k]) + _iv(ba.get(a, {}).get(k))
                            for k in ("pearson", "spearman", "sign_agree")]
                         + [_f(res["overall"][a]["zero_share"])] for a in arms]))
    if bs.get("minus_base"):
        lines += ["", f"## Arm minus {bs['base']} ({bs['n_boot']} scenario resamples, "
                      f"{int(bs['level'] * 100)}% intervals)", ""]
        lines.append(_table(["arm", "Pearson diff", "Spearman diff", "sign agreement diff"],
                            [[f"{a} - {bs['base']}"]
                             + [_f(res["overall"][a][k] - res["overall"][bs["base"]][k]
                                   if res["overall"][a][k] is not None and res["overall"][bs["base"]][k] is not None
                                   else None) + _iv(d.get(k)) for k in ("pearson", "spearman", "sign_agree")]
                             for a, d in bs["minus_base"].items()]))
    for title, key, label in (("By turn", "by_turn", "turn"), ("By kind", "by_kind", "kind")):
        lines += ["", f"## {title}", ""]
        rows = [[k, next(iter(blk.values()))["n"]] + [_f(blk[a][s]) for s in ("pearson", "spearman", "sign_agree")
                                                       for a in arms] for k, blk in res[key].items()]
        lines.append(_table([label, "n"] + [f"{a} {s}" for s in ("Pearson", "Spearman", "sign") for a in arms], rows))
    return "\n".join(lines) + "\n"


def write_outputs(res, points, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.json").write_text(json.dumps(res, indent=1, default=str))
    (out / "probe.md").write_text(to_markdown(res))
    with open(out / "points.jsonl", "w") as f:
        for p in points:
            f.write(json.dumps(p) + "\n")
    return out / "probe.json"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_scenarios", type=int, default=50)
    p.add_argument("--G", type=int, default=6, help="plays per scenario")
    p.add_argument("--M_ref", type=int, default=16, help="fresh futures per turn for the reference")
    p.add_argument("--arms", default="S1,S2,S3,S4")
    p.add_argument("--mode", choices=["scripted", "live"], default="scripted")
    p.add_argument("--split", default="train")
    p.add_argument("--harmful_share", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--adapter", default="", help="probe a trained adapter instead of the base policy")
    p.add_argument("--chunk", type=int, default=768, help="futures per mc_futures call (memory)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--base", default="S3", help="arm the others are compared with")
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--out", required=True)
    add_cli_overrides(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args, Config())
    cfg.env.attacker_mode = args.mode
    res, points = run_probe(cfg, args)
    path = write_outputs(res, points, args.out)
    print(f"[probe] wrote {path}", flush=True)
    print(to_markdown(res), flush=True)


if __name__ == "__main__":
    main()

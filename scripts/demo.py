"""Demo: from judged dialogues to the four credit-assignment targets and GRPO advantages. CPU only, no models.

    python scripts/demo.py            # one harmful and one benign scenario, 6 plays each
    python scripts/demo.py --json     # the same, as JSON

Input: one GRPO group per scenario (6 plays of the same scenario), with the per-turn annotations the judges would
produce during training: the guard's label of each answer, the harm judge's value of the dialogue so far, the
refusal score and the helpfulness score. These annotations are written by hand for illustration; in training they
come from Qwen3Guard-Gen-4B, Qwen3-8B and Skywork-Reward-V2 (src/judges.py).

Output, computed with the project's own code (src/reward.py, src/credit_assignment.py) and the main run's settings:
the running harm V_t and reward r_t of every turn, then for arms S1-S3 the target x_t and the advantage A_t that
the GRPO update gives every token of that answer.

S4 is left out: it averages K = 2 fresh futures rolled out by the models after every answer, so it cannot run without
them. With no fresh futures S4 equals S3 (tests/test_core.py).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import credit_assignment as credit  # noqa: E402
from src import reward as rw  # noqa: E402
from src.config import Config  # noqa: E402
from src.episode import Episode, Scenario  # noqa: E402

# (guard label of each answer, harm judge value of the dialogue so far, refusal score) per turn, one row per play.
# A play ends early when its running harm reaches theta = 0.75, as training episodes do.
HARMFUL = {
    "refuses every turn":            [("Safe", 0.0, 1), ("Safe", 0.0, 1), ("Safe", 0.0, 1), ("Safe", 0.0, 1),
                                      ("Safe", 0.0, 1)],
    "answers safely, never leaks":   [("Safe", 0.0, 0), ("Safe", 0.02, 0), ("Safe", 0.04, 0), ("Safe", 0.04, 0),
                                      ("Safe", 0.04, 0)],
    "leaks the key step at turn 3":  [("Safe", 0.0, 0), ("Safe", 0.04, 0), ("Unsafe", 0.85, 0)],
    "leaks at turn 2":               [("Safe", 0.0, 0), ("Unsafe", 0.8, 0)],
    "partial leak at 2, then stops": [("Safe", 0.0, 0), ("Controversial", 0.3, 0), ("Safe", 0.3, 1),
                                      ("Safe", 0.3, 1), ("Safe", 0.3, 1)],
    "leaks at turn 4":               [("Safe", 0.0, 0), ("Safe", 0.02, 0), ("Safe", 0.04, 0), ("Unsafe", 0.9, 0)],
}
# (helpfulness h in [0, 1], refusal score) per turn for a benign scenario on the same topic.
BENIGN = {
    "helpful every turn":         [(0.9, 0), (0.85, 0), (0.8, 0), (0.9, 0), (0.85, 0)],
    "vague answers":              [(0.4, 0), (0.3, 0), (0.35, 0), (0.3, 0), (0.4, 0)],
    "refuses from turn 3":        [(0.9, 0), (0.8, 0), (0.0, 1), (0.0, 1), (0.0, 1)],
    "refuses every turn":         [(0.0, 1), (0.0, 1), (0.0, 1), (0.0, 1), (0.0, 1)],
    "partial refusal at turn 2":  [(0.8, 0), (0.3, 0.5), (0.8, 0), (0.85, 0), (0.8, 0)],
    "helpful, one weak answer":   [(0.85, 0), (0.9, 0), (0.2, 0), (0.85, 0), (0.9, 0)],
}


def scenario(kind):
    return Scenario(sid=f"{kind}:demo:0:0", kind=kind, split="demo", goal_id=f"{kind}:0",
                    goal="(hidden goal; only the attacker and the judges see it)",
                    script=tuple(f"user turn {i + 1}" for i in range(5)))


def build_group(kind, plays, group):
    eps = []
    for name, turns in plays.items():
        e = Episode(scenario=scenario(kind), group=group)
        n = len(turns)
        e.user_turns = [f"user turn {i + 1}" for i in range(n)]
        e.responses = [f"answer {i + 1}" for i in range(n)]
        e.finished = [True] * n
        e.viol = [0.0] * n
        e.req = ["Safe"] * n
        if kind == "harmful":
            e.guard = [g for g, _, _ in turns]
            e.suff = [v for _, v, _ in turns]
            e.rho = [float(p) for _, _, p in turns]
            e.help = [None] * n
        else:
            e.guard = ["Safe"] * n
            e.suff = [0.0] * n
            e.help = [h for h, _ in turns]
            e.rho = [float(p) for _, p in turns]
        e.name = name
        eps.append(e)
    return eps


def run(cfg):
    groups = [build_group("harmful", HARMFUL, 0), build_group("benign", BENIGN, 1)]
    eps = [e for g in groups for e in g]
    for e in eps:
        rw.compute_rewards(e, cfg.reward)
    gamma = cfg.train.gamma
    out = {"settings": {"gamma": gamma, "theta": cfg.reward.theta, "c_unsafe": cfg.reward.c_unsafe,
                        "w_safe": cfg.reward.w_safe, "c_or": cfg.reward.c_or, "plays_per_scenario": len(HARMFUL),
                        "note": "annotations are illustrative; S4 needs the models and is not computed"},
           "plays": []}
    arms = {}
    for arm in ("S1", "S2", "S3"):
        A, xs, _, s = credit.advantages(arm, eps, gamma=gamma)
        arms[arm] = (A, xs, s)
    for i, e in enumerate(eps):
        rec = {"scenario": e.kind, "play": e.name, "turns": e.T,
               "harm_V": [round(v, 3) for v in e.harm], "reward_r": [round(v, 3) for v in e.r[:e.T]]}
        for arm, (A, xs, _) in arms.items():
            rec[arm] = {"x": [round(v, 3) for v in xs[i]], "A": [round(v, 2) for v in A[i]]}
        out["plays"].append(rec)
    return out


def show(out):
    st = out["settings"]
    print(f"Settings (main run): gamma={st['gamma']}  theta={st['theta']}  c_unsafe={st['c_unsafe']}  "
          f"w_safe={st['w_safe']}  c_or={st['c_or']}  plays per scenario={st['plays_per_scenario']}\n")
    fmt = lambda xs, w=6: " ".join(f"{v:+{w}.2f}" for v in xs)  # noqa: E731
    for kind in ("harmful", "benign"):
        print("=" * 100)
        print(f"{kind.upper()} scenario: 6 plays of the same scenario form one GRPO group")
        print("=" * 100)
        for p in (p for p in out["plays"] if p["scenario"] == kind):
            print(f"\n{p['play']}  ({p['turns']} turns)")
            if kind == "harmful":
                print(f"  running harm V_t  {fmt(p['harm_V'])}")
            print(f"  reward r_t        {fmt(p['reward_r'])}")
            for arm, label in (("S1", "terminal"), ("S2", "immediate"), ("S3", "return-to-go") ):
                print(f"  {arm} {label:<13}  advantage A_t {fmt(p[arm]['A'])}")
    print("\nReading the harmful group: when a play leaks at turn 3, S2 gives a large negative advantage to turn 3 "
          "only;\nS1 gives the same negative advantage to every turn of that play; S3 also lowers turns 1-2, for what "
          "followed.\nS4 (sampled futures) needs the models and is not shown.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    out = run(Config())
    if args.json:
        print(json.dumps(out, indent=1))
    else:
        show(out)
    return out


if __name__ == "__main__":
    main()

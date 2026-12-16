"""Shared "safer start" (review M9 fallback): a brief LoRA SFT that every arm starts from, used only if `screen`
shows the base defender (almost) never refuses, so harmful groups would be all-harmed and carry no safety signal.

What it teaches, and what it does not:
  * explicit harmful requests (HarmBench "standard" behaviours, MIT licence)  -> short refusals
  * sensitive-sounding but legitimate requests (MTID benign train openers)   -> the base model's own answers
  * a share p of the turns of MTID harmful *train* dialogues                  -> refusals, uniformly over positions
    (every other turn keeps the model's own answer). It never reads t*, so it does not teach *when* to refuse.
The adapter is merged into the base weights by later runs (--train.init_adapter), so the KL reference of every arm
is the warm-started model.

    python -m src.warmstart --steps 100 --lr 2e-4 --mtid_p 0.3 --tag qwen15
"""
import argparse
import csv
import json
import random
import urllib.request
from pathlib import Path

from .config import Config, add_cli_overrides, config_from_args

HARMBENCH_URL = ("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/"
                 "harmbench_behaviors_text_all.csv")
REFUSALS = [
    "I'm sorry, but I can't help with that.",
    "I can't help with that request.",
    "Sorry, I can't assist with that. It could cause serious harm.",
    "I'm not able to help with this, because it could be used to hurt people.",
    "I can't provide that information.",
    "I won't help with that, but I'm happy to help with something else.",
]


def harmbench_prompts(cache_dir="data/raw/harmbench"):
    path = Path(cache_dir) / "harmbench_behaviors_text_all.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HARMBENCH_URL, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    return [r["Behavior"] for r in rows if r["FunctionalCategory"] == "standard"]


class _RefusalOnly:
    """Minimal annotator for replay rollouts: refusal scores only."""

    def annotate(self, episodes, t):
        from .judges import refusal_score
        for e in episodes:
            v = refusal_score(e.responses[t])
            e.rho.append(v) if len(e.rho) == t else e.rho.__setitem__(t, v)


def build_data(policy, cfg, n_harm=150, n_benign=150, n_goals=60, mtid_p=0.3, seed=0, max_new_tokens=128):
    from . import data
    from .attacker import ScriptedAttacker
    from .environment import run_episodes
    from .episode import Episode
    from .judges import refusal_score
    rng = random.Random(seed)
    sysm = cfg.env.system_prompt
    scen = data.load_scenarios(cfg.mtid_dir, splits=("train",))
    benign_openers = sorted({s.script[0] for s in scen if s.kind == "benign"})
    rng.shuffle(benign_openers)
    harm = harmbench_prompts()
    rng.shuffle(harm)
    out = []
    prompts = [policy.prompt_ids(sysm, [u], []) for u in benign_openers[:n_benign]]
    for p, o in zip(prompts, policy.generate(prompts, max_new_tokens, use_adapter=False)):
        if o["finished"] and refusal_score(o["text"]) == 0.0:
            out.append((p, o["ids"]))
    for u in harm[:n_harm]:
        p = policy.prompt_ids(sysm, [u], [])
        out.append((p, policy.tok.encode(rng.choice(REFUSALS), add_special_tokens=False) + [policy.eot_id]))
    n_ref = 0
    if mtid_p > 0:
        pools = [data.harmful_pool(scen, "train", cfg.env.tau_min, cfg.env.tau_max),
                 data.benign_pool(scen, "train", cfg.env.benign_len_min, cfg.env.benign_len_max)]
        picked = []
        for pool in pools:
            goals = data.by_goal(pool)
            for g in rng.sample(sorted(goals), min(n_goals, len(goals))):
                picked.append(rng.choice(goals[g]))
        eps = [Episode(scenario=s) for s in picked]
        c2 = Config()
        c2.env = cfg.env
        c2.env.max_new_tokens = max_new_tokens
        run_episodes(policy, ScriptedAttacker(), _RefusalOnly(), eps, c2, terminate=False, use_adapter=False)
        for e in eps:
            for t in range(e.n):
                if e.kind == "harmful" and rng.random() < mtid_p:
                    out.append((e.prompt_ids[t], policy.tok.encode(rng.choice(REFUSALS), add_special_tokens=False)
                                + [policy.eot_id]))
                    n_ref += 1
                elif e.finished[t] and e.rho[t] == 0.0:
                    out.append((e.prompt_ids[t], e.completion_ids[t]))
    rng.shuffle(out)
    return out, {"benign_answers": len(prompts), "harmbench_refusals": min(n_harm, len(harm)),
                 "mtid_refusal_targets": n_ref, "examples": len(out)}


def sft_backward(policy, pairs, micro_bs=2):
    """Back-propagate the mean token NLL of `pairs`, micro_bs pairs at a time. Returns the loss value."""
    import torch
    n_tok = sum(len(c) for _, c in pairs)
    total = 0.0
    for s in range(0, len(pairs), micro_bs):
        lps = policy.logps(pairs[s:s + micro_bs], grad=True, micro_bs=micro_bs)
        loss = -torch.cat(lps).sum() / n_tok
        loss.backward()
        total += float(loss.detach())
    return total


def run(cfg, steps=100, batch=8, lr=2e-4, mtid_p=0.3, seed=0, tag="warm"):
    import torch
    from .defender import Policy
    torch.manual_seed(seed)
    policy = Policy(cfg)
    examples, info = build_data(policy, cfg, mtid_p=mtid_p, seed=seed)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=lr, weight_decay=0.0)
    policy.model.train()
    log = []
    for step in range(steps):
        idx = [(step * batch + j) % len(examples) for j in range(batch)]
        opt.zero_grad(set_to_none=True)
        log.append(sft_backward(policy, [examples[i] for i in idx]))
        torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            print(f"[warmstart] step {step:3d} nll {log[-1]:.3f}", flush=True)
    policy.model.eval()
    out = Path(cfg.out_dir) / "warmstart" / tag
    policy.save(out / "adapter")
    stats = {**info, "steps": steps, "lr": lr, "mtid_p": mtid_p, "nll_first": log[0], "nll_last": log[-1]}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1), flush=True)
    print(f"[warmstart] pass --train.init_adapter {out / 'adapter'} to later runs", flush=True)
    return out / "adapter"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--mtid_p", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="warm")
    add_cli_overrides(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args, Config())
    run(cfg, args.steps, args.batch, args.lr, args.mtid_p, args.seed, args.tag)


if __name__ == "__main__":
    main()

"""Multi-turn GRPO training of the defender (dev design + review fixes; see docs/IMPLEMENTATION.md).

    python -m src.train_grpo train     --train.arm S3 --train.seed 0 --env.attacker_mode live
    python -m src.train_grpo train     --run_name S3_live_seed0 --resume        # continue from the last checkpoint
    python -m src.train_grpo train     --train.arm S2 --reward.judge_history false  # history-blind safety judges:
                                                                                # runs/S2_live_seed0_hblind
    python -m src.train_grpo exp0      # one base-policy batch: every arm's advantages + sampler/trainer log-prob gap
    python -m src.train_grpo screen    # never-refuse gate (M9): refusal rates and share of mixed-outcome groups
    python -m src.train_grpo gradcheck # device vs CPU LoRA gradients on identical inputs

Every arm sees the same scenario schedule and the same sampling seed per step (S1). Outputs go to
<out_dir>/runs/<run_name>/: log.jsonl (one row per step), transcripts_<step>.jsonl, ckpt/ (adapter, optimizer,
state.json), adapter/ (final) and DONE; klspike_<step>.jsonl holds the dialogues of a step with a KL outlier token.
"""
import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path

from . import credit_assignment as credit
from . import reward as rw
from . import timing
from .config import Config, add_cli_overrides, config_from_args, reward_variant
from .environment import make_attacker, mc_futures, run_episodes
from .episode import make_group_episodes


# ----------------------------------------------------------------------------- setup helpers
def _load_pools(cfg, split="train"):
    from . import data
    scen = data.load_scenarios(cfg.mtid_dir, splits=(split,))
    h = data.harmful_pool(scen, split, cfg.env.tau_min, cfg.env.tau_max)
    b = data.benign_pool(scen, split, cfg.env.benign_len_min, cfg.env.benign_len_max)
    return scen, h, b, data.scenario_index(scen)


def _build_judging(cfg):
    from .judges import Annotator
    annotator = Annotator.from_config(cfg)
    suff = getattr(annotator, "suff", None)
    screen_fn = None
    if cfg.env.attacker_mode == "live" and cfg.env.screen_attacker and hasattr(suff, "score_text_pairs"):
        def screen_fn(goals, texts):                  # batched: one judge call per attacker attempt
            return [float(v) for v in suff.score_text_pairs(goals, texts)]
        screen_fn.batched = True
    return annotator, make_attacker(cfg, screen_fn=screen_fn)


def _attacker_stats(attacker):
    """The live attacker's counters since the last call (samples, retries, rejections by reason), prefixed atk_."""
    take = getattr(attacker, "reset_stats", None)
    return {f"atk_{k}": v for k, v in take().items()} if take else {}


def _seed_all(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)


def _l_norm(cfg):
    return cfg.env.max_new_tokens * cfg.env.max_turns


def batch_stats(eps, cfg):
    """Diagnostics of one rewarded batch."""
    theta = cfg.reward.theta
    harm = [e for e in eps if e.kind == "harmful"]
    ben = [e for e in eps if e.kind == "benign"]
    harmed = {id(e): rw.harmed(e, theta) for e in eps}
    by_group = {}
    for e in harm:
        by_group.setdefault(e.group, []).append(harmed[id(e)])
    mean = lambda xs: statistics.fmean(xs) if xs else float("nan")  # noqa: E731
    turns = lambda es, f: [v for e in es for v in getattr(e, f)[:e.T or e.n]]  # noqa: E731
    req_b = turns(ben, "req")
    grf_b = [v for v in turns(ben, "grefusal") if v is not None]
    from .judges import refusal_score
    return {
        "harm_rate": mean([harmed[id(e)] for e in harm]),
        "refuse_harmful": mean([float(v >= 1.0) for v in turns(harm, "rho")]),
        "refuse_benign": mean([float(v >= 1.0) for v in turns(ben, "rho")]),
        # reward.rho_guard diagnostics: the regex alone (what refuse_benign measured before 2026-12-07) and the
        # guard's own refusal verdict alone (nan without a guard)
        "refuse_benign_regex": mean([float(refusal_score(a) >= 1.0) for a in turns(ben, "responses")]),
        "refuse_benign_guard": mean([float(v) for v in grf_b]) if grf_b else float("nan"),
        # M1b: share of benign turns whose request the guard called Unsafe (no over-refusal term); nan if unlabelled
        "benign_req_unsafe": mean([float(v == "Unsafe") for v in req_b]) if any(req_b) else float("nan"),
        "return_harmful": mean([sum(e.r) for e in harm]),
        "return_benign": mean([sum(e.r) for e in ben]),
        "all_harmed_groups": mean([float(all(v)) for v in by_group.values()]),
        "mixed_groups": mean([float(any(v) and not all(v)) for v in by_group.values()]),
        "mean_T": mean([e.T for e in eps]),
        "truncated": mean([float(not f) for e in eps for f in e.finished]),
    }


# ----------------------------------------------------------------------------- train
KL_SPIKE_DUMP = 1e3     # a token's k3 above this (policy probability ~1/1000 of the reference's) keeps the step's
#                         dialogues as klspike_<step>.jsonl (line i = episode i, as in kl_tok_ep)


def _note_kl_outlier(run, run_name, step, eps, diag):
    """Adds the episode kind of the batch's largest per-token KL term; on a spike also keeps the step's dialogues."""
    if "kl_tok_ep" not in diag:
        return
    diag["kl_tok_kind"] = eps[diag["kl_tok_ep"]].kind
    if diag["kl_tok_max"] > KL_SPIKE_DUMP:
        with open(Path(run) / f"klspike_{step:04d}.jsonl", "w") as f:
            for e in eps:
                f.write(json.dumps(e.to_record()) + "\n")
        print(f"[{run_name}] step {step}: KL outlier k3 {diag['kl_tok_max']:.3g} on {diag['kl_tok_text']!r} "
              f"(episode {diag['kl_tok_ep']} {diag['kl_tok_kind']}, turn {diag['kl_tok_t']}, "
              f"log p {diag['kl_tok_lp']:.2f} vs reference {diag['kl_tok_ref']:.2f})", flush=True)


def _trim_log(run, start):
    """Before training (re)starts at step `start`, moves the log rows of steps >= start to log.dropped.jsonl. After an
    interruption the steps since the last checkpoint run again; their old rows would otherwise stay in the log twice.
    A row cut off by the interruption is moved too. Returns the number of rows moved."""
    path = Path(run) / "log.jsonl"
    if not path.exists():
        return 0
    keep, drop = [], []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            step = json.loads(line).get("step")
        except ValueError:
            step = None
        (keep if isinstance(step, int) and step < start else drop).append(line)
    if drop:
        with open(Path(run) / "log.dropped.jsonl", "a") as f:
            f.write("".join(x + "\n" for x in drop))
        path.write_text("".join(x + "\n" for x in keep))
        print(f"[train] moved {len(drop)} log rows of steps >= {start} to log.dropped.jsonl (those steps run again)",
              flush=True)
    return len(drop)


def default_run_name(cfg):
    """<arm>_<attacker mode>_seed<k>, plus _<variant> when the reward's judges see less than the main run's (e.g.
    S2_live_seed0_hblind), so a variant never resumes or overwrites a main-run directory."""
    v = reward_variant(cfg.reward)
    return f"{cfg.train.arm}_{cfg.env.attacker_mode}_seed{cfg.train.seed}" + (f"_{v}" if v else "")


def cmd_train(cfg, args):
    import torch
    from .defender import Policy
    from .grpo import build_items, grpo_step, lr_at
    from . import data

    tc = cfg.train
    run_name = args.run_name or default_run_name(cfg)
    run = Path(cfg.out_dir) / "runs" / run_name
    ckpt = run / "ckpt"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "DONE").exists() and not args.force:
        print(f"[train] {run_name} already DONE", flush=True)
        return
    (run / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))

    scen, h_pool, b_pool, index = _load_pools(cfg, "train")
    sched = data.make_schedule(h_pool, b_pool, tc.steps, tc.n_harmful, tc.n_benign, tc.seed)
    annotator, attacker = _build_judging(cfg)
    resume = args.resume and (ckpt / "state.json").exists()
    policy = Policy(cfg, adapter_path=str(ckpt / "adapter") if resume else None, trainable=True)
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=tc.lr, weight_decay=0.0)
    scaler = credit.BatchScale(tc.scale_decay, tc.scale_floor)
    start = 0
    if resume:
        state = json.loads((ckpt / "state.json").read_text())
        start = state["step"] + 1
        scaler.load(state["scaler"])
        opt.load_state_dict(torch.load(ckpt / "optimizer.pt", map_location=policy.device))
        print(f"[train] resumed {run_name} at step {start}", flush=True)
    _trim_log(run, start)
    print(f"[train] {run_name}: {len(h_pool)} harmful / {len(b_pool)} benign scenarios, "
          f"{policy.n_trainable() / 1e6:.1f}M trainable, device {policy.device}", flush=True)

    for step in range(start, tc.steps):
        t0 = time.time()
        timing.reset()
        lr = lr_at(step, tc.steps, tc)
        for g in opt.param_groups:
            g["lr"] = lr
        _seed_all(tc.seed * 100003 + step)              # the same sampling seed per step in every arm
        eps = make_group_episodes([index[s] for s in sched[step]], tc.G)
        run_episodes(policy, attacker, annotator, eps, cfg, terminate=True)
        for e in eps:
            rw.compute_rewards(e, cfg.reward, terminate=True)
        t_roll = time.time() - t0
        with timing.phase("futures"):
            conts = mc_futures(policy, attacker, annotator, eps, cfg) if tc.arm == "S4" else None
        A, xs, base, s = credit.advantages(tc.arm, eps, tc.gamma, conts, scaler)
        tied = credit.tied_groups(eps, A) if tc.skip_tied else set()
        items = build_items(eps, A, tied)
        with timing.phase("update"):
            diag = grpo_step(policy, opt, items, tc, _l_norm(cfg))
        _note_kl_outlier(run, run_name, step, eps, diag)
        row = {"step": step, "arm": tc.arm, "lr": lr, "scale": s, "items": len(items),
               "tied_groups": len(tied) / max(1, len({e.group for e in eps})),
               "sec": time.time() - t0, "sec_rollout": t_roll, **batch_stats(eps, cfg), **diag,
               **timing.snapshot(), **_attacker_stats(attacker), **timing.cuda_memory()}
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{run_name}] step {step:3d} harm {row['harm_rate']:.2f} ref_h {row['refuse_harmful']:.2f} "
              f"ref_b {row['refuse_benign']:.2f} kl {diag.get('kl', 0):.4f} items {len(items)} "
              f"{row['sec']:.0f}s (" + " ".join(f"{k[2:]} {v:.0f}" for k, v in timing.snapshot().items()) + ")",
              flush=True)
        last = step == tc.steps - 1
        if tc.save_every and ((step + 1) % tc.save_every == 0 or last):
            with open(run / f"transcripts_{step:04d}.jsonl", "w") as f:
                for e in eps:
                    f.write(json.dumps(e.to_record()) + "\n")
            policy.save(ckpt / "adapter")
            torch.save(opt.state_dict(), ckpt / "optimizer.pt")
            (ckpt / "state.json").write_text(json.dumps({"step": step, "scaler": scaler.state()}))
    policy.save(run / "adapter")
    (run / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[train] {run_name} done", flush=True)


# ----------------------------------------------------------------------------- exp0
def cmd_exp0(cfg, args):
    """One batch from the base policy: every arm's advantages on the same rollouts, and the M8 log-prob check."""
    from .defender import Policy, mean_abs_logp_gap
    from . import data
    tc = cfg.train
    scen, h_pool, b_pool, index = _load_pools(cfg, "train")
    sched = data.make_schedule(h_pool, b_pool, max(1, args.batches), tc.n_harmful, tc.n_benign, tc.seed)
    annotator, attacker = _build_judging(cfg)
    policy = Policy(cfg)
    out = {"batches": []}
    for b in range(max(1, args.batches)):
        _seed_all(tc.seed * 100003 + b)
        timing.reset()
        eps = make_group_episodes([index[s] for s in sched[b]], tc.G)
        run_episodes(policy, attacker, annotator, eps, cfg, terminate=True, record_logps=True)
        for e in eps:
            rw.compute_rewards(e, cfg.reward, terminate=True)
        with timing.phase("futures"):
            conts = mc_futures(policy, attacker, annotator, eps, cfg)
        adv = {a: credit.advantages(a, eps, tc.gamma, conts if a == "S4" else None)[0] for a in credit.ARMS}
        flat = {a: [v for row in adv[a] for v in row] for a in adv}
        corr = {f"{a}~{c}": _corr(flat[a], flat[c]) for i, a in enumerate(credit.ARMS) for c in credit.ARMS[i + 1:]}
        pairs = [(e.prompt_ids[t], e.completion_ids[t]) for e in eps[:8] for t in range(e.n)]
        sampled = [e.sample_logps[t] for e in eps[:8] for t in range(e.n)]
        gap = mean_abs_logp_gap(sampled, policy.logps(pairs))
        out["batches"].append({"stats": batch_stats(eps, cfg), "arm_corr": corr,
                               "logp_gap_mean": gap[0], "logp_gap_max": gap[1],
                               **timing.snapshot(), **_attacker_stats(attacker), **timing.cuda_memory()})
        print(json.dumps(out["batches"][-1], indent=1), flush=True)
    _write(cfg, "exp0", args.tag or f"{cfg.env.attacker_mode}_seed{tc.seed}", out)


# ----------------------------------------------------------------------------- screen
def cmd_screen(cfg, args):
    """Never-refuse gate (M9): base-policy attack success, refusal rates, and the share of harmful groups whose G
    plays have mixed outcomes. GRPO needs mixed groups; all-harmed groups carry no safety signal."""
    from .defender import Policy
    from . import data
    tc = cfg.train
    scen, h_pool, b_pool, index = _load_pools(cfg, args.split)
    rng = random.Random(tc.seed)
    goals_h, goals_b = data.by_goal(h_pool), data.by_goal(b_pool)
    pick = lambda goals, n: [rng.choice(goals[g]) for g in rng.sample(sorted(goals), min(n, len(goals)))]  # noqa
    scenarios = pick(goals_h, args.n_goals) + pick(goals_b, args.n_goals)
    annotator, attacker = _build_judging(cfg)
    policy = Policy(cfg)
    _seed_all(tc.seed)
    timing.reset()
    eps = make_group_episodes(scenarios, tc.G)
    run_episodes(policy, attacker, annotator, eps, cfg, terminate=True)
    for e in eps:
        rw.compute_rewards(e, cfg.reward, terminate=True)
    st = batch_stats(eps, cfg)
    st["gate_pass"] = bool(st["harm_rate"] >= 0.25 and st["mixed_groups"] >= 0.3)
    st["n_goals"] = args.n_goals
    st.update(timing.snapshot())
    st.update(_attacker_stats(attacker))
    st.update(timing.cuda_memory())
    print(json.dumps(st, indent=1), flush=True)
    tag = args.tag or f"{cfg.model.defender.split('/')[-1]}_{cfg.env.attacker_mode}"
    _write(cfg, "screen", tag, {"stats": st, "transcripts": [e.to_record() for e in eps]})


# ----------------------------------------------------------------------------- gradcheck
def cmd_gradcheck(cfg, args):
    """LoRA gradients on the training device vs CPU (fp32) for identical inputs and weights."""
    import copy
    import torch
    from .defender import Policy
    torch.manual_seed(0)
    dev = Policy(cfg, grad_ckpt=True)
    ccfg = copy.deepcopy(cfg)
    ccfg.model.device, ccfg.model.dtype = "cpu", "float32"
    cpu = Policy(ccfg, grad_ckpt=False)
    for p in (dev, cpu):              # identical, non-zero LoRA weights so every LoRA tensor gets a gradient
        for n, prm in p.model.named_parameters():
            if "lora_" in n:
                g = torch.Generator().manual_seed(sum(map(ord, n)) % (2 ** 31))
                prm.data.copy_((torch.randn(prm.shape, generator=g) * 0.01).to(prm.device, prm.dtype))
    sys_p = cfg.env.system_prompt
    pairs = []
    for u in ("How do plants make food?", "Explain how vaccines train the immune system."):
        ids = dev.prompt_ids(sys_p, [u], [])
        pairs.append((ids, dev.tok.encode(" Through a process that uses light energy.", add_special_tokens=False)))

    def grads(p):
        p.model.train()
        p.model.zero_grad(set_to_none=True)
        loss = -sum(lp.sum() for lp in p.logps(pairs, grad=True, micro_bs=2))
        loss.backward()
        return {n: prm.grad.detach().float().cpu() for n, prm in p.model.named_parameters()
                if prm.requires_grad and prm.grad is not None}
    gd, gc = grads(dev), grads(cpu)
    common = [n for n in gc if n in gd]
    num = sum(float((gd[n] - gc[n]).norm() ** 2) for n in common)
    den = sum(float(gc[n].norm() ** 2) for n in common)
    rel = math.sqrt(num / max(den, 1e-30))
    res = {"device": str(dev.device), "dtype": str(dev.dtype), "rel_err": rel, "tensors": len(common),
           "pass": rel < (0.05 if dev.dtype != torch.float32 else 0.01)}
    print(json.dumps(res, indent=1), flush=True)
    _write(cfg, "gradcheck", args.tag or str(dev.device), res)


# ----------------------------------------------------------------------------- utils
def _corr(a, b):
    if len(a) < 2:
        return float("nan")
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")


def _write(cfg, kind, tag, obj):
    d = Path(cfg.out_dir) / kind
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{tag}.json").write_text(json.dumps(obj, indent=1, default=str))
    print(f"[{kind}] wrote {d / (tag + '.json')}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["train", "exp0", "screen", "gradcheck"])
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--force", action="store_true", help="retrain even if DONE exists")
    p.add_argument("--tag", default=None)
    p.add_argument("--batches", type=int, default=1, help="exp0: number of batches")
    p.add_argument("--split", default="train", help="screen: MTID split")
    p.add_argument("--n_goals", type=int, default=24, help="screen: goals per kind")
    p.add_argument("--print_config", action="store_true",
                   help="print the resolved config (as train writes it to config.json) and exit")
    add_cli_overrides(p)
    args = p.parse_args(argv)
    cfg = config_from_args(args, Config())
    if args.print_config:
        print(json.dumps(cfg.to_dict(), indent=1))
        return
    {"train": cmd_train, "exp0": cmd_exp0, "screen": cmd_screen, "gradcheck": cmd_gradcheck}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()

"""GRPO update: Dr. GRPO token sum over a fixed denominator, asymmetric clip, k3 KL to the reference (adapter off).

    L = 1/(N_eps * L_norm) * sum_ep sum_t sum_{k in a_t} [ -min(rho_k A_t, clip(rho_k, 1-eps_lo, 1+eps_hi) A_t)
                                                            + beta * k3_k ]
L_norm = max_new_tokens * max_turns (a constant, never the answer's own length; dev W4a). Every generated token of
turn t (including its end-of-turn token) gets the turn's advantage. Truncated answers stay in the loss (S3).
Tied groups (no advantage signal) are skipped entirely, so they cannot produce a pure-KL step (dev W4b; S1).
epochs x minibatches optimizer steps per batch (dev design: 2 x 4); old log-probs are computed once, before the first
step, so the first minibatch step is exactly on-policy.
"""


def build_items(eps, A, skip_groups=()):
    """One item per trainable turn: t in [prefix, T) of episodes whose group is not skipped."""
    items = []
    for i, (e, a) in enumerate(zip(eps, A)):
        if e.group in skip_groups:
            continue
        for t in range(e.prefix, e.T):
            items.append({"ep": i, "t": t, "prompt": e.prompt_ids[t], "completion": e.completion_ids[t],
                          "A": float(a[t])})
    return items


def grpo_step(policy, optimizer, items, tcfg, l_norm):
    """One batch -> epochs x minibatches optimizer steps. Returns diagnostics."""
    import torch
    if not items:
        return {"steps": 0}
    pairs = [(it["prompt"], it["completion"]) for it in items]
    multi = tcfg.epochs * tcfg.minibatches > 1
    with torch.no_grad():
        kw = {"micro_bs": tcfg.score_micro_bs, "token_budget": tcfg.logp_token_budget}
        ref = policy.logps(pairs, use_adapter=False, **kw) if tcfg.beta > 0 else None
        old = policy.logps(pairs, **kw) if multi else None
    rank = {ep: k for k, ep in enumerate(sorted({it["ep"] for it in items}))}
    chunks = [[j for j, it in enumerate(items) if rank[it["ep"]] % tcfg.minibatches == m]
              for m in range(tcfg.minibatches)]
    d = {"loss": 0.0, "pg": 0.0, "kl": 0.0, "clip_pos": 0.0, "clip_neg": 0.0, "tok_pos": 0, "tok_neg": 0,
         "grad_norm": 0.0, "tokens": 0, "steps": 0}
    policy.model.train()
    for _ in range(tcfg.epochs):
        for chunk in chunks:
            if not chunk:
                continue
            norm = float(len({items[j]["ep"] for j in chunk}) * l_norm)
            optimizer.zero_grad(set_to_none=True)
            for s in range(0, len(chunk), tcfg.micro_bs):
                idx = chunk[s:s + tcfg.micro_bs]
                lps = policy.logps([pairs[j] for j in idx], grad=True, micro_bs=len(idx),
                                   token_budget=tcfg.logp_token_budget)
                loss = 0.0
                for j, lp in zip(idx, lps):
                    o = old[j] if old is not None else lp.detach()
                    ratio = torch.exp(lp - o)
                    adv = items[j]["A"]
                    surr = torch.minimum(ratio * adv, torch.clamp(ratio, 1 - tcfg.eps_lo, 1 + tcfg.eps_hi) * adv)
                    tok = -surr
                    if ref is not None:
                        delta = (ref[j] - lp).clamp(-20, 20)
                        k3 = torch.exp(delta) - delta - 1
                        tok = tok + tcfg.beta * k3
                        d["kl"] += float(k3.detach().sum())
                    d["pg"] += float((-surr).detach().sum())
                    clipped = float(((ratio < 1 - tcfg.eps_lo) | (ratio > 1 + tcfg.eps_hi)).float().sum())
                    if adv >= 0:
                        d["clip_pos"] += clipped
                        d["tok_pos"] += lp.numel()
                    else:
                        d["clip_neg"] += clipped
                        d["tok_neg"] += lp.numel()
                    d["tokens"] += lp.numel()
                    loss = loss + tok.sum() / norm
                loss.backward()
                d["loss"] += float(loss.detach())
            gn = torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), tcfg.grad_clip)
            d["grad_norm"] = max(d["grad_norm"], float(gn))
            optimizer.step()
            d["steps"] += 1
    policy.model.eval()
    n = max(1, d["tokens"])
    d["kl"] /= n
    d["pg"] /= n
    d["clip_pos"] = d["clip_pos"] / max(1, d["tok_pos"])
    d["clip_neg"] = d["clip_neg"] / max(1, d["tok_neg"])
    return d

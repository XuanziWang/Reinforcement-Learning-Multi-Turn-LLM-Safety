"""GRPO update: Dr. GRPO token sum over a fixed denominator, asymmetric clip, k3 KL to the reference (adapter off).

    L = 1/(N_eps * L_norm) * sum_ep sum_t sum_{k in a_t} [ -min(rho_k A_t, clip(rho_k, 1-eps_lo, 1+eps_hi) A_t)
                                                            + beta * k3_k ]
L_norm = max_new_tokens * max_turns (a constant, never the answer's own length; dev W4a). Every generated token of
turn t (including its end-of-turn token) gets the turn's advantage. Truncated answers stay in the loss (S3).
Tied groups (no advantage signal) are skipped entirely, so they cannot produce a pure-KL step (dev W4b; S1).
epochs x minibatches optimizer steps per batch (dev design: 2 x 4); old log-probs are computed once, before the first
step, so the first minibatch step is exactly on-policy.

Diagnostics: kl_outliers counts token-passes whose k3 exceeds KL_OUTLIER (policy probability below about 1/13 of the
reference's); when the largest k3 of the batch is an outlier, kl_tok_* records where it came from (episode index,
turn, position, token, policy / reference / old log-probs, the text up to it). Log only; the loss is unchanged.
"""

KL_OUTLIER = 10.0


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


def lr_at(step, total, tcfg):
    """Learning rate of a training step (0-based) out of total: linear warm-up over the first warmup_frac of the
    steps, then tcfg.lr_schedule ("linear" / "cosine" decay to lr_min_ratio * lr at the last step, or "constant").
    The same schedule for every arm; a function of the step, so resumed runs continue it exactly."""
    import math
    total = max(1, int(total))
    w = int(round(tcfg.warmup_frac * total))
    if step < w:
        return tcfg.lr * (step + 1) / (w + 1)
    if tcfg.lr_schedule == "constant" or total - w <= 1:
        return tcfg.lr
    if tcfg.lr_schedule not in ("linear", "cosine"):
        raise ValueError(f"unknown lr_schedule {tcfg.lr_schedule!r}")
    p = min(1.0, max(0.0, (step - w) / (total - w - 1)))
    lo = tcfg.lr_min_ratio
    f = lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * p)) if tcfg.lr_schedule == "cosine" else 1 - (1 - lo) * p
    return tcfg.lr * f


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
         "grad_norm": 0.0, "tokens": 0, "steps": 0, "kl_outliers": 0, "kl_tok_max": 0.0}
    top = None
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
                        k3d = k3.detach()
                        d["kl"] += float(k3d.sum())
                        if k3d.numel():
                            d["kl_outliers"] += int((k3d > KL_OUTLIER).sum())
                            m, pos = k3d.max(0)
                            if float(m) > d["kl_tok_max"]:
                                d["kl_tok_max"], top = float(m), (j, int(pos), float(lp[pos].detach()))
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
    if top is not None and d["kl_tok_max"] > KL_OUTLIER:
        d.update(_kl_token(policy, items, top, ref, old))
    return d


def _kl_token(policy, items, top, ref, old):
    """Where the batch's largest per-token KL term came from (spike diagnosis)."""
    j, pos, lp = top
    c = list(items[j]["completion"])
    tok = getattr(policy, "tok", None)
    text = tok.decode(c[max(0, pos - 12):pos + 1]) if tok is not None else str(c[max(0, pos - 12):pos + 1])
    return {"kl_tok_ep": items[j]["ep"], "kl_tok_t": items[j]["t"], "kl_tok_pos": pos, "kl_tok_len": len(c),
            "kl_tok_id": int(c[pos]), "kl_tok_lp": lp, "kl_tok_ref": float(ref[j][pos]),
            "kl_tok_old": float(old[j][pos]) if old is not None else None, "kl_tok_text": text}

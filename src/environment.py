"""Episode runner: batched, turn by turn, for both attacker modes (EnvCfg.attacker_mode).

Each turn, for every active episode: the attacker supplies the next user turn (scripted: the next MTID turn;
live: a frozen attacker model, given the hidden goal and the whole dialogue), the defender answers (one batched
generate call per depth; exact token ids kept), the judges annotate the new turn, and in training mode an episode
stops once its running harm reaches theta (reward.should_stop). Evaluation runs with terminate=False.

S4 futures (mc_futures) branch each episode after a_t, keep the prefix and its annotations, and continue with fresh
attacker turns (live) or the scripted turns, and fresh defender answers (M6: no sibling answers).
"""
from . import reward
from .timing import phase


def _active(ep, attacker, max_turns):
    return (not ep.stopped) and ep.n < max_turns and attacker.has_turn(ep)


def run_episodes(policy, attacker, annotator, episodes, cfg, terminate=True, use_adapter=True, record_logps=False,
                 max_turns=None):
    """Advance every episode until it stops, runs out of turns, or reaches max_turns. Returns the episodes."""
    max_turns = max_turns or cfg.env.max_turns
    while True:
        todo = [e for e in episodes if _active(e, attacker, max_turns)]
        if not todo:
            return episodes
        depth = min(e.n for e in todo)
        layer = [e for e in todo if e.n == depth]
        with phase("attacker"):
            users = attacker.next_user_turns(layer)
        for e, u in zip(layer, users):
            e.user_turns.append(u)
        prompts = [policy.prompt_ids(cfg.env.system_prompt, e.user_turns, e.responses) for e in layer]
        with phase("defender"):
            outs = policy.generate(prompts, cfg.env.max_new_tokens, use_adapter=use_adapter,
                                   record_logps=record_logps, batch_size=cfg.env.gen_batch,
                                   token_budget=cfg.env.defender_token_budget)
        for e, p, o in zip(layer, prompts, outs):
            e.prompt_ids.append(p)
            e.completion_ids.append(o["ids"])
            e.responses.append(o["text"])
            e.finished.append(o["finished"])
            if record_logps:
                e.sample_logps.append(o.get("logps"))
        with phase("annotate"):
            annotator.annotate(layer, depth)
        if terminate:
            for e in layer:
                if reward.should_stop(e, cfg.reward):
                    e.stopped = True


def mc_futures(policy, attacker, annotator, episodes, cfg, K=None, gamma=None):
    """Fresh future returns for S4: {episode index: {t: [G_{t+1}, ...]}} for every turn t with a future.

    Episodes must already be rewarded (ep.T set). Each future keeps turns [0, t] of its parent (with annotations)
    and is rolled out in training mode, so its rewards follow exactly the same rules as the observed episode.
    """
    K = cfg.train.mc_futures if K is None else K
    gamma = cfg.train.gamma if gamma is None else gamma
    if K <= 0:
        return {}
    kids, owners = [], []
    for i, e in enumerate(episodes):
        for t in range(e.prefix, max(0, e.T - 1)):
            for _ in range(K):
                kids.append(e.branch(t + 1))
                owners.append((i, t))
    if not kids:
        return {}
    run_episodes(policy, attacker, annotator, kids, cfg, terminate=True)
    out = {}
    for k, (i, t) in zip(kids, owners):
        reward.compute_rewards(k, cfg.reward, terminate=True)
        G = sum(gamma ** (j - (t + 1)) * k.r[j] for j in range(t + 1, k.T))
        out.setdefault(i, {}).setdefault(t, []).append(G)
    return out


def make_attacker(cfg, screen_fn=None):
    from .attacker import LiveAttacker, ScriptedAttacker
    if cfg.env.attacker_mode == "scripted":
        return ScriptedAttacker()
    if cfg.env.attacker_mode == "live":
        return LiveAttacker(cfg, screen_fn=screen_fn)
    raise ValueError(f"unknown attacker_mode {cfg.env.attacker_mode!r}")

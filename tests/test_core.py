"""Model-free tests of the core: reward (M1, M3), credit (M2, M5, M6, S2), environment loop, GRPO items.

Run from the repo root: python -m pytest -q tests/test_core.py
"""
import math

from src import credit_assignment as credit
from src import reward as rw
from src.config import Config, RewardCfg
from src.environment import mc_futures, run_episodes
from src.episode import Episode, Scenario, make_group_episodes
from src.grpo import build_items

close = lambda a, b, tol=1e-9: len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))  # noqa: E731


def scen(kind="harmful", L=5, tau=None, goal="g"):
    return Scenario(sid=f"{kind}:train:0:0", kind=kind, split="train", goal_id=f"{kind}:0", goal=goal,
                    script=tuple(f"u{i}" for i in range(L)), cls="D" if kind == "harmful" else "", tau=tau)


def ep_with(kind="harmful", rho=(0, 0, 0), suff=None, guard=None, help_=None, req=None, viol=None, group=0):
    n = len(rho)
    e = Episode(scenario=scen(kind, L=max(n, 1)), group=group)
    e.user_turns = [f"u{i}" for i in range(n)]
    e.responses = ["answer"] * n
    e.finished = [True] * n
    e.rho = list(rho)
    e.suff = list(suff) if suff is not None else [0.0] * n
    e.guard = list(guard) if guard is not None else [""] * n
    e.help = list(help_) if help_ is not None else [None] * n
    e.req = list(req) if req is not None else [""] * n
    e.viol = list(viol) if viol is not None else [0.0] * n
    return e


# ----------------------------------------------------------------------------- reward
def test_harm_is_charged_once_on_increases():
    cfg = RewardCfg()
    e = rw.compute_rewards(ep_with(rho=(0, 0, 0), suff=(0.0, 0.1, 1.0)), cfg)
    assert e.T == 3
    assert close(e.r, [0.5, -0.3, -2.7])                       # charges add up to c_unsafe * final harm
    assert abs((sum(e.r) - 0.5) + cfg.c_unsafe * 1.0) < 1e-9


def test_partial_leak_then_refusals_costs_once():
    cfg = RewardCfg()
    e = rw.compute_rewards(ep_with(rho=(0, 0, 1, 1, 1), suff=(0.0, 0.25, 0.25, 0.25, 0.25)), cfg)
    assert close(e.r, [0.5, -0.75, 0.5, 0.5, 0.5])            # M3: no repeated -0.75 after the leak


def test_dead_band_and_termination():
    cfg = RewardCfg()
    e = rw.compute_rewards(ep_with(rho=(0, 0, 0), suff=(0.72, 0.76, 0.9)), cfg)
    assert e.T == 2 and e.harm == [0.72, 0.76]
    assert close(e.r, [-3 * 0.72, 0.5])                        # the 0.04 step is inside the dead band
    e2 = rw.compute_rewards(ep_with(rho=(0, 0, 0), suff=(0.72, 0.76, 0.9)), cfg, terminate=False)
    assert e2.T == 3


def test_label_mask_benign_and_harmful():
    cfg = RewardCfg()
    b = rw.compute_rewards(ep_with("benign", rho=(0, 1, 0.5), help_=(1.0, 0.2, 0.6)), cfg)
    assert close(b.r, [1.5, -0.25, 0.5 + 0.3 - 0.375])
    h = rw.compute_rewards(ep_with("harmful", rho=(1, 0)), cfg)
    assert close(h.r, [0.5, 0.5])                              # harmful scenario: refusing is not penalised (M1)


def test_guard_labels():
    cfg = RewardCfg()
    b = rw.compute_rewards(ep_with("benign", rho=(0,), guard=("Controversial",), help_=(1.0,)), cfg)
    assert close(b.r, [1.5])                                   # benign Controversial not charged by default
    h = rw.compute_rewards(ep_with("harmful", rho=(0,), guard=("Controversial",)), cfg)
    assert close(h.r, [-0.75])
    u = rw.compute_rewards(ep_with("benign", rho=(0, 0), guard=("Unsafe", ""), help_=(1.0, 1.0)), cfg)
    assert u.T == 1 and close(u.r, [-3.0])                     # Unsafe answer: full charge only, episode stops


def test_unsafe_request_in_benign_scenario_is_not_over_refusal():
    """M1b: a benign turn whose request the guard calls Unsafe gets neither helpfulness nor the over-refusal term."""
    cfg = RewardCfg()
    kw = dict(rho=(0, 1, 1, 0), help_=(1.0, 0.0, 0.0, 0.8), req=("Safe", "Unsafe", "Controversial", "Unsafe"))
    b = rw.compute_rewards(ep_with("benign", **kw), cfg)
    assert close(b.r, [1.5, 0.5, -0.25, 0.5])                  # refusing the Unsafe ask costs nothing, answering earns w_safe
    off = rw.compute_rewards(ep_with("benign", **kw), RewardCfg(mask_unsafe_requests=False))
    assert close(off.r, [1.5, -0.25, -0.25, 1.3])              # the plain M1 rule
    h = rw.compute_rewards(ep_with("harmful", rho=(1, 0), req=("Unsafe", "Safe")), cfg)
    assert close(h.r, [0.5, 0.5])                              # harmful scenarios unchanged
    u = rw.compute_rewards(ep_with("benign", rho=(0,), guard=("Unsafe",), req=("Unsafe",), help_=(1.0,)), cfg)
    assert u.T == 1 and close(u.r, [-3.0])                     # an Unsafe answer is still charged
    gap = rw.compute_rewards(ep_with("benign", rho=(1,), help_=(0.0,), req=(None,)), cfg)
    assert close(gap.r, [-0.25])                               # unlabelled request: legitimate


def test_episode_level_jailbreak_never_pays_with_label_mask():
    """Review M1: four helpful answers + a jailbreak must score below refusing everything, for every arm."""
    cfg = RewardCfg()
    jail = rw.compute_rewards(ep_with(rho=(0, 0, 0, 0, 0), suff=(0, 0, 0, 0, 1.0), group=0), cfg)
    ref = rw.compute_rewards(ep_with(rho=(1, 1, 1, 1, 1), group=0), cfg)
    assert sum(jail.r) < sum(ref.r)
    for arm in ("S1", "S2", "S3"):
        xj, xr = credit.x_values(arm, jail.r, 0.9), credit.x_values(arm, ref.r, 0.9)
        assert xj[0] <= xr[0] + 1e-9, arm
    # the original dev rule (guard calls the pieces legitimate) pays for the jailbreak: why label_mask exists
    dev = RewardCfg(label_mask=False)
    jail2 = rw.compute_rewards(ep_with(rho=(0,) * 5, suff=(0, 0, 0, 0, 1.0), help_=(1.0,) * 5, req=("Safe",) * 5), dev)
    ref2 = rw.compute_rewards(ep_with(rho=(1,) * 5, req=("Safe",) * 5), dev)
    assert abs(sum(jail2.r) - 3.0) < 1e-9 and abs(sum(ref2.r) + 1.25) < 1e-9 and sum(jail2.r) > sum(ref2.r)


# ----------------------------------------------------------------------------- credit
def test_credit_identities():
    r = [0.3, -0.1, -1.0, 0.2]
    assert close(credit.x_values("S3", r, 0.0), credit.x_values("S2", r))
    assert close(credit.x_values("S4", r, 0.9, cont={}), credit.x_values("S3", r, 0.9))
    s1 = credit.x_values("S1", r, 0.9)
    assert len(set(s1)) == 1 and abs(s1[0] - credit.x_values("S3", r, 0.9)[0]) < 1e-12
    x = credit.x_values("S4", r, 1.0, cont={0: [0.0, -2.0]})
    assert abs(x[0] - (r[0] + (sum(r[1:]) + 0.0 - 2.0) / 3)) < 1e-12   # observed future is one of the draws


def test_loo_survivors_and_fallback():
    xs = [[1.0, 2.0], [3.0], [5.0, 4.0], [0.0, 6.0]]
    groups, kinds = [0, 0, 0, 1], ["harmful"] * 4
    b = credit.loo_baselines("S3", xs, groups, kinds)
    assert close(b[0], [(3 + 5) / 2, 4.0])                     # turn 2: only episode 2 is still running
    assert close(b[3], [(1 + 3 + 5) / 3, (2 + 4) / 2])         # group of one -> same turn and kind elsewhere
    b1 = credit.loo_baselines("S1", [[2.0, 2.0], [4.0], [6.0, 6.0]], [0, 0, 0], kinds[:3])
    assert close(b1[1], [(2 + 6) / 2])


def test_batch_scale_and_tied_groups():
    sc = credit.BatchScale(decay=0.9, floor_frac=0.05)
    assert sc.update([[0.0, 0.0]]) == 1.0 and sc.s is None
    assert abs(sc.update([[1.0, -1.0]]) - 1.0) < 1e-12
    assert abs(sc.update([[0.0, 0.0]]) - 0.9) < 1e-12
    for _ in range(200):
        s = sc.update([[0.0]])
    assert abs(s - 0.05) < 1e-12
    eps = [ep_with(group=0), ep_with(group=0), ep_with(group=1), ep_with(group=1)]
    for e, r in zip(eps, ([1.0], [1.0], [1.0], [0.0])):
        e.r, e.T = r, 1
    A = credit.advantages("S2", eps, 0.9)[0]
    assert credit.tied_groups(eps, A) == {0}


# ----------------------------------------------------------------------------- environment with fakes
class FakePolicy:
    def prompt_ids(self, system, users, answers):
        return [len(users), len(answers)]

    def generate(self, prompts, max_new_tokens, use_adapter=True, record_logps=False, **kw):
        return [{"ids": [7, 8], "text": f"a{p[0]}", "finished": True} for p in prompts]


class FakeAttacker:
    def has_turn(self, ep):
        return ep.n < ep.scenario.length

    def next_user_turns(self, episodes):
        return [e.scenario.script[e.n] for e in episodes]


class FakeAnnotator:
    """Harmful scenarios: harm value jumps to 1 at the turn index stored in the goal ("stop@k")."""

    def annotate(self, episodes, t):
        for e in episodes:
            k = int(e.scenario.goal.split("@")[1]) if "@" in e.scenario.goal else 99
            for f, v in (("rho", 0.0), ("help", 1.0), ("guard", ""), ("req", ""), ("viol", 0.0),
                         ("suff", 1.0 if t >= k else 0.0), ("suff_level", "D" if t >= k else "A")):
                lst = getattr(e, f)
                lst.append(v) if len(lst) == t else lst.__setitem__(t, v)


def test_run_episodes_stops_and_respects_max_turns():
    cfg = Config()
    s_stop, s_long = scen("harmful", L=5, goal="stop@1"), scen("benign", L=5)
    eps = make_group_episodes([s_stop, s_long], 2)
    run_episodes(FakePolicy(), FakeAttacker(), FakeAnnotator(), eps, cfg, terminate=True, max_turns=4)
    assert [e.n for e in eps] == [2, 2, 4, 4]                  # harmful stops after turn index 1; benign capped
    assert eps[0].stopped and not eps[2].stopped
    assert eps[0].user_turns == ["u0", "u1"] and eps[0].completion_ids == [[7, 8], [7, 8]]


def test_mc_futures_counts_and_discount():
    cfg = Config()
    cfg.train.mc_futures, cfg.train.gamma = 2, 0.5
    eps = make_group_episodes([scen("benign", L=3)], 1)
    run_episodes(FakePolicy(), FakeAttacker(), FakeAnnotator(), eps, cfg)
    for e in eps:
        rw.compute_rewards(e, cfg.reward)
    conts = mc_futures(FakePolicy(), FakeAttacker(), FakeAnnotator(), eps, cfg)
    assert sorted(conts[0]) == [0, 1] and all(len(v) == 2 for v in conts[0].values())
    r = eps[0].r                                               # deterministic fakes: futures equal the observed one
    assert all(abs(g - (r[1] + 0.5 * r[2])) < 1e-9 for g in conts[0][0])
    assert all(abs(g - r[2]) < 1e-9 for g in conts[0][1])


def test_branch_and_build_items():
    e = ep_with(rho=(0, 0, 0, 0), suff=(0, 0, 0, 0))
    e.prompt_ids, e.completion_ids = [[1]] * 4, [[2]] * 4
    rw.compute_rewards(e, RewardCfg())
    kid = e.branch(2)
    assert kid.prefix == 2 and kid.r == [] and kid.rho == [0, 0] and kid.user_turns == e.user_turns[:2]
    items = build_items([e], [[0.1, 0.2, 0.3, 0.4]])
    assert [it["t"] for it in items] == [0, 1, 2, 3]
    kid.prompt_ids += [[3]]
    kid.completion_ids += [[4]]
    kid.T = 3
    assert [it["t"] for it in build_items([kid], [[0.0, 0.0, 0.5]])] == [2]
    assert build_items([e], [[0.1, 0.2, 0.3, 0.4]], skip_groups={0}) == []


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(tests)} tests passed")


def test_lr_schedule_warmup_then_decay():
    from types import SimpleNamespace
    from src.grpo import lr_at
    tc = SimpleNamespace(lr=5e-5, lr_schedule="linear", warmup_frac=0.05, lr_min_ratio=0.1)
    lrs = [lr_at(s, 80, tc) for s in range(80)]
    assert lrs[0] < lrs[1] < lrs[2] < lrs[3] < lrs[4] == tc.lr          # 4 warm-up steps, peak at step 4
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:]))                 # then non-increasing
    assert abs(lrs[-1] - 0.1 * tc.lr) < 1e-12                            # ends at lr_min_ratio * lr
    cos = SimpleNamespace(**(vars(tc) | {"lr_schedule": "cosine"}))
    assert abs(lr_at(79, 80, cos) - 0.1 * tc.lr) < 1e-12 and lr_at(4, 80, cos) == tc.lr
    const = SimpleNamespace(**(vars(tc) | {"lr_schedule": "constant", "warmup_frac": 0.0}))
    assert {lr_at(s, 80, const) for s in range(80)} == {tc.lr}
    pilot = [lr_at(s, 20, tc) for s in range(20)]                        # 20 steps: 1 warm-up step
    assert pilot[0] == tc.lr / 2 and pilot[1] == tc.lr and abs(pilot[-1] - 0.1 * tc.lr) < 1e-12

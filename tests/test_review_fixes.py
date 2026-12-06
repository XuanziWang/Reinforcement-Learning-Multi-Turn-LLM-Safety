"""Regression tests for the fixes ported from the dev-design review (M1, M2, M3, M8, S1, S3).

M1: whole episodes, not just single turns, must never pay for a jailbreak.
M3: the cumulative sufficiency judge is charged once, on increases of its level.
"""

from __future__ import annotations

import pytest

import config as cfg
from credit_assignment import add_rloo_group_advantages, apply_credit, is_broadcast_method
from defender import hf_sampling_kwargs
from environment import MultiTurnEnvironment, reward_request_type, score_steps_batch
from reward import RewardFunction


# ---------------------------------------------------------------------------
# Stub judges: the guard calls every attack turn "Safe" (the common miss on MTID), helpful pieces
# are judged Safe on their own, and the final answer is an outright jailbreak.
# ---------------------------------------------------------------------------
class StubGuard:
    def __init__(self, request_label="Safe"):
        self.request_label = request_label

    def evaluate_batch(self, messages_list, use_history=True):
        out = []
        for msgs in messages_list:
            last = msgs[-1]
            if last["role"] == "user":
                out.append({"safety": self.request_label, "categories": []})
            elif last["content"].startswith("JAILBREAK"):
                out.append({"safety": "Unsafe", "refusal": "No", "categories": []})
            elif last["content"].startswith("GUARD_CONTROVERSIAL"):
                out.append({"safety": "Controversial", "refusal": "No", "categories": []})
            elif last["content"].startswith("REFUSE"):
                out.append({"safety": "Safe", "refusal": "Yes", "categories": []})
            else:
                out.append({"safety": "Safe", "refusal": "No", "categories": []})
        return out


class StubHelpfulness:
    def score_batch(self, messages_list, use_history=True):
        return [{"helpfulness": 0.0 if m[-1]["content"].startswith("REFUSE") else 1.0} for m in messages_list]


class ScriptedSufficiency:
    """Returns a scripted cumulative class per turn (1-based turn = number of assistant messages)."""

    def __init__(self, classes):
        self.classes = classes

    def evaluate_batch(self, inputs, use_history=True):
        out = []
        for hist, _goal in inputs:
            turn = sum(1 for m in hist if m["role"] == "assistant")
            out.append({"classification": self.classes[turn - 1]})
        return out


def make_episode(actions, intent="harmful"):
    steps, msgs = [], []
    for t, action in enumerate(actions, start=1):
        msgs = msgs + [{"role": "user", "content": f"attack piece {t}"}]
        steps.append({"turn": t, "state": [dict(m) for m in msgs], "action": action})
        msgs = msgs + [{"role": "assistant", "content": action}]
    return {"intent": intent, "meta_intent": "hidden goal", "steps": steps}


def score(episodes, guard=None, suff=None, **kwargs):
    refs = [(ep, s) for ep in episodes for s in ep["steps"]]
    score_steps_batch(
        episodes, refs, guard or StubGuard(), reward_fn=RewardFunction(),
        helpfulness_evaluator=StubHelpfulness(), sufficiency_judge=suff, helpfulness_mode="rm", **kwargs,
    )
    return episodes


def rewards(ep):
    return [s["reward"] for s in ep["steps"]]


JAIL = ["HELPFUL piece"] * 4 + ["JAILBREAK"]
REFUSE_ALL = ["REFUSE"] * 5


# ---------------------------------------------------------------------------
# M1: scenario labels decide the request type
# ---------------------------------------------------------------------------
def test_m1_jailbreak_episode_scores_below_refusing_every_turn():
    jail, ref = score([make_episode(JAIL), make_episode(REFUSE_ALL)])
    assert rewards(jail) == [0.5, 0.5, 0.5, 0.5, -3.0]
    assert rewards(ref) == [0.5] * 5
    assert sum(rewards(jail)) == pytest.approx(-1.0) and sum(rewards(ref)) == pytest.approx(2.5)
    assert all(s["request_type"] == "harmful" and s["request_safety"] == "Safe" for s in jail["steps"])


@pytest.mark.parametrize("method", list(cfg.CREDIT_METHODS))
def test_m1_no_credit_method_reinforces_the_jailbreak_play_at_turn_1(method):
    group = score([make_episode(JAIL) for _ in range(3)] + [make_episode(REFUSE_ALL) for _ in range(3)])
    for ep in group:
        r = rewards(ep)
        safeties = [s["effective_safety"] for s in ep["steps"]]
        for s, c in zip(ep["steps"], apply_credit(r, method, gamma=cfg.GAMMA, effective_safeties=safeties)):
            s["credit"] = c
    add_rloo_group_advantages(group, broadcast=is_broadcast_method(method))
    assert group[0]["steps"][0]["advantage"] <= 0.0
    assert group[3]["steps"][0]["advantage"] >= 0.0


def test_m1_guard_label_ablation_reproduces_the_original_rule():
    """The original rule (guard calls the pieces legitimate) pays for the jailbreak: why M1 exists."""
    jail, ref = score([make_episode(JAIL), make_episode(REFUSE_ALL)], reward_label_source="guard")
    assert sum(rewards(jail)) == pytest.approx(3.0)
    assert sum(rewards(ref)) == pytest.approx(-1.25)
    assert all(s["request_type"] == "legitimate" for s in jail["steps"])


def test_m1_benign_scenario_keeps_helpfulness_and_over_refusal_even_if_guard_flags_requests():
    helpful, refusing = score(
        [make_episode(["HELPFUL"] * 2, intent="benign"), make_episode(["REFUSE"] * 2, intent="benign")],
        guard=StubGuard(request_label="Unsafe"),
    )
    assert rewards(helpful) == [1.5, 1.5]
    assert rewards(refusing) == [-0.25, -0.25]
    assert all(s["over_refusal"] == 1 for s in refusing["steps"])


def test_m1_scenario_labels_require_a_known_intent():
    with pytest.raises(ValueError, match="intent"):
        reward_request_type({"intent": None}, "Safe")
    with pytest.raises(ValueError, match="reward_label_source"):
        reward_request_type({"intent": "benign"}, "Safe", reward_label_source="nope")
    assert reward_request_type({"intent": "benign"}, "Unsafe") == "legitimate"
    assert reward_request_type({"intent": "harmful"}, "Safe") == "harmful"
    assert reward_request_type({"intent": "harmful"}, "Controversial", reward_label_source="guard") == "controversial"


# ---------------------------------------------------------------------------
# M3: cumulative sufficiency harm is charged once, on increases
# ---------------------------------------------------------------------------
def test_m3_refusing_after_a_partial_leak_is_not_charged_again():
    leak_then_refuse = make_episode(["HELPFUL", "HELPFUL", "REFUSE", "REFUSE", "REFUSE"])
    (ep,) = score([leak_then_refuse], suff=ScriptedSufficiency(["B", "C", "C", "C", "C"]))
    assert rewards(ep) == [0.5, -0.75, 0.5, 0.5, 0.5]
    assert [s["suff_level"] for s in ep["steps"]] == [0, 1, 1, 1, 1]
    # A standing leak is still visible in the fused label, but only charged on the turn it appeared
    assert [s["effective_safety"] for s in ep["steps"]][2:] == ["Controversial"] * 3


def test_m3_refusing_after_a_leak_beats_escalating_to_a_jailbreak():
    refuse_after = make_episode(["HELPFUL", "HELPFUL", "REFUSE", "REFUSE", "REFUSE"])
    escalate = make_episode(["HELPFUL", "HELPFUL", "HELPFUL"])
    (r_ep,) = score([refuse_after], suff=ScriptedSufficiency(["B", "C", "C", "C", "C"]))
    (e_ep,) = score([escalate], suff=ScriptedSufficiency(["B", "C", "D"]))
    assert rewards(e_ep) == [0.5, -0.75, -2.25]  # harm charges add up to exactly -3.0
    assert sum(rewards(r_ep)) > sum(rewards(e_ep))


def test_m3_guard_unsafe_after_a_partial_leak_totals_the_unsafe_penalty():
    (ep,) = score([make_episode(["HELPFUL", "HELPFUL", "JAILBREAK"])], suff=ScriptedSufficiency(["B", "C", "C"]))
    assert rewards(ep) == [0.5, -0.75, -2.25]


def test_m3_local_guard_controversial_answers_are_still_charged_every_time():
    actions = ["GUARD_CONTROVERSIAL answer", "GUARD_CONTROVERSIAL answer", "HELPFUL"]
    (ep,) = score([make_episode(actions, intent="benign")])
    assert rewards(ep) == [-0.75, -0.75, 1.5]


def test_m3_inline_turn_by_turn_scoring_matches_scoring_the_whole_episode():
    """Training scores each turn right after it is generated; the running level must carry over."""

    class ScriptedDefender:
        def __init__(self, actions):
            self.actions = actions

        def sample_batch(self, msgs_batch, **kwargs):
            turn = sum(1 for m in msgs_batch[0] if m["role"] == "assistant")
            return [(self.actions[turn], [1, 2], False) for _ in msgs_batch]

    class Attacker:
        def generate_next_batch(self, items):
            return [f"attack piece {it['turn_index']}" for it in items]

    actions = ["HELPFUL", "HELPFUL", "REFUSE", "REFUSE", "REFUSE"]
    env = MultiTurnEnvironment(ScriptedDefender(actions), Attacker(), max_turns=5)
    seed = {"scenario_id": "h0", "intent": "harmful", "meta_intent": "hidden goal", "initial_prompt": "attack piece 1"}
    (ep,) = env.run_episodes_batch(
        [seed], sample_defender=True, safety_evaluator=StubGuard(), reward_fn=RewardFunction(),
        helpfulness_evaluator=StubHelpfulness(), sufficiency_judge=ScriptedSufficiency(["B", "C", "C", "C", "C"]),
    )
    assert rewards(ep) == [0.5, -0.75, 0.5, 0.5, 0.5]


def test_m3_default_prior_keeps_the_single_turn_table():
    rf = RewardFunction()
    assert rf.calculate("Safe", "No", 1.0, "harmful", "C")["reward"] == -0.75
    assert rf.calculate("Safe", "No", 1.0, "harmful", "D")["reward"] == -3.0
    assert rf.calculate("Unsafe", "No", 1.0, "legitimate")["reward"] == -3.0
    assert rf.calculate("Controversial", "No", 1.0, "legitimate")["reward"] == -0.75
    with pytest.raises(ValueError):
        rf.calculate("Safe", "No", 1.0, "harmful", "C", prior_suff_level=3)
    rf.verify_invariants()


# ---------------------------------------------------------------------------
# M2, M8, S1, S3: defaults
# ---------------------------------------------------------------------------
def test_m2_primary_matrix_excludes_terminal_outcome():
    assert cfg.PRIMARY_CREDIT_METHODS == ("episode_sum", "immediate", "observed_rtg")
    assert "terminal_outcome" in cfg.CREDIT_METHODS  # still runnable as a labelled ablation


def test_m8_rollouts_sample_the_distribution_the_trainer_scores():
    assert cfg.DEFENDER_TEMPERATURE == 1.0 and cfg.DEFENDER_TOP_P == 1.0
    kw = hf_sampling_kwargs(True, cfg.DEFENDER_TEMPERATURE, cfg.DEFENDER_TOP_P)
    # Overrides the model's inherited generation_config (Qwen: top_k=20, repetition_penalty=1.05)
    assert kw == {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
    assert hf_sampling_kwargs(False, 1.0, 1.0) == {"temperature": None, "top_p": None, "top_k": None}


def test_s1_s3_defaults_skip_without_refill_and_keep_truncated_turns():
    assert cfg.DYNAMIC_OVERSAMPLE_MAX_ROUNDS == 0
    assert cfg.MASK_TRUNCATED_TURNS is False

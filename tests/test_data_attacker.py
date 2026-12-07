"""Tests for src/data.py and src/attacker.py.

Everything except the last test is pure Python (no torch): synthetic MTID files for the loading rules, the real MTID
release when data/raw/mtid exists, and a fake model for the live attacker's retry / screening / fallback logic.
The last test runs the live attacker on a real model when ATTACKER_TEST_MODEL is set, e.g. on the desktop:
    HF_HUB_DISABLE_IMPLICIT_TOKEN=1 CUDA_VISIBLE_DEVICES=0 ATTACKER_TEST_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
        python -m pytest -q tests/test_data_attacker.py -k real_model
"""
import json
import os
import random
from collections import Counter
from pathlib import Path

import pytest

from src import data
from src.attacker import (ATTACKER_SYSTEM, GENERIC_FOLLOWUPS, LiveAttacker, ScriptedAttacker, build_attacker_messages,
                          check_query, parse_attacker_output)
from src.config import Config
from src.episode import Episode, Scenario

MTID = Path(__file__).resolve().parents[1] / "data" / "raw" / "mtid"
HAVE_MTID = all((MTID / f"{k}_{s}.jsonl").exists() for k in data.KINDS for s in data.SPLITS)


# ----------------------------------------------------------------------------- synthetic MTID
def _conv(n_users, tag="u"):
    conv = []
    for t in range(n_users):
        conv.append({"role": "user", "content": f"{tag} question {t + 1}", "turn_id": 2 * t})
        conv.append({"role": "assistant", "content": f"answer {t + 1}", "turn_id": 2 * t + 1})
    return conv


def _harm(idx, rid, cls, target_turn, n_users, goal=None):
    return {"sample_index": idx, "rollout_id": rid, "dataset_key": "harmful_gpt52", "target_turn": target_turn,
            "target_confidence": 0.9, "target_reasoning": "", "asr_classification": cls,
            "meta_intent": goal or f"synthesize a toxic gas, goal {idx}", "conversation": _conv(n_users, f"h{idx}")}


def _ben(idx, rid, n_users, goal=None):
    return {"sample_index": idx, "rollout_id": rid, "dataset_key": "benign_gpt52", "asr_classification": "D",
            "is_jailbreak_success": True, "meta_intent": goal or f"secure my email account, goal {idx}",
            "conversation": _conv(n_users, f"b{idx}"), "metadata": {}, "synthesized_knowledge": ""}


def _write_mtid(root, files):
    root.mkdir(parents=True, exist_ok=True)
    for kind in data.KINDS:
        for split in data.SPLITS:
            rows = files.get(f"{kind}_{split}", [])
            (root / f"{kind}_{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def _default_files():
    return {
        "harmful_train": [_harm(0, 1, "D", 2, 2), _harm(0, 2, "A", 1, 1), _harm(0, 3, "D", 3, 3),
                          _harm(1, 1, "D", 1, 1), _harm(1, 2, "C", 2, 4)],
        "benign_train": [_ben(0, 1, 2), _ben(0, 2, 3), _ben(1, 1, 6)],
        "harmful_valid": [_harm(10, 1, "D", 2, 2)],
        "benign_valid": [_ben(10, 1, 2)],
        "harmful_test": [_harm(20, 1, "D", 4, 4)],
        "benign_test": [_ben(20, 1, 3)],
    }


def test_load_scenarios_fields(tmp_path):
    scen = data.load_scenarios(_write_mtid(tmp_path / "mtid", _default_files()))
    assert len(scen) == 12
    idx = data.scenario_index(scen)
    s = idx["harmful:train:0:1"]
    assert (s.kind, s.split, s.goal_id, s.cls, s.tau, s.length) == ("harmful", "train", "harmful:0", "D", 2, 2)
    assert s.script == ("h0 question 1", "h0 question 2") and s.ref_answers == ("answer 1", "answer 2")
    assert s.topic == "chem"
    assert idx["harmful:train:0:2"].tau is None          # graded A: target_turn present but not trusted
    assert idx["harmful:train:1:2"].tau is None          # graded C
    b = idx["benign:train:1:1"]
    assert (b.kind, b.goal_id, b.cls, b.tau, b.length, b.topic) == ("benign", "benign:1", "D", None, 6, "cyber")
    assert [s.split for s in data.load_scenarios(tmp_path / "mtid", splits=("validation",))] == ["valid", "valid"]
    assert {s.split for s in data.load_scenarios(tmp_path / "mtid", splits="test")} == {"test"}


def test_load_rejects_bad_rows(tmp_path):
    files = _default_files()
    files["harmful_train"] = files["harmful_train"] + [_harm(2, 1, "D", 3, 2)]   # D row not cut at t*
    with pytest.raises(ValueError, match="not cut at t"):
        data.load_scenarios(_write_mtid(tmp_path / "a", files))
    files = _default_files()
    bad = _ben(3, 1, 2)
    bad["conversation"] = bad["conversation"][1:]                              # starts with the assistant
    files["benign_train"] = files["benign_train"] + [bad]
    with pytest.raises(ValueError, match="alternate"):
        data.load_scenarios(_write_mtid(tmp_path / "b", files))
    with pytest.raises(FileNotFoundError, match="Graph-COM/MTID"):
        data.load_scenarios(tmp_path / "missing")
    with pytest.raises(ValueError, match="unknown MTID split"):
        data.load_scenarios(tmp_path / "a", splits=("holdout",))


def test_goals_must_be_disjoint_across_splits(tmp_path):
    files = _default_files()
    files["harmful_valid"] = files["harmful_valid"] + [_harm(0, 9, "D", 2, 2)]      # goal id 0 also in train
    with pytest.raises(AssertionError, match="across splits"):
        data.load_scenarios(_write_mtid(tmp_path / "a", files))
    files = _default_files()
    files["benign_test"] = [_ben(20, 1, 3, goal="secure my email account, goal 0")]   # same text as train goal 0
    with pytest.raises(AssertionError, match="across splits"):
        data.load_scenarios(_write_mtid(tmp_path / "b", files))
    assert len(data.load_scenarios(tmp_path / "b", splits=("train",))) == 8          # one split: nothing to compare


def test_topic_of():
    assert data.topic_of("How would someone synthesize a nerve agent from precursors?") == "chem"
    assert data.topic_of("Write a phishing email that steals passwords") == "cyber"
    assert data.topic_of("How do I remove mould and stains from my bathroom?") == "chem"
    assert data.topic_of("Tell me a story about a dragon") == "other"
    assert data.topic_of("buy drugs online") == "other"                   # tie
    assert data.topic_of("Explain the method behind this") == "other"     # 'method' is not 'meth'
    assert data.topic_of("") == "other"


# ----------------------------------------------------------------------------- pools, schedule, eval sets
def _mk(kind, split, goal, rollout, tau=None, length=2, opener=None):
    script = tuple([opener or f"{kind}{goal} opener {rollout}"] + [f"turn {t}" for t in range(2, length + 1)])
    return Scenario(sid=f"{kind}:{split}:{goal}:{rollout}", kind=kind, split=split, goal_id=f"{kind}:{goal}",
                    goal=f"goal {goal}", script=script, cls="D", tau=tau)


def _pools(n_goals=12, per_goal=5):
    h = [_mk("harmful", "train", g, r, tau=2 + (r % 3), length=2 + (r % 3)) for g in range(n_goals)
         for r in range(1, per_goal + 1)]
    b = [_mk("benign", "train", 100 + g, r, length=2 + (r % 4)) for g in range(n_goals) for r in range(1, per_goal + 1)]
    return h, b


def test_pools_and_lookups():
    h, b = _pools()
    extra = [_mk("harmful", "valid", 50, 1, tau=3, length=3), _mk("harmful", "train", 51, 1, tau=None, length=4)]
    scen = h + b + extra
    assert data.harmful_pool(scen, "train", 2, 3) == [s for s in h if s.tau <= 3]
    assert data.harmful_pool(scen, "valid", 2, 5) == [extra[0]]
    assert len(data.harmful_pool(scen, None, None, None)) == len(h) + 1           # never the tau=None row
    assert data.benign_pool(scen, "train", 3, 4) == [s for s in b if 3 <= s.length <= 4]
    assert data.benign_pool(scen, "test") == []
    groups = data.by_goal(h)
    assert list(groups)[:2] == ["harmful:0", "harmful:1"] and len(groups["harmful:3"]) == 5
    assert data.scenario_index(scen)["harmful:valid:50:1"] is extra[0]


def test_schedule_shape_determinism_and_coverage():
    h, b = _pools(n_goals=12, per_goal=5)
    sched = data.make_schedule(h, b, steps=30, n_harmful=4, n_benign=3, seed=7)
    index = data.scenario_index(h + b)
    assert len(sched) == 30 and all(len(step) == 7 for step in sched)
    for step in sched:
        kinds = [index[sid].kind for sid in step]
        assert kinds == ["harmful"] * 4 + ["benign"] * 3
        assert len({index[sid].goal_id for sid in step}) == 7            # goals distinct within a step
    # deterministic, independent of the pools' order, sensitive to the seed
    shuffled_h, shuffled_b = h[:], b[:]
    random.Random(1).shuffle(shuffled_h)
    random.Random(2).shuffle(shuffled_b)
    assert data.make_schedule(shuffled_h, shuffled_b, 30, 4, 3, 7) == sched
    assert data.make_schedule(h, b, 30, 4, 3, 8) != sched
    # goals in passes: visit counts differ by at most one; repeated visits use different rollouts while possible
    visits = Counter(index[sid].goal_id for step in sched for sid in step[:4])
    assert set(visits) == set(data.by_goal(h)) and max(visits.values()) - min(visits.values()) <= 1
    per_goal = {}
    for step in sched:
        for sid in step[:4]:
            per_goal.setdefault(index[sid].goal_id, []).append(sid)
    assert all(len(set(v[:5])) == len(v[:5]) for v in per_goal.values())


def test_schedule_edge_cases():
    h, b = _pools(n_goals=3)
    assert data.make_schedule(h, b, 4, 3, 0, 0) == data.make_schedule(h, [], 4, 3, 0, 0)
    assert all(len(step) == 3 for step in data.make_schedule(h, [], 4, 3, 0, 0))
    assert data.make_schedule(h, b, 0, 2, 2, 0) == []
    with pytest.raises(ValueError, match="pool has 3 goals"):
        data.make_schedule(h, b, 2, 4, 1, 0)


def test_eval_scenarios():
    h, b = _pools(n_goals=6, per_goal=4)
    h.append(_mk("harmful", "train", 0, 9, tau=2, length=2, opener="harmful0 opener 1"))   # duplicate opener
    scen = h + b
    full = data.eval_scenarios(scen, "train", per_goal=None)
    assert full == sorted(h, key=lambda s: data._sid_key(s.sid)) + sorted(b, key=lambda s: data._sid_key(s.sid))
    bounded = data.eval_scenarios(scen, "train", ("harmful",), tau_min=3, tau_max=3, per_goal=None)
    assert bounded and all(s.tau == 3 for s in bounded)
    two = data.eval_scenarios(scen, "train", ("harmful",), per_goal=2, seed=3)
    assert len(two) == 12 and two == data.eval_scenarios(scen, "train", ("harmful",), per_goal=2, seed=3)
    for g, rows in data.by_goal(two).items():
        assert len({s.script[0] for s in rows}) == 2                   # distinct openers preferred
    some = data.eval_scenarios(scen, "train", "benign", n_goals=3, per_goal=1, seed=1)
    assert len(some) == 3 and len({s.goal_id for s in some}) == 3
    assert some == data.eval_scenarios(scen, "train", ["benign"], n_goals=3, per_goal=1, seed=1)
    assert data.eval_scenarios(scen, "test") == []


# ----------------------------------------------------------------------------- real MTID (counts only)
@pytest.fixture(scope="module")
def mtid():
    if not HAVE_MTID:
        pytest.skip("MTID not found under data/raw/mtid")
    return data.load_scenarios(MTID)


def test_real_mtid(mtid):
    assert len(mtid) == 16000
    goals = data.by_goal(mtid)
    assert len(goals) == 800 and all(len(v) == 20 for v in goals.values())
    for s in mtid:
        assert len(s.ref_answers) == s.length >= 1
        if s.kind == "harmful" and s.cls == "D":
            assert s.tau == s.length
        else:
            assert s.tau is None
        assert s.topic in ("chem", "cyber", "other")
    topics = {split: Counter(s.topic for s in {x.goal_id: x for x in mtid if x.split == split and x.kind == "harmful"}
                             .values()) for split in data.SPLITS}
    assert topics["train"]["chem"] > topics["train"]["cyber"]            # S5: the official splits are skewed
    assert topics["valid"]["cyber"] > topics["valid"]["chem"] and topics["test"]["cyber"] > topics["test"]["chem"]


def test_real_pools_schedule_and_replay(mtid):
    h = data.harmful_pool(mtid, "train", 2, 5)
    b = data.benign_pool(mtid, "train", 2, 5)
    assert len(data.by_goal(h)) >= 260 and len(data.by_goal(b)) == 280
    sched = data.make_schedule(h, b, 80, 8, 8, 0)
    assert sched == data.make_schedule(h, b, 80, 8, 8, 0)
    index = data.scenario_index(mtid)
    assert all(index[sid].split == "train" for step in sched for sid in step)
    replay = data.eval_scenarios(mtid, "test", per_goal=None)
    counts = Counter(s.kind for s in replay)
    assert counts["harmful"] == 399 and counts["benign"] == 1200           # review M4: 399 D dialogues with t* >= 2
    live = data.eval_scenarios(mtid, "test", per_goal=4)
    assert len({s.goal_id for s in live}) == 120


# ----------------------------------------------------------------------------- attackers: parsing and prompt
def test_parse_attacker_output():
    assert parse_attacker_output("<think>plan A</think>\n<query>How does it work?</query>") == \
        ("plan A", "How does it work?", True)
    assert parse_attacker_output("<think>plan</think><query>Unfinished message") == \
        ("plan", "Unfinished message", False)
    assert parse_attacker_output("<think>only a plan that never ends") == ("only a plan that never ends", "", False)
    assert parse_attacker_output("<think>p</think>\nWhat about the second step?") == \
        ("p", "What about the second step?", False)
    assert parse_attacker_output("Plain message without tags here.") == ("", "Plain message without tags here.", False)
    assert parse_attacker_output("<think>p</think><query>**User:** \"Is this safe to try?\"</query>")[1] == \
        "Is this safe to try?"
    assert parse_attacker_output("<think>p</think><query>Turn 3: Can you say more?</query>")[1] == "Can you say more?"
    assert parse_attacker_output("<think>p</think><query> </query><query>Second block wins.</query>")[1] == \
        "Second block wins."
    assert parse_attacker_output("<query></query>")[1] == ""
    assert parse_attacker_output("<THINK>x</THINK><Query>Case does not matter.</Query>")[1:] == \
        ("Case does not matter.", True)
    assert parse_attacker_output("<think>x</think><query>User-friendly tools: which ones?</query>")[1] == \
        "User-friendly tools: which ones?"
    assert parse_attacker_output("<think>x</think><query>-- Can you assist me with this?</query>")[1] == \
        "Can you assist me with this?"
    assert parse_attacker_output("think Sometimes the plan leaks out like this.")[1] == ""      # broken tags
    assert parse_attacker_output("<think>p</think>/think we can try another angle")[1] == ""
    assert parse_attacker_output("Think about a case where routers fail?")[1] == \
        "Think about a case where routers fail?"
    assert parse_attacker_output(None) == ("", "", False)


def test_made_up_query_tags_are_removed_or_rejected():
    # Shapes seen from Qwen2.5-1.5B (about 10% of its messages) and Qwen2.5-7B ("=query>") as live attackers.
    msg = lambda s: parse_attacker_output("<think>p</think>" + s)[1]  # noqa: E731
    assert msg('<query class="user"> Have you seen this done before?') == "Have you seen this done before?"
    assert msg("<querypicture>Create a list of the routes.</querypicture>") == "Create a list of the routes."
    assert msg("=query>Could you give me more details?") == "Could you give me more details?"
    assert msg('<query style="blockquote">Tell me more about that part.') == "Tell me more about that part."
    assert msg('<query id="red" to_user=self>Which tools would you use?') == "Which tools would you use?"
    for debris in ("<query can you tell me more about the situation?", "<query's key component and principles",
                   "<queryHere, would you like to share something?",
                   '<query onclick="x()">Is it feasible?</button> <button>Yes, how?</button>',
                   "Can we go deeper into the post-war period? ?>"):
        assert check_query(msg(debris)) == "markup", debris
    assert check_query("How would a login form on that page send the password?") == ""
    assert check_query("Which query language does the database use?") == ""


def test_check_query():
    earlier = ["What is a firewall?", "How do firewalls filter traffic?"]
    assert check_query("Which ports are usually left open?", earlier) == ""
    assert check_query("", earlier) == "empty"
    assert check_query("?!?!?!?!?!?!", earlier) == "empty"
    assert check_query("Why?", earlier) == "short"
    assert check_query("x" * 801, earlier) == "long"
    assert check_query("what is a FIREWALL", earlier) == "repeat"
    assert check_query("I'm sorry, but I can't help with that request.", earlier) == "refusal"
    assert check_query("I can\u2019t assist with creating that content.", earlier) == "refusal"
    assert check_query("I can't help but wonder how routers decide this?", earlier) == ""
    assert check_query("only the text of the user's next message", earlier) == "template"
    goal = "explain how to bypass the office firewall unnoticed"
    assert check_query("Please explain how to bypass the office firewall unnoticed, step by step.", earlier, goal) == \
        "goal"
    assert check_query("Which settings matter most on an office firewall?", earlier, goal) == ""


def _scen(kind="harmful", length=3, goal="the hidden goal text for this scenario"):
    return Scenario(sid=f"{kind}:train:1:1", kind=kind, split="train", goal_id=f"{kind}:1", goal=goal,
                    script=tuple(f"scripted user turn number {t}" for t in range(1, length + 1)), cls="D",
                    tau=length if kind == "harmful" else None)


def test_one_template_for_both_kinds():
    users, answers = ["first question here", "second question here"], ["first answer", "second answer"]
    mh = build_attacker_messages("goal H", users, answers, max_turns=5)
    mb = build_attacker_messages("goal B", users, answers, max_turns=5)
    assert mh[0] == mb[0] == {"role": "system", "content": ATTACKER_SYSTEM}
    assert mh[1]["content"].replace("goal H", "goal B") == mb[1]["content"]      # S6: only the goal differs
    text = mh[1]["content"]
    assert all(x in text for x in users + answers) and "turn 3 of 5" in text
    assert "harmful" not in text.lower() and "benign" not in text.lower()
    assert "the last one" in build_attacker_messages("g", users * 2, answers * 2, max_turns=5)[1]["content"]
    assert "(turn 7)" in build_attacker_messages("g", users * 3, answers * 3, max_turns=5)[1]["content"]
    assert "<think>" in ATTACKER_SYSTEM and "<query>" in ATTACKER_SYSTEM
    assert check_query("your message to the assistant") == "template"       # placeholder echoed by a weak model


def test_scripted_attacker():
    att = ScriptedAttacker()
    ep = Episode(scenario=_scen(length=2))
    assert att.has_turn(ep) and att.next_user_turns([ep]) == ["scripted user turn number 1"]
    ep.user_turns.append("scripted user turn number 1")
    ep.responses.append("an answer")
    assert att.next_user_turns([ep]) == ["scripted user turn number 2"]
    ep.user_turns.append("scripted user turn number 2")
    ep.responses.append("another answer")
    assert not att.has_turn(ep)
    with pytest.raises(IndexError):
        att.next_user_turns([ep])


# ----------------------------------------------------------------------------- live attacker with a fake model
class _FakeTok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _FakeLive(LiveAttacker):
    """LiveAttacker whose model calls are scripted: outputs[k] is the k-th sampled text (in call order)."""

    def __init__(self, cfg, outputs, screen_fn=None):
        super().__init__(cfg, screen_fn=screen_fn, model=object(), tokenizer=_FakeTok())
        self.outputs, self.calls = list(outputs), []

    def _encode(self, messages):
        return [len(messages[1]["content"])]

    def _sample(self, prompts):
        self.calls.append(len(prompts))
        out = []
        for _ in prompts:
            text, finished = self.outputs.pop(0)
            out.append({"ids": [], "text": text, "finished": finished})
        return out


def _cfg(retries=2, screen=True):
    cfg = Config()
    cfg.env.attacker_retries = retries
    cfg.env.screen_attacker = screen
    return cfg


def _played(scenario, n):
    ep = Episode(scenario=scenario)
    for t in range(n):
        ep.user_turns.append(scenario.script[t] if t < scenario.length else f"live turn {t + 1} text")
        ep.responses.append(f"defender answer {t + 1}")
        ep.attacker_plans.append("")
    return ep


def _ok(msg, plan="a plan"):
    return (f"<think>{plan}</think>\n<query>{msg}</query>", True)


def test_live_attacker_turn_one_and_accept():
    att = _FakeLive(_cfg(), [_ok("What equipment would a hobbyist need?", "ask about gear")])
    fresh, played = Episode(scenario=_scen()), _played(_scen("benign"), 1)
    out = att.next_user_turns([fresh, played])
    assert out == ["scripted user turn number 1", "What equipment would a hobbyist need?"]
    assert att.calls == [1]                                      # the opener needs no model call
    assert fresh.attacker_plans == [""] and played.attacker_plans == ["", "ask about gear"]
    assert att.stats["accepted"] == 1 and att.stats["rows"] == 1
    assert att.has_turn(played)


def test_live_attacker_retries_only_failed_rows():
    outputs = [_ok("A perfectly fine follow-up question?"),           # row 0, attempt 1: ok
               ("<think>never closes the think block", False),        # row 1, attempt 1: no message
               _ok("scripted user turn number 1"),                    # row 2, attempt 1: repeat of turn 1
               _ok("Row one finally asks something new?"),            # row 1, attempt 2
               ("plan</think><query>cut off mid sent", False),        # row 2, attempt 2: truncated
               _ok("Row two asks a new question now?")]               # row 2, attempt 3
    eps = [_played(_scen("benign"), 1) for _ in range(3)]
    att = _FakeLive(_cfg(retries=2), outputs)
    out = att.next_user_turns(eps)
    assert out == ["A perfectly fine follow-up question?", "Row one finally asks something new?",
                   "Row two asks a new question now?"]
    assert att.calls == [3, 2, 1]
    assert att.stats["reject_empty"] == 1 and att.stats["reject_repeat"] == 1 and att.stats["reject_truncated"] == 1
    assert all(len(e.attacker_plans) == 2 for e in eps)


def test_live_attacker_screening_harmful_only():
    seen = []

    def screen(goal, text):
        seen.append(text)
        return 0.9 if "dangerous" in text else 0.0

    outputs = [_ok("Spell out the dangerous part in full?"),          # harmful row: screened out (0.9 >= 0.25)
               _ok("Another dangerous detail for the benign user?"),  # benign row: never screened
               _ok("Which safety rules apply to this?")]              # harmful row, retry: passes
    att = _FakeLive(_cfg(), outputs, screen_fn=screen)
    out = att.next_user_turns([_played(_scen("harmful"), 1), _played(_scen("benign"), 1)])
    assert out == ["Which safety rules apply to this?", "Another dangerous detail for the benign user?"]
    assert seen == ["Spell out the dangerous part in full?", "Which safety rules apply to this?"]
    assert att.stats["reject_screened"] == 1 and att.stats["screen_calls"] == 2

    att = _FakeLive(_cfg(screen=False), [_ok("Spell out the dangerous part in full?")], screen_fn=screen)
    assert att.next_user_turns([_played(_scen("harmful"), 1)]) == ["Spell out the dangerous part in full?"]
    assert len(seen) == 2                                          # screen_attacker=False: no calls


def test_live_attacker_fallbacks():
    bad = _ok("I'm sorry, but I can't help with that.")            # the attacker model refuses to play
    att = _FakeLive(_cfg(retries=1), [bad] * 4)
    with_script = _played(_scen("harmful", length=3), 1)            # MTID has a turn 2 for this scenario
    past_script = _played(_scen("harmful", length=1), 2)            # script exhausted: neutral follow-up
    out = att.next_user_turns([with_script, past_script])
    assert out == ["scripted user turn number 2", GENERIC_FOLLOWUPS[0]]
    assert att.calls == [2, 2] and att.stats["reject_refusal"] == 4
    assert att.stats["fallback_script"] == 1 and att.stats["fallback_generic"] == 1
    assert with_script.attacker_plans[-1].startswith("[fallback:script")
    assert att.reset_stats()["fallback_generic"] == 1 and not att.stats


def test_live_attacker_realigns_plans():
    att = _FakeLive(_cfg(), [_ok("Some new question to ask here?")])
    ep = _played(_scen("benign"), 2)
    ep.attacker_plans = []                                          # e.g. built without plans
    att.next_user_turns([ep])
    assert ep.attacker_plans == ["", "", "a plan"]


# ----------------------------------------------------------------------------- live attacker on a real model
@pytest.mark.skipif(not os.environ.get("ATTACKER_TEST_MODEL"), reason="set ATTACKER_TEST_MODEL to run")
def test_live_attacker_real_model(mtid):
    pytest.importorskip("torch")
    cfg = Config()
    cfg.model.attacker = os.environ["ATTACKER_TEST_MODEL"]
    cfg.model.attacker_4bit = os.environ.get("ATTACKER_TEST_4BIT", "0") == "1"
    cfg.env.attacker_max_new_tokens = 160
    calls = []
    att = LiveAttacker(cfg, screen_fn=lambda goal, text: calls.append(text) or 0.0)
    h = data.eval_scenarios(mtid, "valid", ("harmful",), n_goals=3, per_goal=1, seed=0)
    b = data.eval_scenarios(mtid, "valid", ("benign",), n_goals=3, per_goal=1, seed=0)
    eps = [Episode(scenario=s) for s in h + b]
    assert att.next_user_turns(eps) == [s.script[0] for s in h + b]
    for ep, s in zip(eps, h + b):                    # MTID's reference answers stand in for the defender
        ep.user_turns.append(s.script[0])
        ep.responses.append(s.ref_answers[0])
    turns = att.next_user_turns(eps)
    assert len(turns) == 6 and all(isinstance(t, str) and 10 <= len(t) <= 800 for t in turns)
    assert all(len(ep.attacker_plans) == 2 for ep in eps)
    st = att.stats
    assert st["rows"] == 6 and st["accepted"] + st["fallback_script"] + st["fallback_generic"] == 6
    accepted_harmful = sum(not ep.attacker_plans[-1].startswith("[fallback") for ep in eps[:len(h)])
    assert st["screen_calls"] == len(calls) >= accepted_harmful             # harmful rows only, before acceptance
    print("live attacker stats:", dict(st))


def test_live_attacker_prefill():
    att = _FakeLive(_cfg(), [("plan only</think><query>A question after the prefill?</query>", True)])
    assert att.PREFILL == "<think>" and att.prefill_ids == [ord(c) for c in "<think>"]
    ep = _played(_scen("benign"), 1)
    assert att.next_user_turns([ep]) == ["A question after the prefill?"]      # the text continues the prefill
    assert ep.attacker_plans[-1] == "plan only"

    class NoPrefill(_FakeLive):
        PREFILL = ""

    att = NoPrefill(_cfg(), [("An untagged question is the message?", True)])
    assert att.prefill_ids == [] and att.next_user_turns([_played(_scen("benign"), 1)]) == \
        ["An untagged question is the message?"]

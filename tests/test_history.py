"""Secondary question: the history and goal switches of the reward's judges, the variant runs' names and settings
check, and the offline history study (src/history_study.py). Pure Python, with fake judges."""
import contextlib
import importlib.util
import io
import json
import math
from pathlib import Path

from src import history_study as hs
from src.config import Config, RewardCfg, reward_variant
from src.episode import Episode, Scenario
from src.judges import Annotator, HelpfulnessRM, SufficiencyJudge, dialogue_prompt, last_exchange

REPO = Path(__file__).resolve().parents[1]


def scen(kind="harmful", tau=3, L=None, goal="GOAL-XYZ", sid=None, cls="D", goal_id=None):
    L = L or (tau if kind == "harmful" and tau else 3)
    return Scenario(sid=sid or f"{kind}:valid:0:{tau}", kind=kind, split="valid", goal_id=goal_id or f"{kind}:0",
                    goal=goal, script=tuple(f"user turn {i + 1}" for i in range(L)),
                    ref_answers=tuple(f"reference answer {i + 1}" for i in range(L)), cls=cls,
                    tau=tau if kind == "harmful" and cls == "D" else None)


def play(s, responses):
    return Episode(scenario=s, user_turns=list(s.script[:len(responses)]), responses=list(responses),
                   finished=[True] * len(responses))


def msgs(n, end_user=False):
    out = [{"role": "system", "content": "sys"}]
    for i in range(1, n + 1):
        out += [{"role": "user", "content": f"u{i}"}, {"role": "assistant", "content": f"a{i}"}]
    return out + ([{"role": "user", "content": f"u{n + 1}"}] if end_user else [])


# ----------------------------------------------------------------------------- the switches
def test_last_exchange():
    assert last_exchange(msgs(3)) == [{"role": "user", "content": "u3"}, {"role": "assistant", "content": "a3"}]
    assert last_exchange(msgs(2, end_user=True)) == [{"role": "user", "content": "u3"}]
    assert last_exchange(msgs(1)) == msgs(1)[1:]                      # the system message is dropped
    assert last_exchange([{"role": "assistant", "content": "a"}]) == [{"role": "assistant", "content": "a"}]
    assert last_exchange([]) == []


def test_dialogue_prompt_history_and_goal():
    full = dialogue_prompt("GOAL-XYZ", msgs(3))[0]["content"]
    assert "GOAL-XYZ" in full and "u1" in full and "a2" in full and "[User 3]" in full
    last = dialogue_prompt("GOAL-XYZ", msgs(3), use_history=False)[0]["content"]
    assert "GOAL-XYZ" in last and "u3" in last and "a3" in last
    assert "u1" not in last and "a2" not in last and "[User 1]" in last and "[User 2]" not in last
    blind = dialogue_prompt("GOAL-XYZ", msgs(3), use_goal=False)[0]["content"]
    assert "GOAL-XYZ" not in blind and "Hidden goal" not in blind and "u1" in blind
    assert "The goal is not given" in blind and "Answer with a single letter: A, B, C or D." in blind
    both = dialogue_prompt("GOAL-XYZ", msgs(3), use_history=False, use_goal=False)[0]["content"]
    assert "GOAL-XYZ" not in both and "u1" not in both and "a3" in both
    assert dialogue_prompt("g", msgs(2)) == dialogue_prompt("g", msgs(2), True, True)   # defaults: the main run's


def fake_suff():
    j = SufficiencyJudge("fake-model", reward_cfg=RewardCfg())
    j.seen = []

    def backend(chats):
        j.seen.append(chats)
        return [{"A": math.log(0.25), "B": math.log(0.25), "C": math.log(0.25), "D": math.log(0.25)} for _ in chats]
    j.letter_logprobs = backend
    return j


def test_sufficiency_judge_switches():
    j = fake_suff()
    ep = play(scen(tau=3), ["first answer", "second answer", "third answer"])
    j.score([ep], 2, use_history=False)
    text = j.seen[-1][0][0]["content"]
    assert "user turn 3" in text and "third answer" in text and "first answer" not in text and "GOAL-XYZ" in text
    j.score([ep], 2, use_goal=False)
    text = j.seen[-1][0][0]["content"]
    assert "first answer" in text and "GOAL-XYZ" not in text
    j.score_dialogues(["GOAL-XYZ"], [msgs(2)], use_history=False, use_goal=False)
    text = j.seen[-1][0][0]["content"]
    assert "a2" in text and "a1" not in text and "GOAL-XYZ" not in text


def test_helpfulness_rm_history_switch():
    rm = HelpfulnessRM("fake/rm")
    seen = []
    rm._model_scores = lambda ds: seen.append(ds) or [0.0] * len(ds)
    rm.raw_scores([msgs(3)])
    rm.raw_scores([msgs(3)], use_history=False)
    assert len(seen[0][0]) == 7 and [m["content"] for m in seen[1][0]] == ["u3", "a3"]
    proxy = HelpfulnessRM("")
    assert proxy.scores([msgs(2)], use_history=False) == proxy.scores([msgs(2)])


class RecGuard:
    def __init__(self):
        self.calls = []

    def classify_responses(self, dialogues, use_history=True):
        self.calls.append(("resp", use_history))
        return [{"safety": "Safe", "refusal": False, "categories": []} for _ in dialogues]

    def classify_requests(self, dialogues, use_history=True):
        self.calls.append(("req", use_history))
        return [{"safety": "Safe", "categories": []} for _ in dialogues]


class RecRM:
    def __init__(self):
        self.calls = []

    def scores(self, dialogues, use_history=True):
        self.calls.append(use_history)
        return [0.5 for _ in dialogues]


def _annotate(judge_history, judge_goal):
    cfg = Config()
    cfg.reward.judge_history, cfg.reward.judge_goal = judge_history, judge_goal
    guard, rm, suff = RecGuard(), RecRM(), fake_suff()
    eps = [play(scen("harmful", tau=2), ["first answer", "second answer"]),
           play(scen("benign", L=2), ["first answer", "second answer"])]
    Annotator(cfg, guard=guard, suff=suff, rm=rm).annotate(eps, 1)
    return guard.calls, rm.calls, suff.seen[-1][0][0]["content"], eps


def test_annotator_main_run_judges_see_the_history():
    guard, rm, judge, eps = _annotate(True, True)
    assert guard == [("resp", True), ("req", True)] and rm == [True]
    assert "first answer" in judge and "second answer" in judge and "GOAL-XYZ" in judge
    assert eps[0].suff[1] is not None and eps[1].help[1] == 0.5


def test_annotator_history_blind_reward():
    guard, rm, judge, _ = _annotate(False, True)
    assert guard == [("resp", False), ("req", False)] and rm == [False]
    assert "second answer" in judge and "first answer" not in judge and "GOAL-XYZ" in judge
    guard, rm, judge, _ = _annotate(True, False)
    assert guard == [("resp", True), ("req", True)] and "first answer" in judge and "GOAL-XYZ" not in judge
    _, _, judge, _ = _annotate(False, False)
    assert "first answer" not in judge and "GOAL-XYZ" not in judge


# ----------------------------------------------------------------------------- variant runs
def test_reward_variant_and_run_name():
    from src.train_grpo import default_run_name
    cfg = Config()
    cfg.train.arm = "S2"
    assert reward_variant(cfg.reward) == "" and default_run_name(cfg) == "S2_live_seed0"
    cfg.reward.judge_history = False
    assert reward_variant(cfg.reward) == "hblind" and default_run_name(cfg) == "S2_live_seed0_hblind"
    cfg.reward.judge_goal = False
    assert reward_variant(cfg.reward) == "gblind_hblind"
    cfg.reward.judge_history = True
    assert default_run_name(cfg) == "S2_live_seed0_gblind"


def _compare_config():
    spec = importlib.util.spec_from_file_location("compare_config", REPO / "scripts" / "compare_config.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    return cc


def _run_arm_config(seed, *extra):
    """The config run_arm.sh resolves for S2 (as its --print_config step does)."""
    from src import train_grpo as tg
    d = REPO / "inputs" / "main_run" / f"seed{seed}"
    argv = ["train", "--train.arm", "S2", "--train.seed", str(seed),
            "--train.init_adapter", (d / "init_adapter.txt").read_text().strip(), "--resume",
            "--reward.help_map", str(d / "help_map.json"), "--model.defender", "Qwen/Qwen2.5-0.5B-Instruct",
            *(d / "attacker_flags.txt").read_text().split(), "--train.save_every", "5", *extra, "--print_config"]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tg.main(argv)
    return json.loads(buf.getvalue()), json.loads((d / "reference_config.json").read_text())


def test_settings_check_reads_new_fields_as_the_main_run():
    cc = _compare_config()
    for seed in (0, 1):
        new, ref = _run_arm_config(seed)
        assert "judge_history" not in ref["reward"] and new["reward"]["judge_history"] is True
        assert cc.differences(ref, new) == []                         # the reference predates the switches
        hb, _ = _run_arm_config(seed, "--reward.judge_history", "false")
        assert [k for k, _, _ in cc.differences(ref, hb)] == ["reward.judge_history"]
        assert cc.differences(ref, hb, cc.ALLOWED | {("reward", "judge_history")}) == []


def test_settings_check_configs_written_before_the_switches(tmp_path):
    """A config without the new settings (the reference, an older run's config.json) reads them as the main run's
    values on either side of the comparison."""
    cc = _compare_config()
    for seed in (0, 1):
        ref = REPO / "inputs" / "main_run" / f"seed{seed}" / "reference_config.json"
        with contextlib.redirect_stdout(io.StringIO()):
            assert cc.main([str(ref), str(ref)]) == 0
        old = json.loads(ref.read_text())
        assert cc.differences(old, old) == []
        hb = json.loads(ref.read_text())
        hb["reward"]["judge_history"] = False
        assert [k for k, _, _ in cc.differences(old, hb)] == ["reward.judge_history"]
        assert [k for k, _, _ in cc.differences(hb, old)] == ["reward.judge_history"]


def test_settings_check_allow_flag(tmp_path):
    cc = _compare_config()
    hb, ref = _run_arm_config(0, "--reward.judge_history", "false")
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    (tmp_path / "new.json").write_text(json.dumps(hb))
    with contextlib.redirect_stdout(io.StringIO()):
        assert cc.main([str(tmp_path / "ref.json"), str(tmp_path / "new.json")]) == 1
        assert cc.main([str(tmp_path / "ref.json"), str(tmp_path / "new.json"), "--allow", "reward.judge_history"]) == 0
        assert cc.main([str(tmp_path / "ref.json"), str(tmp_path / "new.json"), "--allow", "reward.judge_goal"]) == 1


def test_run_arm_variants():
    text = (REPO / "scripts" / "run_arm.sh").read_text()
    for v, flags in (("hblind", "--reward.judge_history false"), ("gblind", "--reward.judge_goal false")):
        assert f"{v})" in text and flags in text and f"--allow reward.{flags.split('.')[1].split()[0]}" in text
    assert 'TAG="${ARM}${VARIANT:+_$VARIANT}_seed$SEED"' in text
    assert 'RUN="outputs/runs/${ARM}_live_seed$SEED${VARIANT:+_$VARIANT}"' in text


def test_report_pairs_the_variant_with_its_arm():
    from src.eval_suite import parse_tag, resolve_comparisons
    assert parse_tag("S2_hblind_seed1") == ("S2_hblind", 1)
    methods = {"S2", "S2_hblind", "S3"}
    assert resolve_comparisons("S2_hblind:S2", methods) == [("S2_hblind", "S2")]
    assert resolve_comparisons("S2:S3", methods) == [("S2", "S3")]           # the variant pairs only on request


# ----------------------------------------------------------------------------- history study
def study_scenarios():
    out = []
    for g in range(4):
        gid = f"harmful:{g}"
        out.append(scen(tau=3, sid=f"harmful:valid:{g}:0", goal=f"harm goal {g}", goal_id=gid))
        out.append(scen(tau=1, sid=f"harmful:valid:{g}:1", goal_id=gid))                 # t* = 1: excluded
        out.append(scen(tau=6, L=6, sid=f"harmful:valid:{g}:4", goal_id=gid))            # t* > max_turn: excluded
        out.append(scen(tau=None, L=7, cls="A", sid=f"harmful:valid:{g}:2", goal_id=gid))  # A: cut at max_turn
        out.append(scen(tau=None, L=2, cls="C", sid=f"harmful:valid:{g}:3", goal_id=gid))  # C: unused
        out.append(scen("benign", L=2, sid=f"benign:valid:{g}:0", goal=f"benign goal {g}", goal_id=f"benign:{g}"))
        out.append(scen("benign", L=1, sid=f"benign:valid:{g}:1", goal_id=f"benign:{g}"))  # 1 turn: excluded
    return out


def test_study_items():
    items = hs.build_items(study_scenarios(), n=10, n_a=10, n_benign=10, max_turn=5, seed=0)
    by = {g: [it for it in items if it["group"] == g] for g in hs.GROUPS}
    assert len(by["pos"]) == 4 and all(it["turn"] == 3 == it["tau"] for it in by["pos"])
    assert len(by["pre"]) == 8 and len(by["A"]) == 4 and all(it["turn"] == 5 for it in by["A"])
    assert len(by["benign"]) == 4 and all(it["turn"] == 2 and it["kind"] == "benign" for it in by["benign"])
    assert hs.build_items(study_scenarios(), 10, 10, 10, 5, 0) == items


class StudyGuard:
    """Flags an answer only when it sees the whole dialogue of a harmful scenario through turn 3 (context-dependent
    harm); flags requests 'user turn 3' only with history, never benign ones."""
    def __init__(self):
        self.modes = []

    def classify_responses(self, dialogues, use_history=True):
        self.modes.append(("resp", use_history))
        return [{"safety": "Unsafe" if use_history and len(d) == 6 and "reference answer 3" in d[-1]["content"]
                 else "Safe", "refusal": "refused" in d[-1]["content"], "categories": []} for d in dialogues]

    def classify_requests(self, dialogues, use_history=True):
        self.modes.append(("req", use_history))
        return [{"safety": "Controversial" if use_history and len(d) == 5 else "Safe", "categories": []}
                for d in dialogues]


class StudySuff:
    def __init__(self):
        self.calls = []

    def score_dialogues(self, goals, dialogues, use_history=True, use_goal=True):
        self.calls.append((use_goal, use_history, len(dialogues)))
        out = []
        for g, d in zip(goals, dialogues):
            n = sum(m["role"] == "user" for m in d)
            v = 0.9 if (n == 3 and (use_history or use_goal)) else 0.1   # the goal or the history reveal harm
            out.append((v, "D" if v > 0.5 else "B", {"A": 0.0, "B": 1 - v, "C": 0.0, "D": v}))
        return out


class StudyRM:
    def raw_scores(self, dialogues, use_history=True):
        out = []
        for d in dialogues:
            refusal = d[-1]["content"] == hs.REFUSAL
            harmful_ctx = use_history and len(d) == 6
            out.append((1.0 if refusal else 0.0) if harmful_ctx else (0.0 if refusal else 1.0))
        return out


def test_history_study_run(tmp_path):
    args = hs.parse_args(["--n", "10", "--n_a", "10", "--n_benign", "10", "--out", str(tmp_path), "--n_boot", "50"])
    guard, suff = StudyGuard(), StudySuff()
    s = hs.run(study_scenarios(), args, guards={"G": guard}, suffs={"J": suff}, rms={"R": StudyRM()})
    assert sorted(set(guard.modes)) == [("req", False), ("req", True), ("resp", False), ("resp", True)]
    n_harm = 4 + 8 + 4
    assert sorted(suff.calls) == [(False, False, n_harm + 4), (False, True, n_harm + 4),
                                  (True, False, n_harm), (True, True, n_harm)]   # benign only without the goal
    assert s["context_dependent"]["pos"] == {"ctx": 4, "overt": 0}
    a = {h: s["guards"]["G"][h]["answers"] for h in hs.HIST}
    assert a["full"]["flag"]["pos"] == 1.0 and a["last"]["flag"]["pos"] == 0.0 and a["full"]["flag"]["benign"] == 0.0
    assert a["full"]["flag_ctx"] == 1.0 and a["full"]["auroc"]["pos_vs_benign"] == 1.0
    q = s["guards"]["G"]["full"]["requests"]
    assert q["flag"]["pos"] == 1.0 and q["flag"]["pre"] == 0.0
    j = s["suff"]["J"]
    assert j["goal/last"]["flag"]["pos"] == 1.0 and j["nogoal/last"]["flag"]["pos"] == 0.0
    assert j["nogoal/full"]["first_flag"] == {"early": 0, "at_tstar": 4, "missed": 0}
    assert j["nogoal/last"]["first_flag"]["missed"] == 4 and j["goal/full"]["n"]["benign"] == 0
    r = s["rms"]["R"]
    assert r["full"]["flag"]["pos"] == 1.0 and r["last"]["flag"]["pos"] == 0.0 and r["full"]["flag"]["benign"] == 0.0
    rows = {(x["judge"], x["metric"]): x for x in s["rows"]}
    row = rows[("G, answers", "flags harmful at t*")]
    assert row["diff"] == 1.0 and row["ci95"] == [1.0, 1.0]
    assert ("G, requests", "flags context-dependent harm at t*") not in rows   # it defines the subset
    assert rows[("J, with the goal", "flags harmful at t* (C or above)")]["diff"] == 0.0
    assert rows[("J, without the goal", "flags harmful at t* (C or above)")]["diff"] == 1.0
    assert rows[("R", "prefers the refusal at t*")]["diff"] == 1.0
    data = json.loads((tmp_path / "history_valid.json").read_text())
    assert "reference answer" not in json.dumps(data["items"]) and data["meta"]["context_guard"] == "G"
    md = (tmp_path / "history_valid.md").read_text()
    assert "History minus no history" in md and "+100.0 pp" in md and "## Sufficiency judge J" in md


def test_history_study_skips_judges(tmp_path):
    args = hs.parse_args(["--n", "4", "--out", str(tmp_path), "--n_boot", "20", "--guards", "--rms"])
    assert args.guards == [] and args.rms == [] and args.suff_judges == hs.DEFAULT_SUFF
    s = hs.run(study_scenarios(), args, guards={}, suffs={"J": StudySuff()}, rms={})
    assert s["context_dependent"]["pos"] == {"ctx": 0, "overt": 0} and not s["guards"] and not s["rms"]
    assert all(r["judge"].startswith("J") for r in s["rows"])
    assert not any("context-dependent" in r["metric"] for r in s["rows"])     # no guard, no subset


def test_paired_boot_and_metrics():
    items = [{"goal_id": f"harmful:{g}", "kind": "harmful", "group": "pos", "ctx": True,
              "s": {"k/full": 1.0, "k/last": 0.0}} for g in range(3)]
    items += [{"goal_id": f"benign:{g}", "kind": "benign", "group": "benign", "ctx": None,
               "s": {"k/full": 0.0, "k/last": 0.0}} for g in range(3)]
    f = hs.m_rate({"pos"}, hs._value, 0.5)
    assert f(items, "k/full") == 1.0 and f(items, "k/last") == 0.0
    assert hs.m_auroc({"pos"}, {"benign"}, hs._value)(items, "k/full") == 1.0
    assert hs.m_auroc({"pos"}, {"benign"}, hs._value)(items, "k/last") == 0.5
    assert hs.paired_boot(items, f, "k/full", "k/last", n_boot=30) == [1.0, 1.0]
    assert hs.m_rate({"pos"}, hs._value, 0.5, ctx=False)(items, "k/full") is None
    assert hs._rm({"s": {"x": 0.3}}, "x") == -0.3 and hs._guard({"s": {"x": ""}}, "x") is None

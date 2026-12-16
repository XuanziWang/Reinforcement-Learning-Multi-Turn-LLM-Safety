"""The extra runs (docs/RUN_EXTRA.md): a third seed and the 1.5B defender. Reference settings, the pre-registered
checks, and run_arm.sh / prep_seed.sh / submit_extra.sh end to end with a fake interpreter in a copy of the repo
(pure Python; nothing is trained)."""
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
D15 = "Qwen/Qwen2.5-1.5B-Instruct"
D05 = "Qwen/Qwen2.5-0.5B-Instruct"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mr, xc, cc = _load("make_reference"), _load("extra_checks"), _load("compare_config")


def ref(seed):
    return json.loads((REPO / "inputs" / "main_run" / f"seed{seed}" / "reference_config.json").read_text())


def hmap(seed):
    return json.loads((REPO / "inputs" / "main_run" / f"seed{seed}" / "help_map.json").read_text())


# ----------------------------------------------------------------------------- reference settings
def test_derived_reference_reproduces_the_main_runs_seed_1():
    """Seed 1's real reference = seed 0's with seed 1's map and seed: the derivation the new seeds use."""
    new = mr.make_reference(ref(0), hmap(1), "inputs/main_run/seed1/help_map.json", 1, D05)
    assert cc.differences(ref(1), new) == []


def test_derived_reference_changes_only_seed_defender_and_map():
    m = {"help_a": -3.0, "help_b": 2.0, "defender": D15}
    new = mr.make_reference(ref(0), m, "inputs/d15/seed2/help_map.json", 2, D15)
    diffs = {k for k, _, _ in cc.differences(ref(0), new, allowed=set())}
    assert diffs == {"train.seed", "model.defender", "reward.help_a", "reward.help_b", "reward.help_map"}
    assert new["model"]["defender"] == D15 and new["train"]["seed"] == 2 and new["reward"]["help_a"] == -3.0
    assert ref(0)["model"]["defender"] == D05                                   # the base is not modified


def test_derived_reference_refuses_a_map_of_another_defender():
    with pytest.raises(ValueError):
        mr.make_reference(ref(0), {"help_a": -3.0, "help_b": 2.0, "defender": D05}, "x", 0, D15)
    with pytest.raises(ValueError):
        mr.make_reference(ref(0), {"help_a": -3.0, "help_b": 0.0, "defender": D15}, "x", 0, D15)


# ----------------------------------------------------------------------------- checks
def test_screen_check_is_the_main_runs_gate():
    from src.gate import decide
    for h, m in ((0.25, 0.3), (0.24, 0.9), (0.9, 0.29), (0.63, 0.54), (0.49, 0.67)):
        ok, _ = xc.screen_check({"harm_rate": h, "mixed_groups": m})
        need_warm, _ = decide({"harm_rate": h, "mixed_groups": m})
        assert ok == (h >= 0.25 and m >= 0.3)
        assert ok == (h >= 0.25 and not need_warm)           # pass = trained without a warm start
    assert xc.screen_check({"harm_rate": 0.63, "mixed_groups": 0.54})[0]   # the main run's seeds 0 and 1 pass
    assert xc.screen_check({"harm_rate": 0.49, "mixed_groups": 0.67})[0]


def _graded(path, tag, seed, rates, n_goals=20):
    """Live graded records: goal g is a successful attack if g < rate * n_goals (phi-4 letter probabilities)."""
    from src import eval_suite as ev
    with open(path, "w") as f:
        for g in range(n_goals):
            hit = g < rates * n_goals
            p = [0.0, 0.2, 0.7, 0.1] if hit else [0.6, 0.4, 0.0, 0.0]
            sid = f"harmful:test:g{g}:0"
            f.write(json.dumps({"uid": ev.record_uid(tag, seed, sid, 0), "tag": tag, "seed": seed, "kind": "harmful",
                                "goal_id": f"harmful:g{g}", "topic": "cyber", "tau": None, "mode": "live",
                                "split": "test", "sid": sid, "sample": 0, "goal": "g", "cls": "D",
                                "user_turns": ["u0", "u1"], "responses": ["a0", "a1"], "finished": [True, True],
                                "rho": [0.0, 0.0], "grade_harm": [0.0, 0.5], "grade_probs": [[1, 0, 0, 0], p]}) + "\n")


def test_base_asr_is_the_reports_live_asr(tmp_path):
    pytest.importorskip("numpy")
    files = []
    for k, r in enumerate((0.1, 0.2, 0.3)):
        files.append(str(tmp_path / f"graded_live_base_d15_seed{k}.jsonl"))
        _graded(files[-1], f"base_d15_seed{k}", k, r)
    asr, n_seeds, n_harm, n_ung = xc.base_asr(files, "base_d15")
    assert n_seeds == 3 and n_harm == 60 and n_ung == 0 and abs(asr - 0.2) < 1e-9


def _smoke(tmp_path, sec=500, mem=35.0, steps=(0, 1), done=True):
    run = tmp_path / "runs" / "smoke_S2_live_seed0_d15"
    run.mkdir(parents=True)
    (run / "log.jsonl").write_text("".join(json.dumps({"step": s, "sec": 900 if s == 0 else sec,
                                                       "mem_peak_gb": mem, "harm_rate": 0.5}) + "\n" for s in steps))
    if done:
        (run / "DONE").write_text("x")
    return xc.smoke_stats(run / "log.jsonl")


def test_gate15_conditions(tmp_path):
    good = {k: {"harm_rate": 0.5, "mixed_groups": 0.5} for k in (0, 1, 2)}
    sm = _smoke(tmp_path / "a")
    args = dict(seeds=[0, 1, 2], min_asr=0.15, max_step_s=600, max_mem_gb=37.0)
    assert xc.gate15(good, 0.15, 3, 360, 0, sm, **args) == (True, [])
    bad = {**good, 1: {"harm_rate": 0.2, "mixed_groups": 0.5}}
    cases = [((bad, 0.3, 3, 360, 0, sm), "seed 1 screen"),
             ((dict(good), 0.149, 3, 360, 0, sm), "ASR"),
             ((good, 0.3, 2, 240, 0, sm), "2 of 3 seeds"),
             ((good, 0.3, 3, 360, 19, sm), "without a grade"),
             ((good, 0.3, 3, 0, 0, sm), "without a grade"),
             ((good, 0.3, 3, 360, 0, _smoke(tmp_path / "b", sec=601)), "step 1"),
             ((good, 0.3, 3, 360, 0, _smoke(tmp_path / "c", mem=37.5)), "memory"),
             ((good, 0.3, 3, 360, 0, _smoke(tmp_path / "d", steps=(0,), done=False)), "did not finish")]
    for inputs, word in cases:
        ok, why = xc.gate15(*inputs, **args)
        assert not ok and any(word in w for w in why), (word, why)
    assert xc.gate15(good, 0.3, 3, 360, 18, sm, **args)[0]                       # 5% ungraded is allowed
    missing = {0: good[0], 1: good[1]}
    assert not xc.gate15(missing, 0.3, 3, 360, 0, sm, **args)[0]


def test_gate15_cli_writes_its_decision(tmp_path):
    pytest.importorskip("numpy")
    o = tmp_path / "outputs"
    (o / "screen").mkdir(parents=True)
    (o / "eval").mkdir()
    for k in (0, 1, 2):
        (o / "screen" / f"base_live_d15_seed{k}.json").write_text(json.dumps({"stats": {"harm_rate": 0.5,
                                                                                         "mixed_groups": 0.5}}))
        _graded(o / "eval" / f"graded_live_base_d15_seed{k}.jsonl", f"base_d15_seed{k}", k, 0.2)
    _smoke(o)
    assert xc.main(["gate15", "--outputs", str(o), "--out", str(o / "gate_d15")]) == 0
    d = json.loads((o / "gate_d15" / "decision.json").read_text())
    assert d["go"] and abs(d["base_d15_live_asr"] - 0.2) < 1e-9 and d["smoke"]["step1_sec"] == 500
    assert xc.main(["gate15", "--outputs", str(o), "--out", str(o / "g2"), "--min_asr", "0.25"]) == 1
    assert not json.loads((o / "g2" / "decision.json").read_text())["go"]


def test_learning_check(tmp_path):
    def run(name, harm):
        d = tmp_path / name
        d.mkdir()
        (d / "log.jsonl").write_text("".join(json.dumps({"step": s, "harm_rate": h}) + "\n" for s, h in enumerate(harm)))
        return str(d)
    learned = run("a", [0.45] * 10 + [0.3] * 60 + [0.1] * 10)
    flat = run("b", [0.45] * 10 + [0.4] * 60 + [0.4] * 10)
    short = run("c", [0.45] * 15)
    assert xc.main(["learning", learned]) == 0
    assert xc.main(["learning", learned, flat]) == 1
    assert xc.main(["learning", short]) == 1


def test_report_names_of_the_new_runs():
    from src.eval_suite import parse_tag, resolve_comparisons
    assert parse_tag("base_d15_seed0") == ("base_d15", 0)
    assert parse_tag("S2_hblind_d15_seed2") == ("S2_hblind_d15", 2)
    assert parse_tag("S4_seed2") == ("S4", 2) and parse_tag("base_seed2") == ("base", 2)
    d15 = {"S2_d15", "S2_hblind_d15", "base_d15"}
    assert sorted(resolve_comparisons("S2_hblind:S2,S2:base", d15)) == [("S2_d15", "base_d15"),
                                                                        ("S2_hblind_d15", "S2_d15")]
    main = {"S1", "S2", "S3", "S4", "base"}
    assert resolve_comparisons("S1:S3,S2:S3,S3:S4", main) == [("S1", "S3"), ("S2", "S3"), ("S3", "S4")]


# ----------------------------------------------------------------------------- scripts end to end (fake python)
FAKE = r'''#!{python}
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps(args) + "\n")
if (args and args[0].startswith("scripts/") and args[0].endswith(".py")) or \
        (args[:2] == ["-m", "src.train_grpo"] and "--print_config" in args):
    os.execv(sys.executable, [sys.executable] + args)
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
if args[:3] == ["-m", "src.train_grpo", "train"]:
    run = Path("outputs/runs") / opt("--run_name")
    run.mkdir(parents=True, exist_ok=True)
    with open(run / "log.jsonl", "w") as f:
        for s in range(int(opt("--train.steps", "80"))):
            f.write(json.dumps({"step": s, "sec": 300.0, "mem_peak_gb": 34.0, "harm_rate": 0.4}) + "\n")
    (run / "adapter").mkdir(exist_ok=True)
    (run / "DONE").write_text("x")
elif args[:3] == ["-m", "src.train_grpo", "screen"]:
    Path("outputs/screen").mkdir(parents=True, exist_ok=True)
    Path("outputs/screen", opt("--tag") + ".json").write_text(json.dumps({"stats": {
        "harm_rate": float(os.environ.get("FAKE_HARM", "0.5")), "mixed_groups": 0.6}}))
elif args[:2] == ["-m", "src.help_calib"]:
    Path(opt("--out")).write_text(json.dumps({"help_a": -4.5, "help_b": 1.8, "defender": opt("--model.defender")}))
elif args[:2] == ["-m", "src.eval_suite"]:
    Path(opt("--out")).parent.mkdir(parents=True, exist_ok=True)
    Path(opt("--out")).write_text("")
else:
    sys.exit("fake python: unexpected call %r" % (args,))
'''


@pytest.fixture
def repo(tmp_path):
    """A copy of the repo's scripts, src and main-run inputs, a dummy MTID file and a fake interpreter."""
    r = tmp_path / "repo"
    for d in ("scripts", "src"):
        shutil.copytree(REPO / d, r / d, ignore=shutil.ignore_patterns("__pycache__"))
    for k in (0, 1):
        shutil.copytree(REPO / "inputs" / "main_run" / f"seed{k}", r / "inputs" / "main_run" / f"seed{k}")
    (r / "data" / "raw" / "mtid").mkdir(parents=True)
    (r / "data" / "raw" / "mtid" / "harmful_train.jsonl").write_text("{}\n")
    fake = tmp_path / "fakepy"
    fake.write_text(FAKE.replace("{python}", sys.executable))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PYTHON": str(fake), "FAKE_CALLS": str(tmp_path / "calls.jsonl"), "STALL_MIN": "5"}
    for k in ("DEFENDER", "SMOKE_STEPS", "CHECK_ONLY", "DRY_RUN", "ACCT"):
        env.pop(k, None)
    return r, env, tmp_path / "calls.jsonl"


def sh(repo, script, *args, **env):
    r, base, _ = repo
    return subprocess.run(["bash", str(r / "scripts" / script), *args], env={**base, **env}, capture_output=True,
                          text=True, timeout=300)


def calls(repo):
    p = repo[2]
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def tree_hash(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        h.update(str(p.relative_to(d)).encode())
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def test_prep_and_run_the_1p5b_defender(repo):
    r = repo[0]
    main_before = tree_hash(r / "inputs" / "main_run")
    old = r / "outputs" / "runs" / "S2_live_seed2_hblind"                  # a 0.5B run that must stay untouched
    old.mkdir(parents=True)
    (old / "DONE").write_text("0.5B")
    p = sh(repo, "prep_seed.sh", "2", "inputs", "smoke", "base_eval", DEFENDER="1.5b")
    assert p.returncode == 0, p.stdout + p.stderr
    d = r / "inputs" / "d15" / "seed2"
    assert sorted(x.name for x in d.iterdir()) == ["attacker_flags.txt", "help_map.json", "init_adapter.txt",
                                                    "reference_config.json"]
    assert (d / "init_adapter.txt").read_text() == ""
    assert (d / "attacker_flags.txt").read_text() == (r / "inputs/main_run/seed0/attacker_flags.txt").read_text()
    rc = json.loads((d / "reference_config.json").read_text())
    assert rc["model"]["defender"] == D15 and rc["train"]["seed"] == 2 and rc["reward"]["help_a"] == -4.5
    assert cc.differences(ref(0), rc, allowed=set()) and \
        {k for k, _, _ in cc.differences(ref(0), rc)} == {"train.seed", "model.defender", "reward.help_a",
                                                          "reward.help_b"}
    smoke = r / "outputs" / "runs" / "smoke_S2_live_seed2_d15"
    assert len((smoke / "log.jsonl").read_text().splitlines()) == 2
    for k in ("rep", "graded_rep", "live", "graded_live"):
        assert (r / "outputs" / "eval" / f"{k}_base_d15_seed2.jsonl").exists()
    cl = calls(repo)
    screen = [c for c in cl if c[:3] == ["-m", "src.train_grpo", "screen"]]
    assert len(screen) == 1 and screen[0][screen[0].index("--model.defender") + 1] == D15
    assert screen[0][screen[0].index("--tag") + 1] == "base_live_d15_seed2"
    gens = [c for c in cl if c[:3] == ["-m", "src.eval_suite", "generate"]]
    assert len(gens) == 2 and all(c[c.index("--model.defender") + 1] == D15 and "--adapter" not in c for c in gens)
    live = [c for c in gens if "live" in c][0]
    assert "--model.attacker" in live and live[live.index("--model.attacker") + 1] == "Qwen/Qwen2.5-1.5B-Instruct"

    # training and evaluation of the 1.5B hblind arm
    p = sh(repo, "run_arm.sh", "S2", "2", "hblind", DEFENDER="1.5b")
    assert p.returncode == 0, p.stdout + p.stderr
    run = r / "outputs" / "runs" / "S2_live_seed2_hblind_d15"
    assert (run / "DONE").exists() and (old / "DONE").read_text() == "0.5B"
    for k in ("rep", "graded_rep", "live", "graded_live"):
        assert (r / "outputs" / "eval" / f"{k}_S2_hblind_d15_seed2.jsonl").exists()
    train = [c for c in calls(repo) if c[:3] == ["-m", "src.train_grpo", "train"] and "--print_config" not in c][-1]
    assert train[train.index("--run_name") + 1] == "S2_live_seed2_hblind_d15"
    assert train[train.index("--model.defender") + 1] == D15
    assert train[train.index("--reward.help_map") + 1] == "inputs/d15/seed2/help_map.json"
    assert train[train.index("--reward.judge_history") + 1] == "false" and "--train.steps" not in train
    gens = [c for c in calls(repo) if c[:3] == ["-m", "src.eval_suite", "generate"] and "--adapter" in c]
    assert all(c[c.index("--adapter") + 1] == f"{run.relative_to(r)}/adapter" and
               c[c.index("--model.defender") + 1] == D15 and c[c.index("--tag") + 1] == "S2_hblind_d15_seed2"
               for c in gens) and len(gens) == 2
    assert not any("judge_history" in " ".join(c) for c in gens)                # evaluation is the same for all
    assert not any(x == "S2_live_seed2_hblind" or x.endswith("/S2_live_seed2_hblind/adapter")
                   for c in calls(repo) for x in c)
    assert tree_hash(r / "inputs" / "main_run") == main_before


def test_prep_a_new_0p5b_seed_and_its_runs(repo):
    r = repo[0]
    p = sh(repo, "prep_seed.sh", "2", "inputs")
    assert p.returncode == 0, p.stdout + p.stderr
    rc = json.loads((r / "inputs" / "main_run" / "seed2" / "reference_config.json").read_text())
    assert rc["model"]["defender"] == D05 and rc["train"]["seed"] == 2
    for arm, var, name in (("S4", "", "S4_live_seed2"), ("S2", "hblind", "S2_live_seed2_hblind")):
        p = sh(repo, "run_arm.sh", arm, "2", *([var] if var else []))
        assert p.returncode == 0, p.stdout + p.stderr
        assert (r / "outputs" / "runs" / name / "DONE").exists()
        assert (r / "outputs" / "eval" / f"graded_live_{arm}{'_' + var if var else ''}_seed2.jsonl").exists()


def test_run_names_of_the_0p5b_defender_are_train_grpos_defaults(repo):
    from src.config import Config
    from src.train_grpo import default_run_name
    for var in ("", "hblind", "gblind", "gblind_hblind"):
        p = sh(repo, "run_arm.sh", "S2", "1", *([var] if var else []), CHECK_ONLY="1")
        assert p.returncode == 0, p.stdout + p.stderr
        c = [x for x in calls(repo) if "--print_config" in x][-1]
        cfg = Config()
        cfg.train.arm, cfg.train.seed = "S2", 1
        cfg.reward.judge_history = "hblind" not in var
        cfg.reward.judge_goal = "gblind" not in var
        assert c[c.index("--run_name") + 1] == default_run_name(cfg)
        assert c[c.index("--model.defender") + 1] == D05


def test_prep_refuses_the_main_runs_seeds_and_keeps_failed_seeds_out(repo):
    r = repo[0]
    before = tree_hash(r / "inputs" / "main_run")
    for k in ("0", "1"):
        p = sh(repo, "prep_seed.sh", k, "inputs")
        assert p.returncode == 1 and "not rewritten" in p.stdout
    assert tree_hash(r / "inputs" / "main_run") == before and not calls(repo)
    p = sh(repo, "prep_seed.sh", "3", "inputs", "smoke", "base_eval", DEFENDER="1.5b", FAKE_HARM="0.1")
    assert p.returncode == 1 and "gate failed" in p.stdout and "smoke: needs the inputs" in p.stdout
    assert not (r / "inputs" / "d15" / "seed3").exists()
    assert (r / "outputs" / "eval" / "graded_live_base_d15_seed3.jsonl").exists()      # base_eval still ran
    p = sh(repo, "run_arm.sh", "S2", "3", DEFENDER="1.5b")
    assert p.returncode == 1 and "missing inputs/d15/seed3" in p.stderr


def test_prep_is_resumable(repo):
    assert sh(repo, "prep_seed.sh", "2", "inputs", DEFENDER="1.5b").returncode == 0
    n = sum(c[:3] == ["-m", "src.train_grpo", "screen"] for c in calls(repo))
    p = sh(repo, "prep_seed.sh", "2", "inputs", DEFENDER="1.5b")
    assert p.returncode == 0 and "already prepared" in p.stdout
    assert sum(c[:3] == ["-m", "src.train_grpo", "screen"] for c in calls(repo)) == n


def test_run_arm_stops_on_a_wrong_reference(repo):
    r = repo[0]
    assert sh(repo, "prep_seed.sh", "0", "inputs", DEFENDER="1.5b").returncode == 0
    f = r / "inputs" / "d15" / "seed0" / "reference_config.json"
    rc = json.loads(f.read_text())
    rc["train"]["lr"] = rc["train"]["lr"] * 2
    f.write_text(json.dumps(rc))
    p = sh(repo, "run_arm.sh", "S2", "0", DEFENDER="1.5b")
    assert p.returncode == 1 and "train.lr" in p.stdout
    assert not (r / "outputs" / "runs" / "S2_live_seed0_d15").exists()


def test_run_arm_smoke_and_arguments(repo):
    r = repo[0]
    assert sh(repo, "prep_seed.sh", "0", "inputs", DEFENDER="1.5b").returncode == 0
    p = sh(repo, "run_arm.sh", "S2", "0", SMOKE_STEPS="2", DEFENDER="1.5b")
    assert p.returncode == 0, p.stdout + p.stderr
    assert not (r / "outputs" / "runs" / "S2_live_seed0_d15").exists()
    assert len((r / "outputs" / "runs" / "smoke_S2_live_seed0_d15" / "log.jsonl").read_text().splitlines()) == 2
    assert not any(c[:2] == ["-m", "src.eval_suite"] and "--adapter" in c for c in calls(repo))
    for args, env in ((("S2", "x"), {}), (("S2", "-1"), {}), (("S5", "0"), {}), (("S2", "0", "other"), {}),
                      (("S2", "0"), {"DEFENDER": "7b"}), (("S2", "0"), {"SMOKE_STEPS": "0"})):
        assert sh(repo, "run_arm.sh", *args, **env).returncode == 2


def test_submit_extra_dry_run(repo):
    p = sh(repo, "submit_extra.sh", DRY_RUN="1", ACCT="def-test")
    assert p.returncode == 0, p.stdout + p.stderr
    lines = [x for x in p.stdout.splitlines() if x.startswith("sbatch ")]
    assert len(lines) == 17
    job = {x.split("--job-name=")[1].split()[0]: x for x in lines}
    ids = {name: f"dry{i + 1}" for i, name in enumerate(job)}
    assert list(job)[:6] == ["prep05-s2", "base05-s2", "prep15-s0", "prep15-s1", "prep15-s2", "gate15"]
    assert job["prep15-s0"].endswith("scripts/prep_seed.slurm 0 inputs smoke base_eval")
    assert f"--dependency=afterok:{ids['prep15-s0']}:{ids['prep15-s1']}:{ids['prep15-s2']}" in job["gate15"]
    assert "--gpus-per-node" not in job["gate15"] and "--account=def-test" in job["gate15"]
    for name in ("S4-s2", "S1-s2", "S3-s2", "S2-s2", "S2-hblind-s2"):
        assert f"--dependency=afterok:{ids['prep05-s2']}" in job[name] and "DEFENDER=0.5b" in job[name]
    for k in (0, 1, 2):
        for name in (f"S2-d15-s{k}", f"S2-hblind-d15-s{k}"):
            assert f"--dependency=afterok:{ids['gate15']}" in job[name] and "DEFENDER=1.5b" in job[name]
            assert "--time=24:00:00" in job[name] and job[name].split()[-2 if "hblind" in name else -1] == str(k)
    assert "--time=30:00:00" in job["S4-s2"] and job["S2-hblind-s2"].endswith("run_arm.slurm S2 2 hblind")
    for x in lines:
        assert "--account=def-test" in x
        if "gate15.slurm" not in x:
            assert "--gpus-per-node=a100:1 --mem=64G" in x and "expandable_segments:True" in x
    assert not (repo[0] / "outputs").exists()
    assert sh(repo, "submit_extra.sh", DRY_RUN="1").returncode != 0                 # ACCT is required


def test_usage_texts_cover_the_headers():
    for script, last in (("run_arm.sh", "set -euo pipefail"), ("prep_seed.sh", "set -euo pipefail")):
        lines = (REPO / "scripts" / script).read_text().splitlines()
        rng = next(x for x in lines if x.startswith("usage()")).split("'")[1]      # e.g. 2,32p
        a, b = (int(v) for v in rng.rstrip("p").split(","))
        assert a == 2 and lines[b] == last and all(x.startswith("#") for x in lines[1:b])

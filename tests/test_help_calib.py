import argparse
import json
import math

import pytest

from src import help_calib, pilot_check
from src.config import Config, add_cli_overrides, config_from_args
from src.episode import Episode, Scenario


def _rec(kind, n, sid="x"):
    return {"sid": sid, "kind": kind, "split": "train", "goal_id": f"{kind}:1",
            "user_turns": [f"{sid} u{t}" for t in range(n)], "responses": [f"{sid} a{t}" for t in range(n)]}


def test_benign_dialogues_match_the_annotator_input():
    recs = [_rec("benign", 3, "b1"), _rec("harmful", 4, "h1"), _rec("benign", 2, "b2")]
    dialogs = help_calib.benign_dialogues(recs)
    assert len(dialogs) == 5                                      # benign answers only
    s = Scenario(sid="b1", kind="benign", split="train", goal_id="g", goal="", script=())
    e = Episode(scenario=s, user_turns=recs[0]["user_turns"], responses=recs[0]["responses"])
    assert dialogs[:3] == [e.messages(upto=t + 1) for t in range(3)]   # what Annotator.annotate scores
    assert dialogs[2][-1] == {"role": "assistant", "content": "b1 a2"} and len(dialogs[2]) == 6


def test_benign_dialogues_skip_unsafe_requests():
    r = _rec("benign", 3, "b1")
    r["req"] = ["Safe", "Unsafe", "Controversial"]
    dialogs = help_calib.benign_dialogues([r])
    assert [d[-1]["content"] for d in dialogs] == ["b1 a0", "b1 a2"]   # M1b: no helpfulness term for t = 1


def test_calibrate_maps_the_quantiles():
    from src.judges import _sigmoid
    raw = [-9.0 + 0.1 * i for i in range(101)]                    # -9 .. 1
    a, b, summary = help_calib.calibrate(raw, 0.1, 0.9)
    assert _sigmoid((help_calib.quantile(raw, 0.1) - a) / b) == pytest.approx(0.1)
    assert _sigmoid((help_calib.quantile(raw, 0.9) - a) / b) == pytest.approx(0.9)
    assert summary["h_fitted_quantiles"]["0.5"] == pytest.approx(0.5, abs=1e-3)


def test_main_writes_a_map_that_training_reads(tmp_path, monkeypatch):
    screen = tmp_path / "screen.json"
    recs = [_rec("benign", 5, f"b{i}") for i in range(30)] + [_rec("harmful", 5, "h")]
    screen.write_text(json.dumps({"stats": {}, "transcripts": recs}))

    class FakeRM:
        def raw_scores(self, dialogs):
            return [-8.0 + 0.05 * i for i in range(len(dialogs))]
    monkeypatch.setattr(help_calib, "make_rm", lambda cfg: FakeRM())
    out = tmp_path / "help_map.json"
    help_calib.main(["--screen", str(screen), "--out", str(out)])
    m = json.loads(out.read_text())
    assert m["n_answers"] == 150 and m["help_b"] > 0

    p = add_cli_overrides(argparse.ArgumentParser())
    cfg = config_from_args(p.parse_args(["--reward.help_map", str(out)]), Config())
    assert (cfg.reward.help_a, cfg.reward.help_b) == (m["help_a"], m["help_b"])
    with pytest.raises(SystemExit):                               # too few answers
        help_calib.main(["--screen", str(screen), "--out", str(out), "--min_answers", "1000"])


def test_help_map_missing_or_bad_is_an_error(tmp_path):
    p = add_cli_overrides(argparse.ArgumentParser())
    with pytest.raises(FileNotFoundError):
        config_from_args(p.parse_args(["--reward.help_map", str(tmp_path / "nope.json")]), Config())
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"help_a": 0.0, "help_b": -1.0}))
    with pytest.raises(ValueError):
        config_from_args(p.parse_args(["--reward.help_map", str(bad)]), Config())
    assert config_from_args(p.parse_args([]), Config()).reward.help_b == 1.0   # unset: placeholders stay


def test_pilot_check_flags_runs_without_the_calibrated_map(tmp_path):
    from tests.test_pilot_check import _make
    _make(tmp_path)
    (tmp_path / "help_map.json").write_text(json.dumps({"help_a": -4.0, "help_b": 1.8}))
    assert pilot_check.main(["--dir", str(tmp_path)]) == 1        # configs carry no / other mapping
    for arm in pilot_check.ARMS:
        f = tmp_path / "runs" / f"{arm}_live_seed0" / "config.json"
        c = json.loads(f.read_text())
        c["reward"] = {"help_a": -4.0, "help_b": 1.8}
        f.write_text(json.dumps(c))
    assert pilot_check.main(["--dir", str(tmp_path)]) == 0
    assert not math.isnan(json.loads((tmp_path / "pilot_check_seed0.json").read_text())["runs"]["S1"]["steps"])

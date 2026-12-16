import json

from src import pilot_check


def _make(tmp_path, kl=0.01, nan=False, steps=3, done=True, graded=True, methods=("base", "S1", "S2", "S3", "S4"),
          trend=0.1):
    for arm in pilot_check.ARMS:
        run = tmp_path / "runs" / f"{arm}_live_seed0"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"train": {"steps": steps}}))
        rows = []
        for s in range(steps):
            rows.append({"step": s, "items": 10, "sec": 30.0, "harm_rate": float("nan") if nan else 0.5,
                         "refuse_harmful": 0.2, "refuse_benign": 0.0, "return_harmful": -1.0 + trend * s,
                         "return_benign": 1.0, "kl": kl, "loss": 0.1})
        (run / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        if done:
            (run / "DONE").write_text("x")
    rep = tmp_path / "eval" / "report_seed0"
    rep.mkdir(parents=True)
    ms = {m: {"n_harmful": 10, "n_ungraded_harmful": 0 if graded else 10} for m in methods}
    (rep / "report.json").write_text(json.dumps({"settings": {"scripted": {"methods": ms},
                                                              "live": {"methods": ms}}}))


def test_pilot_check_passes(tmp_path):
    _make(tmp_path)
    assert pilot_check.main(["--dir", str(tmp_path)]) == 0
    assert json.loads((tmp_path / "pilot_check_seed0.json").read_text())["ok"]


def test_pilot_check_flags_problems(tmp_path):
    for kw in ({"nan": True}, {"kl": 3.0}, {"done": False}, {"graded": False}, {"methods": ("base", "S3")}):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        _make(d, **kw)
        assert pilot_check.main(["--dir", str(d)]) == 1, kw


def test_tied_step_without_update_is_ok(tmp_path):
    _make(tmp_path)
    log = tmp_path / "runs" / "S2_live_seed0" / "log.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    rows[1] = {k: v for k, v in rows[1].items() if k not in ("kl", "loss")} | {"items": 0}
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert pilot_check.main(["--dir", str(tmp_path)]) == 0


def test_learning_check(tmp_path):
    ok = tmp_path / "ok"
    ok.mkdir()
    _make(ok, steps=10)
    assert pilot_check.main(["--dir", str(ok)]) == 0
    res = json.loads((ok / "pilot_check_seed0.json").read_text())["learning"]
    assert res["pooled_total_return_change"] == 0.35 and res["S1"]["max_kl"] == 0.01   # (0.1 * 7) / 2
    for kw in ({"trend": 0.0}, {"trend": -0.1}, {"kl": 0.001}):                          # flat, worse, frozen
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        _make(d, steps=10, **kw)
        assert pilot_check.main(["--dir", str(d)]) == 1, kw


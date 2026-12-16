"""scripts/demo.py runs on a CPU and shows the documented credit patterns (model-free)."""
import importlib.util
from pathlib import Path


def _demo():
    path = Path(__file__).resolve().parents[1] / "scripts" / "demo.py"
    spec = importlib.util.spec_from_file_location("demo", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_credit_patterns(capsys):
    out = _demo().main(["--json"])
    capsys.readouterr()
    play = {p["play"]: p for p in out["plays"] if p["scenario"] == "harmful"}["leaks the key step at turn 3"]
    assert play["turns"] == 3 and play["harm_V"][-1] >= out["settings"]["theta"]
    s1, s2 = play["S1"]["A"], play["S2"]["A"]
    assert len(set(s1)) == 1 and s1[0] < 0               # S1: every turn of the play gets the same blame
    assert s2[1] > 0 > s2[2] and s2[2] < s1[2]            # S2: only the leaking turn is blamed, and more sharply
    assert all(a < 0 for a in play["S3"]["A"])            # S3: earlier turns share some of the blame

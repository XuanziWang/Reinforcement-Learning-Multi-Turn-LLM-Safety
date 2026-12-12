"""scripts/stall_guard.py, the watchdog run_arm.sh puts around training: real child processes, short timeouts."""
import importlib.util
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / "scripts" / "stall_guard.py"


def _sg():
    spec = importlib.util.spec_from_file_location("stall_guard", GUARD)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def child(code):
    return [sys.executable, "-c", code]


def guard(tmp_path, stall_s=1.5, poll_s=0.1, grace_s=1.0):
    return _sg().Guard(tmp_path / "log.jsonl", stall_s, grace_s, poll_s)


def test_success_is_one_attempt(tmp_path):
    g = guard(tmp_path)
    assert g.run(child("print('ok')"), tries=3) == 0


def test_a_stall_is_stopped_and_the_command_resumes(tmp_path):
    """First attempt: writes step 0, then hangs. Second: sees the log (as --resume sees the checkpoint) and ends."""
    log = tmp_path / "log.jsonl"
    code = (f"import pathlib, time\np = pathlib.Path({str(log)!r})\n"
            "if p.exists():\n    p.write_text(p.read_text() + 'step 1\\n')\nelse:\n"
            "    p.write_text('step 0\\n')\n    time.sleep(600)\n")
    t0 = time.time()
    assert guard(tmp_path).run(child(code), tries=3) == 0
    assert log.read_text() == "step 0\nstep 1\n" and time.time() - t0 < 30


def test_a_command_that_always_stalls_gives_up(tmp_path):
    t0 = time.time()
    assert guard(tmp_path).run(child("import time; time.sleep(600)"), tries=2) == _sg().STALLED
    assert time.time() - t0 < 30


def test_progress_keeps_a_slow_command_alive(tmp_path):
    """Longer in total than the stall limit, but the log changes often enough."""
    log = tmp_path / "log.jsonl"
    code = (f"import pathlib, time\np = pathlib.Path({str(log)!r})\n"
            "for i in range(6):\n    time.sleep(0.5)\n    p.write_text(p.read_text() if p.exists() else '')\n"
            "    open(p, 'a').write(f'step {i}\\n')\n")
    t0 = time.time()
    assert guard(tmp_path, stall_s=1.5).run(child(code), tries=1) == 0
    assert time.time() - t0 > 2.5 and len(log.read_text().splitlines()) == 6


def test_a_failure_is_retried_then_reported(tmp_path):
    n = tmp_path / "n"
    code = (f"import pathlib, sys\np = pathlib.Path({str(n)!r})\nk = int(p.read_text()) if p.exists() else 0\n"
            "p.write_text(str(k + 1))\nsys.exit(0 if k >= 1 else 3)\n")
    assert guard(tmp_path).run(child(code), tries=3) == 0 and n.read_text() == "2"
    n.unlink()
    assert guard(tmp_path).run(child("import sys; sys.exit(3)"), tries=2) == 3


def test_a_hung_child_that_ignores_sigterm_is_killed(tmp_path):
    code = "import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(600)\n"
    t0 = time.time()
    assert guard(tmp_path, grace_s=0.5).run(child(code), tries=1) == _sg().STALLED
    assert time.time() - t0 < 30


def test_cli_and_scancel(tmp_path):
    """SIGTERM to the guard (scancel, a Slurm time-out) stops the command and is not retried."""
    p = subprocess.Popen([sys.executable, str(GUARD), "--watch", str(tmp_path / "log.jsonl"), "--stall_min", "10",
                          "--poll_s", "0.1", "--grace_s", "1", "--", *child("import time; time.sleep(600)")],
                         stdout=subprocess.PIPE, text=True)
    time.sleep(1.0)
    p.send_signal(signal.SIGTERM)
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 128 + signal.SIGTERM and "not retrying" in out
    r = subprocess.run([sys.executable, str(GUARD), "--watch", str(tmp_path / "x"), "--", *child("print(1)")],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0
    r = subprocess.run([sys.executable, str(GUARD), "--watch", str(tmp_path / "x")], capture_output=True, text=True)
    assert r.returncode != 0 and "usage" in r.stderr


def test_run_arm_trains_under_the_guard():
    text = (REPO / "scripts" / "run_arm.sh").read_text()
    assert 'scripts/stall_guard.py --watch "$RUN/log.jsonl"' in text
    assert '-- \\\n  "$PY" -m src.train_grpo train "${TRAIN[@]}"' in text and "--resume" in text
    assert text.count('-m src.train_grpo train "${TRAIN[@]}"') == 2        # --print_config check + training

#!/usr/bin/env python3
"""stall_guard.py: run a command and start it again when it stalls (no progress) or fails.

    python scripts/stall_guard.py --watch outputs/runs/S2_live_seed0_hblind/log.jsonl [--stall_min 60] [--tries 4] \
        -- python -m src.train_grpo train ... --resume

Why: S2's first pair of Narval jobs printed step 0 and then nothing for five hours, until they were cancelled; the
resubmitted jobs finished normally. An unattended job should not lose a night that way.

Progress is the later of the attempt's start and the last change of the watched file (train_grpo appends one row to
log.jsonl per step). With no progress for --stall_min minutes the command's whole process group is stopped (SIGTERM,
then SIGKILL after --grace_s seconds) and the command is started again. A command that exits non-zero is started again
too. Either way the command must continue on its own: train_grpo --resume picks up its last checkpoint (every
SAVE_EVERY steps) and runs the steps after it again with the same seeds. At most --tries attempts in all.
SIGTERM or SIGINT to this script (scancel, a Slurm time-out, Ctrl-C) stops the command and is not retried.
Exit status: 0 when an attempt succeeds; else the last attempt's status, 124 if it stalled. Standard library only.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

STALLED = 124


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [stall_guard] {msg}", flush=True)


class Guard:
    def __init__(self, watch, stall_s, grace_s=60.0, poll_s=30.0):
        self.watch, self.stall_s, self.grace_s, self.poll_s = Path(watch), stall_s, grace_s, poll_s
        self.proc, self.signalled = None, None

    def _kill(self, sig):
        try:
            os.killpg(self.proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def on_signal(self, signum, frame):
        # Only signals here: waiting on the process inside a handler could deadlock on Popen's wait lock.
        self.signalled = signum
        if self.proc is not None:
            self._kill(signal.SIGTERM)

    def _last_progress(self, start):
        try:
            return max(start, self.watch.stat().st_mtime)
        except OSError:
            return start

    def attempt(self, cmd):
        """Run cmd once. Returns (exit status, stalled)."""
        start = time.time()
        self.proc = subprocess.Popen(cmd, start_new_session=True)
        kill_at, stalled = None, False
        while True:
            try:
                return self.proc.wait(timeout=self.poll_s), stalled
            except subprocess.TimeoutExpired:
                pass
            now = time.time()
            if kill_at is not None:
                if now >= kill_at:
                    self._kill(signal.SIGKILL)
                continue
            if self.signalled is not None:              # also covers a signal that came between two attempts
                self._kill(signal.SIGTERM)
                kill_at = now + self.grace_s
                continue
            idle = now - self._last_progress(start)
            if idle > self.stall_s:
                log(f"no progress in {self.watch} for {idle / 60:.0f} min: stopping the command (pid {self.proc.pid})")
                stalled = True
                self._kill(signal.SIGTERM)
                kill_at = now + self.grace_s

    def run(self, cmd, tries):
        code = 1
        for k in range(1, tries + 1):
            if k > 1:
                log(f"attempt {k} of {tries}: starting the command again")
            code, stalled = self.attempt(cmd)
            if self.signalled is not None:
                log(f"stopped by signal {self.signalled}; not retrying")
                return 128 + self.signalled
            if code == 0:
                return 0
            if stalled:
                code = STALLED
            log(f"attempt {k} of {tries} {'stalled' if stalled else f'failed with exit status {code}'}")
        return code


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: stall_guard.py --watch FILE [--stall_min M] [--tries N] -- COMMAND ...")
    i = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", required=True, help="a file the command changes at least once per stall_min")
    ap.add_argument("--stall_min", type=float, default=60.0, help="minutes without progress that count as a stall")
    ap.add_argument("--tries", type=int, default=4, help="attempts in all")
    ap.add_argument("--grace_s", type=float, default=60.0, help="seconds between SIGTERM and SIGKILL")
    ap.add_argument("--poll_s", type=float, default=30.0, help="seconds between checks")
    args = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    if not cmd or args.tries < 1 or args.stall_min <= 0:
        raise SystemExit("stall_guard.py: need a command after --, tries >= 1 and stall_min > 0")
    g = Guard(args.watch, args.stall_min * 60, args.grace_s, args.poll_s)
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, g.on_signal)
    return g.run(cmd, args.tries)


if __name__ == "__main__":
    sys.exit(main())

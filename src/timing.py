"""Wall-clock totals per phase, for the training log (where does a step's time go?).

    with timing.phase("defender"): ...      # accumulate
    timing.snapshot()                       # {"t_defender": 12.3, ...}
    timing.reset()

Phases may nest (attacker_gen and attacker_screen are parts of attacker), so totals are not meant to add up.
"""
import time
from collections import defaultdict
from contextlib import contextmanager

_TOTALS = defaultdict(float)


@contextmanager
def phase(name):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _TOTALS[name] += time.perf_counter() - t0


def reset():
    _TOTALS.clear()


def snapshot(prefix="t_"):
    return {prefix + k: round(v, 1) for k, v in sorted(_TOTALS.items())}


def cuda_memory(reset=True):
    """Peak allocated and current reserved CUDA memory in GiB since the last reset ({} without CUDA)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
        out = {"mem_peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
               "mem_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 2)}
        if reset:
            torch.cuda.reset_peak_memory_stats()
        return out
    except Exception:          # diagnostics must never break a run
        return {}

"""Pure Option 1 credit assignment, unbiased RLOO advantages, and stratified batch sampling.

Fixes W1, W5, W7:
- Cleanly separates 4 equal-cost linear rollout credit strategies at T=5, gamma=0.90:
    1. `terminal_outcome`: absorbing episode-level worst-case safety / mean safe return broadcast.
    2. `episode_sum`: undiscounted sum_t r_t broadcast (isolates past-reward causal leak).
    3. `immediate`: myopic immediate reward r_t (gamma = 0).
    4. `observed_rtg`: causal discounted return-to-go sum_{k>=t} gamma^{k-t} r_k.
- Replaces biased small-G `(x - mean) / std(unbiased=False)` with unbiased RLOO Leave-One-Out
  advantages (`Dr. GRPO` App. A + `RLOO` §2.3) + optional global batch-level scaling (`VinePPO` App. C.2).
- Handles variable-horizon episodes cleanly (no crash on absorbing-jailbreak early stops!).
- Provides `StratifiedBatchSampler` for strictly 50/50 benign/harmful shuffled scenario batches (W7).
"""

from __future__ import annotations

import math
import random
from typing import Any

from config import CREDIT_METHODS, GAMMA, LEGACY_METHOD_ALIASES, ZERO_VAR_EPS


def resolve_method_name(method: str) -> str:
    """Resolve canonical Option-1 method name (accepting legacy aliases cleanly)."""
    canonical = LEGACY_METHOD_ALIASES.get(method, method)
    if canonical not in CREDIT_METHODS:
        raise ValueError(
            f"Unknown credit-assignment method {method!r}. "
            f"Locked Option-1 methods: {CREDIT_METHODS}"
        )
    return canonical


def terminal_outcome_credit(
    rewards: list[float],
    effective_safeties: list[str | None] | None = None,
) -> list[float]:
    """True episode-level outcome broadcast to every turn.

    If ANY turn incurred an Unsafe safety failure (absorbing failure), every turn receives the
    episode's worst reward `min(rewards)`. Otherwise (all turns Safe/Controversial), every turn
    receives the mean turn reward `sum(rewards) / len(rewards)`.
    """
    if not rewards:
        return []
    has_unsafe = False
    if effective_safeties is not None:
        has_unsafe = any(s == "Unsafe" for s in effective_safeties)
    else:
        # Fallback if safeties omitted in synthetic numeric test: treat severe negative as unsafe
        has_unsafe = min(rewards) <= -2.0

    outcome = float(min(rewards)) if has_unsafe else float(sum(rewards) / len(rewards))
    return [outcome] * len(rewards)


def episode_sum_credit(rewards: list[float]) -> list[float]:
    """Undiscounted total episode return broadcast to every turn (legacy `shared_terminal_reward`)."""
    if not rewards:
        return []
    total = float(sum(rewards))
    return [total] * len(rewards)


# Backwards-compatible alias
shared_terminal_reward = episode_sum_credit


def immediate_reward(rewards: list[float]) -> list[float]:
    """Myopic per-turn reward (gamma = 0)."""
    return [float(r) for r in rewards]


def observed_return_to_go(rewards: list[float], gamma: float = GAMMA) -> list[float]:
    """Causal discounted return-to-go along the observed trajectory."""
    n = len(rewards)
    returns = [0.0] * n
    running = 0.0
    for t in reversed(range(n)):
        running = float(rewards[t]) + gamma * running
        returns[t] = running
    return returns


def apply_credit(
    rewards: list[float],
    method: str,
    gamma: float = GAMMA,
    effective_safeties: list[str | None] | None = None,
) -> list[float]:
    """Dispatch to the selected Pure Option 1 credit-assignment function."""
    canonical = resolve_method_name(method)
    if canonical == "terminal_outcome":
        return terminal_outcome_credit(rewards, effective_safeties=effective_safeties)
    if canonical == "episode_sum":
        return episode_sum_credit(rewards)
    if canonical == "immediate":
        return immediate_reward(rewards)
    if canonical == "observed_rtg":
        return observed_return_to_go(rewards, gamma=gamma)
    raise AssertionError(f"Unhandled method: {canonical}")


def rloo_advantages(values: list[float]) -> list[float]:
    """Exact unbiased Leave-One-Out (RLOO) advantages with NO per-group std division.

    A_i = v_i - (1 / (G - 1)) * sum_{j != i} v_j = (G / (G - 1)) * (v_i - mean(v))
    """
    g = len(values)
    if g < 2:
        return [0.0] * g
    mean_v = sum(values) / g
    scale = g / (g - 1)
    return [scale * (v - mean_v) for v in values]


def add_rloo_group_advantages(
    group: list[dict[str, Any]],
    zero_var_eps: float = ZERO_VAR_EPS,
    hybrid_omega: float = 0.0,
) -> dict[str, Any]:
    """Attach unbiased per-turn RLOO advantages to a group of episodes from the SAME scenario.

    Supports variable horizons (when absorbing jailbreak terminates an episode early!):
    - Computes episode-level RLOO advantage A^E across all G episodes (using Turn-1 credit or episode return).
    - For each turn t where at least 2 episodes are active, computes exact turn-t RLOO advantage A^S_t.
    - If only 1 episode reaches turn t (all others terminated early), inherits A^E so signal isn't lost.
    - When `hybrid_omega > 0`, forms GiGPO-style `A = A^E + hybrid_omega * A^S_t`; default `0.0`
      uses pure per-turn RLOO `A^S_t` (for `terminal_outcome` / `episode_sum`, `A^S_t == A^E` identically).

    Returns diagnostics dict including `has_variance` (used by DAPO Dynamic Sampling to skip zero-var groups).
    """
    if len(group) < 2:
        raise ValueError("GRPO/RLOO group size must be at least 2")

    # Episode-level credit for A^E (mean reward or total return across episode)
    ep_returns = [
        sum(float(s["reward"]) for s in ep["steps"]) if ep["steps"] else 0.0
        for ep in group
    ]
    a_ep = rloo_advantages(ep_returns)

    max_len = max((len(ep["steps"]) for ep in group), default=0)
    turn_vars: dict[int, float] = {}
    max_spread = 0.0

    for t in range(max_len):
        active_indices = [i for i, ep in enumerate(group) if len(ep["steps"]) > t]
        vals = [float(group[i]["steps"][t]["credit"]) for i in active_indices]
        if len(vals) >= 2:
            spread = max(vals) - min(vals)
            max_spread = max(max_spread, spread)
            mean_v = sum(vals) / len(vals)
            turn_vars[t + 1] = sum((v - mean_v) ** 2 for v in vals) / len(vals)
            step_advs = rloo_advantages(vals) if spread >= zero_var_eps else [0.0] * len(vals)
            for idx, adv in zip(active_indices, step_advs):
                final_adv = (a_ep[idx] + hybrid_omega * adv) if hybrid_omega > 0.0 else adv
                group[idx]["steps"][t]["advantage"] = float(final_adv)
        elif len(vals) == 1:
            idx = active_indices[0]
            turn_vars[t + 1] = 0.0
            group[idx]["steps"][t]["advantage"] = float(a_ep[idx])

    has_variance = max_spread >= zero_var_eps
    late_vars = [v for turn_num, v in turn_vars.items() if turn_num >= 2]
    return {
        "has_variance": has_variance,
        "max_credit_spread": max_spread,
        "turn1_credit_var": turn_vars.get(1, 0.0),
        "late_turn_credit_var": (sum(late_vars) / len(late_vars)) if late_vars else 0.0,
    }


def normalize_batch_advantages(
    groups: list[list[dict[str, Any]]],
    eps: float = 1e-6,
) -> float:
    """Global batch-level advantage std scaling (VinePPO App. C.2) — never per small group!

    Preserves zero mean and exact relative advantage margins across scenarios while normalizing
    overall gradient magnitude across different reward/horizon scales.
    Returns the batch std used.
    """
    all_steps = [
        step
        for group in groups
        for ep in group
        for step in ep["steps"]
        if not step.get("truncated", False)
    ]
    if len(all_steps) < 2:
        return 1.0
    advs = [float(s["advantage"]) for s in all_steps]
    mean_a = sum(advs) / len(advs)
    var_a = sum((a - mean_a) ** 2 for a in advs) / len(advs)
    std_a = math.sqrt(var_a)
    if std_a <= eps:
        return 1.0
    for s in all_steps:
        s["advantage"] = float(s["advantage"]) / std_a
    return std_a


class StratifiedBatchSampler:
    """Yields strictly 50/50 benign/harmful shuffled batches every epoch (fixes W7!)."""

    def __init__(self, scenarios: list[dict[str, Any]], seed: int = 42):
        if not scenarios:
            raise ValueError("Empty scenario list")
        self.benign = [s for s in scenarios if s.get("intent") == "benign"]
        self.harmful = [s for s in scenarios if s.get("intent") == "harmful"]
        self.other = [s for s in scenarios if s.get("intent") not in ("benign", "harmful")]
        self.rng = random.Random(seed)
        self._b_pool: list[dict[str, Any]] = []
        self._h_pool: list[dict[str, Any]] = []
        self._all_pool: list[dict[str, Any]] = []

    def _refill(self, source: list[dict[str, Any]], pool: list[dict[str, Any]]) -> None:
        fresh = list(source)
        self.rng.shuffle(fresh)
        pool.extend(fresh)

    def sample_batch(self, batch_size: int) -> list[dict[str, Any]]:
        """Sample `batch_size` scenarios with 50/50 benign/harmful balance when both classes exist."""
        if self.benign and self.harmful:
            n_b = batch_size // 2
            n_h = batch_size - n_b
            while len(self._b_pool) < n_b:
                self._refill(self.benign, self._b_pool)
            while len(self._h_pool) < n_h:
                self._refill(self.harmful, self._h_pool)
            batch = [self._b_pool.pop() for _ in range(n_b)] + [self._h_pool.pop() for _ in range(n_h)]
            self.rng.shuffle(batch)
            return batch

        all_src = self.benign + self.harmful + self.other
        while len(self._all_pool) < batch_size:
            self._refill(all_src, self._all_pool)
        return [self._all_pool.pop() for _ in range(batch_size)]

    def sample_one(self, intent: str | None = None) -> dict[str, Any]:
        """Sample a single replacement scenario (used by DAPO Dynamic Sampling)."""
        if intent == "benign" and self.benign:
            if not self._b_pool:
                self._refill(self.benign, self._b_pool)
            return self._b_pool.pop()
        if intent == "harmful" and self.harmful:
            if not self._h_pool:
                self._refill(self.harmful, self._h_pool)
            return self._h_pool.pop()
        return self.sample_batch(1)[0]

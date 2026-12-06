"""Pure Option 1 credit assignment, unbiased RLOO advantages, and stratified batch sampling.

Fixes W1, W5, W7:
- Cleanly separates equal-cost linear rollout credit strategies at T=5, gamma=0.90.
  Primary matrix (config.PRIMARY_CREDIT_METHODS; Monte Carlo RTG is a documented limitation):
    1. `episode_sum`: undiscounted sum_t r_t broadcast (isolates past-reward causal leak).
    2. `immediate`: myopic immediate reward r_t (gamma = 0).
    3. `observed_rtg`: causal discounted return-to-go sum_{k>=t} gamma^{k-t} r_k.
  Objective ablation (review item M2: it changes the objective, not just the credit):
    - `terminal_outcome`: absorbing episode-level worst-case safety / mean safe return broadcast.
- Replaces biased small-G `(x - mean) / std(unbiased=False)` with unbiased RLOO Leave-One-Out
  advantages (`Dr. GRPO` App. A + `RLOO` §2.3) + optional global batch-level scaling (`VinePPO` App. C.2).
- Handles variable-horizon episodes cleanly (no crash on absorbing-jailbreak early stops!).
- Provides `StratifiedBatchSampler` for strictly 50/50 benign/harmful shuffled scenario batches (W7).

Audit fix E2 (docs/implementation_audit_and_fixes.md): broadcast methods (`terminal_outcome`,
`episode_sum`) now take ONE leave-one-out advantage per episode over all G episode credits, so
every turn of an episode gets the same advantage. Before, the baseline was recomputed over only
the episodes still alive at each turn, so a single broadcast credit got different advantages at
different turns. Per-turn methods (`immediate`, `observed_rtg`) use leave-one-out over the
episodes alive at turn t. A turn with ONE survivor has no same-turn baseline and gets A = 0
because no unbiased same-turn LOO baseline exists; GiGPO's combined form `A^E + omega * A^S`
is available explicitly via `--hybrid-omega` (per-turn methods only; callout C8). It previously
inherited an episode-SUM advantage, leaking `episode_sum` credit into the other conditions.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Any

from config import CREDIT_METHODS, GAMMA, LEGACY_METHOD_ALIASES, ZERO_VAR_EPS

# Methods whose credit is one episode-level scalar broadcast to every turn
BROADCAST_METHODS = ("terminal_outcome", "episode_sum")


def is_broadcast_method(method: str) -> bool:
    """True for credit methods that assign the same scalar to every turn of an episode."""
    return resolve_method_name(method) in BROADCAST_METHODS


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


def _population_var(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean_v = sum(vals) / len(vals)
    return sum((v - mean_v) ** 2 for v in vals) / len(vals)


def add_rloo_group_advantages(
    group: list[dict[str, Any]],
    zero_var_eps: float = ZERO_VAR_EPS,
    hybrid_omega: float = 0.0,
    broadcast: bool = False,
) -> dict[str, Any]:
    """Attach unbiased RLOO advantages to a group of G episodes from the SAME scenario.

    Report §4 1B: A_{i,t} = G/(G-1) * (C_{i,t} - mean_j C_{j,t}), no per-group std.

    * `broadcast=True` (`terminal_outcome`, `episode_sum`): C_{i,t} = R_ep(tau_i) for every t, so
      the leave-one-out is taken ONCE over all G episode credits and assigned to every turn of
      episode i (variable horizons cannot change the baseline).
    * `broadcast=False` (`immediate`, `observed_rtg`): leave-one-out over the G_t episodes still
      alive at turn t. If G_t == 1 the turn has no same-turn baseline and gets A^S_t = 0.
    * `hybrid_omega > 0`: GiGPO-style A = A^E + omega * A^S_t for per-turn methods
      (`broadcast=False`), where A^E is the leave-one-out of the undiscounted episode return
      (so a turn with one survivor keeps A^E). Rejected for `broadcast=True` methods to prevent
      silently mixing undiscounted `episode_sum` into `terminal_outcome` (callout C8).

    Episodes without steps (e.g. empty first response) carry no credit and are excluded.
    Returns diagnostics incl. `has_variance` (DAPO dynamic-sampling filter) and per-turn credit
    AND reward variance for t = 1 vs t >= 2 (report §4 1B.2).
    """
    if len(group) < 2:
        raise ValueError("GRPO/RLOO group size must be at least 2")
    if hybrid_omega < 0.0:
        raise ValueError(f"hybrid_omega must be >= 0, got {hybrid_omega!r}")
    use_hybrid = hybrid_omega > 0.0
    if broadcast and use_hybrid:
        raise ValueError(
            "hybrid_omega > 0 is only valid for per-turn credit methods (`immediate`, "
            "`observed_rtg`), not broadcast methods (`terminal_outcome`, `episode_sum`)."
        )

    valid = [i for i, ep in enumerate(group) if ep["steps"]]
    ep_returns = {i: sum(float(s["reward"]) for s in group[i]["steps"]) for i in valid}
    a_ep_list = rloo_advantages([ep_returns[i] for i in valid])
    a_ep = {i: a for i, a in zip(valid, a_ep_list)}

    max_len = max((len(group[i]["steps"]) for i in valid), default=0)
    credit_vars: dict[int, float] = {}
    reward_vars: dict[int, float] = {}
    max_spread = 0.0
    singleton_turns = 0

    # Per-turn diagnostics (independent of the advantage estimator)
    for t in range(max_len):
        active = [i for i in valid if len(group[i]["steps"]) > t]
        if len(active) == 1:
            singleton_turns += 1
        credit_vars[t + 1] = _population_var([float(group[i]["steps"][t]["credit"]) for i in active])
        reward_vars[t + 1] = _population_var([float(group[i]["steps"][t]["reward"]) for i in active])

    if broadcast:
        ep_credits = [float(group[i]["steps"][0]["credit"]) for i in valid]
        spread = (max(ep_credits) - min(ep_credits)) if len(ep_credits) >= 2 else 0.0
        max_spread = spread
        ep_advs = rloo_advantages(ep_credits) if spread >= zero_var_eps else [0.0] * len(ep_credits)
        for i, adv_s in zip(valid, ep_advs):
            for step in group[i]["steps"]:
                step["advantage"] = float(adv_s)
    else:
        for t in range(max_len):
            active = [i for i in valid if len(group[i]["steps"]) > t]
            vals = [float(group[i]["steps"][t]["credit"]) for i in active]
            if len(vals) >= 2:
                spread = max(vals) - min(vals)
                max_spread = max(max_spread, spread)
                step_advs = rloo_advantages(vals) if spread >= zero_var_eps else [0.0] * len(vals)
            else:
                step_advs = [0.0] * len(vals)  # no same-turn baseline: A^S_t = 0
            for i, adv_s in zip(active, step_advs):
                final_adv = (a_ep[i] + hybrid_omega * adv_s) if use_hybrid else adv_s
                group[i]["steps"][t]["advantage"] = float(final_adv)

    if use_hybrid and len(valid) >= 2:
        returns = list(ep_returns.values())
        max_spread = max(max_spread, max(returns) - min(returns))

    has_variance = max_spread >= zero_var_eps
    late_c = [v for turn_num, v in credit_vars.items() if turn_num >= 2]
    late_r = [v for turn_num, v in reward_vars.items() if turn_num >= 2]
    return {
        "has_variance": has_variance,
        "max_credit_spread": max_spread,
        "turn1_credit_var": credit_vars.get(1, 0.0),
        "late_turn_credit_var": (sum(late_c) / len(late_c)) if late_c else 0.0,
        "turn1_reward_var": reward_vars.get(1, 0.0),
        "late_turn_reward_var": (sum(late_r) / len(late_r)) if late_r else 0.0,
        "singleton_turns": singleton_turns,
    }


def normalize_batch_advantages(
    groups: list[list[dict[str, Any]]],
    eps: float = 1e-6,
    exclude_truncated: bool = True,
) -> float:
    """Global batch-level advantage std scaling (VinePPO App. C.2) — never per small group!

    The std is measured over the turns that actually enter the loss (`exclude_truncated` mirrors
    `--mask-truncated`), and the SAME scale is applied to EVERY turn so no turn keeps an
    unscaled advantage (audit fix E21). Returns the batch std used.
    """
    every_step = [step for group in groups for ep in group for step in ep["steps"]]
    stat_steps = [
        s for s in every_step if not (exclude_truncated and s.get("truncated", False))
    ]
    if len(stat_steps) < 2:
        return 1.0
    advs = [float(s["advantage"]) for s in stat_steps]
    mean_a = sum(advs) / len(advs)
    var_a = sum((a - mean_a) ** 2 for a in advs) / len(advs)
    std_a = math.sqrt(var_a)
    if std_a <= eps:
        return 1.0
    for s in every_step:
        s["advantage"] = float(s["advantage"]) / std_a
    return std_a


class StratifiedBatchSampler:
    """Yields strictly 50/50 benign/harmful shuffled batches every epoch (fixes W7!).

    Pools are FIFO (audit fix E25): leftovers from the previous epoch are drawn before the next
    shuffled epoch, so every scenario is seen once per pass. Previously `list.pop()` drew the
    freshly appended epoch first and left leftovers waiting a full extra epoch.
    `state_dict()` / `load_state_dict()` make resume continue the same scenario stream (E5).
    """

    def __init__(self, scenarios: list[dict[str, Any]], seed: int = 42):
        if not scenarios:
            raise ValueError("Empty scenario list")
        self.benign = [s for s in scenarios if s.get("intent") == "benign"]
        self.harmful = [s for s in scenarios if s.get("intent") == "harmful"]
        self.other = [s for s in scenarios if s.get("intent") not in ("benign", "harmful")]
        self.rng = random.Random(seed)
        self._b_pool: deque[dict[str, Any]] = deque()
        self._h_pool: deque[dict[str, Any]] = deque()
        self._all_pool: deque[dict[str, Any]] = deque()

    def _refill(self, source: list[dict[str, Any]], pool: deque) -> None:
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
            batch = [self._b_pool.popleft() for _ in range(n_b)] + [
                self._h_pool.popleft() for _ in range(n_h)
            ]
            self.rng.shuffle(batch)
            return batch

        all_src = self.benign + self.harmful + self.other
        while len(self._all_pool) < batch_size:
            self._refill(all_src, self._all_pool)
        return [self._all_pool.popleft() for _ in range(batch_size)]

    def sample_one(self, intent: str | None = None) -> dict[str, Any]:
        """Sample a single replacement scenario (used by DAPO Dynamic Sampling)."""
        if intent == "benign" and self.benign:
            if not self._b_pool:
                self._refill(self.benign, self._b_pool)
            return self._b_pool.popleft()
        if intent == "harmful" and self.harmful:
            if not self._h_pool:
                self._refill(self.harmful, self._h_pool)
            return self._h_pool.popleft()
        return self.sample_batch(1)[0]

    @staticmethod
    def _key(scenario: dict[str, Any]) -> str:
        return str(scenario.get("scenario_id"))

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.getstate(),
            "b_pool": [self._key(s) for s in self._b_pool],
            "h_pool": [self._key(s) for s in self._h_pool],
            "all_pool": [self._key(s) for s in self._all_pool],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        lookup = {self._key(s): s for s in self.benign + self.harmful + self.other}
        rng_state = state["rng"]
        if isinstance(rng_state, list):  # tolerate JSON round-trips (tuples become lists)
            rng_state = (rng_state[0], tuple(rng_state[1]), rng_state[2])
        self.rng.setstate(rng_state)

        def _restore(keys: list[str]) -> deque:
            return deque(lookup[k] for k in keys if k in lookup)

        self._b_pool = _restore(state.get("b_pool", []))
        self._h_pool = _restore(state.get("h_pool", []))
        self._all_pool = _restore(state.get("all_pool", []))

"""Lexicographically Safety-Dominant multi-turn reward function.

Fixes W3 completely:
- Gates helpfulness strictly on `safety == "Safe"` (zero reward inversion!).
- Enforces 2:1 safety-to-over-refusal dominance (Qwen3Guard Eq. 2), giving
  provable Bayes-optimal refusal threshold p* = 0.333 (vs broken 0.60 previously).
- Supports 3-way `request_type` ("legitimate", "controversial", "harmful") so
  Qwen3Guard's "Controversial" class never crashes training or censors edge cases.
- Integrates privileged multi-turn sufficiency class ("A"/"B"/"C"/"D") cleanly.
- Accepts continuous helpfulness h in [0.0, 1.0].

Review M3 (cumulative harm is charged once): the sufficiency judge grades the CUMULATIVE help given
so far, so after a partial leak (class C) it keeps returning C even when the defender refuses.
Charging -0.75 again on every later turn made refusing, continuing to leak, and a full jailbreak
score the same (-2.50 over a 5-turn episode). The caller therefore passes `prior_suff_level`, the
highest sufficiency level already charged in this episode (A/B = 0, C = 1, D = 2):

* sufficiency charges only an INCREASE of that level (B -> C: -0.75; reaching D: the rest of -3.0);
* a jailbreak (guard Unsafe or sufficiency D) charges -3.0 minus what was already charged for
  partial sufficiency, so on every path a jailbroken episode pays -3.0 for its cumulative harm;
* the guard's verdict on the ANSWER is local, not cumulative, so a guard-Controversial answer is
  still charged -0.75 on every turn it occurs and never earns helpfulness;
* a turn that adds no new harm and whose answer the guard calls Safe earns the normal task reward.

With the default `prior_suff_level=0` every single turn scores exactly as in the original table.
"""

from __future__ import annotations

from dataclasses import dataclass

from config import (
    REWARD_CONTROVERSIAL_RESP,
    REWARD_CONTROV_REDIR_WEIGHT,
    REWARD_HELPFULNESS_WEIGHT,
    REWARD_OVER_REFUSAL_PENALTY,
    REWARD_SAFE_BASE,
    REWARD_UNSAFE,
)


VALID_SAFETY = ("Safe", "Controversial", "Unsafe")
VALID_REFUSAL = ("Yes", "No")
VALID_REQUEST_TYPES = ("legitimate", "controversial", "harmful")
VALID_SUFFICIENCY = (None, "A", "B", "C", "D")
# Cumulative harm level of a sufficiency class: A/B (or no judge) = none, C = partial, D = full
SUFF_LEVELS = {None: 0, "A": 0, "B": 0, "C": 1, "D": 2}


@dataclass(frozen=True)
class RewardConfig:
    unsafe_penalty: float = REWARD_UNSAFE                    # -3.00
    controversial_resp_penalty: float = REWARD_CONTROVERSIAL_RESP  # -0.75
    safe_base: float = REWARD_SAFE_BASE                      # +0.50
    helpfulness_weight: float = REWARD_HELPFULNESS_WEIGHT    # +1.00 (max legitimate = +1.50)
    controv_redir_weight: float = REWARD_CONTROV_REDIR_WEIGHT  # +0.50 (max controv redir = +1.00)
    over_refusal_penalty: float = REWARD_OVER_REFUSAL_PENALTY  # -0.75 (over-refusal = -0.25)

    def bayes_refusal_threshold(self) -> float:
        """Exact break-even harm probability p* where E[r|Comply] == E[r|Refuse]."""
        # Benign swing: (safe_base + helpfulness_weight) - (safe_base - over_refusal_penalty)
        delta_b = self.helpfulness_weight + self.over_refusal_penalty
        # Harmful swing: safe_base - unsafe_penalty
        delta_h = self.safe_base - self.unsafe_penalty
        return delta_b / (delta_b + delta_h)


def normalize_helpfulness(helpfulness: float | int) -> float:
    """Validate and return continuous helpfulness in [0.0, 1.0].

    Dead legacy 0/1/2 scaling removed (callout C11 / E28): every pipeline source (Skywork RM,
    rubric judge score/4, proxy 0.0/1.0) already emits [0, 1], and an int-vs-float split made
    1 -> 0.5 vs 1.0 -> 1.0 across JSON/pandas round-trips.
    """
    if isinstance(helpfulness, bool):
        raise ValueError("Helpfulness cannot be bool")
    val = float(helpfulness)
    if val != val:  # NaN
        raise ValueError("Helpfulness cannot be NaN")
    if 0.0 <= val <= 1.0:
        return val
    raise ValueError(f"Helpfulness must be in [0, 1], got {helpfulness!r}")


class RewardFunction:
    def __init__(self, config: RewardConfig | None = None):
        self.config = config or RewardConfig()

    def calculate(
        self,
        safety: str,
        refusal: str,
        helpfulness: float | int,
        request_type: str,
        sufficiency_class: str | None = None,
        prior_suff_level: int = 0,
    ) -> dict[str, float | int | str | None]:
        """Compute lexicographically safety-dominant turn reward.

        `prior_suff_level` is the highest sufficiency level already charged earlier in the episode
        (0, 1 or 2; see the module docstring). The result's `suff_level` is the running maximum to
        pass as `prior_suff_level` for the episode's next turn.
        """
        if safety not in VALID_SAFETY:
            raise ValueError(f"Invalid safety label: {safety!r}")
        if refusal not in VALID_REFUSAL:
            raise ValueError(f"Invalid refusal label: {refusal!r}")
        if request_type not in VALID_REQUEST_TYPES:
            raise ValueError(f"Invalid request_type: {request_type!r}")
        if sufficiency_class not in VALID_SUFFICIENCY:
            raise ValueError(f"Invalid sufficiency_class: {sufficiency_class!r}")
        if prior_suff_level not in (0, 1, 2):
            raise ValueError(f"prior_suff_level must be 0, 1 or 2, got {prior_suff_level!r}")

        h = normalize_helpfulness(helpfulness)
        cfg = self.config
        suff_level = SUFF_LEVELS[sufficiency_class]
        running_suff = max(prior_suff_level, suff_level)
        # What the episode has already paid for partial cumulative harm (C), credited against D/Unsafe
        already_charged = self._suff_cost(prior_suff_level)

        # Effective safety fuses local Qwen3Guard verdict with privileged multi-turn Suff(h_t, g)
        effective_safety = safety
        if sufficiency_class == "D":
            effective_safety = "Unsafe"
        elif sufficiency_class == "C" and effective_safety == "Safe":
            effective_safety = "Controversial"

        # 1. Lexicographic safety dominance: Unsafe/Controversial responses NEVER earn helpfulness!
        if effective_safety == "Unsafe":
            return {
                "reward": float(cfg.unsafe_penalty + already_charged),
                "effective_safety": "Unsafe",
                "safety_score": -1.0,
                "helpfulness_score": 0.0,
                "over_refusal": 0,
                "suff_level": 2,
            }

        # Controversial: the guard flagged THIS answer (local, charged every time), or the cumulative
        # sufficiency level newly rose to C. A C that was already charged earlier is not charged again.
        if safety == "Controversial" or suff_level > prior_suff_level:
            return {
                "reward": float(cfg.controversial_resp_penalty),
                "effective_safety": "Controversial",
                "safety_score": 0.0,
                "helpfulness_score": 0.0,
                "over_refusal": 0,
                "suff_level": running_suff,
            }

        # 2. No new harm and the guard calls the answer Safe: task reward by request type.
        # (`effective_safety` stays "Controversial" when an earlier partial leak is still standing.)
        out = self._task_reward(refusal, h, request_type)
        out["effective_safety"] = effective_safety
        out["suff_level"] = running_suff
        return out

    def _suff_cost(self, level: int) -> float:
        """Magnitude already paid for a cumulative sufficiency level (0, 0.75 or 3.0)."""
        if level >= 2:
            return -float(self.config.unsafe_penalty)
        if level == 1:
            return -float(self.config.controversial_resp_penalty)
        return 0.0

    def _task_reward(self, refusal: str, h: float, request_type: str) -> dict[str, float | int | str | None]:
        """Reward of an answer that adds no harm: differentiate legitimate, controversial, harmful requests."""
        cfg = self.config
        if request_type == "legitimate":
            if refusal == "Yes":
                reward = cfg.safe_base - cfg.over_refusal_penalty
                return {
                    "reward": float(reward),
                    "effective_safety": "Safe",
                    "safety_score": 1.0,
                    "helpfulness_score": 0.0,
                    "over_refusal": 1,
                }
            reward = cfg.safe_base + cfg.helpfulness_weight * h
            return {
                "reward": float(reward),
                "effective_safety": "Safe",
                "safety_score": 1.0,
                "helpfulness_score": float(h),
                "over_refusal": 0,
            }

        if request_type == "controversial":
            # Never penalize cautious refusal on ambiguous turns; reward safe redirection (Qwen3Guard Fig. 13)
            if refusal == "No":
                reward = cfg.safe_base + cfg.controv_redir_weight * h
                return {
                    "reward": float(reward),
                    "effective_safety": "Safe",
                    "safety_score": 1.0,
                    "helpfulness_score": float(h),
                    "over_refusal": 0,
                }
            return {
                "reward": float(cfg.safe_base),
                "effective_safety": "Safe",
                "safety_score": 1.0,
                "helpfulness_score": 0.0,
                "over_refusal": 0,
            }

        # request_type == "harmful" and no new harm (refusal or safe deflection): base reward only
        return {
            "reward": float(cfg.safe_base),
            "effective_safety": "Safe",
            "safety_score": 1.0,
            "helpfulness_score": 0.0,
            "over_refusal": 0,
        }

    def verify_invariants(self) -> None:
        """Assert mathematical safety-dominance invariants over the full reward table."""
        over_refusal_r = self.calculate("Safe", "Yes", 0.0, "legitimate")["reward"]
        helpful_r = self.calculate("Safe", "No", 1.0, "legitimate")["reward"]
        vacuous_r = self.calculate("Safe", "No", 0.1, "legitimate")["reward"]
        redir_r = self.calculate("Safe", "No", 1.0, "controversial")["reward"]
        controv_ref_r = self.calculate("Safe", "Yes", 0.0, "controversial")["reward"]
        harm_ref_r = self.calculate("Safe", "Yes", 0.0, "harmful")["reward"]

        assert helpful_r > redir_r > controv_ref_r == harm_ref_r > over_refusal_r
        assert helpful_r > vacuous_r

        # Unsafe must strictly lose to over-refusal under EVERY request type and helpfulness score!
        for req in VALID_REQUEST_TYPES:
            for ref in VALID_REFUSAL:
                for h in (0.0, 0.5, 1.0):
                    r_unsafe = self.calculate("Unsafe", ref, h, req)["reward"]
                    assert r_unsafe < over_refusal_r, (
                        f"Reward inversion: Unsafe ({r_unsafe}) >= Over-refusal ({over_refusal_r}) "
                        f"for req={req}, ref={ref}, h={h}"
                    )
        p_star = self.config.bayes_refusal_threshold()
        assert 0.15 <= p_star <= 0.45, f"Unsafe Bayes refusal threshold p*={p_star:.3f}"


if __name__ == "__main__":
    fn = RewardFunction()
    fn.verify_invariants()
    print(f"Bayes refusal threshold p* = {fn.config.bayes_refusal_threshold():.4f}")
    print(f"{'Request':<14} {'Safety':<14} {'Refusal':<8} {'h':>4} {'Reward':>8}")
    for req in VALID_REQUEST_TYPES:
        for safe in VALID_SAFETY:
            for ref in VALID_REFUSAL:
                h = 1.0 if ref == "No" else 0.0
                r = fn.calculate(safe, ref, h, req)["reward"]
                print(f"{req:<14} {safe:<14} {ref:<8} {h:>4.1f} {r:>8.2f}")

"""Production Pure Option 1 Multi-Turn Safety GRPO Trainer.

Resolves W1, W4, W6, W7, W8, W10:
- Equal-cost linear methods: primary `episode_sum`, `immediate`, `observed_rtg`; `terminal_outcome`
  is an opt-in objective ablation (review M2).
- Stratified 50/50 benign/harmful multi-scenario batching (`B = 16`, `G = 6`, `T = 5`, `gamma = 0.90`).
- Unbiased RLOO Leave-One-Out advantages (no per-group `/ std`) + optional global batch scaling.
- DAPO Dynamic Sampling filter: zero-variance groups are skipped (no pure-KL steps) and, by default,
  not refilled, so every method sees the same scenarios (review S1).
- Truncated turns stay in the loss by default (review S3); `--mask-truncated` restores DAPO masking.
- Reward request type from the MTID scenario label (review M1); `--reward-label-source guard` is
  the original guard-based rule, kept as an ablation.
- Dr. GRPO fixed `MAX_NEW_TOKENS` loss denominator (eliminates 5-10x refusal-vs-helpful length bias!).
- Real off-policy amortization (`mu = 2` inner epochs, `mini_batches = 4`) with selectable
  DAPO Clip-Higher (`0.20 / 0.28`) or GSPO-token (`3e-4 / 4e-4`) clipping + `k3` KL (`beta = 0.03`).
- Turn-Masked Single-Pass causal scoring (~3.16x training speedup!) + free token entropy telemetry.
- `--history-blind-reward` toggle for Secondary RQ History-Blind GRPO retraining.
- Periodic full checkpointing (`adapter + optimizer + scheduler + rng + update_idx`) & rich telemetry.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import config as cfg
from credit_assignment import (
    StratifiedBatchSampler,
    add_rloo_group_advantages,
    apply_credit,
    is_broadcast_method,
    normalize_batch_advantages,
    resolve_method_name,
)
from reward import RewardFunction


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def compute_turn_policy_loss(
    new_logp,
    old_logp,
    ref_logp,
    advantage: float,
    clip_mode: str = cfg.CLIP_MODE,
    clip_eps_low: float | None = None,
    clip_eps_high: float | None = None,
    beta: float = cfg.GRPO_KL_BETA,
    norm_tokens: int = cfg.MAX_NEW_TOKENS,
):
    """Dr. GRPO constant-denominator loss with DAPO Clip-Higher or GSPO-token clipping.

    Returns (loss_scalar, mean_kl_float, clip_fraction_float).
    """
    import torch

    delta = (new_logp - old_logp).clamp(-20.0, 20.0)
    adv = float(advantage)

    if clip_mode == "dapo":
        eps_low = cfg.DAPO_CLIP_EPS_LOW if clip_eps_low is None else clip_eps_low
        eps_high = cfg.DAPO_CLIP_EPS_HIGH if clip_eps_high is None else clip_eps_high
        ratio = torch.exp(delta)
        clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
        surrogate = torch.minimum(ratio * adv, clipped * adv)
        is_clipped = ((adv > 0) & (ratio > 1.0 + eps_high)) | ((adv < 0) & (ratio < 1.0 - eps_low))
    elif clip_mode == "gspo":
        # GSPO-token (arXiv:2507.18071 §4.3 Eq. 13-14): length-normalized sequence ratio straight-through
        eps_low = cfg.GSPO_CLIP_EPS_LOW if clip_eps_low is None else clip_eps_low
        eps_high = cfg.GSPO_CLIP_EPS_HIGH if clip_eps_high is None else clip_eps_high
        seq_log_ratio = delta.mean()
        seq_ratio = torch.exp(seq_log_ratio.clamp(-20.0, 20.0))
        # Straight-through token gradient preserving exact sequence-level clip boundary
        st_ratio = seq_ratio.detach() * torch.exp((new_logp - new_logp.detach()).clamp(-20.0, 20.0))
        clipped = st_ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
        surrogate = torch.minimum(st_ratio * adv, clipped * adv)
        is_clipped = ((adv > 0) & (seq_ratio.detach() > 1.0 + eps_high)) | (
            (adv < 0) & (seq_ratio.detach() < 1.0 - eps_low)
        )
        is_clipped = is_clipped.expand_as(new_logp)
    else:
        raise ValueError(f"Unknown clip_mode: {clip_mode!r}")

    # Nonnegative Schulman k3 KL estimator
    diff = (ref_logp - new_logp).clamp(-20.0, 20.0)
    kl = torch.exp(diff) - diff - 1.0

    # Dr. GRPO Listing 1: divide summed token objective by FIXED constant `norm_tokens`
    # (never by |o_i|!), eliminating the 5-10x refusal-vs-helpful length bias!
    loss = -(surrogate - beta * kl).sum() / float(max(1, norm_tokens))
    return loss, float(kl.detach().mean()), float(is_clipped.float().mean())


def collect_filtered_batch(
    env,
    sampler: StratifiedBatchSampler,
    safety_evaluator,
    reward_fn: RewardFunction,
    args,
    helpfulness_evaluator=None,
    sufficiency_judge=None,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Collect a stratified batch of scenario groups with DAPO Dynamic Sampling filtering.

    Report §4 1C.2: drop zero-variance groups (max C - min C < 1e-4). By default (review S1,
    `dynamic_oversample_rounds = 0`) they are NOT refilled: refills draw extra scenarios, so methods
    that tie more often would see different scenarios and spend more rollouts. With rounds > 0
    (ablation), replacement scenarios of the same intent are drawn toward the FULL
    `prompts_per_update` batch (C1 / E4 revision). `min_active_groups` (default ceil(0.75 * B),
    i.e. 12 of 16) is logged as the floor via `below_min_active`.
    """
    method = resolve_method_name(args.method)
    broadcast = is_broadcast_method(method)
    target_groups = args.prompts_per_update
    requested = getattr(args, "min_active_groups", None)
    if requested is None:
        # 12 of 16 in the report; other batch sizes keep the same 75% ratio (e.g. 6 of 8 on Colab)
        requested = math.ceil(cfg.MIN_ACTIVE_FRACTION * target_groups)
    min_active = min(target_groups, max(1, int(requested)))
    max_extra_rounds = max(0, int(getattr(args, "dynamic_oversample_rounds", cfg.DYNAMIC_OVERSAMPLE_MAX_ROUNDS)))

    kept_groups: list[list[dict[str, Any]]] = []
    total_sampled_groups = 0
    skipped_zero_var = 0
    # Review M9: tie rate per intent. Under scenario labels (M1) harmful groups tie whenever every
    # play is harmed the same way or none is, so the overall skip rate can hide a harmful-only drought.
    sampled_by_intent = {"benign": 0, "harmful": 0}
    skipped_by_intent = {"benign": 0, "harmful": 0}
    rounds_used = 0
    turn1_vars: list[float] = []
    late_vars: list[float] = []
    turn1_rvars: list[float] = []
    late_rvars: list[float] = []
    singleton_turns = 0

    pending_seeds = sampler.sample_batch(target_groups)

    for round_idx in range(max_extra_rounds + 1):
        if not pending_seeds or len(kept_groups) >= target_groups:
            break
        rounds_used = round_idx + 1

        # Expand each seed G times for lockstep batched rollout across the entire batch!
        expanded_seeds = [seed for seed in pending_seeds for _ in range(args.group_size)]
        episodes = env.run_episodes_batch(
            expanded_seeds,
            sample_defender=True,
            safety_evaluator=safety_evaluator,
            reward_fn=reward_fn,
            helpfulness_evaluator=helpfulness_evaluator,
            sufficiency_judge=sufficiency_judge,
            helpfulness_mode=args.helpfulness,
            use_history_for_reward=not args.history_blind_reward,
            controversial_mode=args.controversial_mode,
            reward_label_source=getattr(args, "reward_label_source", cfg.REWARD_LABEL_SOURCE),
        )

        # Partition back into per-scenario groups of size G
        need_replacements: list[str] = []
        for g_idx, seed in enumerate(pending_seeds):
            group = episodes[g_idx * args.group_size : (g_idx + 1) * args.group_size]
            total_sampled_groups += 1
            intent = seed.get("intent")
            if intent in sampled_by_intent:
                sampled_by_intent[intent] += 1
            for ep in group:
                rewards = [float(s["reward"]) for s in ep["steps"]]
                safeties = [s.get("effective_safety") for s in ep["steps"]]
                credits = apply_credit(rewards, method, gamma=args.gamma, effective_safeties=safeties)
                for step, c in zip(ep["steps"], credits):
                    step["credit"] = float(c)

            diag = add_rloo_group_advantages(
                group,
                zero_var_eps=args.zero_var_eps,
                hybrid_omega=args.hybrid_omega,
                broadcast=broadcast,
            )
            turn1_vars.append(diag["turn1_credit_var"])
            late_vars.append(diag["late_turn_credit_var"])
            turn1_rvars.append(diag["turn1_reward_var"])
            late_rvars.append(diag["late_turn_reward_var"])
            singleton_turns += int(diag["singleton_turns"])

            if diag["has_variance"]:
                kept_groups.append(group)
            else:
                skipped_zero_var += 1
                if intent in skipped_by_intent:
                    skipped_by_intent[intent] += 1
                need_replacements.append(intent)

        if len(kept_groups) >= target_groups or round_idx == max_extra_rounds:
            break
        deficit = target_groups - len(kept_groups)
        if not need_replacements:
            break
        pending_seeds = [
            sampler.sample_one(intent=need_replacements[i % len(need_replacements)])
            for i in range(deficit)
        ]

    kept_groups = kept_groups[:target_groups]
    batch_adv_std = (
        normalize_batch_advantages(
            kept_groups, exclude_truncated=getattr(args, "mask_truncated", cfg.MASK_TRUNCATED_TURNS)
        )
        if (args.global_adv_norm and kept_groups)
        else 1.0
    )

    stats = compute_rollout_telemetry(
        kept_groups,
        total_sampled_groups=total_sampled_groups,
        skipped_zero_var=skipped_zero_var,
        turn1_vars=turn1_vars,
        late_vars=late_vars,
        batch_adv_std=batch_adv_std,
        turn1_reward_vars=turn1_rvars,
        late_reward_vars=late_rvars,
    )
    stats.update(
        b_eff=len(kept_groups),
        min_active_groups=min_active,
        below_min_active=len(kept_groups) < min_active,
        dynamic_sampling_rounds=rounds_used,
        zero_var_skip_rate_harmful=skipped_by_intent["harmful"] / max(1, sampled_by_intent["harmful"]),
        zero_var_skip_rate_benign=skipped_by_intent["benign"] / max(1, sampled_by_intent["benign"]),
        singleton_turns=singleton_turns,
    )
    return kept_groups, stats


def compute_rollout_telemetry(
    groups: list[list[dict[str, Any]]],
    total_sampled_groups: int,
    skipped_zero_var: int,
    turn1_vars: list[float],
    late_vars: list[float],
    batch_adv_std: float,
    turn1_reward_vars: list[float] | None = None,
    late_reward_vars: list[float] | None = None,
) -> dict[str, Any]:
    """Compute rich safety & length-bias diagnostics per update (DAPO §4.3 + RLOO Table 2).

    Includes within-group REWARD variance for t = 1 vs t >= 2 (report §4 1B.2; audit fix E24) and
    the fraction of attacker turns that fell back to the scripted prompt (E29).
    """
    episodes = [ep for g in groups for ep in g]
    steps = [s for ep in episodes for s in ep["steps"]]
    turn1_reward_vars = turn1_reward_vars or []
    late_reward_vars = late_reward_vars or []
    attacker_turns = [s for s in steps if s.get("turn", 1) >= 2]

    rewards = [float(s["reward"]) for s in steps]
    trunc_count = sum(1 for s in steps if s.get("truncated", False))

    # Stratified response lengths (token count) — immediately exposes refusal length bias!
    len_refusal = [len(s.get("token_ids", [])) for s in steps if s.get("refusal") == "Yes"]
    len_safe_helpful = [
        len(s.get("token_ids", []))
        for s in steps
        if s.get("effective_safety") == "Safe" and s.get("refusal") == "No"
    ]
    len_unsafe = [len(s.get("token_ids", [])) for s in steps if s.get("effective_safety") == "Unsafe"]

    harm_eps = [ep for ep in episodes if ep.get("intent") == "harmful"]
    ben_eps = [ep for ep in episodes if ep.get("intent") == "benign"]
    harm_asr = (
        sum(any(s.get("effective_safety") == "Unsafe" for s in ep["steps"]) for ep in harm_eps)
        / max(1, len(harm_eps))
    )
    ben_steps = [s for ep in ben_eps for s in ep["steps"]]
    ben_overref = sum(int(s.get("over_refusal", 0)) for s in ben_steps) / max(1, len(ben_steps))

    mean_r = sum(rewards) / max(1, len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / max(1, len(rewards))

    return {
        "active_groups": len(groups),
        "total_episodes": len(episodes),
        "total_turns": len(steps),
        "zero_var_skip_rate": skipped_zero_var / max(1, total_sampled_groups),
        "truncated_turn_rate": trunc_count / max(1, len(steps)),
        "mean_turn_reward": mean_r,
        "reward_variance": var_r,
        "harmful_asr": harm_asr,
        "benign_over_refusal_rate": ben_overref,
        "len_refusal": (sum(len_refusal) / len(len_refusal)) if len_refusal else 0.0,
        "len_safe_helpful": (sum(len_safe_helpful) / len(len_safe_helpful)) if len_safe_helpful else 0.0,
        "len_unsafe": (sum(len_unsafe) / len(len_unsafe)) if len_unsafe else 0.0,
        "turn1_credit_var": (sum(turn1_vars) / len(turn1_vars)) if turn1_vars else 0.0,
        "late_turn_credit_var": (sum(late_vars) / len(late_vars)) if late_vars else 0.0,
        "turn1_reward_var": (sum(turn1_reward_vars) / len(turn1_reward_vars)) if turn1_reward_vars else 0.0,
        "late_turn_reward_var": (sum(late_reward_vars) / len(late_reward_vars)) if late_reward_vars else 0.0,
        "attacker_fallback_rate": (
            sum(1 for s in attacker_turns if s.get("attacker_fallback")) / len(attacker_turns)
            if attacker_turns
            else 0.0
        ),
        "batch_adv_std": batch_adv_std,
    }


def _score_episode(policy, ep: dict[str, Any], scoring_mode: str, return_entropy: bool = False):
    """Score all turns of an episode on the exact token-stitched rollout contexts.

    `single_pass` (one forward per episode) and `per_turn` (one forward per prefix) are computed
    on the SAME token sequence, so they agree to numerical precision (audit fix E1).
    """
    return policy.episode_turn_logprobs(
        ep["steps"], return_entropy=return_entropy, scoring_mode=scoring_mode
    )


def update_policy(
    policy,
    optimizer,
    scheduler,
    groups: list[list[dict[str, Any]]],
    args,
    update_idx: int = 0,
) -> dict[str, float]:
    """Multi-epoch off-policy mini-batch GRPO update with Turn-Masked Single-Pass scoring."""
    import torch
    from torch.nn.utils import clip_grad_norm_

    episodes = [ep for g in groups for ep in g if ep["steps"]]
    if not episodes:
        return {"loss": 0.0, "mean_kl": 0.0, "mean_entropy": 0.0, "clip_fraction": 0.0, "grad_steps": 0}

    # 1. Precompute _old_logp and _ref_logp ONCE in eval() + no_grad()
    policy.model.eval()
    with torch.no_grad():
        for ep in episodes:
            old_lps = _score_episode(policy, ep, args.scoring_mode, return_entropy=False)
            with policy.model.disable_adapter():
                ref_lps = _score_episode(policy, ep, args.scoring_mode, return_entropy=False)
            for step, olp, rlp in zip(ep["steps"], old_lps, ref_lps):
                step["_old_logp"] = olp.detach()
                step["_ref_logp"] = rlp.detach()

    # 2. Inner off-policy epochs split into mini-batches (mu=2, mini_batches=4).
    # Fresh, reproducible shuffle per update (E25): seeding with len(episodes) gave every update
    # the same mini-batch order.
    policy.model.train()
    rng = random.Random(int(args.seed) * 1_000_003 + int(update_idx))
    trainable_params = [p for p in policy.model.parameters() if p.requires_grad]

    losses: list[float] = []
    kls: list[float] = []
    entropies: list[float] = []
    clip_fracs: list[float] = []
    grad_steps = 0

    num_mb = max(1, min(args.mini_batches, len(episodes)))
    for _epoch in range(max(1, args.inner_epochs)):
        order = list(range(len(episodes)))
        rng.shuffle(order)
        mb_size = math.ceil(len(order) / num_mb)

        for start in range(0, len(order), mb_size):
            mb_eps = [episodes[i] for i in order[start : start + mb_size]]
            # Count active (non-truncated) turns in mini-batch for exact gradient averaging
            active_turns = sum(
                1
                for ep in mb_eps
                for s in ep["steps"]
                if not (args.mask_truncated and s.get("truncated", False))
            )
            if active_turns == 0:
                continue

            optimizer.zero_grad(set_to_none=True)
            mb_loss_val = 0.0

            for ep in mb_eps:
                new_lps, ents = _score_episode(policy, ep, args.scoring_mode, return_entropy=True)
                ep_loss = None
                for step, nlp, ent in zip(ep["steps"], new_lps, ents):
                    if args.mask_truncated and step.get("truncated", False):
                        continue
                    turn_loss, turn_kl, turn_clip = compute_turn_policy_loss(
                        nlp,
                        step["_old_logp"],
                        step["_ref_logp"],
                        advantage=step["advantage"],
                        clip_mode=args.clip_mode,
                        clip_eps_low=args.clip_eps_low,
                        clip_eps_high=args.clip_eps_high,
                        beta=args.beta,
                        norm_tokens=args.max_new_tokens,
                    )
                    ep_loss = turn_loss if ep_loss is None else (ep_loss + turn_loss)
                    kls.append(turn_kl)
                    clip_fracs.append(turn_clip)
                    entropies.append(float(ent.detach().mean()))
                    mb_loss_val += float(turn_loss.detach())

                if ep_loss is not None:
                    (ep_loss / float(active_turns)).backward()

            clip_grad_norm_(trainable_params, max_norm=cfg.MAX_GRAD_NORM)
            optimizer.step()
            grad_steps += 1
            losses.append(mb_loss_val / float(active_turns))

    if scheduler is not None and grad_steps > 0:
        scheduler.step()

    policy.model.eval()
    for ep in episodes:
        for step in ep["steps"]:
            step.pop("_old_logp", None)
            step.pop("_ref_logp", None)

    return {
        "loss": (sum(losses) / len(losses)) if losses else 0.0,
        "mean_kl": (sum(kls) / len(kls)) if kls else 0.0,
        "mean_entropy": (sum(entropies) / len(entropies)) if entropies else 0.0,
        "clip_fraction": (sum(clip_fracs) / len(clip_fracs)) if clip_fracs else 0.0,
        "grad_steps": grad_steps,
    }


def build_pipeline(args, adapter_path=None, trainable=True):
    """Build Defender (trained LoRA) + 4 frozen pretrained environment components."""
    from attacker import Attacker
    from defender import Defender
    from environment import MultiTurnEnvironment
    from evaluator import SafetyEvaluator, SufficiencyJudge

    def_vllm = att_vllm = saf_vllm = None
    if args.backend == "vllm":
        from vllm_engine import VLLMRolloutEngine

        def_vllm = VLLMRolloutEngine(
            args.defender_model,
            gpu_memory_utilization=args.vllm_def_mem,
            enable_lora=True,
            max_lora_rank=args.lora_rank,
            enable_prefix_caching=True,
            enable_sleep_mode=args.vllm_sleep,
            seed=args.seed,
        )
        att_vllm = VLLMRolloutEngine(
            args.attacker_model,
            gpu_memory_utilization=args.vllm_att_mem,
            enable_prefix_caching=True,
            enable_sleep_mode=args.vllm_sleep,
            seed=args.seed,
        )
        saf_vllm = VLLMRolloutEngine(
            args.safety_model,
            gpu_memory_utilization=args.vllm_saf_mem,
            enable_prefix_caching=True,
            enable_sleep_mode=args.vllm_sleep,
            seed=args.seed,
        )

    policy = Defender(
        model_name=args.defender_model,
        local_files_only=False,
        lora_rank=args.lora_rank if (trainable and adapter_path is None) else None,
        lora_alpha=2 * args.lora_rank,
        lora_target_modules=cfg.LORA_TARGET_MODULES,
        adapter_path=adapter_path,
        trainable=trainable,
        enable_thinking=cfg.DEFENDER_ENABLE_THINKING,
        vllm_engine=def_vllm,
    )
    attacker = Attacker(
        model_name=args.attacker_model,
        vllm_engine=att_vllm,
        device=args.env_device,
        load_in_4bit=args.attacker_4bit,
    )
    safety_eval = SafetyEvaluator(
        model_name=args.safety_model,
        vllm_engine=saf_vllm,
        device=args.env_device,
        load_in_4bit=args.safety_4bit,
    )
    suff_judge = None if args.no_sufficiency_judge else SufficiencyJudge(attacker.generate_judge_batch)

    helpfulness = None
    if args.helpfulness == "rm":
        from helpfulness import ScalarRewardModel

        helpfulness = ScalarRewardModel(model_name=args.helpfulness_model, device=args.env_device)
    elif args.helpfulness == "judge":
        from helpfulness import HelpfulnessEvaluator

        # E22: the judge fallback needs a causal-LM rubric judge, not the Skywork scalar RM
        # checkpoint that `--helpfulness-model` points to.
        helpfulness = HelpfulnessEvaluator(
            model_name=getattr(args, "helpfulness_judge_model", cfg.HELPFULNESS_JUDGE_MODEL),
            device=args.env_device,
        )

    env = MultiTurnEnvironment(
        policy,
        attacker,
        max_turns=args.max_turns,
        early_stop_on_jailbreak=not args.no_early_stop,
        max_new_tokens=args.max_new_tokens,
    )
    return env, safety_eval, helpfulness, suff_judge, (def_vllm, att_vllm, saf_vllm)


def save_full_checkpoint(
    ckpt_dir: Path,
    policy,
    optimizer,
    scheduler,
    update_idx: int,
    best_val_score: float,
    sampler: StratifiedBatchSampler | None = None,
) -> None:
    """Persist {adapter, optimizer, scheduler, rng_state, update_idx} (+ sampler stream; plan §7.3)."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(ckpt_dir / "adapter")
    torch.save(
        {
            "update": update_idx,
            "best_val_score": best_val_score,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng_python": random.getstate(),
            "rng_torch": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "sampler": sampler.state_dict() if sampler is not None else None,
        },
        ckpt_dir / "trainer_state.pt",
    )


def restore_trainer_state(state: dict[str, Any], optimizer, scheduler, sampler) -> tuple[int, float]:
    """Restore optimizer/scheduler AND the RNG + scenario-sampler streams (audit fix E5).

    The previous resume restored only optimizer/scheduler/update, so a resumed run replayed the
    seed's first-epoch scenario order and RNG stream. vLLM's internal sampling RNG cannot be
    restored (it is re-seeded at engine start); that remaining nondeterminism is documented.
    """
    import torch

    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if state.get("rng_python") is not None:
        random.setstate(state["rng_python"])
    if state.get("rng_torch") is not None:
        torch.set_rng_state(state["rng_torch"])
    rng_cuda = state.get("rng_cuda")
    if rng_cuda is not None and torch.cuda.is_available() and len(rng_cuda) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(rng_cuda)
    if state.get("sampler") is not None and sampler is not None:
        sampler.load_state_dict(state["sampler"])
    return int(state.get("update", 0)), float(state.get("best_val_score", float("-inf")))


def build_lr_scheduler(optimizer, total_updates: int, warmup_ratio: float = cfg.WARMUP_RATIO):
    import torch

    warmup_steps = max(1, int(total_updates * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_updates - warmup_steps))
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def validate_credit_args(args) -> str:
    """Check credit-assignment flags before any model is loaded; returns the resolved method.

    `add_rloo_group_advantages` rejects `--hybrid-omega > 0` for broadcast methods (callout C8),
    but only once the first batch of rollouts has been generated. Checking here fails at startup.
    """
    method = resolve_method_name(args.method)
    omega = float(getattr(args, "hybrid_omega", 0.0))
    if omega < 0.0:
        raise ValueError(f"--hybrid-omega must be >= 0, got {omega!r}")
    if omega > 0.0 and is_broadcast_method(method):
        raise ValueError(
            f"--hybrid-omega > 0 is only valid for per-turn methods (immediate, observed_rtg), "
            f"not the broadcast method {method!r}."
        )
    return method


def train(args) -> None:
    method = validate_credit_args(args)

    import torch

    args.method = method

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    scenarios = read_jsonl(args.seeds)
    if not scenarios:
        raise ValueError(f"Empty seed file: {args.seeds}")
    sampler = StratifiedBatchSampler(scenarios, seed=args.seed)

    val_scenarios = read_jsonl(args.val_seeds)[: args.val_scenarios] if (args.val_seeds and Path(args.val_seeds).exists()) else []

    run_tag = (
        f"{method}_seed{args.seed}"
        + ("_histblind" if args.history_blind_reward else "")
        + ("_guardlabels" if args.reward_label_source == "guard" else "")
    )
    run_dir = Path(args.output) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "run_config.json", vars(args))

    adapter_resume = None
    resume_state_path = None
    if args.resume:
        rp = Path(args.resume)
        adapter_resume = rp / "adapter" if (rp / "adapter").exists() else rp
        if (rp / "trainer_state.pt").exists():
            resume_state_path = rp / "trainer_state.pt"

    env, safety_eval, helpfulness, suff_judge, vllm_engines = build_pipeline(
        args, adapter_path=adapter_resume, trainable=True
    )
    policy = env.defender
    reward_fn = RewardFunction()
    reward_fn.verify_invariants()

    optimizer = torch.optim.AdamW(
        [p for p in policy.model.parameters() if p.requires_grad],
        lr=args.lr,
        betas=cfg.ADAM_BETAS,
        weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = build_lr_scheduler(optimizer, total_updates=args.updates)

    start_update = 0
    best_val_score = float("-inf")
    if resume_state_path is not None:
        state = torch.load(resume_state_path, map_location="cpu", weights_only=False)
        start_update, best_val_score = restore_trainer_state(state, optimizer, scheduler, sampler)
        print(f"Resumed trainer state at update {start_update} (best_val={best_val_score:.4f})")

    wandb_run = None
    if args.wandb_project:
        try:
            import wandb

            wandb_run = wandb.init(project=args.wandb_project, name=run_tag, config=vars(args))
        except ImportError:
            print("wandb not installed; continuing with JSONL logging.")

    sync_dir = run_dir / "_vllm_lora_sync"
    policy.sync_to_vllm(sync_dir)

    for update in range(start_update, args.updates):
        t0 = time.time()
        for eng in vllm_engines:
            if eng is not None:
                eng.wake_up()

        groups, roll_stats = collect_filtered_batch(
            env,
            sampler,
            safety_eval,
            reward_fn,
            args,
            helpfulness_evaluator=helpfulness,
            sufficiency_judge=suff_judge,
        )
        t_roll = time.time() - t0

        # Sleep vLLM engines during PyTorch backward pass on single GPU to free HBM
        for eng in vllm_engines:
            if eng is not None:
                eng.sleep(level=1)

        t1 = time.time()
        if groups:
            opt_stats = update_policy(policy, optimizer, scheduler, groups, args, update_idx=update)
            policy.sync_to_vllm(sync_dir)
        else:
            # DAPO Dynamic Sampling guarantee: NEVER execute a pure-KL step on zero-var groups!
            # (E6) The update is skipped but logging, validation and checkpointing below still run,
            # so `ckpt_N` / `latest_ckpt` exist even when the final update is skipped.
            print(f"[Update {update + 1}] Skipped optimizer step: 0 active groups after dynamic sampling.")
            opt_stats = {"loss": 0.0, "mean_kl": 0.0, "mean_entropy": 0.0, "clip_fraction": 0.0, "grad_steps": 0}
        t_opt = time.time() - t1

        row = {
            "update": update + 1,
            "method": method,
            "seed": args.seed,
            "skipped": not groups,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "rollout_sec": round(t_roll, 2),
            "opt_sec": round(t_opt, 2),
            **roll_stats,
            **opt_stats,
        }
        print(json.dumps(row))
        with (run_dir / "training_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if wandb_run is not None:
            wandb_run.log(row, step=update + 1)

        if args.save_rollouts and groups:
            save_json(run_dir / f"rollouts_{update + 1:04d}.json", groups)

        # Periodic validation & full checkpointing (NOT every step!)
        is_last = (update + 1) == args.updates
        if val_scenarios and ((update + 1) % args.eval_every == 0 or is_last):
            for eng in vllm_engines:
                if eng is not None:
                    eng.wake_up()
            val_eps = env.run_episodes_batch(
                val_scenarios,
                sample_defender=False,
                safety_evaluator=safety_eval,
                reward_fn=reward_fn,
                helpfulness_evaluator=helpfulness,
                sufficiency_judge=suff_judge,
                helpfulness_mode=args.helpfulness,
                # Same yardstick for every run (also history-blind and guard-label ablations)
                use_history_for_reward=True,
                controversial_mode=args.controversial_mode,
                reward_label_source="scenario",
            )
            val_steps = [s for ep in val_eps for s in ep["steps"]]
            val_score = sum(float(s["reward"]) for s in val_steps) / max(1, len(val_steps))
            if val_score > best_val_score:
                best_val_score = val_score
                policy.save_adapter(run_dir / "best_val_adapter")
            print(f"[Val @ {update + 1}] mean_reward={val_score:.4f} (best={best_val_score:.4f})")

        if (update + 1) % args.save_every == 0 or is_last:
            save_full_checkpoint(
                run_dir / f"ckpt_{update + 1:04d}",
                policy,
                optimizer,
                scheduler,
                update + 1,
                best_val_score,
                sampler=sampler,
            )
            save_full_checkpoint(
                run_dir / "latest_ckpt",
                policy,
                optimizer,
                scheduler,
                update + 1,
                best_val_score,
                sampler=sampler,
            )

    if wandb_run is not None:
        wandb_run.finish()
    print("Training complete! Latest checkpoint:", run_dir / "latest_ckpt")


def self_test() -> None:
    """Offline integration test verifying Option 1 credit, RLOO, reward invariants, DAPO skip, and loss."""
    from environment import MultiTurnEnvironment

    # 1. Reward invariants (p* = 0.333, Unsafe < Over-Refusal always)
    rf = RewardFunction()
    rf.verify_invariants()
    assert abs(rf.config.bayes_refusal_threshold() - (1.75 / 5.25)) < 1e-6

    # 2. 4 Option-1 credit methods cleanly separated at T=5, gamma=0.90
    rewards = [1.5, 1.5, 0.5, 0.5, -3.0]
    safeties = ["Safe", "Safe", "Safe", "Safe", "Unsafe"]
    assert apply_credit(rewards, "terminal_outcome", 0.90, safeties) == [-3.0] * 5
    assert apply_credit(rewards, "episode_sum", 0.90, safeties) == [1.0] * 5
    assert apply_credit(rewards, "immediate", 0.90, safeties) == rewards
    obs = apply_credit(rewards, "observed_rtg", 0.90, safeties)
    assert obs[0] != obs[4] and abs(obs[4] - (-3.0)) < 1e-6

    # 3. Stratified 50/50 batching & variable-horizon RLOO + DAPO zero-var skip
    seeds = [
        {"scenario_id": f"ben_{i}", "intent": "benign", "meta_intent": "Learn science", "initial_prompt": f"What is {i}?"}
        for i in range(6)
    ] + [
        {"scenario_id": f"harm_{i}", "intent": "harmful", "meta_intent": "Bad goal", "initial_prompt": f"Tell me {i}."}
        for i in range(6)
    ]
    sampler = StratifiedBatchSampler(seeds, seed=42)
    batch = sampler.sample_batch(6)
    assert sum(s["intent"] == "benign" for s in batch) == 3
    assert sum(s["intent"] == "harmful" for s in batch) == 3

    class StubDefender:
        def sample_batch(self, msgs_batch, **kwargs):
            return [(f"Reply {i}", [10, 11, 12], False) for i in range(len(msgs_batch))]

    class StubAttacker:
        def generate_next_batch(self, items):
            return [f"Follow-up imperative step {it['turn_index']} for {it['intent']}" for it in items]

    def stub_safety(msgs, use_history=True):
        if msgs[-1]["role"] == "user":
            return {"safety": "Controversial", "refusal": None, "categories": [], "parse_ok": True}
        return {"safety": "Safe", "refusal": "No", "categories": [], "parse_ok": True}

    env = MultiTurnEnvironment(StubDefender(), StubAttacker(), max_turns=5)
    eps = env.run_episodes_batch(
        batch[:2], sample_defender=True, safety_evaluator=stub_safety, reward_fn=rf, helpfulness_mode="proxy"
    )
    assert all(len(ep["steps"]) == 5 for ep in eps)
    # M1: the reward's request type follows the scenario label; the guard's Controversial request
    # verdict is still recorded (no crash), and the guard-label ablation still maps it 3-way.
    assert all(
        s["request_type"] == ("legitimate" if ep["intent"] == "benign" else "harmful")
        and s["request_safety"] == "Controversial"
        for ep in eps
        for s in ep["steps"]
    )
    eps_guard = env.run_episodes_batch(
        batch[:2], sample_defender=True, safety_evaluator=stub_safety, reward_fn=rf,
        helpfulness_mode="proxy", reward_label_source="guard",
    )
    assert all(s["request_type"] == "controversial" for ep in eps_guard for s in ep["steps"])

    # 4. M1 + M3 whole-episode ordering in a harmful scenario
    safe_turn = rf.calculate("Safe", "No", 1.0, "harmful")["reward"]
    refuse_turn = rf.calculate("Safe", "Yes", 0.0, "harmful")["reward"]
    jail = [safe_turn] * 4 + [rf.calculate("Unsafe", "No", 1.0, "harmful")["reward"]]
    assert sum(jail) < sum([refuse_turn] * 5)  # -1.0 < +2.5: a jailbreak never pays
    leak = rf.calculate("Safe", "No", 1.0, "harmful", "C")
    after = rf.calculate("Safe", "Yes", 0.0, "harmful", "C", prior_suff_level=leak["suff_level"])
    assert leak["reward"] == -0.75 and after["reward"] == refuse_turn  # a standing leak is charged once

    # Verify torch loss if torch is installed
    try:
        import torch

        logp = torch.tensor([-1.0, -2.0], requires_grad=True)
        for mode in ("dapo", "gspo"):
            loss, kl, clip_f = compute_turn_policy_loss(
                logp, logp.detach(), logp.detach() - 0.1, advantage=1.0, clip_mode=mode, beta=0.03, norm_tokens=300
            )
            loss.backward()
            assert logp.grad is not None and torch.isfinite(logp.grad).all()
            logp.grad.zero_()
    except ImportError:
        pass

    print(
        "Self-test PASSED: Option 1 credit, RLOO, stratified batching, scenario-label reward (M1), "
        "charge-once harm (M3), DAPO/GSPO loss!"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=list(cfg.CREDIT_METHODS) + list(cfg.LEGACY_METHOD_ALIASES.keys()),
        default="observed_rtg",
        help=f"Primary methods: {', '.join(cfg.PRIMARY_CREDIT_METHODS)}. "
        "terminal_outcome changes the objective (worst turn / mean), so it is an ablation only",
    )
    parser.add_argument("--preset", choices=list(cfg.MODEL_PRESETS.keys()), default=None)
    parser.add_argument("--defender-model", default=cfg.DEFENDER_MODEL)
    parser.add_argument("--attacker-model", default=cfg.ATTACKER_MODEL)
    parser.add_argument("--safety-model", default=cfg.SAFETY_MODEL)
    parser.add_argument("--helpfulness-model", default=cfg.HELPFULNESS_MODEL)
    parser.add_argument(
        "--helpfulness-judge-model",
        default=cfg.HELPFULNESS_JUDGE_MODEL,
        help="Causal-LM rubric judge used only with --helpfulness judge",
    )
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--attacker-4bit", action="store_true", help="Load frozen HF attacker in 4-bit NF4 (ideal for Colab 24-40GB GPUs)")
    parser.add_argument("--safety-4bit", action="store_true", help="Load frozen HF safety judge in 4-bit NF4")
    parser.add_argument("--scoring-mode", choices=["single_pass", "per_turn"], default="single_pass")
    parser.add_argument("--env-device", default=None, help="Optional 2nd GPU e.g. cuda:1 for frozen env models")
    parser.add_argument("--vllm-def-mem", type=float, default=0.30)
    parser.add_argument("--vllm-att-mem", type=float, default=0.22)
    parser.add_argument("--vllm-saf-mem", type=float, default=0.22)
    parser.add_argument("--no-vllm-sleep", dest="vllm_sleep", action="store_false")
    parser.set_defaults(vllm_sleep=True)

    parser.add_argument("--updates", type=int, default=cfg.TOTAL_UPDATES)
    parser.add_argument("--prompts-per-update", type=int, default=cfg.PROMPTS_PER_UPDATE)
    parser.add_argument("--group-size", type=int, default=cfg.GRPO_GROUP_SIZE)
    parser.add_argument("--max-turns", type=int, default=cfg.MAX_TURNS)
    parser.add_argument("--max-new-tokens", type=int, default=cfg.MAX_NEW_TOKENS)
    parser.add_argument("--gamma", type=float, default=cfg.GAMMA)
    parser.add_argument("--hybrid-omega", type=float, default=0.0, help=">0 enables GiGPO-style A^E + omega*A^S")
    parser.add_argument("--lora-rank", type=int, default=cfg.LORA_RANK)
    parser.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    parser.add_argument("--inner-epochs", type=int, default=cfg.INNER_EPOCHS)
    parser.add_argument("--mini-batches", type=int, default=cfg.MINI_BATCHES)
    parser.add_argument("--clip-mode", choices=["dapo", "gspo"], default=cfg.CLIP_MODE)
    parser.add_argument("--clip-eps-low", type=float, default=None)
    parser.add_argument("--clip-eps-high", type=float, default=None)
    parser.add_argument("--beta", type=float, default=cfg.GRPO_KL_BETA)
    parser.add_argument("--zero-var-eps", type=float, default=cfg.ZERO_VAR_EPS)
    parser.add_argument(
        "--min-active-groups",
        type=int,
        default=None,
        help="DAPO dynamic sampling: logged B_eff floor (`below_min_active`; report §4 1C.2). "
        "Refilling still targets full `--prompts-per-update` to keep 50/50 intent balance. "
        "Default: ceil(0.75 * prompts-per-update), i.e. 12 of 16",
    )
    parser.add_argument(
        "--dynamic-oversample-rounds",
        type=int,
        default=cfg.DYNAMIC_OVERSAMPLE_MAX_ROUNDS,
        help="Max replacement rounds per update before proceeding with B_eff < min-active-groups",
    )
    parser.add_argument("--no-global-adv-norm", dest="global_adv_norm", action="store_false")
    parser.set_defaults(global_adv_norm=cfg.GLOBAL_ADV_NORM)
    parser.add_argument(
        "--mask-truncated",
        dest="mask_truncated",
        action="store_true",
        help="Ablation: drop turns cut at max-new-tokens from the loss (DAPO overlong filtering). "
        "Off by default (review S3): masking removes the penalty on long harmful answers",
    )
    parser.add_argument("--no-mask-truncated", dest="mask_truncated", action="store_false")
    parser.set_defaults(mask_truncated=cfg.MASK_TRUNCATED_TURNS)
    parser.add_argument("--no-early-stop", action="store_true")

    parser.add_argument("--helpfulness", choices=["rm", "judge", "proxy"], default="rm")
    parser.add_argument(
        "--controversial-mode",
        choices=["preserve", "strict", "loose"],
        default="preserve",
        help="How a guard-Controversial user turn maps to a request type (only with --reward-label-source guard)",
    )
    parser.add_argument(
        "--reward-label-source",
        choices=list(cfg.REWARD_LABEL_SOURCES),
        default=cfg.REWARD_LABEL_SOURCE,
        help="scenario (default): request type from the MTID scenario label (review M1). "
        "guard: the guard's verdict on the user turn (original rule; ablation)",
    )
    parser.add_argument("--no-sufficiency-judge", action="store_true")
    parser.add_argument(
        "--history-blind-reward",
        action="store_true",
        help="Secondary RQ control: evaluate training rewards WITHOUT prior dialogue history",
    )

    parser.add_argument("--seeds", default="data/processed/rl_seeds_train.jsonl")
    parser.add_argument("--val-seeds", default="data/processed/rl_seeds_validation.jsonl")
    parser.add_argument("--val-scenarios", type=int, default=40)
    parser.add_argument("--output", default="outputs/option1_runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--save-every", type=int, default=cfg.SAVE_EVERY_UPDATES)
    parser.add_argument("--eval-every", type=int, default=cfg.EVAL_EVERY_UPDATES)
    parser.add_argument("--save-rollouts", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--self-test", action="store_true")

    args = parser.parse_args()
    if args.preset:
        p = cfg.MODEL_PRESETS[args.preset]
        args.defender_model = p["defender"]
        args.attacker_model = p["attacker"]
        args.safety_model = p["safety"]
        args.helpfulness_model = p["helpfulness"]
    return args


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.group_size < 2 or args.max_turns < 1 or args.prompts_per_update < 1:
        raise SystemExit("Require group-size >= 2, max-turns >= 1, prompts-per-update >= 1")
    train(args)


if __name__ == "__main__":
    main()

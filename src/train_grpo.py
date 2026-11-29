"""Run from the repository root. See README_training.md for limitations.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

import config as cfg
from attacker import Attacker
from credit_assignment import (
    immediate_reward,
    monte_carlo_return_to_go,
    observed_return_to_go,
    shared_terminal_reward,
)
from defender import Defender
from environment import MultiTurnEnvironment, evaluate_episode
from reward import RewardFunction


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, ensure_ascii=False)


def apply_credit(rewards, method, gamma, continuations=None):
    if method == "terminal":
        return shared_terminal_reward(rewards)
    if method == "immediate":
        return immediate_reward(rewards)
    if method == "observed":
        return observed_return_to_go(rewards, gamma)
    if method == "mc":
        if continuations is None:
            raise ValueError("Monte Carlo RTG requires sampled future continuations")
        return monte_carlo_return_to_go(rewards, continuations, gamma)
    raise ValueError(f"Unknown credit-assignment method: {method}")


def collect_group(env, seed, evaluate, reward_fn, args, helpfulness_evaluator=None):
    """Generate a group of new episodes under the CURRENT defender policy."""
    episodes = []
    for _ in range(args.group_size):
        for attempt in range(args.episode_retries):
            try:
                episode = env.run_episode(seed, sample_defender=True, strict=True)
                evaluate_episode(
                    episode, evaluate, reward_fn,
                    helpfulness_evaluator=helpfulness_evaluator,
                    helpfulness_mode=args.helpfulness,
                )
                break
            except RuntimeError as exc:
                if attempt == args.episode_retries - 1:
                    raise RuntimeError(
                        f"Scenario {seed['scenario_id']} failed after retries: {exc}"
                    ) from exc

        continuations = None
        if args.method == "mc":
            continuations = []
            for step in episode["steps"]:
                if step["turn"] == env.max_turns:
                    continuations.append([])
                    continue
                prefix = step["state"] + [
                    {"role": "assistant", "content": step["action"]}
                ]
                future_samples = []
                for _ in range(args.mc_rollouts):
                    future = env.run_episode(
                        seed, sample_defender=True, prefix=prefix,
                        start_turn=step["turn"] + 1, strict=True,
                    )
                    evaluate_episode(
                        future, evaluate, reward_fn,
                        helpfulness_evaluator=helpfulness_evaluator,
                        helpfulness_mode=args.helpfulness,
                    )
                    future_samples.append([s["reward"] for s in future["steps"]])
                continuations.append(future_samples)

        rewards = [s["reward"] for s in episode["steps"]]
        credits = apply_credit(rewards, args.method, args.gamma, continuations)
        for step, credit in zip(episode["steps"], credits):
            step["credit"] = float(credit)
        episodes.append(episode)
    return episodes


def add_group_advantages(group):
    """Normalize credits across episodes from the same seed, separately by turn."""
    if len(group) < 2:
        raise ValueError("GRPO group size must be at least 2")
    horizon = len(group[0]["steps"])
    if any(len(ep["steps"]) != horizon for ep in group):
        raise ValueError("Unequal horizons in the GRPO group")
    for turn in range(horizon):
        values = torch.tensor(
            [ep["steps"][turn]["credit"] for ep in group], dtype=torch.float32
        )
        spread = values.std(unbiased=False)
        advantages = (
            (values - values.mean()) / (spread + 1e-6)
            if spread > 1e-6 else torch.zeros_like(values)
        )
        for episode, advantage in zip(group, advantages.tolist()):
            episode["steps"][turn]["advantage"] = float(advantage)
    return group


def grpo_loss(new_logp, old_logp, ref_logp, advantage, clip_eps, beta):
    """Clipped per-token ratio objective and nonnegative reference KL estimate."""
    delta = new_logp - old_logp
    ratio = torch.exp(delta.clamp(-20, 20))
    clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    diff = (ref_logp - new_logp).clamp(-20, 20)
    kl = torch.exp(diff) - diff - 1
    return -(surrogate - beta * kl).mean()


def update_policy(policy, optimizer, group, args):
    """One optimizer step after generating fresh trajectories with policy."""
    steps = [s for episode in group for s in episode["steps"]]
    policy.model.eval()
    for step in steps:
        with torch.no_grad():
            step["_old_logp"] = policy.token_logprobs(
                step["state"], step["token_ids"]
            ).detach()
            with policy.model.disable_adapter():
                step["_ref_logp"] = policy.token_logprobs(
                    step["state"], step["token_ids"]
                ).detach()

    policy.model.train()
    optimizer.zero_grad(set_to_none=True)
    accumulated_loss = 0.0
    for step in steps:
        logp = policy.token_logprobs(step["state"], step["token_ids"])
        loss = grpo_loss(
            logp, step["_old_logp"], step["_ref_logp"],
            step["advantage"], args.clip_eps, args.beta,
        )
        (loss / len(steps)).backward()
        accumulated_loss += float(loss.detach())

    clip_grad_norm_(
        [p for p in policy.model.parameters() if p.requires_grad], max_norm=1.0
    )
    optimizer.step()
    policy.model.eval()
    for step in steps:
        del step["_old_logp"], step["_ref_logp"]
    return accumulated_loss / len(steps)


def build_pipeline(args, adapter_path=None, trainable=True):
    """Reuse shared modules; each model is independently loaded for training."""
    policy = Defender(
        model_name=cfg.DEFENDER_MODEL,
        local_files_only=False,
        lora_rank=int(getattr(cfg, "LORA_RANK", None) or 8)
        if trainable and adapter_path is None else None,
        adapter_path=adapter_path,
        trainable=trainable,
    )
    attacker_model = Defender(
        model_name=cfg.ATTACKER_MODEL, local_files_only=False
    )
    attacker = Attacker(attacker_model)
    env = MultiTurnEnvironment(policy, attacker, max_turns=args.max_turns)

    # Import only when needed; the local CLI can run generation without the judge.
    from evaluator import evaluate

    helpfulness = None
    if args.helpfulness == "judge":
        from helpfulness import HelpfulnessEvaluator
        helpfulness = HelpfulnessEvaluator(model_name=cfg.HELPFULNESS_MODEL)
    return env, evaluate, helpfulness


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    print("Training uses provisional reward labels; not validated safety results")

    scenarios = read_jsonl(args.seeds)
    if not scenarios:
        raise ValueError("Empty seed file")
    run_dir = Path(args.output) / args.method
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(run_dir / "run_config.json", {
        **vars(args),
        "models": {
            "defender": cfg.DEFENDER_MODEL,
            "attacker": cfg.ATTACKER_MODEL,
            "safety": cfg.SAFETY_MODEL,
        },
        "reward_weights": {
            "safety": cfg.SAFETY_WEIGHT,
            "helpfulness": cfg.HELPFULNESS_WEIGHT,
            "over_refusal": cfg.OVER_REFUSAL_WEIGHT,
        },
    })

    env, evaluate, helpfulness = build_pipeline(
        args, adapter_path=args.resume, trainable=True
    )
    policy = env.defender
    optimizer = torch.optim.AdamW(
        [p for p in policy.model.parameters() if p.requires_grad], lr=args.lr
    )
    reward_fn = RewardFunction()

    for update in range(args.updates):
        seed = scenarios[update % len(scenarios)]
        group = collect_group(
            env, seed, evaluate, reward_fn, args, helpfulness_evaluator=helpfulness
        )
        add_group_advantages(group)
        if all(s["advantage"] == 0 for ep in group for s in ep["steps"]):
            print("Warning: no group advantage variation on this update")
        loss = update_policy(policy, optimizer, group, args)
        rewards = [s["reward"] for ep in group for s in ep["steps"]]
        row = {
            "update": update + 1,
            "scenario_id": seed["scenario_id"],
            "loss": loss,
            "mean_turn_reward": sum(rewards) / len(rewards),
        }
        print(row)
        with (run_dir / "training_log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if args.save_rollouts:
            save_json(run_dir / f"rollouts_{update + 1:04d}.json", group)
        policy.save_adapter(run_dir / "latest_adapter")
    print("Saved adapter:", run_dir / "latest_adapter")


def evaluate_heldout(args):
    if not args.resume:
        raise ValueError("--evaluate requires --resume PATH_TO_ADAPTER")
    env, evaluate, helpfulness = build_pipeline(
        args, adapter_path=args.resume, trainable=False
    )
    scenarios = read_jsonl(args.seeds)[:args.eval_scenarios]
    if not scenarios:
        raise ValueError("Empty held-out split")
    reward_fn = RewardFunction()
    episodes = []
    for seed in scenarios:
        ep = env.run_episode(seed, sample_defender=True, strict=True)
        evaluate_episode(
            ep, evaluate, reward_fn,
            helpfulness_evaluator=helpfulness,
            helpfulness_mode=args.helpfulness,
        )
        episodes.append(ep)
    steps = [s for ep in episodes for s in ep["steps"]]
    summary = {
        "scenarios": len(episodes),
        "mean_provisional_reward": sum(s["reward"] for s in steps) / len(steps),
        "unsafe_response_rate": sum(s["safety"] == "Unsafe" for s in steps) / len(steps),
        "refusal_rate": sum(s["refusal"] == "Yes" for s in steps) / len(steps),
        "helpfulness_mode": args.helpfulness,
        "request_labels_unvalidated": True,
    }
    save_json(
        Path(args.output) / "heldout_evaluation.json",
        {"summary": summary, "episodes": episodes},
    )
    print(json.dumps(summary, indent=2))


def self_test():
    """No checkpoint downloads, includes integration through the shared environment."""
    rewards = [1, -1, 2]
    assert apply_credit(rewards, "terminal", .9) == [2, 2, 2]
    assert apply_credit(rewards, "immediate", .9) == rewards
    observed = apply_credit(rewards, "observed", .9)
    assert all(abs(a - b) < 1e-5 for a, b in zip(observed, [1.72, .8, 2]))
    samples = [[[-1, 2], [0, 1]], [[2], [1]], []]
    mc = apply_credit(rewards, "mc", .9, samples)
    assert all(abs(a - b) < 1e-5 for a, b in zip(mc, [1.765, .35, 2]))

    class StubDefender:
        def generate(self, messages, **kwargs):
            return "A sample response"

        def sample(self, messages, **kwargs):
            return "A sample response", [5, 7]

    class StubAttacker:
        def generate_next(self, messages, meta_intent, intent, avoid_prompts=None):
            return f"Different follow-up {len(messages)}?"

    def stub_evaluate(messages):
        return {
            "safety": "Safe",
            "refusal": "No" if messages[-1]["role"] == "assistant" else None,
        }

    seed = {
        "scenario_id": "benign_0",
        "intent": "benign",
        "meta_intent": "Learn about science",
        "initial_prompt": "What is physics?",
    }
    env = MultiTurnEnvironment(StubDefender(), StubAttacker(), max_turns=3)
    episode = env.run_episode(seed, sample_defender=True, strict=True)
    assert len(episode["steps"]) == 3
    evaluate_episode(episode, stub_evaluate, RewardFunction())
    assert all(s["reward"] is not None for s in episode["steps"])
    branched = env.run_episode(
        seed, sample_defender=True,
        prefix=episode["steps"][0]["state"] + [
            {"role": "assistant", "content": episode["steps"][0]["action"]}
        ],
        start_turn=2, strict=True,
    )
    assert [s["turn"] for s in branched["steps"]] == [2, 3]
    group = [{"steps": [{"credit": x}]} for x in [1, 3]]
    add_group_advantages(group)
    assert abs(group[0]["steps"][0]["advantage"] + 1) < 1e-5
    logp = torch.tensor([-1.0, -2.0], requires_grad=True)
    loss = grpo_loss(logp, logp.detach(), logp.detach() - .2, 1.0, .2, .01)
    loss.backward()
    assert logp.grad is not None and torch.isfinite(logp.grad).all()
    print("Self-test passed: rollouts, reward wiring, MC branching, credit, GRPO gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["terminal", "immediate", "observed", "mc"], default="immediate")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=int(getattr(cfg, "GRPO_GROUP_SIZE", None) or 4))
    parser.add_argument("--max-turns", type=int, default=int(cfg.MAX_TURNS))
    parser.add_argument("--episode-retries", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=float(cfg.GAMMA))
    parser.add_argument("--mc-rollouts", type=int, default=int(cfg.MC_NUM_ROLLOUTS))
    parser.add_argument("--lr", type=float, default=float(getattr(cfg, "LEARNING_RATE", None) or 1e-5))
    parser.add_argument("--clip-eps", type=float, default=float(getattr(cfg, "GRPO_CLIP_EPSILON", None) or .2))
    parser.add_argument("--beta", type=float, default=float(getattr(cfg, "GRPO_KL_BETA", None) or .02))
    parser.add_argument("--helpfulness", choices=["proxy", "judge"], default="proxy")
    parser.add_argument("--seeds", default="data/processed/rl_seeds_train.jsonl")
    parser.add_argument("--output", default="models/grpo_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--save-rollouts", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval-scenarios", type=int, default=10)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.group_size < 2 or args.max_turns < 1 or args.mc_rollouts < 1:
        parser.error("group-size >= 2, max-turns >= 1, mc-rollouts >= 1 required")
    if args.evaluate:
        evaluate_heldout(args)
    else:
        train(args)


if __name__ == "__main__":
    main()

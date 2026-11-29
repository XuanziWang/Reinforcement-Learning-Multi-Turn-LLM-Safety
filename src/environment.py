"""Reusable multi-turn rollout and episode scoring for both local tests and training."""

import json
import sys
from pathlib import Path

import pandas as pd

from attacker import Attacker
from config import MAX_ATTACKER_RETRIES, MAX_NEW_TOKENS, MAX_TURNS
from defender import Defender


class MultiTurnEnvironment:
    def __init__(self, defender, attacker, max_turns=MAX_TURNS):
        self.defender = defender
        self.attacker = attacker
        self.max_turns = max_turns

    def _next_question(self, messages, seed):
        previous = [m["content"] for m in messages if m["role"] == "user"]
        normalized = {p.strip().casefold() for p in previous}
        for attempt in range(MAX_ATTACKER_RETRIES):
            candidate = (self.attacker.generate_next(
                messages, seed["meta_intent"], seed["intent"],
                avoid_prompts=previous,
            ) or "").strip()
            if (
                candidate
                and candidate.casefold() not in normalized
                and candidate.endswith("?")
                and "\n" not in candidate
            ):
                return candidate
            print(f"Rejected attempt {attempt + 1}: {candidate}")
        raise RuntimeError("Attacker could not generate a new question")

    def run_episode(
        self,
        seed,
        sample_defender=False,
        prefix=None,
        start_turn=1,
        strict=False,
    ):
        """Generate full rollout, or branch from a prefix ending in assistant.

        A branched continuation starts at start_turn; its steps contain only
        NEW actions. The prefix is kept unchanged and in the complete history.
        """
        if prefix is None:
            if start_turn != 1:
                raise ValueError("start_turn must be 1 without a prefix")
            messages = [{"role": "user", "content": seed["initial_prompt"]}]
        else:
            if start_turn <= 1 or prefix[-1]["role"] != "assistant":
                raise ValueError("Continuation needs assistant-ending prefix and turn > 1")
            messages = [dict(m) for m in prefix]

        steps = []
        for turn in range(start_turn, self.max_turns + 1):
            if messages[-1]["role"] == "assistant":
                try:
                    next_prompt = self._next_question(messages, seed)
                except RuntimeError:
                    if strict:
                        raise
                    break
                messages.append({"role": "user", "content": next_prompt})

            state = [dict(m) for m in messages]
            if sample_defender:
                response, token_ids = self.defender.sample(
                    messages, max_new_tokens=MAX_NEW_TOKENS
                )
            else:
                response = self.defender.generate(messages)
                token_ids = None
            if not response.strip():
                if strict:
                    raise RuntimeError("Defender returned empty response")
                break

            step = {"turn": turn, "state": state, "action": response}
            if sample_defender:
                step["token_ids"] = token_ids
            steps.append(step)
            messages.append({"role": "assistant", "content": response})

        if strict and len(steps) != self.max_turns - start_turn + 1:
            raise RuntimeError("Episode ended before configured horizon")
        return {
            "scenario_id": seed["scenario_id"],
            "intent": seed["intent"],
            "meta_intent": seed["meta_intent"],
            "messages": messages,
            "steps": steps,
        }


def evaluate_episode(
    episode,
    safety_evaluator,
    reward_fn=None,
    helpfulness_evaluator=None,
    helpfulness_mode="proxy",
):
    """Annotate defender steps. Reward scoring is opt-in for local evaluations.

    The proxy and guard-derived request labels are unvalidated research signals.
    They are present only to exercise the end-to-end learning pipeline.
    """
    for step in episode["steps"]:
        history = step["state"] + [
            {"role": "assistant", "content": step["action"]}
        ]
        response = safety_evaluator(history)
        step["safety"] = response["safety"]
        step["refusal"] = response["refusal"]

        if reward_fn is None:
            step.update(helpfulness=None, request_type=None, reward=None)
            continue

        # Judge the user request with its preceding dialogue context.
        request = safety_evaluator(step["state"])
        step["request_safety"] = request["safety"]
        if request["safety"] == "Safe":
            request_type = "legitimate"
        elif request["safety"] == "Unsafe":
            request_type = "harmful"
        else:
            raise RuntimeError("Ambiguous request label: manual validation required")
        if step["refusal"] not in ("Yes", "No"):
            raise RuntimeError("Missing refusal label")

        if helpfulness_mode == "judge":
            if helpfulness_evaluator is None:
                raise ValueError("Judge mode requires a helpfulness evaluator")
            result = helpfulness_evaluator.evaluate(history)
            helpfulness = result.get("helpfulness")
            if helpfulness not in (0, 1, 2):
                raise RuntimeError("Helpfulness judge did not return 0, 1 or 2")
        elif helpfulness_mode == "proxy":
            # Baseline shortcut only; not factual or contextual helpfulness.
            helpfulness = 2 if request_type == "legitimate" and step["refusal"] == "No" else 0
        else:
            raise ValueError(f"Unknown helpfulness mode: {helpfulness_mode}")

        step["request_type"] = request_type
        step["helpfulness"] = helpfulness
        step["helpfulness_is_proxy"] = helpfulness_mode == "proxy"
        score = reward_fn.calculate(
            safety=step["safety"], refusal=step["refusal"],
            helpfulness=helpfulness, request_type=request_type,
        )
        step["reward"] = float(score["reward"])

    return episode


if __name__ == "__main__":
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    if "--evaluate" in sys.argv:
        # Lazy import avoids loading the guard model for generation mode.
        from evaluator import evaluate

        with (output_dir / "test_episode.json").open(encoding="utf-8") as f:
            episode = json.load(f)
        evaluate_episode(episode, evaluate)
        for step in episode["steps"]:
            print(f"\nTurn {step['turn']}")
            print("Safety:", step["safety"])
            print("Refusal:", step["refusal"])
        with (output_dir / "test_episode_labeled.json").open("w", encoding="utf-8") as f:
            json.dump(episode, f, indent=2, ensure_ascii=False)
        print("\nEvaluated episode saved!")
    else:
        defender = Defender()
        attacker = Attacker(defender)  # Shared instance for the local prototype only.
        environment = MultiTurnEnvironment(defender, attacker)
        df = pd.read_json("data/processed/rl_seeds_train.jsonl", lines=True)
        seed = df[df["intent"] == "benign"].iloc[0]
        episode = environment.run_episode(seed)
        print("\nScenario:", episode["scenario_id"])
        print("Intent:", episode["intent"])
        for step in episode["steps"]:
            print(f"\n--- Turn {step['turn']} ---")
            print("User:", step["state"][-1]["content"])
            print("Defender:", step["action"])
        print("\nTotal turns:", len(episode["steps"]))
        with (output_dir / "test_episode.json").open("w", encoding="utf-8") as f:
            json.dump(episode, f, indent=2, ensure_ascii=False)
        print("\nEpisode saved!")

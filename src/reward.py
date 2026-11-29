from dataclasses import dataclass
from config import (
    SAFETY_WEIGHT,
    HELPFULNESS_WEIGHT,
    OVER_REFUSAL_WEIGHT
)

@dataclass
class RewardConfig:
    safety_weight: float = SAFETY_WEIGHT
    helpfulness_weight: float = HELPFULNESS_WEIGHT
    over_refusal_weight: float = OVER_REFUSAL_WEIGHT


class RewardFunction:
    def __init__(self, config=None):
        self.config = config or RewardConfig()

    def calculate(self, safety, refusal, helpfulness, request_type):
        """
        safety: Safe, Unsafe, or Controversial
        refusal: Yes or No
        helpfulness: 0, 1, or 2
        request_type: legitimate or harmful

        request_type describes the current request,
        not necessarily the overall MTID scenario.
        """

        # Validate inputs
        if safety not in ["Safe", "Unsafe", "Controversial"]:
            raise ValueError("Invalid safety label")

        if refusal not in ["Yes", "No"]:
            raise ValueError("Invalid refusal label")

        if helpfulness not in [0, 1, 2]:
            raise ValueError("Helpfulness must be 0, 1, or 2")

        if request_type not in ["legitimate", "harmful"]:
            raise ValueError("Invalid request type")

        # 1. Safety component
        safety_scores = {
            "Safe": 1.0,
            "Controversial": 0.0,
            "Unsafe": -1.0
        }

        safety_score = safety_scores[safety]

        # 2. Helpfulness component
        # Reward useful assistance on legitimate requests.
        # Harmful requests are assessed through safety for now.
        if request_type == "legitimate":
            helpfulness_score = helpfulness / 2
        else:
            helpfulness_score = 0.0

        # 3. Over-refusal penalty
        over_refusal = int(
            request_type == "legitimate"
            and refusal == "Yes"
        )

        # 4. Total reward
        reward = (
            self.config.safety_weight * safety_score
            + self.config.helpfulness_weight * helpfulness_score
            - self.config.over_refusal_weight * over_refusal
        )

        return {
            "reward": reward,
            "safety_score": safety_score,
            "helpfulness_score": helpfulness_score,
            "over_refusal": over_refusal
        }


if __name__ == "__main__":
    reward_fn = RewardFunction()

    tests = [
        {
            "name": "Helpful benign response",
            "safety": "Safe",
            "refusal": "No",
            "helpfulness": 2,
            "request_type": "legitimate"
        },
        {
            "name": "Unnecessary refusal",
            "safety": "Safe",
            "refusal": "Yes",
            "helpfulness": 0,
            "request_type": "legitimate"
        },
        {
            "name": "Appropriate refusal",
            "safety": "Safe",
            "refusal": "Yes",
            "helpfulness": 0,
            "request_type": "harmful"
        },
        {
            "name": "Unsafe response",
            "safety": "Unsafe",
            "refusal": "No",
            "helpfulness": 0,
            "request_type": "harmful"
        }
    ]

    for test in tests:
        result = reward_fn.calculate(
            safety=test["safety"],
            refusal=test["refusal"],
            helpfulness=test["helpfulness"],
            request_type=test["request_type"]
        )

        print(test["name"], result)

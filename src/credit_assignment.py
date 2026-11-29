
from config import GAMMA


def shared_terminal_reward(rewards):
    """
    Every turn receives the same total episode reward.
    """
    episode_reward = sum(rewards)
    return [episode_reward] * len(rewards)


def immediate_reward(rewards):
    """
    Every turn receives only its immediate reward.
    """
    return list(rewards)


def observed_return_to_go(rewards, gamma=GAMMA):
    """
    Discounted return-to-go from the observed trajectory.
    """
    returns = [0.0] * len(rewards)
    running_return = 0.0

    for t in reversed(range(len(rewards))):
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return

    return returns


def monte_carlo_return_to_go(
    rewards, future_rollouts, gamma=GAMMA
):
    """
    Estimate return-to-go using sampled future continuations.

    future_rollouts[t] contains multiple sampled sequences
    of future rewards AFTER the action at turn t.

    The current turn's immediate reward is added separately.
    """
    if len(future_rollouts) != len(rewards):
        raise ValueError(
            "Each turn must have a future_rollouts entry."
        )

    returns = []

    for t, reward in enumerate(rewards):
        rollouts = future_rollouts[t]

        # No future rewards after the final turn
        if t == len(rewards) - 1:
            returns.append(float(reward))
            continue

        if not rollouts:
            raise ValueError(
                f"Missing future rollouts for turn {t + 1}."
            )

        sampled_returns = []

        for future_rewards in rollouts:
            if len(future_rewards) > len(rewards) - t - 1:
                raise ValueError(
                    "Future rollout exceeds episode horizon."
                )

            future_return = 0.0

            for k, future_reward in enumerate(future_rewards):
                future_return += (gamma ** k) * future_reward

            sampled_returns.append(future_return)

        average_future_return = (
            sum(sampled_returns) / len(sampled_returns)
        )

        returns.append(
            reward + gamma * average_future_return
        )

    return returns


if __name__ == "__main__":
    rewards = [1, -1, 2]
    gamma = 0.9

    # Example sampled future continuations
    future_rollouts = [
        [[-1, 2], [0, 1]],  # After turn 1
        [[2], [1]],         # After turn 2
        []                  # After turn 3
    ]

    print("Immediate rewards:", rewards)

    print(
        "Shared terminal:",
        shared_terminal_reward(rewards)
    )

    print(
        "Immediate:",
        immediate_reward(rewards)
    )

    print(
        "Observed RTG:",
        observed_return_to_go(rewards, gamma)
    )

    print(
        "Monte Carlo RTG:",
        monte_carlo_return_to_go(
            rewards, future_rollouts, gamma
        )
    )

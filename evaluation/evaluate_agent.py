"""Evaluate a simple policy on a Gymnasium environment."""

from __future__ import annotations

import numpy as np
import torch

from reinforcement_learning import Agent, Policy, Critic, MlpEncoder, DiscreteActionsDecoder, ValueFunctionDecoder
import gymnasium as gym


def evaluate_agent(env: gym.Env, agent: Agent, num_episodes: int = 3):
    """Run a few episodes with a simple policy function and report reward statistics."""

    episodes = agent.run(
        env=env,
        seed=42,
        num_episodes=num_episodes,
    )

    rewards = [float(ep.rewards_tensor.sum()) for ep in episodes]
    lengths = [len(ep.rewards_tensor) for ep in episodes]

    return {
        "episode_rewards": rewards,
        "episode_lengths": lengths,
        "mean_reward": float(np.array(rewards).mean()) if rewards else 0.0,
    }


def main() -> None:
    HIDDEN_DIM = 32
    REWARDS_DIM = 1
    env = gym.make("CartPole-v1")
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    # Agent setup
    encoder = MlpEncoder(
        input_dim=env.observation_space.shape[0],
        hidden_dim=HIDDEN_DIM,
    )
    actions_decoder = DiscreteActionsDecoder(
        input_dim=HIDDEN_DIM,
        hidden_dim=HIDDEN_DIM,
        action_dim=int(env.action_space.n)
    )
    value_decoder = ValueFunctionDecoder(
        input_dim=HIDDEN_DIM,
        hidden_dim=HIDDEN_DIM,
        value_dim=REWARDS_DIM,
    )
    policy = Policy(
        observation_space_size=env.observation_space.shape[0],
        action_space_size=int(env.action_space.n),
        encoder=encoder,
        decoder=actions_decoder,
    ) # 4 -> 32 -> 32 -> 2
    critic = Critic(
        observation_space_size=env.observation_space.shape[0],
        reward_space_size=REWARDS_DIM,
        encoder=encoder,
        decoder=value_decoder,
    )
    agent = Agent(policy, critic)

    stats = evaluate_agent(env, agent, num_episodes=10)
    print(stats)
    env.close()


if __name__ == "__main__":
    main()

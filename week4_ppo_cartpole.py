"""Train a tiny PPO agent on CartPole for a few iterations.

This script is intentionally simple and is meant to verify that the PPO module
works on a standard Gymnasium environment before integrating it with the
locomotion environment.
"""

from __future__ import annotations

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch

from environments.action_wrapper import TorchActionWrapper
from reinforcement_learning import Agent, Policy, Critic, MlpEncoder, DiscreteActionsDecoder, ValueFunctionDecoder
from evaluation.evaluate_agent import evaluate_agent
from training.train_agent import train_agent

HIDDEN_DIM = 32
REWARDS_DIM = 1

def main() -> None:
    # Environment setup
    env = gym.make("CartPole-v1", max_episode_steps=100)
    env = TorchActionWrapper(env)
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert env.observation_space.shape == (4, )
    observation_space_labels = {
        "Position": f"{env.observation_space.low[0]} - {env.observation_space.high[0]}",
        "Velocity": f"{env.observation_space.low[1]} - {env.observation_space.high[1]}",
        "Angle": f"{env.observation_space.low[2]} - {env.observation_space.high[2]}",
        "Angular velocity": f"{env.observation_space.low[3]} - {env.observation_space.high[3]}",
    }
    print("Observation space:")
    print(observation_space_labels)
    assert isinstance(env.action_space, gym.spaces.Discrete)
    action_space_labels = {0: "Left", 1: "Right"}
    print("Action space:")
    print(action_space_labels)
    assert env.action_space.n == 2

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
    agent, train_stats = train_agent("PPO", agent, env, episodes=5000, min_buffer_for_update=1000, batch_size=64)

    eval_stats = evaluate_agent(env, agent, num_episodes=50)
    print(f"evaluation mean_reward: {eval_stats['mean_reward']:.2f}")
    env.close()

    plot_training(train_stats)


def plot_training(
    train_stats: dict,
    path: str = "week4_ppo_cartpole.png",
    window: int = 50,
) -> None:
    """Plot reward for every episode and PPO loss at each policy update."""
    episode_rewards = train_stats["episode_rewards"]
    episodes = np.arange(len(episode_rewards))
    window = min(window, len(episode_rewards))
    moving_average = np.convolve(episode_rewards, np.ones(window) / window, mode="valid")
    update_episodes = [s["episode_number"] for s in train_stats["updates"]]
    losses = [s["mean_loss"] for s in train_stats["updates"]]

    fig, (reward_ax, loss_ax) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    reward_ax.plot(episodes, episode_rewards, color="#a9c9ef", linewidth=1, label="Episode reward")
    reward_ax.plot(episodes[window - 1 :], moving_average, color="#2a78d6", linewidth=2, label=f"{window}-episode average")
    reward_ax.set_title("Episode reward", loc="left", fontsize=11)
    reward_ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)

    loss_ax.plot(update_episodes, losses, color="#2a78d6", linewidth=2)
    loss_ax.set_title("Mean PPO loss per update", loc="left", fontsize=11)
    loss_ax.set_xlabel("Training episode")

    for ax in (reward_ax, loss_ax):
        ax.grid(axis="y", color="#e5e5e2", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved training plot to {path}")
    plt.show()


if __name__ == "__main__":
    main()

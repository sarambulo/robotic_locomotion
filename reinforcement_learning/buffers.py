"""Rollout and PPO buffers for PPO training."""

from __future__ import annotations

from typing import List

import torch

from .gae import GAE


class Episode:
    """Store transitions collected from an environment."""

    def __init__(self):
        self.observations_list = []
        self.actions_list = []
        self.rewards_list = []

    def add_step(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
    ) -> None:
        assert isinstance(obs, torch.Tensor)
        assert isinstance(action, torch.Tensor)
        assert isinstance(reward, torch.Tensor)
        self.observations_list.append(obs)
        self.actions_list.append(action)
        self.rewards_list.append(reward)

    def finalize(self, final_observation: torch.Tensor, truncated: bool) -> None:
        self.final_observation = final_observation
        self.truncated = truncated
        self.observations_tensor = torch.stack(self.observations_list) # (E, O)
        del self.observations_list
        self.actions_tensor = torch.stack(self.actions_list) # (E, A)
        del self.actions_list
        self.rewards_tensor = torch.stack(self.rewards_list) # (E, R)
        del self.rewards_list


class PPOReplayBuffer:
    """Buffer container for PPO training batch data."""

    def __init__(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.advantages = []
        self.returns = []
        self.num_steps = 0

    def add_episode(self, episode: Episode, values: torch.Tensor, log_probs: torch.Tensor, next_value: torch.Tensor, gae_gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        """Append all timesteps from an Episode and compute advantages/returns.

        `next_value` is the value estimate for the state following the episode
        (zero if terminal). This function computes GAE and stores per-step
        tensors into the replay buffer.
        """
        episode_length = len(episode.actions_tensor)
        assert episode_length == len(values) == len(log_probs)
        if episode_length == 0:
            return

        advantages, returns = GAE(episode.rewards_tensor, values, next_value, gamma=gae_gamma, lamda=gae_lambda)

        self.obs.append(episode.observations_tensor)
        self.actions.append(episode.actions_tensor)
        self.rewards.append(episode.rewards_tensor)
        self.values.append(values)
        self.log_probs.append(log_probs)
        self.advantages.append(advantages)
        self.returns.append(returns)
        self.num_steps += episode_length

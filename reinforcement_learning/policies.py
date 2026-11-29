"""Policy and value networks for PPO."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions.distribution import Distribution


class Policy(nn.Module):
    def __init__(
        self,
        observation_space_size: int,
        action_space_size: int,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.observation_space_size = observation_space_size
        self.action_space_size = action_space_size
        self.encoder = encoder
        self.decoder = decoder
        # TODO: Check that components match

    def forward(self, obs: torch.Tensor) -> Distribution:
        embeddings = self.encoder(obs)
        distributions = self.decoder(embeddings)
        return distributions
        


class Critic(nn.Module):
    def __init__(
        self,
        observation_space_size: int,
        reward_space_size: int,
        encoder: nn.Module,
        decoder: nn.Module,
    ):
        super().__init__()
        self.observation_space_size = observation_space_size
        self.reward_space_size = reward_space_size
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder(obs)
        values = self.decoder(embeddings)
        return values


from os import access

import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal

class ContinuousActionsDecoder(nn.Module):
    """Simple MLP+Normal decoder for continuous actions."""

    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(input_dim, action_dim)
        self.log_std_head = nn.Linear(input_dim, action_dim)

    def forward(self, embeddings: torch.Tensor) -> Normal:
        z = self.mlp(embeddings)
        mu = self.mu_head(z)
        log_std = torch.clamp(self.log_std_head(z), min=-2.0, max=2.0)
        std = torch.exp(log_std)
        dist = Normal(mu, std)
        return dist


class DiscreteActionsDecoder(nn.Module):
    """Simple MLP+Softmax decoder for discrete actions."""

    def __init__(self, input_dim: int, hidden_dim: int, action_dim: int, action_num: int = 1):
        super().__init__()
        assert action_dim % action_num == 0, f"action_dim {action_dim} must be divisible by action_num {action_num}"
        self.action_dim = action_dim
        self.action_num = action_num
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.logits_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, embeddings: torch.Tensor) -> Categorical:
        z = self.mlp(embeddings)
        logits = self.logits_head(z).unflatten(-1, (self.action_num, self.action_dim // self.action_num))
        dist = Categorical(logits=logits)
        return dist


class ValueFunctionDecoder(nn.Module):
    """Simple MLP decoder for value function."""

    def __init__(self, input_dim: int, hidden_dim: int, value_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.value_head = nn.Linear(hidden_dim, value_dim)

    def forward(self, embeddings: torch.Tensor) -> tuple[Categorical, torch.Tensor]:
        z = self.mlp(embeddings)
        values = self.value_head(z)
        return values
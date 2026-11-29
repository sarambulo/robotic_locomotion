"""Generalized Advantage Estimation utilities."""

from __future__ import annotations

import torch


def GAE(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    lamda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute generalized advantage estimates and returns.
    
    gamma: intertemporal discount factor
    lambda: 0 = 1-Step Temporal Difference Advantages, 1 = Monte Carlo Estimate Advantage

    """
    assert next_value.dim() == 1, "Next value must be a 1D tensor."
    T = len(rewards)
    assert T == len(values), "Rewards and values must have the same length."

    next_return = next_value

    returns = torch.zeros((T, 1), dtype=torch.float32) # (T, 1)
    advantages = torch.zeros_like(values) # (T, 1)

    for t in reversed(range(T)):
        returns[t] = rewards[t] + gamma * next_return
        delta =  rewards[t] + gamma * next_value - values[t]
        advantages[t] = delta + gamma * lamda * advantages[t + 1] if t + 1 < T else delta
        next_value = values[t]
        next_return = returns[t]

    return advantages, returns

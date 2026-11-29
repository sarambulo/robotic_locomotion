"""Training utilities for PPO."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from gymnasium import Env
import torch.nn as nn
from .buffers import Episode, PPOReplayBuffer
from .agent import Agent


def ppo_algorithm(
    env: Env,
    agent: Agent,
    episodes: int,
    lr: float = 1e-4,
    epochs_per_buffer: int = 2,
    batch_size: int = 64,
    discount_rate: float = 0.99,
    gae_lambda: float = 0.95,
    clip_epsilon_high: float = 0.1,
    clip_epsilon_low: float = 0.1,
    min_buffer_for_update: int = 5000,
    seed_start: int | None = None,
    verbose: bool = False,
) -> tuple[Agent, dict]:
    parameters = torch.nn.ModuleList([agent.policy, agent.critic]).parameters()
    optimizer = torch.optim.AdamW(parameters, lr=lr)
    ppo_buffer = PPOReplayBuffer()

    stats = {"updates": [], "episode_rewards": []}
    env.reset(seed=seed_start)
    for episode_index in range(episodes):
        episode: Episode = agent.run(env, num_episodes=1)[0]
        log_probs, values = agent.assess(
           episode.observations_tensor, episode.actions_tensor
        )
        assert log_probs.shape == episode.actions_tensor.shape, f"Expected action log probs to have shape {episode.actions_tensor.shape} not {log_probs.shape}"
        assert values.shape == episode.rewards_tensor.shape, f"Values should be of shape {episode.rewards_tensor.shape}, not {values.shape}"
        final_value = agent.assess(episode.final_observation, torch.zeros(1, dtype=torch.float32))[1] # (1,)
        next_value = final_value if episode.truncated else final_value * 0 # (1,)
        episode_reward = episode.rewards_tensor.sum().item()
        stats["episode_rewards"].append(episode_reward)

        ppo_buffer.add_episode(
            episode,
            values.detach(),
            log_probs.detach(),
            next_value.detach(),
            discount_rate,
            gae_lambda,
        )
        if ppo_buffer.num_steps >= min_buffer_for_update:
            train_stats = _update_agent(
                agent, ppo_buffer, optimizer, batch_size, epochs_per_buffer, clip_epsilon_high, clip_epsilon_low
            )
            train_stats["episode_number"] = episode_index
            train_stats["episode_reward"] = episode_reward
            stats["updates"].append(train_stats)
            ppo_buffer = PPOReplayBuffer()
            if verbose:
                print(
                    f"episode={episode_index} reward={episode_reward:.2f} loss={train_stats['mean_loss']:.6f}"
                )

    return agent, stats

def _update_agent(agent, ppo_buffer: PPOReplayBuffer, optimizer: torch.optim.Optimizer, batch_size: int, epochs_per_buffer: int, clip_epsilon_high: float, clip_epsilon_low: float) -> dict:
    # Prepare full training tensors from PPOBuffer
    if not ppo_buffer.obs:
        return {"mean_loss": 0.0}

    obs = torch.concat(ppo_buffer.obs) # (N, O)
    actions = torch.concat(ppo_buffer.actions) # (N, A)
    returns = torch.concat(ppo_buffer.returns) # (N, R)
    values = torch.concat(ppo_buffer.values) # (N, R)
    log_probs = torch.concat(ppo_buffer.log_probs) # (N, A)
    advantages = torch.concat(ppo_buffer.advantages) # (N, R)

    normalized_advantages = (advantages - advantages.mean(dim=0, keepdim=True)) / (advantages.std(dim=0, keepdim=True) + 1e-8)
    dataset = TensorDataset(obs, actions, log_probs, normalized_advantages, returns, values)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    losses = []

    for _ in range(epochs_per_buffer):
        for batch_obs, batch_actions, batch_old_log, batch_adv, batch_ret, batch_val in loader:
            loss = _agent_gradient_step(
                agent, optimizer, batch_obs, batch_actions, batch_old_log, batch_adv, batch_ret, clip_epsilon_high, clip_epsilon_low
            )
            losses.append(float(loss))

    mean_loss = float(sum(losses) / len(losses)) if losses else 0.0
    return {"mean_loss": mean_loss}

def _agent_gradient_step(
    agent: Agent,
    optimizer: torch.optim.Optimizer,
    observations: torch.Tensor,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    clip_epsilon_high: float,
    clip_epsilon_low: float,
) -> torch.Tensor:
    agent.policy.train()
    agent.critic.train()
    optimizer.zero_grad()
    # New assessment
    new_log_probs, predicted_values = agent.assess(observations, actions)
    # Guard against unintended broadcasting
    assert new_log_probs.shape == old_log_probs.shape == advantages.shape, (
        f"Shape mismatch: new_log_prob {new_log_probs.shape}, old_log_prob {old_log_probs.shape}, advantage {advantages.shape}"
    )
    assert predicted_values.shape == returns.shape, f"Shape mismatch: predicted_values {predicted_values.shape}, returns {returns.shape}"
    ratio = torch.exp(new_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1 - clip_epsilon_low, 1 + clip_epsilon_high)
    surrogate = torch.min(ratio * advantages, clipped_ratio * advantages)
    value_loss = F.mse_loss(predicted_values, returns)
    loss = -surrogate.mean() + 0.5 * value_loss
    loss.backward()
    optimizer.step()
    return loss.detach()

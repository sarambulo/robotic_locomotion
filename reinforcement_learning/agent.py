from gymnasium import Env
import torch
from .buffers import Episode
from .policies import Policy, Critic

class Agent:
    def __init__(self, policy: Policy, critic: Critic):
        self.policy = policy
        self.critic = critic

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        """Sample an action from the current policy and return tensors.

        Returns: action
        """
        dist = self.policy(obs)
        action: torch.Tensor = dist.sample()
        return action

    def assess(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Provides the agent's opinion of how good these states are (based on the observations)
        and how much it agrees with the actions taken
        
        Returns:
            log_probs: The log-probability of chosing the actions conditioned on the observations
            values: The value estimations for the observations
        """
        # Actions need to batched and must match the action space size (A)
        assert actions.size(-1) == 1, f"Expected last dimension of actions to have size {1}, not {actions.size(-1)}"
        distributions = self.policy(obs)
        values = self.critic(obs)
        log_probs: torch.Tensor = distributions.log_prob(actions).sum(dim=-1, keepdim=True)
        assert log_probs.shape == actions.shape, f"Expected log_probs {log_probs.shape} to have the same shape as actions {actions.shape}"
        return log_probs, values

    def run(self, env: Env, seed: int | None = None, num_episodes: int = 1) -> list[Episode]:
        """Run the agent in the environment for a number of episodes and return the episodes."""
        episodes: list[Episode] = []
        for episode_index in range(num_episodes):
            obs, _ = env.reset(seed=seed)
            episode = Episode()
            done = False
            truncated = False
            while not done:
                obs_tensor = torch.from_numpy(obs).to(torch.float32) # (O,)
                action_tensor = self.act(obs_tensor) # (A,)
                next_obs, reward, terminated, truncated, _ = env.step(action_tensor)
                reward_tensor = torch.tensor(reward, dtype=torch.float32).reshape(1,) # (1,)
                done = terminated or truncated
                episode.add_step(obs_tensor, action_tensor, reward_tensor)
                obs = next_obs
            final_observation = torch.from_numpy(obs).to(torch.float32) # (O,)
            episode.finalize(final_observation, truncated)
            episodes.append(episode)
        return episodes
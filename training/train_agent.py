"""
Training script for RL agents.
"""
from reinforcement_learning import ppo_algorithm, agent

def train_agent(training_algorithm: str, agent, env, episodes: int, lr: float = 1e-3, **kwargs):

    if training_algorithm == "PPO":
        agent, stats = ppo_algorithm(
            env=env,
            agent=agent,
            episodes=episodes,
            lr=lr,
            seed_start=42,
            verbose=True,
            **kwargs,
        )
        return agent, stats
    else:
        raise ValueError(f"Unsupported training algorithm: {training_algorithm}")

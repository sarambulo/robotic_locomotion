import gymnasium as gym
import torch

from reinforcement_learning import (
    Agent,
    ContinuousActorCritic,
    DiscreteActorCritic,
    GAE,
    PPOReplayBuffer,
    Episode,
    ppo_algorithm,
)
from reinforcement_learning.training import _agent_gradient_step


def test_actor_critic_outputs_expected_shapes():
    model = ContinuousActorCritic(input_dim=4, hidden_dim=8, action_dim=2)
    obs = torch.randn(3, 4)
    action_dist, value = model(obs)

    assert action_dist.mean.shape == (3, 2)
    assert action_dist.stddev.shape == (3, 2)
    assert value.shape == (3, 1)


def test_discrete_actor_critic_outputs_expected_shapes():
    model = DiscreteActorCritic(input_dim=4, hidden_dim=8, action_dim=3)
    obs = torch.randn(3, 4)
    action_dist, value = model(obs)

    assert isinstance(action_dist, torch.distributions.Categorical)
    assert value.shape == (3, 1)


def test_gae_computes_expected_advantages():
    rewards = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    values = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    next_value = torch.tensor([2.5], dtype=torch.float32)
    gamma, lamda = 0.9, 0.95

    advantages, returns = GAE(rewards, values, next_value, gamma=gamma, lamda=lamda)

    delta_2 = 3.0 + gamma * 2.5 - 2.0
    delta_1 = 2.0 + gamma * 2.0 - 1.0
    delta_0 = 1.0 + gamma * 1.0 - 0.0
    adv_2 = delta_2
    adv_1 = delta_1 + gamma * lamda * adv_2
    adv_0 = delta_0 + gamma * lamda * adv_1
    expected_advantages = torch.tensor([adv_0, adv_1, adv_2])

    ret_2 = 3.0 + gamma * 2.5
    ret_1 = 2.0 + gamma * ret_2
    ret_0 = 1.0 + gamma * ret_1
    expected_returns = torch.tensor([ret_0, ret_1, ret_2])

    assert advantages.shape == (3,)
    assert returns.shape == (3,)
    assert torch.allclose(advantages, expected_advantages)
    assert torch.allclose(returns, expected_returns)


def test_episode_collects_steps_and_final_state():
    episode = Episode()
    for i in range(4):
        episode.add_step(
            obs=torch.full((2,), float(i)),
            action=torch.tensor(i % 2),
            reward=torch.tensor(float(i)),
        )
    episode.finalize(torch.zeros(2), truncated=True)

    assert len(episode.observations_list) == 4
    assert len(episode.actions_list) == 4
    assert len(episode.rewards_list) == 4
    assert episode.truncated is True
    assert episode.final_observation.shape == (2,)


def test_ppo_buffer_stores_episode_with_advantages_and_returns():
    episode = Episode()
    for reward in [1.0, 2.0]:
        episode.add_step(obs=torch.randn(3), action=torch.tensor(0), reward=torch.tensor(reward))
    episode.finalize(torch.randn(3), truncated=False)

    values = [torch.tensor(0.5), torch.tensor(0.25)]
    log_probs = [torch.tensor(-0.7), torch.tensor(-0.6)]

    buffer = PPOReplayBuffer()
    buffer.add_episode(episode, values, log_probs, torch.zeros(1))

    assert len(buffer.obs) == 2
    assert len(buffer.advantages) == 2
    assert len(buffer.returns) == 2
    assert torch.isfinite(torch.stack(buffer.advantages)).all()
    assert torch.allclose(torch.stack(buffer.returns), torch.tensor([1.0 + 0.99 * 2.0, 2.0]))


def test_agent_run_returns_finalized_episodes():
    env = gym.make("CartPole-v1", max_episode_steps=10)
    policy = DiscreteActorCritic(input_dim=4, hidden_dim=8, action_dim=2)
    agent = Agent(policy)

    episodes = agent.run(env, seed=0, num_episodes=2)
    env.close()

    assert len(episodes) == 2
    for episode in episodes:
        assert 0 < len(episode.observations_list) <= 10
        assert len(episode.observations_list) == len(episode.actions_list) == len(episode.rewards_list)
        assert episode.final_observation.shape == (4,)


def test_policy_gradient_step_returns_finite_loss():
    policy = DiscreteActorCritic(input_dim=2, hidden_dim=8, action_dim=3)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)

    loss = _agent_gradient_step(
        policy,
        optimizer,
        observations=torch.randn(4, 2),
        actions=torch.randint(0, 3, (4, 1)),
        old_log_probs=torch.randn(4, 1),
        advantages=torch.randn(4, 1),
        returns=torch.randn(4, 1),
        clip_epsilon_high=0.2,
        clip_epsilon_low=0.2,
    )
    assert torch.isfinite(loss)


def test_ppo_algorithm_runs_an_update_on_cartpole():
    env = gym.make("CartPole-v1", max_episode_steps=20)
    policy = DiscreteActorCritic(input_dim=4, hidden_dim=8, action_dim=2)
    agent = Agent(policy)

    agent, stats = ppo_algorithm(
        env, agent, episodes=5, batch_size=8, min_buffer_for_update=10, seed_start=0
    )
    env.close()

    assert len(stats["episode_rewards"]) == 5
    assert len(stats["updates"]) >= 1
    assert all(torch.isfinite(torch.tensor(s["mean_loss"])) for s in stats["updates"])

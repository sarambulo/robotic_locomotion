import gymnasium as gym
import numpy as np
import torch


class TorchActionWrapper(gym.ActionWrapper):

    def action(self, action: torch.Tensor):
        assert isinstance(action, torch.Tensor), f"action must be of type {torch.Tensor}"

        # Single scalar
        if isinstance(self.action_space, gym.spaces.Discrete):
            return int(action.item())

        # Arrays
        elif isinstance(self.action_space, gym.spaces.Box):
            return action.detach().cpu().numpy()   

        else:
            raise ValueError(f"Unsupported action space: {self.action_space}")

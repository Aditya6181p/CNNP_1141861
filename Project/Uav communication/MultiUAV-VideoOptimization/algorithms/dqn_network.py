"""PyTorch neural network for outer-layer DQN action selection."""

import torch
from torch import nn


class DQNNetwork(nn.Module):
    """A two-hidden-layer ReLU DQN mapping normalized state to Q-values."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__()
        if state_dim <= 0 or action_dim <= 0:
            raise ValueError("state_dim and action_dim must be positive.")
        if len(hidden_sizes) != 2 or any(size <= 0 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain two positive values.")

        first_hidden, second_hidden = hidden_sizes
        self.network = nn.Sequential(
            nn.Linear(state_dim, first_hidden),
            nn.ReLU(),
            nn.Linear(first_hidden, second_hidden),
            nn.ReLU(),
            nn.Linear(second_hidden, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)

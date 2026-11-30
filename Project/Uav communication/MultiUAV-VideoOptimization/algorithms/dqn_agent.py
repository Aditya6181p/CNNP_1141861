"""DQN agent with epsilon-greedy action selection and target-network updates."""

import copy
import math
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn

from .dqn_network import DQNNetwork
from .dqn_replay_buffer import ReplayBuffer


class DQNAgent:
    """PyTorch DQN agent using Bellman Q-value targets."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        seed: int = 42,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        replay_capacity: int = 50_000,
        target_update_frequency: int = 100,
        replay_frequency: int = 1,
        hidden_sizes: tuple[int, int] = (128, 128),
    ) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be in [0, 1].")
        if not 0 <= epsilon_end <= epsilon_start <= 1:
            raise ValueError("Invalid epsilon range.")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be in (0, 1].")
        if batch_size <= 0 or target_update_frequency <= 0:
            raise ValueError("batch_size and target_update_frequency are positive.")
        if replay_frequency <= 0:
            raise ValueError("replay_frequency must be positive.")
        torch.set_num_threads(1)

        self.seed = int(seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.target_update_frequency = int(target_update_frequency)
        self.replay_frequency = int(replay_frequency)
        self.replay_calls = 0
        self.epsilon = float(epsilon_start)
        self.epsilon_end = float(epsilon_end)
        self.epsilon_decay = float(epsilon_decay)
        self.update_count = 0
        self.target_update_count = 0

        self.policy_network = DQNNetwork(
            state_dim, action_dim, hidden_sizes
        ).to(self.device)
        self.target_network = copy.deepcopy(self.policy_network).to(self.device)
        self.target_network.eval()
        self.optimizer = torch.optim.Adam(
            self.policy_network.parameters(), lr=float(learning_rate)
        )
        self.loss_function = nn.MSELoss()
        self.replay_buffer = ReplayBuffer(replay_capacity, seed=self.seed)

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """Use epsilon-greedy exploration or greedy evaluation."""
        if training and random.random() < self.epsilon:
            return random.randrange(self.policy_network.network[-1].out_features)

        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_network(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def remember(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    def replay(self) -> Optional[float]:
        """Sample and apply one Bellman update; return the scalar MSE loss."""
        self.replay_calls += 1
        if self.replay_calls % self.replay_frequency != 0:
            return None
        experiences = self.replay_buffer.sample(self.batch_size)
        if not experiences:
            return None

        states = torch.as_tensor(
            np.asarray([experience.state for experience in experiences]),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            [experience.action for experience in experiences],
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(1)
        rewards = torch.as_tensor(
            [experience.reward for experience in experiences],
            dtype=torch.float32,
            device=self.device,
        )
        next_states = torch.as_tensor(
            np.asarray([experience.next_state for experience in experiences]),
            dtype=torch.float32,
            device=self.device,
        )
        dones = torch.as_tensor(
            [experience.done for experience in experiences],
            dtype=torch.float32,
            device=self.device,
        )

        current_q = self.policy_network(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1).values
            target_q = rewards + self.gamma * next_q * (1.0 - dones)

        loss = self.loss_function(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.update_count += 1
        if self.update_count % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.policy_network.state_dict())
            self.target_update_count += 1
        return float(loss.item())

    def save(
        self,
        model_path: Path,
        *,
        metadata: Optional[dict[str, object]] = None,
    ) -> None:
        payload = {
            "state_dim": int(self.policy_network.network[0].in_features),
            "action_dim": int(self.policy_network.network[-1].out_features),
            "model_state_dict": self.policy_network.state_dict(),
            "epsilon": float(self.epsilon),
            "seed": self.seed,
            "update_count": self.update_count,
            "target_update_count": self.target_update_count,
            "metadata": metadata or {},
        }
        torch.save(payload, model_path)

    def load(self, model_path: Path) -> dict[str, object]:
        payload = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False,
        )
        if payload["state_dim"] != self.policy_network.network[0].in_features:
            raise ValueError("Saved DQN state dimension does not match this agent.")
        if payload["action_dim"] != self.policy_network.network[-1].out_features:
            raise ValueError("Saved DQN action dimension does not match this agent.")
        self.policy_network.load_state_dict(payload["model_state_dict"])
        self.policy_network.eval()
        self.target_network.load_state_dict(self.policy_network.state_dict())
        self.target_network.eval()
        self.epsilon = 0.0
        self.update_count = int(payload.get("update_count", 0))
        self.target_update_count = int(payload.get("target_update_count", 0))
        return payload.get("metadata", {})

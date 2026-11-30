"""Uniform experience replay buffer for DQN training."""

import random
from collections import deque
from typing import Deque, NamedTuple

import numpy as np


class Experience(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """A seeded deque-based replay buffer."""

    def __init__(self, capacity: int, seed: int = 42) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        self.capacity = int(capacity)
        self._buffer: Deque[Experience] = deque(maxlen=self.capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._buffer)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._buffer.append(
            Experience(
                np.asarray(state, dtype=np.float32).copy(),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32).copy(),
                bool(done),
            )
        )

    def sample(self, batch_size: int) -> list[Experience]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if len(self._buffer) < batch_size:
            return []
        return self._rng.sample(list(self._buffer), batch_size)

"""Experience replay for SAC."""
from __future__ import annotations

import numpy as np
import torch

from ..device import DEFAULT_DEVICE


class ReplayBuffer:
    """Store collected experiences for SAC training.

    Uses a fixed-size circular buffer of transitions ``(obs, action, reward, next_obs, terminated)``; when the
    buffer is full, the oldest experiences are replaced by new ones.

    Args:
        capacity: Maximum number of transitions ``C``.
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        device: Device of the sampled tensors (default: the GPU if this machine has one, else the CPU).

    Attributes (required; ``float32`` NumPy arrays):
        obs: ``(C, O)`` stored observations.
        actions: ``(C, A)`` stored actions.
        rewards: ``(C,)`` rewards received.
        next_obs: ``(C, O)`` observations after taking the actions.
        terminated: ``(C,)`` 1 where the episode ended naturally, else 0.
        pos: Index where the next transition will be written.
        size: Number of valid transitions (at most ``C``).

    Notes:
        ``next_obs`` must be the true successor of ``obs``: when an episode ends, the vectorised environment has
        already reset, so use the final observation ``infos[i]["final_observation"]``.

        Only naturally terminated episodes are marked as terminated. Episodes that end because of the time limit
        are stored with ``terminated = 0``, so that their future values are still bootstrapped.
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int,
                 device: str | torch.device = DEFAULT_DEVICE) -> None:
        self.capacity, self.obs_dim, self.act_dim = int(capacity), int(obs_dim), int(act_dim)
        self.device = torch.device(device)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, self.act_dim), dtype=np.float32)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.pos, self.size = 0, 0

    def __len__(self) -> int:
        """The number of valid transitions, ``size``."""
        return self.size

    def add(self, obs, actions, rewards, next_obs, terminated) -> None:
        """Add a batch of new experiences to the replay buffer.

        Stores the transitions in order at ``pos, pos + 1, ...`` (wrapping around); if the buffer is full, the oldest
        experiences are overwritten.

        Args:
            obs: ``(N, O)`` observations before taking the actions.
            actions: ``(N, A)`` actions taken.
            rewards: ``(N,)`` rewards received.
            next_obs: ``(N, O)`` true next observations (the final observation where an episode ended).
            terminated: ``(N,)`` 1 where the episode ended naturally, else 0.
        """
        obs = np.asarray(obs, dtype=np.float32).reshape(-1, self.obs_dim)
        n = obs.shape[0]
        actions = np.asarray(actions, dtype=np.float32).reshape(n, self.act_dim)
        rewards = np.asarray(rewards, dtype=np.float32).reshape(n)
        next_obs = np.asarray(next_obs, dtype=np.float32).reshape(n, self.obs_dim)
        terminated = np.asarray(terminated, dtype=np.float32).reshape(n)
        idx = (self.pos + np.arange(n)) % self.capacity
        self.obs[idx], self.actions[idx], self.rewards[idx] = obs, actions, rewards
        self.next_obs[idx], self.terminated[idx] = next_obs, terminated
        self.pos = int((self.pos + n) % self.capacity)
        self.size = int(min(self.size + n, self.capacity))

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
        """Randomly sample experiences from the replay buffer.

        Samples ``batch_size`` transitions uniformly **with replacement** from the valid ones, with the indices
        ``rng.integers(0, size, batch_size)``.

        Args:
            batch_size: Number of experiences ``B`` to sample.
            rng: NumPy random generator used for sampling.

        Returns:
            A dict of ``float32`` tensors on ``device`` with the keys ``obs`` ``(B, O)``, ``actions`` ``(B, A)``,
            ``rewards`` ``(B,)``, ``next_obs`` ``(B, O)`` and ``terminated`` ``(B,)``.

        Raises:
            ValueError: If the replay buffer is empty.
        """
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        idx = rng.integers(0, self.size, batch_size)
        t = lambda x: torch.as_tensor(x[idx], dtype=torch.float32, device=self.device)  # noqa: E731
        return {"obs": t(self.obs), "actions": t(self.actions), "rewards": t(self.rewards),
                "next_obs": t(self.next_obs), "terminated": t(self.terminated)}

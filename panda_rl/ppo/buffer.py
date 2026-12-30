"""PPO rollout buffer.

The buffer holds one rollout of ``num_steps`` steps of ``num_envs`` parallel environments, computes advantages and
returns with :func:`panda_rl.ppo.losses.compute_gae`, and serves shuffled minibatches of the flattened rollout.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import torch

from ..device import DEFAULT_DEVICE
from .losses import compute_gae


def _t(x, device, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x, device=device).to(dtype)


class RolloutBuffer:
    """Storage for one rollout of ``T = num_steps`` steps of ``N = num_envs`` parallel environments.

    Args:
        num_steps: Steps per rollout ``T``.
        num_envs: Number of parallel environments ``N``.
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        device: Device of the stored tensors (default: the GPU if this machine has one, else the CPU).

    Attributes (required; float32 tensors on ``device``, created in ``__init__`` / ``reset``):
        obs: ``(T, N, O)``.
        actions: ``(T, N, A)``.
        log_probs: ``(T, N)``.
        values: ``(T, N)``.
        rewards: ``(T, N)``.
        terminated: ``(T, N)``, 0/1.
        truncated: ``(T, N)``, 0/1.
        final_values: ``(T, N)``.
        advantages: ``(T, N)``, filled by :meth:`compute_returns_and_advantages`.
        returns: ``(T, N)``, filled by :meth:`compute_returns_and_advantages`.
        pos: Number of steps stored so far (an ``int``).
    """

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, act_dim: int,
                 device: str | torch.device = DEFAULT_DEVICE) -> None:
        self.num_steps, self.num_envs = int(num_steps), int(num_envs)
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        self.device = torch.device(device)
        self.reset()

    def reset(self) -> None:
        """Empty the buffer (``pos = 0``) and zero all storage."""
        T, N = self.num_steps, self.num_envs
        zeros = lambda *shape: torch.zeros(shape, dtype=torch.float32, device=self.device)  # noqa: E731
        self.obs = zeros(T, N, self.obs_dim)
        self.actions = zeros(T, N, self.act_dim)
        self.log_probs = zeros(T, N)
        self.values = zeros(T, N)
        self.rewards = zeros(T, N)
        self.terminated = zeros(T, N)
        self.truncated = zeros(T, N)
        self.final_values = zeros(T, N)
        self.advantages = zeros(T, N)
        self.returns = zeros(T, N)
        self.pos = 0

    @property
    def full(self) -> bool:
        """``True`` once ``num_steps`` steps are stored."""
        return self.pos >= self.num_steps

    def add(self, obs, actions, log_probs, values, rewards, terminated, truncated, final_values) -> None:
        """Store one step of all environments (tensors or arrays; converted to float32 on ``device``) at row ``pos``.

        Args:
            obs: ``(N, O)`` the (normalised) observations the policy acted on.
            actions: ``(N, A)`` the **unclipped** sampled actions.
            log_probs: ``(N,)`` log-probabilities of ``actions`` at collection time.
            values: ``(N,)`` ``V(obs)`` at collection time.
            rewards: ``(N,)`` rewards of this step.
            terminated: ``(N,)`` bool: the episode ended naturally at this step.
            truncated: ``(N,)`` bool: the episode reached the time limit at this step.
            final_values: ``(N,)`` ``V(final observation)`` for environments whose episode was truncated at this step
                (anything elsewhere; it is only used where ``truncated`` is true and ``terminated`` false).

        Raises:
            RuntimeError: If the buffer is already full.
        """
        if self.full:
            raise RuntimeError("the rollout buffer is full; call reset() first")
        t, d = self.pos, self.device
        self.obs[t] = _t(obs, d).reshape(self.num_envs, self.obs_dim)
        self.actions[t] = _t(actions, d).reshape(self.num_envs, self.act_dim)
        self.log_probs[t] = _t(log_probs, d).reshape(self.num_envs)
        self.values[t] = _t(values, d).reshape(self.num_envs)
        self.rewards[t] = _t(rewards, d).reshape(self.num_envs)
        self.terminated[t] = _t(terminated, d).reshape(self.num_envs)
        self.truncated[t] = _t(truncated, d).reshape(self.num_envs)
        self.final_values[t] = _t(final_values, d).reshape(self.num_envs)
        self.pos += 1

    def compute_returns_and_advantages(self, last_values, gamma: float, gae_lambda: float) -> None:
        """Calculate the advantages and returns for the collected experiences.

        Fills ``advantages`` and ``returns`` of the full buffer with :func:`compute_gae`, using the stored rewards
        and values and the values of the next observations::

            next_values[t]     = values[t + 1]     for t < T - 1
            next_values[T - 1] = last_values
            next_values[t]     = final_values[t]   wherever the episode was truncated at step t

        (with the same-step auto-reset of the vectorised environment, ``values[t + 1]`` belongs to the *next* episode
        there) and ``dones = terminated | truncated``.

        Args:
            last_values: ``(N,)`` values of the observations after the last stored step (the start of the next rollout).
            gamma: Discount factor for future rewards.
            gae_lambda: GAE parameter.

        Raises:
            RuntimeError: If the buffer is not full.
        """
        if not self.full:
            raise RuntimeError(f"the rollout buffer holds {self.pos} of {self.num_steps} steps")
        next_values = torch.empty_like(self.values)
        next_values[:-1] = self.values[1:]
        next_values[-1] = _t(last_values, self.device).reshape(self.num_envs)
        # truncated (time limit, not terminal): bootstrap with V(final observation) of the finished episode
        cut = (self.truncated > 0.5) & (self.terminated < 0.5)
        next_values = torch.where(cut, self.final_values, next_values)
        dones = torch.maximum(self.terminated, self.truncated)
        self.advantages, self.returns = compute_gae(self.rewards, self.values, next_values, self.terminated, dones,
                                                    gamma, gae_lambda)

    def minibatches(self, batch_size: int, generator: torch.Generator | None = None) -> Iterator[dict]:
        """Split the collected experiences into randomly ordered minibatches.

        One pass over the flattened rollout (``T * N`` samples) in the order
        ``torch.randperm(T * N, generator=generator)``; every sample is included in exactly one minibatch.

        Args:
            batch_size: Number of samples ``M`` in each minibatch.
            generator: Optional ``torch.Generator`` for the permutation (the same seed gives the same order).

        Yields:
            Dicts with the keys ``obs`` ``(M, O)``, ``actions`` ``(M, A)``, and ``log_probs``, ``values``,
            ``advantages``, ``returns`` (all ``(M,)``).

        Raises:
            ValueError: If ``batch_size`` does not divide ``T * N``.
        """
        total = self.num_steps * self.num_envs
        if batch_size < 1 or total % batch_size:
            raise ValueError(f"batch_size {batch_size} does not divide the rollout size {total}")
        flat = {"obs": self.obs.reshape(total, self.obs_dim), "actions": self.actions.reshape(total, self.act_dim),
                "log_probs": self.log_probs.reshape(total), "values": self.values.reshape(total),
                "advantages": self.advantages.reshape(total), "returns": self.returns.reshape(total)}
        order = torch.randperm(total, generator=generator).to(self.device)
        for start in range(0, total, batch_size):
            idx = order[start:start + batch_size]
            yield {k: v[idx] for k, v in flat.items()}

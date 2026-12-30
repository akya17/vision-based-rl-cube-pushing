"""PPO networks: a Gaussian policy with a state-independent standard deviation and a value network.

Shapes: ``B`` = batch size, ``O`` = observation size (32), ``A`` = action size (3). All inputs are float32 tensors of
the (normalised) observations; methods accept any batch size ``B >= 1``.

The policy is a diagonal Gaussian over **unbounded** actions ``u ~ N(mean(obs), diag(std^2))``. The environment
clips actions to [-1, 1]; the log-probabilities are those of the unclipped sample ``u`` (store ``u`` in the rollout
buffer, not the clipped action). For evaluation the policy acts with ``clamp(mean, -1, 1)``.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal

from ..common.nets import build_mlp, init_mlp


class GaussianActor(nn.Module):
    """Gaussian policy ``N(mean, std)`` with ``mean = mean_net(obs)`` and a learned, state-independent ``log_std``.

    The LeRobot policy ``PandaPPOPolicy`` builds it as ``GaussianActor(obs_dim, act_dim, hidden_sizes, activation,
    init_log_std)`` from its ``config.json``; ``model.safetensors`` stores its ``state_dict()`` under ``actor.*``.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        hidden_sizes: Hidden layer widths of ``mean_net``.
        activation: Activation of ``mean_net`` (see :func:`build_mlp`).
        init_log_std: Initial value of every entry of ``log_std``.

    Attributes (required structure):
        mean_net: ``build_mlp(obs_dim, act_dim, hidden_sizes, activation)``.
        log_std: ``nn.Parameter`` of shape ``(act_dim,)``, initialised to ``init_log_std``.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256), activation: str = "tanh",
                 init_log_std: float = -0.5) -> None:
        super().__init__()
        self.mean_net = init_mlp(build_mlp(obs_dim, act_dim, hidden_sizes, activation), output_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the action mean and standard deviation from the observations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``(mean, std)``, both ``(B, A)``, with ``std = exp(log_std)`` broadcast over the batch.
        """
        mean = self.mean_net(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return mean, std

    def distribution(self, obs: torch.Tensor) -> Normal:
        """Create the action distribution for the given observations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``torch.distributions.Normal(mean, std)`` with batch shape ``(B, A)``.
        """
        mean, std = self(obs)
        return Normal(mean, std)

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Calculate how likely the given actions are under the current policy.

        Args:
            obs: ``(B, O)`` observations.
            actions: ``(B, A)`` **unclipped** actions ``u``.

        Returns:
            Log-densities of the actions, summed over the action dimensions: ``(B,)``.
        """
        return self.distribution(obs).log_prob(actions).sum(dim=-1)

    def entropy(self, obs: torch.Tensor) -> torch.Tensor:
        """Calculate the entropy of the policy for the given observations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            Entropies summed over the action dimensions: ``(B,)``.
        """
        return self.distribution(obs).entropy().sum(dim=-1)

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample actions ``u ~ N(mean, std)`` from the policy for the given observations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``(u, log_prob(u))``: the sampled actions ``(B, A)`` - **not** clipped - and their log-probabilities
            ``(B,)``.
        """
        dist = self.distribution(obs)
        u = dist.sample()
        return u, dist.log_prob(u).sum(dim=-1)

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Get the policy's action for evaluation without random sampling (used by ``panda_rl.policy``).

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``clamp(mean, -1, 1)`` of shape ``(B, A)``.
        """
        mean, _ = self(obs)
        return torch.clamp(mean, -1.0, 1.0)


class ValueCritic(nn.Module):
    """State-value network ``V(obs)``.

    Args:
        obs_dim: Observation size ``O``.
        hidden_sizes: Hidden layer widths of ``value_net``.
        activation: Activation of ``value_net`` (see :func:`build_mlp`).

    Attributes (required structure):
        value_net: ``build_mlp(obs_dim, 1, hidden_sizes, activation)``.
    """

    def __init__(self, obs_dim: int, hidden_sizes=(256, 256), activation: str = "tanh") -> None:
        super().__init__()
        self.value_net = init_mlp(build_mlp(obs_dim, 1, hidden_sizes, activation), output_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict the value of the given observations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            Values of shape ``(B,)`` (not ``(B, 1)``).
        """
        return self.value_net(obs).squeeze(-1)

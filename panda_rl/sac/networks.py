"""SAC networks: a tanh-squashed Gaussian policy and two Q-networks.

The policy produces actions between -1 and 1 by sampling ``u ~ N(mean(obs), diag(std(obs)^2))`` with the
**reparameterisation trick** (``u = mean + std * eps``, ``eps ~ N(0, I)``), so that the policy can be trained through
gradient updates, and acting with ``a = tanh(u)``.

The log probabilities of the actions are adjusted to account for the tanh transformation (change of variables)::

    log pi(a|s) = sum_i [ log N(u_i; mean_i, std_i) - log(1 - tanh(u_i)^2) ]

using the numerically stable form ``log(1 - tanh(u)^2) = 2 * (log 2 - u - softplus(-2 u))`` (no ``atanh``, no
``log(0)`` for large ``|u|``).

Shapes:
    B: Batch size.
    O: Observation size (32).
    A: Action size (3).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Normal

from ..common.nets import ACTIVATIONS, build_mlp

LOG2 = math.log(2.0)


def tanh_log_det_jacobian(u: torch.Tensor) -> torch.Tensor:
    """Calculate the log correction for actions transformed by tanh.

    Computes ``sum_i log(1 - tanh(u_i)^2)`` over the last dimension with the numerically stable form of the module
    docstring, so that it matches the direct formula where that is representable and stays finite for large inputs.

    Args:
        u: Values before applying tanh, with shape ``(B, A)``.

    Returns:
        The correction summed over the last dimension, with shape ``(B,)``; finite for any finite ``u``
        (e.g. ``u = +-50``).
    """
    return (2.0 * (LOG2 - u - F.softplus(-2.0 * u))).sum(dim=-1)


class TanhGaussianActor(nn.Module):
    """Actor network that produces continuous actions in (-1, 1) using a tanh-squashed Gaussian policy.

    Takes observations as input and predicts the mean and log standard deviation of the Gaussian over ``u``; actions
    are ``tanh(u)``. The LeRobot policy ``PandaSACPolicy`` builds it as ``TanhGaussianActor(obs_dim, act_dim,
    hidden_sizes, activation, log_std_min, log_std_max)`` from its ``config.json``; ``model.safetensors`` stores its
    weights under ``actor.*``.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        hidden_sizes: Hidden layer widths; at least one.
        activation: Activation of the hidden layers (see :func:`build_mlp`).
        log_std_min: Lower bound of ``log_std``.
        log_std_max: Upper bound of ``log_std``.

    Attributes (required structure):
        trunk: The shared hidden layers followed by the activation:
            ``nn.Sequential(build_mlp(obs_dim, hidden_sizes[-1], hidden_sizes[:-1], activation), activation)``.
        mean_head: ``nn.Linear(hidden_sizes[-1], act_dim)``, predicts the means.
        log_std_head: ``nn.Linear(hidden_sizes[-1], act_dim)``, predicts the unbounded ``raw`` log standard
            deviations, which are squashed into ``[log_std_min, log_std_max]`` with
            ``log_std_min + 0.5 * (log_std_max - log_std_min) * (tanh(raw) + 1)``.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256), activation: str = "relu",
                 log_std_min: float = -5.0, log_std_max: float = 2.0) -> None:
        super().__init__()
        hidden_sizes = list(hidden_sizes)
        if not hidden_sizes:
            raise ValueError("TanhGaussianActor needs at least one hidden layer")
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; use one of {sorted(ACTIVATIONS)}")
        width = hidden_sizes[-1]
        self.trunk = nn.Sequential(build_mlp(obs_dim, width, hidden_sizes[:-1], activation), ACTIVATIONS[activation]())
        self.mean_head = nn.Linear(width, act_dim)
        self.log_std_head = nn.Linear(width, act_dim)
        self.log_std_min, self.log_std_max = float(log_std_min), float(log_std_max)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the action means and log standard deviations.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``(mean, log_std)``, both ``(B, A)``, with ``log_std`` squashed into ``[log_std_min, log_std_max]``.
        """
        h = self.trunk(obs)
        raw = self.log_std_head(h)
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(raw) + 1.0)
        return self.mean_head(h), log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample actions from the policy and calculate their log probabilities.

        Uses the reparameterisation trick (``u = Normal(mean, std).rsample()``), so that gradients flow from both the
        action and its log-probability to the network parameters, and passes the samples through tanh to keep them
        between -1 and 1. The log-probability uses :func:`tanh_log_det_jacobian`.

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``(a, log_prob)``: the actions ``a = tanh(u)`` ``(B, A)`` in (-1, 1) and their log probabilities ``(B,)``.
        """
        mean, log_std = self(obs)
        dist = Normal(mean, log_std.exp())
        u = dist.rsample()
        log_prob = dist.log_prob(u).sum(dim=-1) - tanh_log_det_jacobian(u)
        return torch.tanh(u), log_prob

    def deterministic_action(self, obs: torch.Tensor) -> torch.Tensor:
        """Get actions for evaluation without random sampling (used by ``panda_rl.policy``).

        Args:
            obs: ``(B, O)`` observations.

        Returns:
            ``tanh(mean)`` of shape ``(B, A)``.
        """
        mean, _ = self(obs)
        return torch.tanh(mean)


class QNetwork(nn.Module):
    """Network that estimates the value ``Q(obs, action)`` of an observation and action.

    Combines the observation and action into one input, ``concat([obs, action], -1)``, and predicts a single
    Q-value for each sample.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        hidden_sizes: Hidden layer widths of ``q_net``.
        activation: Activation of ``q_net`` (see :func:`build_mlp`).

    Attributes (required structure):
        q_net: ``build_mlp(obs_dim + act_dim, 1, hidden_sizes, activation)``.
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256), activation: str = "relu") -> None:
        super().__init__()
        self.q_net = build_mlp(obs_dim + act_dim, 1, hidden_sizes, activation)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Calculate the Q-values for the given observations and actions.

        Args:
            obs: ``(B, O)`` observations.
            actions: ``(B, A)`` actions taken in those observations.

        Returns:
            Q-values of shape ``(B,)``.
        """
        return self.q_net(torch.cat([obs, actions], dim=-1)).squeeze(-1)


class TwinQNetwork(nn.Module):
    """Two independent Q-networks used to estimate action values (clipped double-Q).

    Uses two separate networks to reduce overestimation of Q-values.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        hidden_sizes: Hidden layer widths of each Q-network.
        activation: Activation of each Q-network.

    Attributes (required structure):
        q1: First :class:`QNetwork`.
        q2: Second :class:`QNetwork` (own parameters).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(256, 256), activation: str = "relu") -> None:
        super().__init__()
        self.q1 = QNetwork(obs_dim, act_dim, hidden_sizes, activation)
        self.q2 = QNetwork(obs_dim, act_dim, hidden_sizes, activation)

    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Calculate the Q-values using both critic networks.

        Args:
            obs: ``(B, O)`` observations.
            actions: ``(B, A)`` actions taken in those observations.

        Returns:
            ``(q1, q2)``: the Q-values of the first and second network, each of shape ``(B,)``.
        """
        return self.q1(obs, actions), self.q2(obs, actions)

"""Building blocks for the networks of PPO and SAC.

Both algorithms build their networks from :func:`build_mlp`. Keep the layer structure exactly as specified: the
checkpoints store ``state_dict()`` of your actors, and loading rebuilds them with your classes.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from ..device import DEFAULT_DEVICE

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}


def build_mlp(in_dim: int, out_dim: int, hidden_sizes, activation: str = "tanh") -> nn.Sequential:
    """Create a multi-layer perceptron using ``nn.Sequential``.

    Layers: ``Linear(in_dim, h1), act, Linear(h1, h2), act, ..., Linear(h_k, out_dim)`` - an activation after every
    hidden layer, none after the output layer. With ``hidden_sizes == ()`` it is the single layer
    ``Linear(in_dim, out_dim)``.

    Args:
        in_dim: Number of input features.
        out_dim: Number of output features.
        hidden_sizes: Sizes of the hidden layers, e.g. ``(256, 256)``; may be empty.
        activation: Activation after every hidden layer: ``"tanh"``, ``"relu"`` or ``"elu"`` (:data:`ACTIVATIONS`).

    Returns:
        An ``nn.Sequential`` mapping ``(B, in_dim)`` to ``(B, out_dim)``.

    Raises:
        ValueError: If ``activation`` is not one of :data:`ACTIVATIONS`.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}; use one of {sorted(ACTIVATIONS)}")
    layers: list[nn.Module] = []
    width = in_dim
    for hidden in hidden_sizes:
        layers += [nn.Linear(width, hidden), ACTIVATIONS[activation]()]
        width = hidden
    layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


def init_layer(layer: nn.Linear, gain: float = math.sqrt(2.0), bias: float = 0.0) -> nn.Linear:
    """Orthogonal weight initialisation with ``gain`` and a constant bias (in place); returns the layer.

    Recommended: gain ``sqrt(2)`` for hidden layers, ``0.01`` for the PPO policy-mean output layer and
    ``1.0`` for value outputs.
    """
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


def init_mlp(mlp: nn.Sequential, hidden_gain: float = math.sqrt(2.0), output_gain: float = 1.0) -> nn.Sequential:
    """Apply :func:`init_layer` to every ``nn.Linear`` of an MLP: ``output_gain`` for the last, ``hidden_gain`` else."""
    linears = [m for m in mlp if isinstance(m, nn.Linear)]
    for i, layer in enumerate(linears):
        init_layer(layer, output_gain if i == len(linears) - 1 else hidden_gain)
    return mlp


def as_tensor(x, device: str | torch.device = DEFAULT_DEVICE) -> torch.Tensor:
    """``x`` (array-like or tensor) as a float32 tensor on ``device`` (default: the GPU if this machine has one, else
    the CPU - :data:`panda_rl.device.DEFAULT_DEVICE`)."""
    return torch.as_tensor(x, dtype=torch.float32, device=device)

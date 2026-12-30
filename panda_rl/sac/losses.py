"""SAC's mathematical core as pure functions.

Shapes: ``B`` = batch size. ``alpha`` may be a float or a scalar tensor; treat it as a constant in the critic target
and in the actor loss (``detach`` a tensor). The functions must not modify their inputs.
"""
from __future__ import annotations

import torch
from torch import nn


def _const(alpha) -> torch.Tensor | float:
    return alpha.detach() if isinstance(alpha, torch.Tensor) else float(alpha)


def soft_q_target(rewards: torch.Tensor, terminated: torch.Tensor, next_q1: torch.Tensor, next_q2: torch.Tensor,
                  next_log_probs: torch.Tensor, alpha, gamma: float) -> torch.Tensor:
    """Calculate the target Q-values for SAC training (soft Bellman target).

    Uses the rewards and the estimated values of the next states; the lower of the two Q-value estimates is used,
    with an adjustment for the policy's entropy::

        y = r + gamma * (1 - terminated) * (min(Q1', Q2') - alpha * log pi(a'|s'))

    Args:
        rewards: ``(B,)`` rewards received for the actions.
        terminated: ``(B,)`` 0/1: the episode ended naturally (true terminal states only, NOT time-limit
            truncations).
        next_q1: ``(B,)`` first target critic's values of ``(s', a')`` with ``a' ~ pi(.|s')``.
        next_q2: ``(B,)`` second target critic's values of ``(s', a')``.
        next_log_probs: ``(B,)`` log probabilities ``log pi(a'|s')`` of the sampled next actions.
        alpha: Entropy weight (a constant here).
        gamma: Discount factor for future rewards.

    Returns:
        Target Q-values of shape ``(B,)``, without gradients (``detach``).
    """
    with torch.no_grad():
        soft_next = torch.min(next_q1, next_q2) - _const(alpha) * next_log_probs
        return (rewards + gamma * (1.0 - terminated.float()) * soft_next).detach()


def critic_loss(q1: torch.Tensor, q2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate the loss for both critic networks.

    Compares the predicted Q-values with the target values and penalizes the errors of both critics:
    ``mean((q1 - y)^2) + mean((q2 - y)^2)``.

    Args:
        q1: ``(B,)`` Q-value predictions of the first critic.
        q2: ``(B,)`` Q-value predictions of the second critic.
        target: ``(B,)`` target Q-values ``y`` (a constant).

    Returns:
        The combined loss of both critics as a scalar tensor.
    """
    target = target.detach()
    return ((q1 - target) ** 2).mean() + ((q2 - target) ** 2).mean()


def actor_loss(q1_pi: torch.Tensor, q2_pi: torch.Tensor, log_probs: torch.Tensor, alpha) -> torch.Tensor:
    """Calculate the loss for the actor network.

    Encourages the actor to choose actions with high Q-values while maintaining enough randomness in its actions:
    ``mean(alpha * log pi(a|s) - min(Q1(s, a), Q2(s, a)))`` with ``a ~ pi(.|s)`` reparameterised. Gradients flow
    through ``log_probs`` and the Q-values to the actor, not to ``alpha``.

    Args:
        q1_pi: ``(B,)`` first critic's values of the sampled actions.
        q2_pi: ``(B,)`` second critic's values of the sampled actions.
        log_probs: ``(B,)`` log probabilities of the sampled actions.
        alpha: Weight of the entropy (a constant here).

    Returns:
        The actor loss as a scalar tensor.
    """
    return (_const(alpha) * log_probs - torch.min(q1_pi, q2_pi)).mean()


def temperature_loss(log_alpha: torch.Tensor, log_probs: torch.Tensor, target_entropy: float) -> torch.Tensor:
    """Calculate the loss for automatic entropy tuning.

    Adjusts the entropy weight ``alpha = exp(log_alpha)`` to keep the policy's randomness close to the desired level:
    ``-mean(log_alpha * (log_probs + target_entropy))`` with ``log_probs`` constant. Minimising it raises ``alpha``
    when the policy entropy ``-E[log pi]`` is below ``target_entropy`` and lowers it otherwise.

    Args:
        log_alpha: Scalar tensor with ``requires_grad``: the logarithm of the entropy weight.
        log_probs: ``(B,)`` log probabilities of the sampled actions.
        target_entropy: Desired entropy level.

    Returns:
        The temperature loss as a scalar tensor (gradient only with respect to ``log_alpha``).
    """
    return -(log_alpha * (log_probs.detach() + target_entropy)).mean()


@torch.no_grad()
def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Slowly update the target network using the source network (Polyak averaging, in place).

    Moves every parameter and floating-point buffer of the target closer to the source:
    ``theta_target <- tau * theta_source + (1 - tau) * theta_target``.

    Args:
        target: Network that will be updated.
        source: Network with the same structure, providing the new values.
        tau: Interpolation factor; ``tau = 1`` copies the source.
    """
    pairs = list(zip(target.parameters(), source.parameters()))
    pairs += [(t, s) for t, s in zip(target.buffers(), source.buffers()) if torch.is_floating_point(t)]
    for t, s in pairs:
        if tau == 1.0:
            t.data.copy_(s.data)
        else:
            t.data.mul_(1.0 - tau).add_(s.data, alpha=tau)

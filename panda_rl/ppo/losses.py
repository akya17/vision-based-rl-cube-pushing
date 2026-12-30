"""PPO's mathematical core as pure functions.

Shapes: ``T`` = rollout steps, ``N`` = parallel environments, ``M`` = minibatch size. All arguments are tensors;
the functions must not modify their inputs and must be differentiable where a loss is returned.

**Episode ends inside a rollout.** At step ``t`` of environment ``n`` the episode may *terminate* (a true terminal
state: failure - no future reward) or be *truncated* (the time limit - the state is not terminal, the future reward
is estimated with the value of the last observation). ``dones = terminated | truncated`` stops the recursion of the
advantage at the end of an episode; ``terminated`` alone removes the bootstrap value.
"""
from __future__ import annotations

import torch


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, next_values: torch.Tensor, terminated: torch.Tensor,
                dones: torch.Tensor, gamma: float, gae_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Calculate advantages and returns using Generalised Advantage Estimation (GAE).

    Calculates the advantages by working backwards through the rollout, from ``t = T - 1`` with ``A_T = 0``::

        delta_t   = r_t + gamma * (1 - terminated_t) * next_values_t - values_t
        A_t       = delta_t + gamma * gae_lambda * (1 - dones_t) * A_{t+1}
        returns_t = A_t + values_t

    Args:
        rewards: ``(T, N)`` reward of step ``t``.
        values: ``(T, N)`` value ``V(s_t)`` of the state the policy acted in.
        next_values: ``(T, N)`` value of the state reached by step ``t``: ``V(s_{t+1})`` inside an episode,
            ``V(final observation)`` where the episode was truncated at ``t`` (any value where it terminated; it is
            masked).
        terminated: ``(T, N)`` bool or 0/1: the episode ended naturally (a true terminal state) at step ``t``.
        dones: ``(T, N)`` bool or 0/1: the episode ended at step ``t``, naturally or because of the time limit.
        gamma: Discount factor for future rewards.
        gae_lambda: GAE parameter: how much later steps contribute to the advantage.

    Returns:
        ``(advantages, returns)``, both float tensors of shape ``(T, N)``.
    """
    rewards = rewards.float()
    values = values.float()
    next_values = next_values.float()
    not_terminated = 1.0 - terminated.float()
    not_done = 1.0 - dones.float()
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(num_steps)):
        delta = rewards[t] + gamma * not_terminated[t] * next_values[t] - values[t]
        last = delta + gamma * gae_lambda * not_done[t] * last
        advantages[t] = last
    return advantages, advantages + values


def normalize_advantages(advantages: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalize advantages by subtracting the mean and dividing by the standard deviation.

    Computes ``(A - mean(A)) / (std(A) + eps)`` over all elements, with the sample standard deviation (Bessel's
    correction, as ``torch.std``). A single element is returned as ``A - mean(A)``, i.e. zero.

    Args:
        advantages: Values to normalize (any shape).
        eps: Small value added to avoid division by zero.

    Returns:
        Normalized advantages with the same shape as the input.
    """
    centred = advantages - advantages.mean()
    if advantages.numel() < 2:
        return centred
    return centred / (advantages.std() + eps)


def ppo_policy_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor,
                    clip_coef: float) -> tuple[torch.Tensor, dict[str, float]]:
    """Calculate the PPO policy loss using the clipped objective (a loss to *minimise*).

    Limits how much the policy can change during an update to keep training stable. With
    ``ratio = exp(new_log_probs - old_log_probs)`` and ``eps = clip_coef``::

        loss          = -mean(min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))
        approx_kl     = mean((ratio - 1) - log(ratio))      # low-variance estimator of KL(old || new)
        clip_fraction = mean(|ratio - 1| > eps)

    Args:
        new_log_probs: ``(M,)`` log probabilities of the actions under the current policy (differentiable).
        old_log_probs: ``(M,)`` log probabilities of the actions when they were collected (constants).
        advantages: ``(M,)`` estimated advantages of the actions (already normalised if you normalise).
        clip_coef: ``eps`` of the clipped objective: limits how much the policy is allowed to change.

    Returns:
        ``(loss, info)``: ``loss`` is a scalar tensor; ``info`` is ``{"approx_kl": float, "clip_fraction": float}``.
    """
    log_ratio = new_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages
    loss = -torch.min(unclipped, clipped).mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
        clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean().item()
    return loss, {"approx_kl": approx_kl, "clip_fraction": clip_fraction}


def value_loss(new_values: torch.Tensor, returns: torch.Tensor, old_values: torch.Tensor | None = None,
               clip_coef: float | None = None) -> torch.Tensor:
    """Calculate the loss for the value network.

    Optionally limits how much the predicted values can change during an update to keep training stable:

    * without clipping (``clip_coef is None``): ``0.5 * mean((V - R)^2)``;
    * with clipping: ``V_clip = old_values + clip(V - old_values, -clip_coef, clip_coef)`` and
      ``0.5 * mean(max((V - R)^2, (V_clip - R)^2))``.

    Args:
        new_values: ``(M,)`` current value predictions ``V``.
        returns: ``(M,)`` returns ``R`` used as training targets.
        old_values: ``(M,)`` value predictions at collection time, needed when clipping is used.
        clip_coef: Maximum allowed change of the value predictions. If ``None``, clipping is disabled.

    Returns:
        The value loss as a scalar tensor.

    Raises:
        ValueError: If ``clip_coef`` is given without ``old_values``.
    """
    if clip_coef is None:
        return 0.5 * ((new_values - returns) ** 2).mean()
    if old_values is None:
        raise ValueError("value clipping needs old_values")
    clipped = old_values + torch.clamp(new_values - old_values, -clip_coef, clip_coef)
    return 0.5 * torch.max((new_values - returns) ** 2, (clipped - returns) ** 2).mean()


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """``1 - Var(y_true - y_pred) / Var(y_true)`` (provided; a diagnostic of the critic, NaN if Var(y_true) = 0)."""
    var_y = torch.var(y_true)
    if var_y.item() == 0:
        return float("nan")
    return float(1.0 - torch.var(y_true - y_pred) / var_y)

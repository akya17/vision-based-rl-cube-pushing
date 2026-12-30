"""The PPO agent: networks, optimiser, observation normalisation, the update and checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..checkpoint import (TRAINING_STATE_DIR, load_policy_weights, load_training_state, normalizer_state,
                          pretrained_dir, read_policy_config, save_checkpoint)
from ..common.normalization import RunningMeanStd
from ..config import PPOConfig
from ..policies.panda_ppo.configuration_panda_ppo import PandaPPOConfig
from ..policies.panda_ppo.modeling_panda_ppo import PandaPPOPolicy
from .buffer import RolloutBuffer
from .losses import explained_variance, normalize_advantages, ppo_policy_loss, value_loss

OBS_CLIP = 10.0


class PPOAgent:
    """PPO agent that uses a :class:`GaussianActor` and a :class:`ValueCritic`.

    The actor and critic are built by the LeRobot policy ``PandaPPOPolicy`` (provided). The policy contains both
    networks and is what :meth:`save` stores in LeRobot's format.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        config: The PPO training configuration.

    Attributes (required):
        cfg: The :class:`PPOConfig`.
        device: Device used for training (CPU or GPU).
        policy: The LeRobot policy containing the actor and critic (given).
        actor: ``policy.actor`` (given): the network that selects actions.
        critic: ``policy.critic`` (given): the network that estimates the value of observations.
        optimizer: One ``torch.optim.Adam`` over all parameters of ``policy`` with ``lr = cfg.learning_rate`` and
            ``eps = 1e-5``.
        obs_rms: A :class:`RunningMeanStd` of shape ``(obs_dim,)`` if ``cfg.normalize_observations``, else ``None``.
    """

    def __init__(self, obs_dim: int, act_dim: int, config: PPOConfig) -> None:
        self.cfg, self.obs_dim, self.act_dim = config, int(obs_dim), int(act_dim)
        self.device = torch.device(config.device)
        # the LeRobot policy (provided): builds your networks; save() stores it in LeRobot's format
        self.policy = PandaPPOPolicy(PandaPPOConfig.from_training_config(config, obs_dim, act_dim)).to(self.device)
        self.actor, self.critic = self.policy.actor, self.policy.critic
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.learning_rate, eps=1e-5)
        self.obs_rms = RunningMeanStd((self.obs_dim,)) if config.normalize_observations else None

    def preprocess(self, obs: np.ndarray, update: bool = False) -> torch.Tensor:
        """Turn raw observations into the network input.

        With normalisation: if ``update``, first merge ``obs`` into ``obs_rms``; then return
        ``obs_rms.normalize(obs, OBS_CLIP)``. Without normalisation, ``obs`` is returned unchanged.

        Args:
            obs: ``(N, O)`` raw observations.
            update: Whether to merge ``obs`` into the statistics first.

        Returns:
            A float32 tensor ``(N, O)`` on ``device``.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if self.obs_rms is not None:
            if update:
                self.obs_rms.update(obs.reshape(-1, self.obs_dim))
            obs = self.obs_rms.normalize(obs, OBS_CLIP)
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions for a rollout.

        Args:
            x: ``(N, O)`` preprocessed observations.

        Returns:
            ``(actions, log_probs, values)`` without gradients: ``actions`` ``(N, A)`` unclipped, ``log_probs`` and
            ``values`` ``(N,)``.
        """
        actions, log_probs = self.actor.sample(x)
        return actions, log_probs, self.critic(x)

    @torch.no_grad()
    def value(self, x: torch.Tensor) -> torch.Tensor:
        """Values of preprocessed observations.

        Args:
            x: ``(N, O)`` preprocessed observations.

        Returns:
            ``V(x)`` of shape ``(N,)``, without gradients.
        """
        return self.critic(x)

    @torch.no_grad()
    def deterministic_action(self, obs: np.ndarray) -> np.ndarray:
        """Evaluation actions for raw observations.

        Preprocesses ``obs`` (without updating the statistics) and applies ``actor.deterministic_action``.

        Args:
            obs: ``(O,)`` or ``(N, O)`` raw observations.

        Returns:
            A float32 NumPy array ``(A,)`` or ``(N, A)`` in [-1, 1].
        """
        obs = np.asarray(obs, dtype=np.float32)
        single = obs.ndim == 1
        x = self.preprocess(obs[None] if single else obs, update=False)
        a = self.actor.deterministic_action(x).cpu().numpy().astype(np.float32)
        return a[0] if single else a

    def set_learning_rate(self, lr: float) -> None:
        """Set the learning rate of every parameter group of ``optimizer``."""
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def update(self, buffer: RolloutBuffer, generator: torch.Generator | None = None) -> dict[str, float]:
        """Update the model using the collected training data.

        Performs several training passes over the buffer, updating the policy and value networks. For
        ``cfg.update_epochs`` epochs, for every minibatch of ``buffer.minibatches(cfg.minibatch_size, generator)``:

        1. new log-probabilities and entropies of the stored actions, values of the stored observations;
        2. advantages normalised per minibatch (:func:`normalize_advantages`) if ``cfg.normalize_advantages``;
        3. ``loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * mean(entropy)`` with
           :func:`ppo_policy_loss` and :func:`value_loss` (value clipping with ``cfg.clip_coef`` iff
           ``cfg.clip_value_loss``);
        4. **early stopping**: if ``cfg.target_kl`` is not ``None`` and the minibatch's ``approx_kl`` exceeds
           ``1.5 * cfg.target_kl``, stop the whole update *without* taking this gradient step;
        5. otherwise ``zero_grad``, ``backward``, clip the global gradient norm of all parameters to
           ``cfg.max_grad_norm``, ``optimizer.step()``.

        Args:
            buffer: A full buffer whose advantages and returns are computed.
            generator: Optional generator used to shuffle the minibatches.

        Returns:
            A dict: the means over the minibatches that were evaluated of ``policy_loss``, ``value_loss``, ``entropy``,
            ``approx_kl`` and ``clip_fraction``; ``explained_variance`` (stored values vs. returns), ``gradient_steps``
            (int), ``early_stopped`` (bool) and ``learning_rate``.
        """
        cfg = self.cfg
        value_clip = cfg.clip_coef if cfg.clip_value_loss else None
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}
        gradient_steps, early_stopped = 0, False
        self.policy.train()
        for _ in range(cfg.update_epochs):
            for mb in buffer.minibatches(cfg.minibatch_size, generator):
                new_log_probs = self.actor.log_prob(mb["obs"], mb["actions"])
                entropy = self.actor.entropy(mb["obs"]).mean()
                new_values = self.critic(mb["obs"])
                advantages = mb["advantages"]
                if cfg.normalize_advantages:
                    advantages = normalize_advantages(advantages)
                pg_loss, info = ppo_policy_loss(new_log_probs, mb["log_probs"], advantages, cfg.clip_coef)
                v_loss = value_loss(new_values, mb["returns"], mb["values"], value_clip)
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy
                stats["policy_loss"].append(pg_loss.item())
                stats["value_loss"].append(v_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(info["approx_kl"])
                stats["clip_fraction"].append(info["clip_fraction"])
                if cfg.target_kl is not None and info["approx_kl"] > 1.5 * cfg.target_kl:
                    early_stopped = True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                gradient_steps += 1
            if early_stopped:
                break
        out = {k: float(np.mean(v)) if v else float("nan") for k, v in stats.items()}
        out["explained_variance"] = explained_variance(buffer.values.flatten(), buffer.returns.flatten())
        out["gradient_steps"] = int(gradient_steps)
        out["early_stopped"] = bool(early_stopped)
        out["learning_rate"] = float(self.optimizer.param_groups[0]["lr"])
        out["action_std"] = float(torch.exp(self.actor.log_std).mean().item())
        return out

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        """Save the model and training state as a LeRobot checkpoint.

        Writes the checkpoint with :func:`panda_rl.checkpoint.save_checkpoint`: the policy (``self.policy``), the
        observation statistics (``obs_rms``), the optimiser as ``optimizers={"optimizer": self.optimizer}`` and, in
        ``training_state``, the given ``metadata`` plus ``"config": self.cfg.to_dict()``, so that :meth:`load` can
        resume training.

        Args:
            path: Directory where the checkpoint will be saved.
            metadata: Optional additional information to save, e.g. ``{"step": env_steps}``.

        Returns:
            The path of the saved checkpoint directory.
        """
        state = dict(metadata or {})
        state["config"] = self.cfg.to_dict()
        return save_checkpoint(path, policy=self.policy, obs_rms=self.obs_rms, optimizers={"optimizer": self.optimizer},
                               training_state=state)

    @classmethod
    def load(cls, path: str | Path, config: PPOConfig | None = None) -> "PPOAgent":
        """Load a PPO agent from a LeRobot checkpoint written by :meth:`save`.

        Restores the policy weights (:func:`load_policy_weights`) and the observation statistics
        (:func:`normalizer_state`). If ``training_state/`` exists, also restores the optimizer
        (:func:`load_training_state`) so that training can be continued.

        Args:
            path: A checkpoint directory or its ``pretrained_model`` directory.
            config: Optional PPO configuration; defaults to the one stored in ``training_state``, else to one matching
                the policy's ``config.json``.

        Returns:
            The restored agent.
        """
        path = Path(path)
        pcfg = read_policy_config(path, device=config.device if config is not None else "cuda")
        root = pretrained_dir(path).parent
        has_training_state = (root / TRAINING_STATE_DIR).is_dir()
        if config is None:
            stored = None
            if (root / TRAINING_STATE_DIR / "training_step.json").is_file():
                text = (root / TRAINING_STATE_DIR / "training_step.json").read_text(encoding="utf-8")
                stored = json.loads(text).get("config")
            if stored is not None:
                config = PPOConfig.from_dict(stored)
            else:
                mode = pcfg.normalization_mapping["STATE"]
                config = PPOConfig(hidden_sizes=tuple(pcfg.hidden_sizes), activation=pcfg.activation,
                                   init_log_std=float(pcfg.init_log_std), learning_rate=float(pcfg.learning_rate),
                                   normalize_observations=str(getattr(mode, "value", mode)) == "MEAN_STD",
                                   device=str(pcfg.device))
        agent = cls(pcfg.obs_dim, pcfg.act_dim, config)
        load_policy_weights(agent.policy, path)
        norm = normalizer_state(path)
        if agent.obs_rms is not None and norm is not None:
            agent.obs_rms.load_state_dict(norm)
        if has_training_state:
            load_training_state(root, {"optimizer": agent.optimizer})
        return agent

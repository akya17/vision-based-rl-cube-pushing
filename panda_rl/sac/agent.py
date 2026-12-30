"""The SAC agent: actor, twin critics with target networks, temperature, update and checkpoints."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..checkpoint import (TRAINING_STATE_DIR, load_policy_weights, load_training_state, normalizer_state,
                          pretrained_dir, read_policy_config, save_checkpoint)
from ..common.normalization import RunningMeanStd
from ..config import SACConfig
from ..policies.panda_sac.configuration_panda_sac import PandaSACConfig
from ..policies.panda_sac.modeling_panda_sac import PandaSACPolicy
from .losses import actor_loss, critic_loss, soft_q_target, soft_update, temperature_loss

OBS_CLIP = 10.0


class SACAgent:
    """Soft Actor-Critic agent with two critics, target networks and automatic entropy tuning.

    The networks are built by the LeRobot policy ``PandaSACPolicy`` (provided): the actor, the twin critic, its target
    copy (parameters frozen, ``requires_grad=False``) and the entropy parameter ``log_alpha = log(cfg.init_alpha)``.
    The policy is what :meth:`save` stores in LeRobot's format.

    Args:
        obs_dim: Observation size ``O``.
        act_dim: Action size ``A``.
        config: The SAC training configuration.

    Attributes (required):
        cfg: The :class:`SACConfig`.
        device: Device used for training (CPU or GPU).
        policy: The LeRobot policy containing all networks and the entropy parameter (given).
        actor: ``policy.actor`` (given): the network that selects actions.
        critic: ``policy.critic`` (given): the :class:`TwinQNetwork` that estimates action values.
        critic_target: ``policy.critic_target`` (given): target copy of the critic, used for more stable training.
        log_alpha: ``policy.log_alpha`` (given): controls the entropy level; set its ``requires_grad`` to
            ``cfg.autotune_alpha``.
        target_entropy: Desired entropy level: ``cfg.target_entropy``, or ``-act_dim`` if that is ``None``.
        actor_optimizer: ``torch.optim.Adam`` over the actor's parameters with ``lr = cfg.actor_lr``.
        critic_optimizer: ``torch.optim.Adam`` over both critics' parameters with ``lr = cfg.critic_lr``.
        alpha_optimizer: ``torch.optim.Adam`` over ``[log_alpha]`` with ``lr = cfg.alpha_lr``, or ``None`` if
            ``cfg.autotune_alpha`` is false.
        obs_rms: A :class:`RunningMeanStd` of shape ``(obs_dim,)`` if ``cfg.normalize_observations``, else ``None``.
        num_updates: Number of critic updates performed so far, initially 0.
    """

    def __init__(self, obs_dim: int, act_dim: int, config: SACConfig) -> None:
        self.cfg, self.obs_dim, self.act_dim = config, int(obs_dim), int(act_dim)
        self.device = torch.device(config.device)
        # the LeRobot policy (provided): builds your networks; save() stores it in LeRobot's format
        self.policy = PandaSACPolicy(PandaSACConfig.from_training_config(config, obs_dim, act_dim)).to(self.device)
        self.actor, self.critic = self.policy.actor, self.policy.critic
        self.critic_target, self.log_alpha = self.policy.critic_target, self.policy.log_alpha
        cfg = config
        self.log_alpha.requires_grad_(bool(cfg.autotune_alpha))
        self.target_entropy = float(cfg.target_entropy) if cfg.target_entropy is not None else -float(self.act_dim)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr) if cfg.autotune_alpha else None
        self.obs_rms = RunningMeanStd((self.obs_dim,)) if cfg.normalize_observations else None
        self.num_updates = 0

    @property
    def alpha(self) -> float:
        """The current entropy weight ``exp(log_alpha)`` as a float."""
        return float(self.log_alpha.detach().exp())

    def update_normalizer(self, obs: np.ndarray) -> None:
        """Merge raw observations into ``obs_rms`` (no-op without normalisation).

        Args:
            obs: ``(N, O)`` raw observations.
        """
        if self.obs_rms is not None:
            self.obs_rms.update(np.asarray(obs, dtype=np.float64))

    def preprocess(self, obs) -> torch.Tensor:
        """Prepare observations before passing them to the networks.

        Converts the observations to float32 tensors on ``device``. If observation normalization is enabled, normalizes
        them with the *current* ``obs_rms`` (no update) and clips them to ``+-OBS_CLIP``.

        Args:
            obs: ``(N, O)`` raw observations as an array or tensor.

        Returns:
            The processed observations as a float32 tensor ``(N, O)`` on ``device``.
        """
        if isinstance(obs, torch.Tensor):
            obs = obs.detach().cpu().numpy()
        obs = np.asarray(obs, dtype=np.float32)
        if self.obs_rms is not None:
            obs = self.obs_rms.normalize(obs, OBS_CLIP)
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Choose actions for raw observations.

        During training, actions are reparameterised samples from the policy; with ``deterministic=True`` (evaluation),
        ``actor.deterministic_action``, i.e. ``tanh(mean)``.

        Args:
            obs: ``(O,)`` or ``(N, O)`` raw observations.
            deterministic: If ``True``, use the deterministic action instead of sampling.

        Returns:
            The actions as a float32 NumPy array of the same leading shape, ``(A,)`` or ``(N, A)``, in [-1, 1].
        """
        obs = np.asarray(obs, dtype=np.float32)
        single = obs.ndim == 1
        x = self.preprocess(obs[None] if single else obs)
        a = self.actor.deterministic_action(x) if deterministic else self.actor.sample(x)[0]
        a = np.clip(a.cpu().numpy().astype(np.float32), -1.0, 1.0)
        return a[0] if single else a

    def deterministic_action(self, obs: np.ndarray) -> np.ndarray:
        """Evaluation actions: ``act(obs, deterministic=True)``."""
        return self.act(obs, deterministic=True)

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Update the SAC agent using a batch of collected experiences.

        1. **Critic** (every call): next actions ``a' ~ pi(.|s')`` without gradient, target ``y`` with
           :func:`soft_q_target` from the *target* critic and the current ``alpha``; :func:`critic_loss` of both
           Q-networks; one ``critic_optimizer`` step (gradient norm clipped to ``cfg.max_grad_norm`` if that is not
           ``None``). Then ``num_updates += 1``.
        2. **Actor and temperature**: when ``num_updates % cfg.actor_update_interval == 0``, an actor step on
           :func:`actor_loss` with fresh reparameterised actions (this step must not change the critic's parameters);
           then, with automatic entropy tuning, a temperature step on :func:`temperature_loss`.
        3. **Target critic**: when ``num_updates % cfg.target_update_interval == 0``, :func:`soft_update` of
           ``critic_target`` with ``cfg.tau``.

        Args:
            batch: A batch from :meth:`ReplayBuffer.sample` with raw observations (preprocessed here), actions,
                rewards, next observations and termination flags.

        Returns:
            A dict of floats: ``critic_loss``, ``q_mean`` (mean of Q1 on the batch) and ``alpha``; when the actor was
            updated also ``actor_loss``, ``log_prob_mean`` and ``alpha_loss`` (0 without automatic entropy tuning).
        """
        cfg = self.cfg
        obs, next_obs = self.preprocess(batch["obs"]), self.preprocess(batch["next_obs"])
        actions = batch["actions"].to(self.device)
        rewards, terminated = batch["rewards"].to(self.device), batch["terminated"].to(self.device)
        alpha = self.log_alpha.detach().exp()

        # 1. critic
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_obs)
            next_q1, next_q2 = self.critic_target(next_obs, next_actions)
            target = soft_q_target(rewards, terminated, next_q1, next_q2, next_log_probs, alpha, cfg.gamma)
        q1, q2 = self.critic(obs, actions)
        c_loss = critic_loss(q1, q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        c_loss.backward()
        if cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        self.num_updates += 1
        out = {"critic_loss": float(c_loss.item()), "q_mean": float(q1.mean().item()), "alpha": float(alpha.item())}

        # 2. actor and temperature (delayed)
        if self.num_updates % cfg.actor_update_interval == 0:
            for p in self.critic.parameters():
                p.requires_grad_(False)
            try:
                new_actions, log_probs = self.actor.sample(obs)
                q1_pi, q2_pi = self.critic(obs, new_actions)
                a_loss = actor_loss(q1_pi, q2_pi, log_probs, alpha)
                self.actor_optimizer.zero_grad(set_to_none=True)
                a_loss.backward()
                if cfg.max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
                self.actor_optimizer.step()
            finally:
                for p in self.critic.parameters():
                    p.requires_grad_(True)
            alpha_loss = 0.0
            if self.alpha_optimizer is not None:
                t_loss = temperature_loss(self.log_alpha, log_probs.detach(), self.target_entropy)
                self.alpha_optimizer.zero_grad(set_to_none=True)
                t_loss.backward()
                self.alpha_optimizer.step()
                alpha_loss = float(t_loss.item())
            out.update(actor_loss=float(a_loss.item()), log_prob_mean=float(log_probs.mean().item()),
                       alpha_loss=alpha_loss, alpha=self.alpha)

        # 3. target critic
        if self.num_updates % cfg.target_update_interval == 0:
            soft_update(self.critic_target, self.critic, cfg.tau)
        return out

    def save(self, path: str | Path, metadata: dict | None = None) -> Path:
        """Save the SAC agent and its training state as a LeRobot checkpoint.

        Writes the checkpoint with :func:`panda_rl.checkpoint.save_checkpoint`: the policy (actor, critics, target
        critic and ``log_alpha``), the observation statistics (``obs_rms``), the optimizers as
        ``{"actor": ..., "critic": ..., "alpha": ...}`` (``"alpha"`` only with automatic entropy tuning) and, in
        ``training_state``, the given ``metadata`` plus ``"num_updates"`` and ``"config": self.cfg.to_dict()``, so that
        :meth:`load` can resume training.

        Args:
            path: Directory where the checkpoint will be saved.
            metadata: Optional additional information to save, e.g. ``{"step": env_steps}``.

        Returns:
            The path of the saved checkpoint directory.
        """
        optimizers = {"actor": self.actor_optimizer, "critic": self.critic_optimizer}
        if self.alpha_optimizer is not None:
            optimizers["alpha"] = self.alpha_optimizer
        state = dict(metadata or {})
        state["num_updates"] = int(self.num_updates)
        state["config"] = self.cfg.to_dict()
        return save_checkpoint(path, policy=self.policy, obs_rms=self.obs_rms, optimizers=optimizers,
                               training_state=state)

    @classmethod
    def load(cls, path: str | Path, config: SACConfig | None = None) -> "SACAgent":
        """Load a SAC agent from a LeRobot checkpoint written by :meth:`save` (the inverse of :meth:`save`).

        Restores the networks and the observation statistics. If ``training_state/`` exists, also restores the
        optimizers and ``num_updates`` so that training can be continued; a ``pretrained_model`` directory alone
        restores the networks and the statistics.

        Args:
            path: A checkpoint directory or its ``pretrained_model`` directory.
            config: Optional SAC configuration; defaults to the one stored in ``training_state``, else to one matching
                the policy's ``config.json``.

        Returns:
            The restored agent.
        """
        path = Path(path)
        pcfg = read_policy_config(path, device=config.device if config is not None else "cuda")
        root = pretrained_dir(path).parent
        step_file = root / TRAINING_STATE_DIR / "training_step.json"
        stored = json.loads(step_file.read_text(encoding="utf-8")) if step_file.is_file() else {}
        if config is None:
            if stored.get("config") is not None:
                config = SACConfig.from_dict(stored["config"])
            else:
                mode = pcfg.normalization_mapping["STATE"]
                config = SACConfig(hidden_sizes=tuple(pcfg.hidden_sizes), activation=pcfg.activation,
                                   log_std_min=float(pcfg.log_std_min), log_std_max=float(pcfg.log_std_max),
                                   init_alpha=float(pcfg.init_alpha), actor_lr=float(pcfg.actor_lr),
                                   critic_lr=float(pcfg.critic_lr),
                                   normalize_observations=str(getattr(mode, "value", mode)) == "MEAN_STD",
                                   device=str(pcfg.device))
        agent = cls(pcfg.obs_dim, pcfg.act_dim, config)
        load_policy_weights(agent.policy, path)
        for p in agent.critic_target.parameters():
            p.requires_grad_(False)
        agent.log_alpha.requires_grad_(bool(agent.cfg.autotune_alpha))
        norm = normalizer_state(path)
        if agent.obs_rms is not None and norm is not None:
            agent.obs_rms.load_state_dict(norm)
        if (root / TRAINING_STATE_DIR).is_dir():
            optimizers = {"actor": agent.actor_optimizer, "critic": agent.critic_optimizer}
            if agent.alpha_optimizer is not None:
                optimizers["alpha"] = agent.alpha_optimizer
            state = load_training_state(root, optimizers)
            agent.num_updates = int(state.get("num_updates", 0))
        return agent

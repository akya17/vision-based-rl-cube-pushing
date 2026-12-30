"""The ``panda_sac`` LeRobot policy (provided): your SAC networks behind LeRobot's ``PreTrainedPolicy``.

* ``self.actor`` = ``TanhGaussianActor``, ``self.critic`` and ``self.critic_target`` = ``TwinQNetwork``
  (``panda_rl/sac/networks.py``, your code; the target starts as a copy of the critic and never gets gradients) and
  ``self.log_alpha`` (scalar ``nn.Parameter``, ``log(init_alpha)``); all of them are the policy's ``state_dict``
  (``model.safetensors``), like LeRobot's own actor-critic policies.
* Inputs are LeRobot batches: ``batch["observation.state"]`` ``(B, 32)``, normalised by the pre-processor and
  (with normalisation) clipped to ``[-obs_clip, obs_clip]`` here.
* ``select_action`` returns the deterministic action ``tanh(mean)`` = ``actor.deterministic_action(x)``,
  ``(B, 3)``; ``predict_action_chunk`` returns ``(B, 1, 3)``.
* Training is online (``panda_rl.sac.train``): ``forward`` (LeRobot's offline training loss) is not supported.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from lerobot.policies.pretrained import PreTrainedPolicy

from ...sac.networks import TanhGaussianActor, TwinQNetwork
from ..common import policy_input
from .configuration_panda_sac import PandaSACConfig


class PandaSACPolicy(PreTrainedPolicy):
    """Deterministic SAC policy for LeRobot (see the module docstring)."""

    config_class = PandaSACConfig
    name = "panda_sac"

    def __init__(self, config: PandaSACConfig, **kwargs) -> None:
        super().__init__(config)
        config.validate_features()
        self.config = config
        hs, act = list(config.hidden_sizes), config.activation
        self.actor = TanhGaussianActor(config.obs_dim, config.act_dim, hs, act, config.log_std_min,
                                       config.log_std_max)
        self.critic = TwinQNetwork(config.obs_dim, config.act_dim, hs, act)
        self.critic_target = TwinQNetwork(config.obs_dim, config.act_dim, hs, act)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(config.init_alpha), dtype=torch.float32))

    def get_optim_params(self) -> dict:
        """Parameter groups like LeRobot's SAC (the training loop builds its own optimisers)."""
        return {"actor": self.actor.parameters(), "critic": self.critic.parameters(), "temperature": [self.log_alpha]}

    def reset(self) -> None:
        """Stateless policy: nothing to reset between episodes."""

    def _input(self, batch: dict[str, Tensor]) -> Tensor:
        """The (normalised, clipped) observation tensor ``(B, obs_dim)`` of a batch."""
        return policy_input(self.config, batch)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        return self.actor.deterministic_action(self._input(batch))

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        return self.select_action(batch).unsqueeze(1)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        raise NotImplementedError("panda_sac is trained online with panda_rl.sac.train; LeRobot's offline training "
                                  "loop is not supported")

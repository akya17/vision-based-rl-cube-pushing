"""The ``panda_ppo`` LeRobot policy (provided): your PPO networks behind LeRobot's ``PreTrainedPolicy``.

* ``self.actor`` = ``GaussianActor`` and ``self.critic`` = ``ValueCritic`` from ``panda_rl/ppo/networks.py`` (your
  code), built from the configuration; their parameters are the policy's ``state_dict`` (``model.safetensors``).
* Inputs are LeRobot batches: ``batch["observation.state"]`` of shape ``(B, 32)``, already normalised by the
  policy pre-processor (``policy_preprocessor.json``); with normalisation the policy clips them to
  ``[-obs_clip, obs_clip]``.
* ``select_action`` returns the deterministic action ``actor.deterministic_action(x)`` of shape ``(B, 3)`` in
  [-1, 1]; ``predict_action_chunk`` returns it as a chunk of length 1, ``(B, 1, 3)``.
* Training is online (``panda_rl.ppo.train``): ``forward`` (LeRobot's offline training loss) is not supported.
"""
from __future__ import annotations

import torch
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy

from ...ppo.networks import GaussianActor, ValueCritic
from ..common import policy_input
from .configuration_panda_ppo import PandaPPOConfig


class PandaPPOPolicy(PreTrainedPolicy):
    """Deterministic PPO policy for LeRobot (see the module docstring)."""

    config_class = PandaPPOConfig
    name = "panda_ppo"

    def __init__(self, config: PandaPPOConfig, **kwargs) -> None:
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.actor = GaussianActor(config.obs_dim, config.act_dim, list(config.hidden_sizes), config.activation,
                                   config.init_log_std)
        self.critic = ValueCritic(config.obs_dim, list(config.hidden_sizes), config.activation)

    def get_optim_params(self) -> dict:
        """All parameters (LeRobot's interface; the training loop builds its own optimiser)."""
        return self.parameters()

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
        raise NotImplementedError("panda_ppo is trained online with panda_rl.ppo.train (PPO needs the environment); "
                                  "LeRobot's offline training loop is not supported")

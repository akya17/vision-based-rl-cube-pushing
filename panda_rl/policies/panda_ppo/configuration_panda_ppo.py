"""Configuration of the ``panda_ppo`` LeRobot policy (provided).

Serialised as ``config.json`` of a LeRobot ``pretrained_model`` directory (``"type": "panda_ppo"``). The fields
below rebuild the network; ``input_features`` / ``output_features`` / ``normalization_mapping`` follow LeRobot's
conventions (``observation.state`` (32,) STATE, ``action`` (3,) ACTION).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamConfig

from ..common import (ACT_DIM, OBS_DIM, default_input_features, default_output_features, normalization_mapping,
                      validate_state_action_features)


@PreTrainedConfig.register_subclass("panda_ppo")
@dataclass
class PandaPPOConfig(PreTrainedConfig):
    """PPO actor-critic for the Panda push task: ``GaussianActor`` + ``ValueCritic`` (``panda_rl.ppo.networks``)."""

    input_features: dict[str, PolicyFeature] | None = field(default_factory=default_input_features)
    output_features: dict[str, PolicyFeature] | None = field(default_factory=default_output_features)
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=lambda: normalization_mapping(True))
    device: str | None = "cuda"
    push_to_hub: bool = False
    # network (the keyword arguments of GaussianActor / ValueCritic)
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    activation: str = "tanh"
    init_log_std: float = -0.5
    # the normalised observation is clipped to [-obs_clip, obs_clip] inside the policy
    obs_clip: float = 10.0
    # optimiser preset (LeRobot convention; training itself uses panda_rl.ppo.train)
    learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        super().__post_init__()
        self.hidden_sizes = [int(h) for h in self.hidden_sizes]
        self.validate_features()

    @property
    def observation_delta_indices(self) -> list[int] | None:
        return None

    @property
    def action_delta_indices(self) -> list[int] | None:
        return None

    @property
    def reward_delta_indices(self) -> list[int] | None:
        return None

    def get_optimizer_preset(self) -> AdamConfig:
        return AdamConfig(lr=self.learning_rate, eps=1e-5, weight_decay=0.0, grad_clip_norm=0.5)

    def get_scheduler_preset(self) -> None:
        return None

    def validate_features(self) -> None:
        validate_state_action_features(self)

    @property
    def obs_dim(self) -> int:
        return int(self.input_features["observation.state"].shape[0])

    @property
    def act_dim(self) -> int:
        return int(self.output_features["action"].shape[0])

    @classmethod
    def from_training_config(cls, ppo_config, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> "PandaPPOConfig":
        """The policy configuration that matches a :class:`panda_rl.config.PPOConfig`."""
        from lerobot.configs.types import FeatureType

        return cls(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(obs_dim,))},
                   output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(act_dim,))},
                   normalization_mapping=normalization_mapping(bool(ppo_config.normalize_observations)),
                   device=ppo_config.device, hidden_sizes=list(ppo_config.hidden_sizes),
                   activation=ppo_config.activation, init_log_std=float(ppo_config.init_log_std),
                   learning_rate=float(ppo_config.learning_rate))

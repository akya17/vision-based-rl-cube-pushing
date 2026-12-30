"""Configuration of the ``panda_sac`` LeRobot policy (provided).

Serialised as ``config.json`` of a LeRobot ``pretrained_model`` directory (``"type": "panda_sac"``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamConfig

from ..common import (ACT_DIM, OBS_DIM, default_input_features, default_output_features, normalization_mapping,
                      validate_state_action_features)


@PreTrainedConfig.register_subclass("panda_sac")
@dataclass
class PandaSACConfig(PreTrainedConfig):
    """SAC for the Panda push task: ``TanhGaussianActor``, ``TwinQNetwork`` critic and target critic
    (``panda_rl.sac.networks``) and the log-temperature ``log_alpha``."""

    input_features: dict[str, PolicyFeature] | None = field(default_factory=default_input_features)
    output_features: dict[str, PolicyFeature] | None = field(default_factory=default_output_features)
    normalization_mapping: dict[str, NormalizationMode] = field(default_factory=lambda: normalization_mapping(True))
    device: str | None = "cuda"
    push_to_hub: bool = False
    # networks (keyword arguments of TanhGaussianActor / TwinQNetwork)
    hidden_sizes: list[int] = field(default_factory=lambda: [256, 256])
    activation: str = "relu"
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    init_alpha: float = 0.1
    obs_clip: float = 10.0
    # optimiser presets (LeRobot convention; training itself uses panda_rl.sac.train)
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4

    def __post_init__(self) -> None:
        super().__post_init__()
        self.hidden_sizes = [int(h) for h in self.hidden_sizes]
        if not self.hidden_sizes:
            raise ValueError("panda_sac needs at least one hidden layer")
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
        return AdamConfig(lr=self.actor_lr, weight_decay=0.0)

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
    def from_training_config(cls, sac_config, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM) -> "PandaSACConfig":
        """The policy configuration that matches a :class:`panda_rl.config.SACConfig`."""
        from lerobot.configs.types import FeatureType

        return cls(input_features={"observation.state": PolicyFeature(type=FeatureType.STATE, shape=(obs_dim,))},
                   output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(act_dim,))},
                   normalization_mapping=normalization_mapping(bool(sac_config.normalize_observations)),
                   device=sac_config.device, hidden_sizes=list(sac_config.hidden_sizes),
                   activation=sac_config.activation, log_std_min=float(sac_config.log_std_min),
                   log_std_max=float(sac_config.log_std_max), init_alpha=float(sac_config.init_alpha),
                   actor_lr=float(sac_config.actor_lr), critic_lr=float(sac_config.critic_lr))

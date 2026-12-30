"""Shared parts of the two LeRobot policy configurations (provided)."""
from __future__ import annotations

from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_STATE

from ..config import MAX_OBSTACLES

# = panda_rl.envs.OBS_DIM / ACT_DIM (not imported from there: keeps the simulator out of LeRobot loads)
OBS_DIM, ACT_DIM = 21 + 3 * MAX_OBSTACLES + 2, 3


def default_input_features() -> dict[str, PolicyFeature]:
    """LeRobot input features: the 32-D state ``observation.state``."""
    return {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(OBS_DIM,))}


def default_output_features() -> dict[str, PolicyFeature]:
    """LeRobot output features: the 3-D ``action``."""
    return {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACT_DIM,))}


def normalization_mapping(normalize_observations: bool) -> dict[str, NormalizationMode]:
    """Observations: MEAN_STD with the running statistics of training (or IDENTITY); actions are already in [-1, 1]."""
    return {"STATE": NormalizationMode.MEAN_STD if normalize_observations else NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY}


def policy_input(config, batch) -> "torch.Tensor":  # noqa: F821 - torch is imported lazily below
    """``batch["observation.state"]`` (already normalised by the pre-processor) as a float32 ``(B, obs_dim)``
    tensor; with ``MEAN_STD`` normalisation clipped to ``[-obs_clip, obs_clip]`` - exactly what the agents compute
    with ``RunningMeanStd.normalize(obs, OBS_CLIP)`` during training."""
    import torch

    x = batch[OBS_STATE]
    if x.dim() == 1:
        x = x.unsqueeze(0)
    x = x.to(torch.float32)
    mode = config.normalization_mapping.get("STATE")
    if str(getattr(mode, "value", mode)) == NormalizationMode.MEAN_STD.value:
        x = torch.clamp(x, -config.obs_clip, config.obs_clip)
    return x


def validate_state_action_features(config) -> None:
    """Check that a policy configuration has exactly one 1-D state input and one 1-D action output."""
    state = (config.input_features or {}).get(OBS_STATE)
    action = (config.output_features or {}).get(ACTION)
    if state is None or state.type is not FeatureType.STATE or len(state.shape) != 1:
        raise ValueError(f"{config.type}: input_features must contain '{OBS_STATE}' (STATE, 1-D)")
    if action is None or action.type is not FeatureType.ACTION or len(action.shape) != 1:
        raise ValueError(f"{config.type}: output_features must contain '{ACTION}' (ACTION, 1-D)")
    extra = set(config.input_features) - {OBS_STATE}
    if extra:
        raise ValueError(f"{config.type}: only '{OBS_STATE}' is supported as input, got also {sorted(extra)}")

"""Pre-/post-processors of the ``panda_ppo`` policy (provided): LeRobot's default pipeline pair.

Pre-processor: rename (none) -> add batch dimension -> device -> normalise (``observation.state``: MEAN_STD with
the running statistics of training, or IDENTITY). Post-processor: unnormalise (``action``: IDENTITY) -> CPU.
Saved as ``policy_preprocessor.json`` / ``policy_postprocessor.json`` (+ the statistics as safetensors).
"""
from __future__ import annotations

from typing import Any

import torch

from lerobot.processor import PolicyAction, PolicyProcessorPipeline, make_default_pre_post_processors

from .configuration_panda_ppo import PandaPPOConfig


def make_panda_ppo_pre_post_processors(
    config: PandaPPOConfig, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
           PolicyProcessorPipeline[PolicyAction, PolicyAction]]:
    """LeRobot's default pre-/post-processor pair for this configuration (found by LeRobot through its name)."""
    return make_default_pre_post_processors(config, dataset_stats)

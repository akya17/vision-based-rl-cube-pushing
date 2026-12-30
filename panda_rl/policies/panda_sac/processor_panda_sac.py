"""Pre-/post-processors of the ``panda_sac`` policy (provided): LeRobot's default pipeline pair (see panda_ppo)."""
from __future__ import annotations

from typing import Any

import torch

from lerobot.processor import PolicyAction, PolicyProcessorPipeline, make_default_pre_post_processors

from .configuration_panda_sac import PandaSACConfig


def make_panda_sac_pre_post_processors(
    config: PandaSACConfig, dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
           PolicyProcessorPipeline[PolicyAction, PolicyAction]]:
    """LeRobot's default pre-/post-processor pair for this configuration (found by LeRobot through its name)."""
    return make_default_pre_post_processors(config, dataset_stats)

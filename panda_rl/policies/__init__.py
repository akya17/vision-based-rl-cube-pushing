"""LeRobot policies of the assignment (provided): ``panda_ppo`` and ``panda_sac``.

Both are LeRobot policies in the sense of LeRobot 0.7: ``PandaPPOPolicy`` / ``PandaSACPolicy`` subclass
``lerobot.policies.pretrained.PreTrainedPolicy``, their configurations subclass
``lerobot.configs.policies.PreTrainedConfig`` and are registered under the policy types ``panda_ppo`` and
``panda_sac``. The package follows LeRobot's plugin naming convention (``configuration_<type>.py``,
``modeling_<type>.py``, ``processor_<type>.py``), so LeRobot's own factory functions work on it:

    import panda_rl.policies                                   # registers the two policy types with LeRobot
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained("checkpoints/ppo")                 # config.json -> PandaPPOConfig
    policy = get_policy_class(cfg.type).from_pretrained("checkpoints/ppo")    # model.safetensors
    pre, post = make_pre_post_processors(cfg, pretrained_path="checkpoints/ppo")
    action = post(policy.select_action(pre({"observation.state": obs})))      # obs (32,) -> action (1, 3)

LeRobot command-line tools find the policies with ``--policy.discover_packages_path=panda_rl.policies`` or, after
``pip install -e .`` of this project, automatically (distribution ``lerobot_policy_panda_rl``).

Importing this package registers the configurations only; the networks (your code) are imported when a policy
class is used.
"""
from __future__ import annotations

from .panda_ppo.configuration_panda_ppo import PandaPPOConfig
from .panda_sac.configuration_panda_sac import PandaSACConfig

POLICY_TYPES = {"ppo": "panda_ppo", "sac": "panda_sac"}
ALGORITHM_OF_TYPE = {v: k for k, v in POLICY_TYPES.items()}

__all__ = ["ALGORITHM_OF_TYPE", "POLICY_TYPES", "PandaPPOConfig", "PandaSACConfig"]

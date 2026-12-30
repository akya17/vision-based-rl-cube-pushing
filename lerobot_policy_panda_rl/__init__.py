"""LeRobot plugin entry point (provided).

LeRobot's command-line tools import every installed distribution whose name starts with ``lerobot_policy_``
(``lerobot.utils.import_utils.register_third_party_plugins``). After ``pip install -e .`` of this project, the
distribution ``lerobot_policy_panda_rl`` makes them import this module, which registers the policy types
``panda_ppo`` and ``panda_sac``.
"""
import panda_rl.policies  # noqa: F401

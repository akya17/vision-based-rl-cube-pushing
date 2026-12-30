"""The push task: scene, low-level controller, Gymnasium environment, policy observation and vectorised
environments.

* :class:`PandaPushEnv` - the robot with its sensors (``gymnasium.make("PandaPush-v0")``): camera frames and the
  robot state, never the simulator's state.
* :class:`PerceptionEnv` / :func:`make_env` - the task as the policy sees it: your perception turns the frames into
  a scene estimate, :func:`policy_observation` (:mod:`panda_rl.observation`) builds the 32-D policy
  observation from it.
* :func:`make_vec_env` - ``N`` copies of :func:`make_env` for training.
"""
from __future__ import annotations

import gymnasium as gym

from ..observation import OBS_DIM, OBS_HIGH, OBS_LAYOUT, OBS_LOW, OBS_NAMES, perceive, policy_observation
from .perception_env import PerceptionEnv, make_env
from .push_env import ACT_DIM, STATE_DIM, STATE_LAYOUT, PandaPushEnv, compute_reward
from .vec_env import SubprocVecEnv, SyncVecEnv, make_vec_env

ENV_ID = "PandaPush-v0"
if ENV_ID not in gym.registry:
    # the robot environment (sensor observations); it truncates itself at max_episode_steps: no TimeLimit wrapper
    gym.register(id=ENV_ID, entry_point="panda_rl.envs.push_env:PandaPushEnv")

__all__ = ["ACT_DIM", "ENV_ID", "OBS_DIM", "OBS_HIGH", "OBS_LAYOUT", "OBS_LOW", "OBS_NAMES", "STATE_DIM",
           "STATE_LAYOUT", "PandaPushEnv", "PerceptionEnv", "SubprocVecEnv", "SyncVecEnv", "compute_reward",
           "make_env", "make_vec_env", "perceive", "policy_observation"]

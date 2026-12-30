"""The task as the policy sees it (provided): the robot environment + your perception -> 32-D observations.

    env = make_env()                      # PerceptionEnv(PandaPushEnv(), ScenePerception())
    obs, info = env.reset(seed=0)         # obs (32,): robot state + scan estimate
    obs, reward, terminated, truncated, info = env.step(action)

After every reset and step :class:`PerceptionEnv` runs the perception on the new camera frame
(:func:`perceive`: ``scan`` for the scan frame, ``track`` otherwise), reports the estimate to the robot's
controller (:meth:`PandaPushEnv.set_scene_estimate`: gradual approach, hand yaw) and returns
:func:`panda_rl.observation.policy_observation`. Evaluation runs exactly this sequence, with your perception in
the policy process. ``make_vec_env`` and ``evaluate_policy`` use it for every environment copy.
"""
from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..config import EnvConfig
from ..perception.types import SceneEstimate
from ..observation import OBS_DIM, OBS_HIGH, OBS_LOW, perceive, policy_observation
from .push_env import PandaPushEnv


def default_perception():
    """A new :class:`panda_rl.perception.tracker.ScenePerception` (your perception)."""
    from ..perception.tracker import ScenePerception

    return ScenePerception()


def report_estimate(env: PandaPushEnv, est: SceneEstimate | None) -> None:
    """Hand a scene estimate to the robot's controller (``None``: no approach limit)."""
    if est is None:
        env.set_scene_estimate(None, 0.0, ())
    else:
        env.set_scene_estimate(est.cube_pos[:2], est.cube_yaw, est.obstacles, est.target_xy)


class PerceptionEnv(gym.Wrapper):
    """:class:`PandaPushEnv` seen through the perception: observations are the 32-D policy vectors.

    ``perception``: an object with ``reset()``, ``scan(frame, state)`` and ``track(frame, state)`` returning
    :class:`SceneEstimate` (default: :func:`default_perception`). Attribute ``estimate``: the latest estimate."""

    def __init__(self, env: PandaPushEnv, perception=None) -> None:
        super().__init__(env)
        self.perception = perception if perception is not None else default_perception()
        self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, shape=(OBS_DIM,), dtype=np.float32)
        self.estimate: SceneEstimate | None = None

    def _observe(self, obs: dict) -> np.ndarray:
        self.estimate = perceive(self.perception, obs)
        report_estimate(self.env.unwrapped, self.estimate)
        return policy_observation(obs["state"], self.estimate)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._observe(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._observe(obs), reward, terminated, truncated, info


def make_env(env_config: EnvConfig | dict | None = None, perception_factory: Callable[[], Any] | None = None,
             **env_kwargs) -> PerceptionEnv:
    """``PerceptionEnv(PandaPushEnv(env_config, **env_kwargs), perception_factory())``; ``env_kwargs`` are the
    rendering arguments of :class:`PandaPushEnv`. ``perception_factory`` defaults to :func:`default_perception`."""
    factory = perception_factory or default_perception
    return PerceptionEnv(PandaPushEnv(env_config, **env_kwargs), factory())

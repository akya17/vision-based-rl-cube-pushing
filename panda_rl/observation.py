"""The policy observation (provided): a 32-D vector built from the robot state and the **perceived** scene.

PPO and SAC see the task only through this vector. It contains no simulator state: the robot's own measurements
(TCP position and velocity from the joint encoders, its previous command) and what *your perception* estimated
from the wrist camera (:class:`panda_rl.perception.types.SceneEstimate`); the relative vectors are derived from
these. Perception errors therefore reach the policy exactly as they would on a real robot.

:func:`perceive` is one perception update for an environment observation. This module does not import the
simulator: the deployed policy process uses it too.
"""
from __future__ import annotations

import math

import numpy as np

from .config import MAX_OBSTACLES
from .footprint import push_point
from .perception.types import STATE_LAYOUT, SceneEstimate

OBS_DIM = 21 + 3 * MAX_OBSTACLES + 2
#: observation vector layout: name -> slice (all in the robot base frame, metres / m/s)
OBS_LAYOUT: dict[str, slice] = {
    "tcp_pos": slice(0, 3),          # measured TCP position (forward kinematics of the joint encoders)
    "tcp_vel": slice(3, 6),          # finite difference of tcp_pos over one control period
    "cube_pos": slice(6, 9),         # perceived cube centre
    "cube_yaw": slice(9, 11),        # [sin 4*yaw, cos 4*yaw] of the perceived yaw (90-degree symmetric cube)
    "target_xy": slice(11, 13),      # perceived centre of the target marker
    "cube_rel_tcp": slice(13, 16),   # cube_pos - tcp_pos
    "target_rel_cube": slice(16, 18),  # target_xy - cube_pos[:2]
    "prev_action": slice(18, 21),    # the previous (clipped) action, zeros after reset
    "obstacle_rel_tcp": slice(21, 21 + 2 * MAX_OBSTACLES),   # perceived obstacle centre xy - tcp xy (0 if empty)
    "obstacle_mask": slice(21 + 2 * MAX_OBSTACLES, 21 + 3 * MAX_OBSTACLES),  # 1 = slot holds an obstacle, 0 = empty
    "push_rel_tcp": slice(21 + 3 * MAX_OBSTACLES, OBS_DIM),  # push point (pushing side of the cube) xy - tcp xy
}
OBS_NAMES: list[str] = [f"{k}[{i}]" for k, s in OBS_LAYOUT.items() for i in range(s.stop - s.start)]
#: bounds of the observation space (observations are clipped into them)
_BOUND = {"tcp_pos": 2.0, "tcp_vel": 10.0, "cube_pos": 2.0, "cube_yaw": 1.0, "target_xy": 2.0, "cube_rel_tcp": 2.0,
          "target_rel_cube": 2.0, "prev_action": 1.0, "obstacle_rel_tcp": 2.0, "obstacle_mask": 1.0,
          "push_rel_tcp": 2.0}
OBS_HIGH = np.concatenate([np.full(s.stop - s.start, _BOUND[k]) for k, s in OBS_LAYOUT.items()]).astype(np.float32)
OBS_LOW = -OBS_HIGH


def policy_observation(state: np.ndarray, estimate: SceneEstimate) -> np.ndarray:
    """The policy observation (:data:`OBS_LAYOUT`) from the robot state ``obs["state"]`` and a scene estimate."""
    state = np.asarray(state, dtype=float).reshape(-1)
    est = estimate.checked()
    tcp, tcp_vel = state[STATE_LAYOUT["tcp_pos"]], state[STATE_LAYOUT["tcp_vel"]]
    prev_action = state[STATE_LAYOUT["prev_action"]]
    cube, target, yaw = est.cube_pos, est.target_xy, est.cube_yaw
    obst_rel, obst_mask = np.zeros((MAX_OBSTACLES, 2)), np.zeros(MAX_OBSTACLES)
    k = len(est.obstacles)
    obst_rel[:k] = est.obstacles - tcp[:2]
    obst_mask[:k] = 1.0
    push_rel = push_point(cube, target)[:2] - tcp[:2]
    obs = np.concatenate([
        tcp, tcp_vel, cube, [math.sin(4.0 * yaw), math.cos(4.0 * yaw)], target,
        cube - tcp, target - cube[:2], prev_action, obst_rel.ravel(), obst_mask, push_rel,
    ])
    obs = np.where(np.isfinite(obs), obs, 0.0)
    return np.clip(obs, OBS_LOW, OBS_HIGH).astype(np.float32)


def perceive(perception, obs: dict) -> SceneEstimate:
    """One perception update for an environment observation: ``scan`` for the scan frame (``obs["scan"] == 1``,
    after ``reset``; the perception is reset first), ``track`` otherwise. Returns the checked estimate."""
    if int(obs["scan"]):
        perception.reset()
        est = perception.scan(obs, obs["state"])
    else:
        est = perception.track(obs, obs["state"])
    if not isinstance(est, SceneEstimate):
        raise TypeError(f"the perception must return a SceneEstimate, got {type(est).__name__}")
    return est.checked()

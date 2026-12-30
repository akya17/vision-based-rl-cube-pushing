"""The common policy interface of PPO and SAC (provided).

    from panda_rl.policy import load_policy, load_robot_policy
    policy = load_policy("checkpoints/ppo")             # a LeRobot pretrained_model (or checkpoint) directory
    policy.reset()                                       # at the start of every episode
    action = policy.act(obs)                             # obs (32,) float -> action (3,) float32 in [-1, 1]

    robot = load_robot_policy("checkpoints/ppo")         # the same policy behind your perception
    robot.reset()
    action = robot.act(sensor_obs)                       # an observation of PandaPushEnv (camera frame + state)
    robot.estimate                                       # the perception's scene estimate after that call

Deployment runs :class:`RobotPolicy` - your perception (``panda_rl.perception.tracker.ScenePerception``) and your
policy - in a separate process that receives only the robot's sensor observations.

``load_policy`` uses LeRobot's own loaders (``panda_rl.checkpoint.build_policy``):
``PreTrainedConfig.from_pretrained`` reads ``config.json`` (policy type ``panda_ppo`` or ``panda_sac``),
``get_policy_class(type).from_pretrained(..., strict=True)`` rebuilds the LeRobot policy - which builds **your**
actor class (``GaussianActor`` / ``TanhGaussianActor``) - and loads ``model.safetensors``, and
``make_pre_post_processors`` loads the normalisation pipelines. Per step, as in LeRobot's own rollouts:

1. ``batch = preprocessor({"observation.state": obs})`` (batch dimension, device, MEAN_STD normalisation);
2. ``a = policy.select_action(batch)`` - the normalised observation clipped to ``[-obs_clip, obs_clip]``, then
   ``actor.deterministic_action`` (PPO: the clipped Gaussian mean; SAC: ``tanh`` of the Gaussian mean);
3. ``a = postprocessor(a)``; ``a`` must be finite with shape ``(N, 3)`` (else :class:`PolicyError`) and is clipped to
   [-1, 1] and returned as float32.

The policy is deterministic and stateless; ``act`` also accepts a batch ``(N, 32) -> (N, 3)``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from lerobot.utils.constants import OBS_STATE

from .checkpoint import CheckpointError, build_policy, read_policy_config
from .policies import ALGORITHM_OF_TYPE


class PolicyError(RuntimeError):
    """The policy produced an invalid action or cannot be built from the checkpoint."""


class PandaPolicy:
    """Deterministic policy around a LeRobot policy and its processors (see the module docstring)."""

    def __init__(self, policy, preprocessor, postprocessor) -> None:
        self.lerobot_policy = policy.eval()
        self.preprocessor, self.postprocessor = preprocessor, postprocessor
        self.config = policy.config
        self.algorithm = ALGORITHM_OF_TYPE[policy.config.type]
        self.obs_dim, self.act_dim = int(policy.config.obs_dim), int(policy.config.act_dim)

    @property
    def actor(self) -> torch.nn.Module:
        """Your actor network inside the LeRobot policy."""
        return self.lerobot_policy.actor

    def reset(self) -> None:
        """Start of an episode."""
        self.lerobot_policy.reset()

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """Deterministic action(s) for ``obs`` (32,) or (N, 32): float32 in [-1, 1], shape (3,) or (N, 3)."""
        obs = np.asarray(obs, dtype=np.float32)
        single = obs.ndim == 1
        if obs.shape[-1] != self.obs_dim or obs.ndim not in (1, 2):
            raise PolicyError(f"observation must have shape ({self.obs_dim},) or (N, {self.obs_dim}), "
                              f"got {obs.shape}")
        batch = self.preprocessor({OBS_STATE: torch.from_numpy(obs[None] if single else obs)})
        a = self.postprocessor(self.lerobot_policy.select_action(batch))
        n = 1 if single else obs.shape[0]
        if not isinstance(a, torch.Tensor) or tuple(a.shape) != (n, self.act_dim):
            raise PolicyError(f"the policy must return actions of shape ({n}, {self.act_dim}), "
                              f"got {getattr(a, 'shape', type(a))}")
        a = a.detach().to("cpu", torch.float32).numpy()
        if not np.all(np.isfinite(a)):
            raise PolicyError("the policy produced a non-finite action")
        a = np.clip(a, -1.0, 1.0)
        return a[0] if single else a

    __call__ = act


def load_policy(path: str | Path, device: str = "cuda", expected_algorithm: str | None = None) -> PandaPolicy:
    """Load a PPO or SAC checkpoint as a deterministic policy (the common interface of the assignment), on ``device``
    or - on a machine without it - on the CPU."""
    cfg = read_policy_config(path, device=device)
    algo = ALGORITHM_OF_TYPE[cfg.type]
    if expected_algorithm is not None and algo != expected_algorithm:
        raise CheckpointError(f"{path}: a {algo} checkpoint, expected {expected_algorithm}")
    try:
        policy, pre, post = build_policy(cfg, path)
    except CheckpointError:
        raise
    except Exception as err:  # noqa: BLE001
        raise PolicyError(f"cannot rebuild the {algo} policy from {path}: {type(err).__name__}: {err}") from err
    return PandaPolicy(policy, pre, post)


class RobotPolicy:
    """Perception + policy: acts on the observations of ``PandaPushEnv`` (camera frame and robot state).

    Per call, as in :class:`panda_rl.envs.PerceptionEnv`: :func:`panda_rl.observation.perceive` (``scan``
    for the scan frame, ``track`` otherwise), :func:`panda_rl.observation.policy_observation`, then
    :meth:`PandaPolicy.act`. ``estimate`` holds the latest scene estimate (the robot's controller uses it for the
    gradual approach)."""

    def __init__(self, policy: PandaPolicy, perception=None) -> None:
        if perception is None:
            from .perception.tracker import ScenePerception

            perception = ScenePerception()
        self.policy = policy
        self.perception = perception
        self.estimate = None

    def reset(self) -> None:
        """Start of an episode."""
        self.policy.reset()
        self.perception.reset()
        self.estimate = None

    def act(self, obs: dict) -> np.ndarray:
        """Action (3,) float32 in [-1, 1] for one sensor observation."""
        from .observation import perceive, policy_observation

        self.estimate = perceive(self.perception, obs)
        return self.policy.act(policy_observation(obs["state"], self.estimate))

    __call__ = act


def load_robot_policy(path: str | Path, device: str = "cuda", expected_algorithm: str | None = None,
                      perception=None) -> RobotPolicy:
    """:func:`load_policy` behind a perception (default: your ``ScenePerception``)."""
    return RobotPolicy(load_policy(path, device, expected_algorithm), perception)

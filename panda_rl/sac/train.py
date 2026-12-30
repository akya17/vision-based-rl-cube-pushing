"""The SAC training loop. Run it with ``python scripts/train.py --algo sac``."""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..common.evaluation import evaluate_policy
from ..common.logger import RunLogger, set_global_seed
from ..config import EnvConfig, SACConfig
from ..envs import ACT_DIM, OBS_DIM, make_vec_env
from .agent import SACAgent
from .replay_buffer import ReplayBuffer

EVAL_SEED = 10_000   # evaluation episodes use seeds EVAL_SEED, EVAL_SEED + 1, ...
LOG_EVERY = 5_000    # environment steps between progress rows


def train_sac(config: SACConfig, out_dir: str | Path, env_config: EnvConfig | None = None) -> dict:
    """Train a Soft Actor-Critic (SAC) agent and save the training results.

    Creates the training environments, collects experience and stores it in a replay buffer. Once enough experience
    has been collected, the agent starts learning by updating its actor and critic networks. The agent is evaluated
    regularly, and the best-performing checkpoint is saved alongside regular and final checkpoints. Training progress
    and results are stored in the run folder (``panda_rl.common.logger.RunLogger``).

    Required behaviour:

    * **Seeding** - everything is seeded with ``config.seed``: ``set_global_seed(config.seed)``,
      ``envs.reset(seed=config.seed)`` and one ``np.random.default_rng(config.seed)`` for the warm-up actions and the
      replay sampling.
    * **Environments** - ``make_vec_env(config.num_envs, env_config, kind=config.vec_env)``.
    * **Acting** - until ``config.total_steps`` environment steps: actions uniform in [-1, 1] for the first
      ``config.learning_starts`` steps, then sampled from the policy; the observation statistics are updated with the
      observations acted on (if normalising).
    * **Replay** - transitions are stored with the **true** next observation (``infos[i]["final_observation"]`` where
      an episode ended; the vectorised environment has already reset) and ``terminated`` - not ``truncated`` - as
      the done flag, so that time-limit truncations are bootstrapped.
    * **Updates** - from ``config.learning_starts`` on, ``config.updates_per_step`` gradient updates per environment
      step on average: keep a fractional credit (with ``N`` environments one vector step earns
      ``N * config.updates_per_step``); each update uses ``replay.sample(config.batch_size, rng)``.
    * **Logging** - a ``progress.csv`` row about every ``LOG_EVERY`` environment steps with at least ``env_steps``,
      ``episode_return``, ``episode_success`` and the latest update statistics.
    * **Evaluation** - every ``config.eval_every`` environment steps and at the end, deterministic actions with
      ``evaluate_policy(agent.deterministic_action, config.eval_episodes, EVAL_SEED, env_config)``, logged as
      ``eval_success_rate`` and ``eval_return``. The best evaluation (success rate, ties broken by the return) is
      saved as the checkpoint ``best``.
    * **Checkpoints** - LeRobot checkpoint directories written with ``agent.save`` (metadata
      ``{"step": env_steps, ...}``) at ``logger.checkpoint_path("best")``, at
      ``logger.step_checkpoint_path(env_steps, config.total_steps)`` every ``config.save_every`` steps and at
      ``logger.checkpoint_path("last")`` at the end.
    * **Run folder** - ``config.json`` is ``{"algorithm": "sac", "sac": config.to_dict(), "env": env_config.to_dict()}``
      (the ``config`` argument of ``RunLogger``); the returned summary is also written to ``summary.json``
      (``logger.write_json``).

    Args:
        config: SAC training configuration.
        out_dir: The run folder, where the logs and checkpoints are written.
        env_config: Environment configuration; default: the standard task (``EnvConfig()``) with the overrides of
            ``config.env``.

    Returns:
        A summary dict with at least ``env_steps`` (total environment steps), ``best_eval_success_rate``,
        ``final_eval`` (the last evaluation summary without per-episode data) and ``wall_time_s`` (training time
        in seconds).
    """
    t_start = time.time()
    if env_config is None:
        env_config = EnvConfig.from_dict(config.env)
    set_global_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    logger = RunLogger(out_dir, {"algorithm": "sac", "sac": config.to_dict(), "env": env_config.to_dict()})

    envs = make_vec_env(config.num_envs, env_config, kind=config.vec_env)
    agent = SACAgent(OBS_DIM, ACT_DIM, config)
    replay = ReplayBuffer(config.buffer_size, OBS_DIM, ACT_DIM, device=agent.device)
    n = config.num_envs

    recent_returns, recent_success, recent_lengths = deque(maxlen=50), deque(maxlen=50), deque(maxlen=50)
    env_steps, update_credit, last_stats = 0, 0.0, {}
    next_log, next_eval, next_save = LOG_EVERY, config.eval_every, config.save_every
    best_key, best_success, final_eval = None, float("nan"), {}
    t_log, steps_at_log = time.time(), 0

    def evaluate() -> dict:
        agent.policy.eval()
        result = evaluate_policy(agent.deterministic_action, config.eval_episodes, EVAL_SEED, env_config)
        agent.policy.train()
        return {k: v for k, v in result.items() if k != "per_episode"}

    try:
        obs = envs.reset(seed=config.seed)
        while env_steps < config.total_steps:
            agent.update_normalizer(obs)
            if env_steps < config.learning_starts:
                actions = rng.uniform(-1.0, 1.0, size=(n, ACT_DIM)).astype(np.float32)
            else:
                actions = agent.act(obs)
            next_obs, rewards, terminated, truncated, infos = envs.step(actions)
            real_next = np.array(next_obs, dtype=np.float32, copy=True)
            for i in range(n):
                if terminated[i] or truncated[i]:
                    real_next[i] = infos[i]["final_observation"]
                if "episode" in infos[i]:
                    recent_returns.append(float(infos[i]["episode"]["return"]))
                    recent_lengths.append(float(infos[i]["episode"]["length"]))
                    recent_success.append(float(infos[i]["episode"]["success"]))
            replay.add(obs, actions, rewards, real_next, terminated)
            obs = next_obs
            env_steps += n

            if env_steps >= config.learning_starts:
                update_credit += n * config.updates_per_step
                while update_credit >= 1.0:
                    last_stats = {**last_stats, **agent.update(replay.sample(config.batch_size, rng))}
                    update_credit -= 1.0

            done = env_steps >= config.total_steps
            row = None
            if env_steps >= next_log or done:
                while next_log <= env_steps:
                    next_log += LOG_EVERY
                now = time.time()
                row = {"env_steps": env_steps,
                       "episode_return": float(np.mean(recent_returns)) if recent_returns else float("nan"),
                       "episode_success": float(np.mean(recent_success)) if recent_success else float("nan"),
                       "episode_length": float(np.mean(recent_lengths)) if recent_lengths else float("nan"),
                       "num_updates": agent.num_updates, "buffer_size": len(replay), **last_stats,
                       "fps": round((env_steps - steps_at_log) / max(now - t_log, 1e-9), 1)}
                t_log, steps_at_log = now, env_steps
            if env_steps >= next_eval or done:
                while next_eval <= env_steps:
                    next_eval += config.eval_every
                final_eval = evaluate()
                row = row if row is not None else {"env_steps": env_steps, "num_updates": agent.num_updates}
                row["eval_success_rate"] = final_eval["success_rate"]
                row["eval_return"] = final_eval["return_mean"]
                key = (final_eval["success_rate"], final_eval["return_mean"])
                if best_key is None or key > best_key:
                    best_key, best_success = key, final_eval["success_rate"]
                    agent.save(logger.checkpoint_path("best"), {"step": env_steps, "eval": final_eval})
                t_log = time.time()
            if env_steps >= next_save:
                while next_save <= env_steps:
                    next_save += config.save_every
                agent.save(logger.step_checkpoint_path(env_steps, config.total_steps), {"step": env_steps})
            if row is not None:
                logger.log(row)

        agent.save(logger.checkpoint_path("last"), {"step": env_steps, "eval": final_eval})
    finally:
        envs.close()

    summary = {"env_steps": env_steps, "num_updates": agent.num_updates, "best_eval_success_rate": best_success,
               "best_eval_return": best_key[1] if best_key else float("nan"), "final_eval": final_eval,
               "wall_time_s": round(time.time() - t_start, 2)}
    logger.write_json("summary.json", summary)
    return summary

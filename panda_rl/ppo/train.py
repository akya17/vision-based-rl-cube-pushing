"""The PPO training loop. Run it with ``python scripts/train.py --algo ppo``."""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from ..common.evaluation import evaluate_policy
from ..common.logger import RunLogger, set_global_seed
from ..config import EnvConfig, PPOConfig
from ..envs import ACT_DIM, OBS_DIM, make_vec_env
from .agent import PPOAgent
from .buffer import RolloutBuffer

EVAL_SEED = 10_000   # evaluation episodes use seeds EVAL_SEED, EVAL_SEED + 1, ...


def train_ppo(config: PPOConfig, out_dir: str | Path, env_config: EnvConfig | None = None) -> dict:
    """Train a PPO agent and save the results and checkpoints.

    Creates the training environments, collects experience and updates the agent over multiple iterations.
    Periodically evaluates the agent and saves the best-performing checkpoint, as well as regular and final
    checkpoints. Training progress and results are stored in the run folder (``panda_rl.common.logger.RunLogger``).

    Required behaviour:

    * **Seeding** - everything is seeded with ``config.seed``: ``set_global_seed(config.seed)``,
      ``envs.reset(seed=config.seed)`` and a ``torch.Generator`` seeded with ``config.seed`` for the minibatch
      permutations.
    * **Environments** - ``make_vec_env(config.num_envs, env_config, kind=config.vec_env)``.
    * **Iterations** - ``ceil(config.total_steps / (config.num_envs * config.rollout_steps))`` iterations of: collect
      a rollout (the observation statistics are updated with the observations the policy acts on; for every
      environment whose episode was **truncated**, the value of ``infos[i]["final_observation"]`` goes into
      ``final_values``), bootstrap with the value of the observations after the rollout,
      :meth:`RolloutBuffer.compute_returns_and_advantages`, :meth:`PPOAgent.update`. With ``config.anneal_lr`` the
      learning rate decays linearly from ``config.learning_rate`` to 0 over the iterations.
    * **Logging** - one ``progress.csv`` row per iteration with at least ``env_steps``, ``episode_return`` and
      ``episode_success`` (means over the episodes finished in the last iterations) and the update statistics.
    * **Evaluation** - every ``config.eval_every`` environment steps and at the end, deterministic actions with
      ``evaluate_policy(agent.deterministic_action, config.eval_episodes, EVAL_SEED, env_config)``; its
      ``success_rate`` and ``return_mean`` are logged as ``eval_success_rate`` and ``eval_return``. The best
      evaluation (success rate, ties broken by the return) is saved as the checkpoint ``best``.
    * **Checkpoints** - LeRobot checkpoint directories written with ``agent.save`` (metadata
      ``{"step": env_steps, ...}``) at ``logger.checkpoint_path("best")``, at
      ``logger.step_checkpoint_path(env_steps, config.total_steps)`` every ``config.save_every`` steps and at
      ``logger.checkpoint_path("last")`` at the end.
    * **Run folder** - ``config.json`` is ``{"algorithm": "ppo", "ppo": config.to_dict(), "env": env_config.to_dict()}``
      (the ``config`` argument of ``RunLogger``); the returned summary is also written to ``summary.json``
      (``logger.write_json``).

    Args:
        config: PPO training configuration.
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
    generator = torch.Generator().manual_seed(config.seed)
    logger = RunLogger(out_dir, {"algorithm": "ppo", "ppo": config.to_dict(), "env": env_config.to_dict()})

    envs = make_vec_env(config.num_envs, env_config, kind=config.vec_env)
    agent = PPOAgent(OBS_DIM, ACT_DIM, config)
    buffer = RolloutBuffer(config.rollout_steps, config.num_envs, OBS_DIM, ACT_DIM, device=agent.device)
    batch = config.num_envs * config.rollout_steps
    num_iterations = math.ceil(config.total_steps / batch)

    recent_returns, recent_success, recent_lengths = deque(maxlen=50), deque(maxlen=50), deque(maxlen=50)
    env_steps, next_eval, next_save = 0, config.eval_every, config.save_every
    best_key, best_success, final_eval = None, float("nan"), {}

    def evaluate() -> dict:
        agent.policy.eval()
        result = evaluate_policy(agent.deterministic_action, config.eval_episodes, EVAL_SEED, env_config)
        return {k: v for k, v in result.items() if k != "per_episode"}

    try:
        obs = envs.reset(seed=config.seed)
        for iteration in range(1, num_iterations + 1):
            if config.anneal_lr:
                agent.set_learning_rate(config.learning_rate * (1.0 - (iteration - 1) / num_iterations))
            buffer.reset()
            agent.policy.eval()
            t_rollout = time.time()
            for _ in range(config.rollout_steps):
                x = agent.preprocess(obs, update=True)
                actions, log_probs, values = agent.act(x)
                next_obs, rewards, terminated, truncated, infos = envs.step(actions.cpu().numpy())
                final_values = np.zeros(config.num_envs, dtype=np.float32)
                cut = [i for i in range(config.num_envs) if truncated[i] and not terminated[i]]
                if cut:
                    final_obs = np.stack([infos[i]["final_observation"] for i in cut])
                    final_values[cut] = agent.value(agent.preprocess(final_obs)).cpu().numpy()
                for info in infos:
                    if "episode" in info:
                        recent_returns.append(float(info["episode"]["return"]))
                        recent_lengths.append(float(info["episode"]["length"]))
                        recent_success.append(float(info["episode"]["success"]))
                buffer.add(x, actions, log_probs, values, rewards, terminated, truncated, final_values)
                obs = next_obs
                env_steps += config.num_envs
            rollout_time = time.time() - t_rollout
            last_values = agent.value(agent.preprocess(obs))
            buffer.compute_returns_and_advantages(last_values, config.gamma, config.gae_lambda)
            t_update = time.time()
            stats = agent.update(buffer, generator)
            update_time = time.time() - t_update

            row = {"iteration": iteration, "env_steps": env_steps,
                   "episode_return": float(np.mean(recent_returns)) if recent_returns else float("nan"),
                   "episode_success": float(np.mean(recent_success)) if recent_success else float("nan"),
                   "episode_length": float(np.mean(recent_lengths)) if recent_lengths else float("nan"),
                   **stats, "fps": round(batch / max(rollout_time + update_time, 1e-9), 1)}

            if env_steps >= next_eval or iteration == num_iterations:
                while next_eval <= env_steps:
                    next_eval += config.eval_every
                final_eval = evaluate()
                row["eval_success_rate"] = final_eval["success_rate"]
                row["eval_return"] = final_eval["return_mean"]
                key = (final_eval["success_rate"], final_eval["return_mean"])
                if best_key is None or key > best_key:
                    best_key, best_success = key, final_eval["success_rate"]
                    agent.save(logger.checkpoint_path("best"),
                               {"step": env_steps, "iteration": iteration, "eval": final_eval})
            if env_steps >= next_save:
                while next_save <= env_steps:
                    next_save += config.save_every
                agent.save(logger.step_checkpoint_path(env_steps, config.total_steps),
                           {"step": env_steps, "iteration": iteration})
            logger.log(row)

        agent.save(logger.checkpoint_path("last"), {"step": env_steps, "iteration": num_iterations, "eval": final_eval})
    finally:
        envs.close()

    summary = {"env_steps": env_steps, "iterations": num_iterations, "best_eval_success_rate": best_success,
               "best_eval_return": best_key[1] if best_key else float("nan"), "final_eval": final_eval,
               "wall_time_s": round(time.time() - t_start, 2)}
    logger.write_json("summary.json", summary)
    return summary

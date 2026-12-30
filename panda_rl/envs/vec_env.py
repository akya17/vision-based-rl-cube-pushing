"""Vectorised environments (provided): ``N`` copies of the task stepped together.

Every copy is a :class:`~panda_rl.envs.perception_env.PerceptionEnv`: the robot environment plus its own perception
(``perception_factory()``, default: your :class:`panda_rl.perception.tracker.ScenePerception`), so observations are
the 32-D policy vectors built from the perceived scene. Both classes have the same interface and the same semantics
(independent of the Gymnasium version installed):

* ``reset(seed=None) -> obs`` of shape ``(N, 32)``. With a seed, copy ``i`` is reset with ``seed + i``.
* ``step(actions) -> (obs, rewards, terminated, truncated, infos)`` with ``actions`` of shape ``(N, 3)``;
  ``rewards``/``terminated``/``truncated`` have shape ``(N,)``, ``infos`` is a list of ``N`` dicts.
* **Same-step auto-reset.** When the episode of copy ``i`` ends (``terminated[i] or truncated[i]``), the copy is
  reset immediately: ``obs[i]`` is already the *first* observation of its next episode and the *last* observation of
  the finished episode is ``infos[i]["final_observation"]`` (needed to bootstrap truncated episodes).
  ``infos[i]["episode"] = {"return", "length", "success"}`` summarises the finished episode.
* ``SyncVecEnv`` steps all copies in this process; ``SubprocVecEnv`` runs one process per copy (faster with several
  CPU cores; uses the ``spawn`` start method, so scripts need the ``if __name__ == "__main__":`` guard).
"""
from __future__ import annotations

import multiprocessing as mp
import sys
import traceback
from typing import Any, Callable

import numpy as np
from gymnasium import spaces

from ..config import EnvConfig
from ..observation import OBS_DIM, OBS_HIGH, OBS_LOW
from .perception_env import PerceptionEnv, make_env
from .push_env import ACT_DIM


class _EpisodeTracker:
    """Return and length of the running episode of one environment copy (for ``infos[i]["episode"]``)."""

    def __init__(self) -> None:
        self.ret, self.length = 0.0, 0

    def update(self, reward: float) -> None:
        self.ret += reward
        self.length += 1

    def finish(self, success: bool) -> dict:
        out = {"return": self.ret, "length": self.length, "success": bool(success)}
        self.ret, self.length = 0.0, 0
        return out


def _step_one(env: PerceptionEnv, tracker: _EpisodeTracker, action: np.ndarray):
    """Step one copy with same-step auto-reset (see the module docstring)."""
    obs, reward, terminated, truncated, info = env.step(action)
    tracker.update(reward)
    if terminated or truncated:
        info = dict(info, final_observation=obs, episode=tracker.finish(info["is_success"]))
        obs, _ = env.reset()
    return obs, reward, terminated, truncated, info


class SyncVecEnv:
    """All copies in the calling process."""

    def __init__(self, num_envs: int, env_config: EnvConfig | dict | None = None,
                 perception_factory: Callable[[], Any] | None = None) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        cfg = env_config.to_dict() if isinstance(env_config, EnvConfig) else dict(env_config or {})
        self.envs = [make_env(cfg, perception_factory) for _ in range(num_envs)]
        self._trackers = [_EpisodeTracker() for _ in range(num_envs)]
        self.num_envs = num_envs
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space
        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM

    def reset(self, seed: int | None = None) -> np.ndarray:
        obs = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=None if seed is None else seed + i)
            self._trackers[i] = _EpisodeTracker()
            obs.append(o)
        return np.stack(obs)

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, ACT_DIM)
        results = [_step_one(env, tr, a) for env, tr, a in zip(self.envs, self._trackers, actions)]
        obs, rew, term, trunc, infos = zip(*results)
        return (np.stack(obs), np.asarray(rew, dtype=np.float32), np.asarray(term, dtype=bool),
                np.asarray(trunc, dtype=bool), list(infos))

    def close(self) -> None:
        for env in self.envs:
            env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _worker(remote, parent_remote, cfg: dict, perception_factory=None) -> None:
    """Main loop of a :class:`SubprocVecEnv` worker: one environment, commands ``step`` / ``reset`` / ``close``
    over the pipe; replies are ``("ok", result)`` or ``("error", traceback)``."""
    parent_remote.close()
    torch = sys.modules.get("torch")    # workers never need PyTorch: do not import it (~300 MB per worker)
    if torch is not None:
        torch.set_num_threads(1)        # keep a worker single-threaded if something imported it anyway
    env, tracker = None, _EpisodeTracker()
    try:
        env = make_env(cfg, perception_factory)
        while True:
            cmd, payload = remote.recv()
            if cmd == "step":
                remote.send(("ok", _step_one(env, tracker, payload)))
            elif cmd == "reset":
                tracker = _EpisodeTracker()
                remote.send(("ok", env.reset(seed=payload)[0]))
            elif cmd == "close":
                remote.send(("ok", None))
                break
            else:
                remote.send(("error", f"unknown command {cmd!r}"))
    except (KeyboardInterrupt, EOFError, BrokenPipeError):
        pass
    except Exception:  # noqa: BLE001 - report to the parent
        try:
            remote.send(("error", traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        remote.close()


class SubprocVecEnv:
    """One worker process per copy (``spawn`` start method; ``perception_factory`` must then be picklable, e.g. a
    module-level class or function)."""

    def __init__(self, num_envs: int, env_config: EnvConfig | dict | None = None,
                 perception_factory: Callable[[], Any] | None = None) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        cfg = env_config.to_dict() if isinstance(env_config, EnvConfig) else dict(env_config or {})
        EnvConfig.from_dict(cfg)  # validate here, not in the workers
        ctx = mp.get_context("spawn")
        self.num_envs = num_envs
        self._remotes, self._procs, self._closed = [], [], False
        for _ in range(num_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, parent, cfg, perception_factory), daemon=True)
            proc.start()
            child.close()
            self._remotes.append(parent)
            self._procs.append(proc)
        self.single_observation_space = spaces.Box(OBS_LOW, OBS_HIGH, shape=(OBS_DIM,), dtype=np.float32)
        self.single_action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.obs_dim, self.act_dim = OBS_DIM, ACT_DIM

    def _gather(self) -> list[Any]:
        out = []
        for r in self._remotes:
            status, payload = r.recv()
            if status != "ok":
                self.close()
                raise RuntimeError(f"environment worker failed:\n{payload}")
            out.append(payload)
        return out

    def reset(self, seed: int | None = None) -> np.ndarray:
        for i, r in enumerate(self._remotes):
            r.send(("reset", None if seed is None else seed + i))
        return np.stack(self._gather())

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32).reshape(self.num_envs, ACT_DIM)
        for r, a in zip(self._remotes, actions):
            r.send(("step", a))
        obs, rew, term, trunc, infos = zip(*self._gather())
        return (np.stack(obs), np.asarray(rew, dtype=np.float32), np.asarray(term, dtype=bool),
                np.asarray(trunc, dtype=bool), list(infos))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for r in self._remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
        for r in self._remotes:
            r.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_vec_env(num_envs: int, env_config: EnvConfig | dict | None = None, kind: str = "sync",
                 perception_factory: Callable[[], Any] | None = None):
    """``SyncVecEnv`` (``kind="sync"``) or ``SubprocVecEnv`` (``kind="subproc"``; with one env: sync)."""
    if kind == "subproc" and num_envs > 1:
        return SubprocVecEnv(num_envs, env_config, perception_factory)
    if kind not in ("sync", "subproc"):
        raise ValueError("kind must be 'sync' or 'subproc'")
    return SyncVecEnv(num_envs, env_config, perception_factory)

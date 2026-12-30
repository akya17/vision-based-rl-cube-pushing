"""Evaluation of a policy on the push task (provided).

``evaluate_policy(act_fn, num_episodes, seed)`` runs complete episodes with a *deterministic* action function
``act_fn(obs (32,)) -> action (3,)`` on :func:`panda_rl.envs.make_env` - the robot environment seen through your
perception: episode ``k`` is reset with ``seed + k``, so two calls with the same seed see the same initial
configurations. An episode is successful if ``info["is_success"]`` holds at its last step.

The evaluation also reports what the policy can never see, as **episode statistics** computed by the simulator:
contacts on the cube's top face (always 0: the TCP height band only allows sideways pushes), obstacle contacts, how
smooth and gentle the motion was (:class:`MotionStats`) and how accurate the perception was (:class:`PerceptionStats`:
the scan errors and the tracking error of the cube estimate). They come from a private per-step summary of the
simulator (``PandaPushEnv._diagnostics``); use them to judge your policy and your perception - they are not
available to either while they run.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

from ..config import EnvConfig
from ..envs.perception_env import PerceptionEnv, make_env
from ..envs.push_env import F_SOFT


class MotionStats:
    """Smoothness and contact quality of one episode, accumulated from the action and the simulator's diagnostics
    (``PandaPushEnv._diagnostics``) of every step.

    ``result()``: ``contact_force_max`` (peak robot-cube contact force [N]), ``impact_speed`` (TCP speed in the
    table plane in the step before the first contact [m/s]), ``harsh_contact_steps`` (steps with a contact force
    above 5 N), ``recontacts`` (contacts that started again after an earlier one ended), ``contact_steps``,
    ``cube_speed_max`` [m/s], ``cube_unstable_steps`` (steps with a ``cube`` penalty: too fast, running away,
    tipping or bouncing), ``obstacle_contact_steps``, ``joint_acc_mean`` / ``joint_acc_max`` (RMS joint acceleration
    relative to the Panda's limits), ``action_rate_mean`` (mean ``|a_t - a_{t-1}|``) and ``tcp_speed_max`` [m/s]."""

    KEYS = ("contact_force_max", "impact_speed", "harsh_contact_steps", "recontacts", "contact_steps",
            "cube_speed_max", "cube_unstable_steps", "obstacle_contact_steps", "joint_acc_mean", "joint_acc_max",
            "action_rate_mean", "tcp_speed_max")

    def __init__(self) -> None:
        self._s = dict.fromkeys(self.KEYS, 0.0)
        self._n, self._ja, self._da = 0, 0.0, 0.0
        self._prev_action, self._prev_speed, self._touched = None, 0.0, False

    def add(self, action: np.ndarray, info: dict) -> None:
        """Accumulate one step (the action that was applied and the simulator's diagnostics of that step)."""
        ph, terms, s = info.get("physics"), info.get("reward_terms", {}), self._s
        if not ph:
            return
        a = np.clip(np.nan_to_num(np.asarray(action, dtype=float)), -1.0, 1.0)
        speed = float(np.hypot(ph["tcp_vel"][0], ph["tcp_vel"][1]))
        if ph["in_contact"] and not self._touched:
            s["impact_speed"] = self._prev_speed
            self._touched = True
        s["contact_force_max"] = max(s["contact_force_max"], ph["contact_force"])
        s["harsh_contact_steps"] += ph["contact_force"] > F_SOFT
        s["recontacts"] += bool(ph["recontact"])
        s["contact_steps"] += bool(ph["in_contact"])
        s["cube_speed_max"] = max(s["cube_speed_max"], ph["cube_speed"])
        s["cube_unstable_steps"] += terms.get("cube", 0.0) < 0.0
        s["obstacle_contact_steps"] += bool(ph["obstacle_contact"])
        s["joint_acc_max"] = max(s["joint_acc_max"], ph["joint_acc"])
        s["tcp_speed_max"] = max(s["tcp_speed_max"], float(np.linalg.norm(ph["tcp_vel"])))
        self._ja += ph["joint_acc"]
        if self._prev_action is not None:
            self._da += float(np.linalg.norm(a - self._prev_action))
        self._prev_action, self._prev_speed, self._n = a, speed, self._n + 1

    def result(self) -> dict:
        """The statistics of the episode so far (keys :attr:`KEYS`; step counts as ``int``)."""
        out = {k: float(v) for k, v in self._s.items()}
        out["joint_acc_mean"] = self._ja / max(self._n, 1)
        out["action_rate_mean"] = self._da / max(self._n - 1, 1)
        for k in ("harsh_contact_steps", "recontacts", "contact_steps", "cube_unstable_steps",
                  "obstacle_contact_steps"):
            out[k] = int(out[k])
        return out


def _yaw_error(a: float, b: float) -> float:
    """|a - b| in degrees for the yaw of a cube (90-degree symmetric)."""
    return abs(math.degrees((a - b + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0))


class PerceptionStats:
    """Accuracy of the perception in one episode (compared with the simulator's true state).

    ``result()``: ``scan_cube_error`` [m] (xy) and ``scan_yaw_error`` [deg] of the scan, ``scan_target_error`` [m],
    ``scan_obstacle_error`` [m] (mean distance of each true obstacle to the nearest estimate; NaN without
    estimates), ``scan_obstacles_wrong`` (the scan found a different number of obstacles), ``track_cube_error_mean``
    and ``track_cube_error_max`` [m] (cube xy over the steps) and ``cube_visible_rate`` (fraction of steps in which
    the perception reported a measurement of the cube)."""

    def __init__(self, estimate, task: dict) -> None:
        cube, target = np.asarray(task["cube_xy"], dtype=float), np.asarray(task["target_xy"], dtype=float)
        obst = np.asarray(task["obstacles"], dtype=float).reshape(-1, 2)
        est_o = np.asarray(estimate.obstacles, dtype=float).reshape(-1, 2)
        o_err = [float(np.min(np.linalg.norm(est_o - o, axis=1))) for o in obst] if len(est_o) else []
        self._scan = {"scan_cube_error": float(np.linalg.norm(estimate.cube_pos[:2] - cube)),
                      "scan_yaw_error": _yaw_error(estimate.cube_yaw, float(task["cube_yaw"])),
                      "scan_target_error": float(np.linalg.norm(estimate.target_xy - target)),
                      "scan_obstacle_error": float(np.mean(o_err)) if o_err else (0.0 if not len(obst) else math.nan),
                      "scan_obstacles_wrong": int(len(est_o) != len(obst))}
        self._err: list[float] = []
        self._vis: list[bool] = []

    def add(self, estimate, diagnostics: dict) -> None:
        """Accumulate one step (the estimate after the step and the simulator's diagnostics)."""
        if estimate is None or "cube_pos" not in diagnostics or diagnostics.get("unstable"):
            return
        self._err.append(float(np.linalg.norm(estimate.cube_pos[:2] - np.asarray(diagnostics["cube_pos"][:2]))))
        self._vis.append(bool(estimate.cube_visible))

    def result(self) -> dict:
        out = dict(self._scan)
        out["track_cube_error_mean"] = float(np.mean(self._err)) if self._err else math.nan
        out["track_cube_error_max"] = float(np.max(self._err)) if self._err else math.nan
        out["cube_visible_rate"] = float(np.mean(self._vis)) if self._vis else math.nan
        return out


def run_episode(env: PerceptionEnv, act_fn: Callable[[np.ndarray], np.ndarray], seed: int | None = None,
                options: dict | None = None, reset_fn: Callable[[], None] | None = None) -> dict:
    """Run one complete episode with ``act_fn`` on a :class:`PerceptionEnv` (``reset_fn`` is called after the
    reset, e.g. ``policy.reset``).

    An action counts as invalid if its shape is not ``(3,)``, it is not finite or it lies outside ``[-1, 1]`` (the
    environment still clips / replaces it). Returns ``return``, ``length``, ``success``, ``final_distance``,
    ``failure``, ``invalid_actions``, ``top_contact_steps``, ``obstacle_contact_steps``, ``motion`` and
    ``perception``."""
    obs, _ = env.reset(seed=seed, options=options)
    sim = env.unwrapped
    if reset_fn is not None:
        reset_fn()
    ret, length, invalid, top, hits = 0.0, 0, 0, 0, 0
    motion = MotionStats()
    perception = PerceptionStats(env.estimate, sim._diagnostics["task"])
    while True:
        action = np.asarray(act_fn(obs), dtype=np.float32)
        if action.shape != (3,) or not np.all(np.isfinite(action)) or np.any(np.abs(action) > 1.0):
            invalid += 1
        obs, reward, terminated, truncated, info = env.step(action)
        diag = sim._diagnostics
        ret += reward
        length += 1
        top += bool(diag.get("top_contact", False))
        hits += bool(diag.get("obstacle_contact", False))
        motion.add(action, diag)
        perception.add(env.estimate, diag)
        if terminated or truncated:
            break
    return {"return": ret, "length": length, "success": bool(info["is_success"]),
            "final_distance": float(diag["distance_to_target"]), "failure": bool(diag["failure"]),
            "invalid_actions": invalid, "top_contact_steps": top, "obstacle_contact_steps": hits,
            "motion": motion.result(), "perception": perception.result()}


def summarize(episodes: list[dict]) -> dict:
    """Aggregate :func:`run_episode` results (success and failure rates, return statistics, motion means)."""
    if not episodes:
        return {"episodes": 0}
    rets = np.array([e["return"] for e in episodes])
    return {
        "episodes": len(episodes),
        "success_rate": float(np.mean([e["success"] for e in episodes])),
        "return_mean": float(rets.mean()), "return_std": float(rets.std()),
        "return_min": float(rets.min()), "return_max": float(rets.max()),
        "length_mean": float(np.mean([e["length"] for e in episodes])),
        "final_distance_mean": float(np.nanmean([e["final_distance"] for e in episodes])),
        "failure_rate": float(np.mean([e["failure"] for e in episodes])),
        "invalid_actions": int(sum(e["invalid_actions"] for e in episodes)),
        "top_contact_steps": int(sum(e.get("top_contact_steps", 0) for e in episodes)),
        "obstacle_contact_rate": float(np.mean([e.get("obstacle_contact_steps", 0) > 0 for e in episodes])),
        "motion": summarize_motion([e["motion"] for e in episodes if "motion" in e]),
        "perception": summarize_perception([e["perception"] for e in episodes if "perception" in e]),
    }


def summarize_motion(records: list[dict]) -> dict:
    """Means over episodes of :class:`MotionStats` records (``*_max`` also as the maximum over episodes)."""
    if not records:
        return {}
    out = {k: float(np.mean([r[k] for r in records])) for k in MotionStats.KEYS}
    for k in ("contact_force_max", "joint_acc_max", "cube_speed_max"):
        out[k + "_worst"] = float(max(r[k] for r in records))
    out["harsh_contact_episode_rate"] = float(np.mean([r["harsh_contact_steps"] > 0 for r in records]))
    return out


def summarize_perception(records: list[dict]) -> dict:
    """Means over episodes of :class:`PerceptionStats` records (``*_max`` also as the maximum over episodes)."""
    if not records:
        return {}
    out = {k: float(np.nanmean([r[k] for r in records])) if any(np.isfinite(r[k]) for r in records) else math.nan
           for k in records[0]}
    out["track_cube_error_max_worst"] = float(np.nanmax([r["track_cube_error_max"] for r in records]))
    out["scan_obstacles_wrong"] = int(sum(r["scan_obstacles_wrong"] for r in records))
    return out


def evaluate_policy(act_fn: Callable[[np.ndarray], np.ndarray], num_episodes: int = 20, seed: int = 10_000,
                    env_config: EnvConfig | dict | None = None, render_mode: str | None = None,
                    reset_fn: Callable[[], None] | None = None, verbose: bool = False, camera: str = "scene",
                    wrist_inset: bool = False, perception_factory: Callable[[], Any] | None = None) -> dict:
    """Deterministic evaluation; returns the summary plus the per-episode results under ``"per_episode"``.

    ``env_config`` defaults to the standard task (``EnvConfig()``); ``camera`` / ``wrist_inset`` choose the view when
    ``render_mode`` is set (see ``PandaPushEnv``); ``perception_factory`` defaults to your ``ScenePerception``."""
    env = make_env(env_config, perception_factory, render_mode=render_mode, camera=camera, wrist_inset=wrist_inset)
    episodes, t0 = [], time.time()
    try:
        for k in range(num_episodes):
            ep = run_episode(env, act_fn, seed=seed + k, reset_fn=reset_fn)
            episodes.append(ep)
            if verbose:
                print(f"episode {k:3d} seed {seed + k}: return {ep['return']:7.2f}  success {ep['success']!s:5}  "
                      f"final distance {ep['final_distance']:.3f} m")
    finally:
        env.close()
    out = summarize(episodes)
    out["wall_time_s"] = time.time() - t0
    out["per_episode"] = episodes
    return out

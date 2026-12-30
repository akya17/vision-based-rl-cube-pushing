"""``PandaPushEnv``: push a cube into a target region with the Franka Panda (Gymnasium API).

The environment is the simulated **robot with its sensors**. It never tells the policy where the cube, the target or
the obstacles are: the robot has to find them with its hand-in-eye camera (``wrist_camera`` of ``panda.xml``).

* **Episode start: scan.** Every episode starts with the arm in the **scan pose** (``EnvConfig.scan_tcp``, ~0.6 m
  above the table), where the wrist camera sees the whole workspace. The scan image is taken there; then the arm
  moves (scripted, smoothly) above the episode's start position and down to it, at pushing height. ``reset`` returns
  the **scan frame** (``obs["scan"] == 1``) together with the robot state at the start position. The hand has its
  home yaw there; at the beginning of the first step it turns in place until its camera side points in the push
  direction the perception reported for the scan (from the cube to the target; scripted, before the action is
  executed; no turn without a reported cube and target).
* **Observation** (``gymnasium.spaces.Dict``) - only what the real robot measures:
  ``state`` (10,) float32 = measured TCP position (forward kinematics of the joint encoders), TCP velocity (finite
  difference over one control period), the previous (clipped) action and the measured hand yaw (direction of the
  camera side, :mod:`panda_rl.footprint`) (:data:`STATE_LAYOUT`);
  ``rgb`` (H, W, 3) uint8 and ``depth`` (H, W) float32 [m along the optical axis, 0 = no measurement] - the wrist
  camera's RGB-D frame with sensor noise; ``camera_pose`` (4, 4) - camera -> robot base transform of that frame
  (OpenCV optical frame: x right, y down, z forward; from the arm's forward kinematics and the camera mounting);
  ``camera_matrix`` (3, 3) - the intrinsics K (pixel (row i, column j) has its centre at u = j + 0.5, v = i + 0.5);
  ``scan`` - 1 for the scan frame of ``reset``, 0 for the frames taken after every step at pushing height.
  **Perception** (``panda_rl.perception``, your code) turns these frames into a scene estimate (cube pose, target,
  obstacles); :mod:`panda_rl.observation` builds the policy input from it. Report the estimate to the robot with
  :meth:`PandaPushEnv.set_scene_estimate` (``panda_rl.envs.PerceptionEnv`` does all of this).
* **Action** ``a`` (3,) float32 in [-1, 1]: TCP **velocity command** ``[vx, vy, vz] = a * v_max`` (``v_max`` =
  0.3 m/s, also the limit of its norm) in the robot base frame, executed smoothly by the provided controller: the
  commanded velocity changes with at most ``max_accel`` = 2 m/s^2, the approach to the cube and the obstacles *as
  last reported by the perception* slows down to ``contact_speed`` = 0.12 m/s at contact, the joint reference is a
  C1 spline and the joints are controlled compliantly with model feed-forward (:mod:`panda_rl.envs.controller`).
  The controller also turns the hand about the vertical so that the wrist camera leads the push: the hand's camera
  side points in the reported push direction (from the cube to the target), so behind the cube the camera looks
  over the fingers at the cube they push and the fingers push with their wide side across the cube-target line
  (within the wrist joint's range; the policy commands only the TCP velocity).
  Values outside [-1, 1] are clipped; a non-finite action is replaced by zeros and reported in
  ``info["invalid_action"]``. The set-point stays in a low height band (``tcp_low[2]..tcp_high[2]``): the fingertips
  are always below the cube top and the hand always above it, so the gripper can only nudge the cube **sideways**.
* **Obstacles**: 1-3 immovable boxes at random positions, kept clear of the cube, the target region, the
  cube-target corridor and the start position; the hand passes over them.
* **Reward** :func:`compute_reward` (the same for PPO and SAC; computed by the simulator from its true state - the
  learning signal, never a policy input): reach the cube's pushing side and push the cube to the target - gently
  and smoothly. It also rewards a steady gentle contact and penalises fast approaches, harsh contact forces,
  tapping, an uncontrolled cube (too fast, running away, tipping, bouncing), obstacle collisions, abrupt commands
  and joint accelerations, measured during the step (:class:`StepPhysics`).
* **Episode**: 200 control steps (10 s) at 20 Hz. ``terminated`` only on failure (cube leaves the table area or the
  simulation becomes unstable); ``truncated`` when the horizon is reached. Success (``info["is_success"]``) = cube
  centre within 5 cm (xy) of the target centre; an episode counts as successful if it is a success at its **last**
  step. ``info`` holds only ``is_success`` and ``invalid_action``.
* **Reset** ``reset(seed=None, options=None)`` is reproducible: the same seed gives the same episode, including the
  sensor noise. ``options`` may fix parts of the initial state: ``cube_xy``, ``cube_yaw``, ``target_xy``,
  ``tcp_start``, ``cube_mass``, ``cube_friction``, ``obstacles`` (a list of 0-3 ``[x, y]`` centres; they must
  satisfy the placement rules) - anything not given is sampled (:func:`sample_task`).
* **Rendering** (for watching only; the policy never sees these images) ``render_mode`` ``"human"`` (live MuJoCo
  viewer) or ``"rgb_array"``; ``camera`` ``"scene"`` (standard view) or ``"wrist"`` (the hand-in-eye camera);
  ``wrist_inset=True`` adds the hand-in-eye image as a picture-in-picture to the scene view. Both can be changed at
  any time with :meth:`PandaPushEnv.set_view`; in the live viewer F9 switches scene/hand-in-eye view and F10 the
  inset.

The simulator's true state (cube pose, task configuration, contact forces) stays inside this class; the provided
evaluation code reads a private per-step summary of it to report success and motion statistics.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..config import MAX_OBSTACLES, EnvConfig
from ..footprint import PUSH_OFFSET, PUSHER_HALF, push_point  # noqa: F401 - re-exported
from ..perception.types import STATE_DIM, STATE_LAYOUT  # noqa: F401 - STATE_LAYOUT re-exported
from .controller import CartesianController, hand_yaw_of
from .scene import OBSTACLE_PARKING, OBSTACLE_RGBA, build_model, resolve_ids

# ------------------------------------------------------------------------------------------------ spaces
ACT_DIM = 3

# ------------------------------------------------------------------------------------------------ reward
# Reward constants: identical for PPO and SAC, not configurable.
# task terms
W_REACH, K_REACH = 0.3, 10.0
W_PUSH, K_PUSH = 1.0, 5.0
W_SUCCESS = 1.0
W_PRECISION = 0.5          # extra reward inside the target region, largest at its centre
R_FAILURE = -10.0
# interaction terms
W_CONTACT = 0.2            # sustained gentle contact on the pushing side while the cube is not yet at the target
F_SOFT, F_HARD = 5.0, 20.0  # [N] robot-cube contact force: no penalty up to F_SOFT, full penalty from F_HARD
W_FORCE = 1.0
W_RECONTACT = 0.2          # a contact that starts again after an earlier one ended (tapping the cube)
W_APPROACH = 1.0           # approaching the cube faster than the gradual approach profile (before contact)
V_GENTLE = 0.08            # [m/s] allowed approach speed at contact ...
APPROACH_DIST = 0.10       # [m] ... rising linearly to v_max at this gap between fingers and cube
W_CUBE = 0.5               # uncontrolled cube: too fast, running away from the fingers, tipping, bouncing
#: (free, scale) of the cube measures: no penalty up to 'free', full penalty at 'free + scale'
CUBE_SPEED = (0.15, 0.15)   # [m/s] push gently: the cube moves at most 0.15 m/s without penalty
CUBE_RUNAWAY = (0.02, 0.1)  # [m/s]
CUBE_TILT = (1.0, 5.0)      # [deg]
CUBE_LIFT = (0.001, 0.005)  # [m]
FORCE_FILTER_TAU = 0.01     # [s] time constant of the contact force low-pass filter (StepPhysics.contact_force)
W_COLLISION = 0.5          # the robot or the cube touches an obstacle
# smoothness terms
W_ACTION = 0.01
W_ACTION_RATE = 0.05       # |a_t - a_{t-1}|^2: abrupt changes of the command
W_JOINT_ACC = 0.2          # (RMS joint acceleration / Panda acceleration limits)^2 over the period
#: Franka Panda joint acceleration limits [rad/s^2] (datasheet), the scale of the joint acceleration term
QDD_LIMIT = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
#: detour term of d_reach: radius of the way around the cube [m] (cube + finger half diagonals + margin) and the
#: angle from the pushing side within which the fingers reach the push point directly [rad]
DETOUR_RADIUS = 0.07
DETOUR_FREE_ANGLE = math.pi / 4

# ------------------------------------------------------------------------------------------------ episode / rendering
#: physics steps of holding still in the scan pose (0.1 s) and after the descent to the start position (0.5 s: the
#: stiff position servos catch up with the end of the scripted motion to < 1 mm), so that every episode starts at rest
SETTLE_SUBSTEPS = 50
TRANSFER_SETTLE_SUBSTEPS = 250
#: the in-place turn of the first step (to the reported push direction): peak yaw rate of its quintic time scaling
#: [rad/s] (joint7: 77 % of the Panda's limit), shortest duration [s], IK increments [rad], settling physics steps
TURN_SPEED = 2.0
TURN_MIN_TIME = 0.2
TURN_IK_STEP = 0.3
TURN_SETTLE_SUBSTEPS = 100
#: radius of the circle enclosing the closed fingers' footprint (``PUSHER_HALF``) [m]: the fingers sweep within it
#: when the hand turns in place
PUSHER_RADIUS = math.hypot(*PUSHER_HALF)
#: range of the depth sensor [m]: farther surfaces give no measurement (0)
MAX_DEPTH = 10.0
#: rendered views: the standard scene view and the robot's hand-in-eye camera
CAMERAS = ("scene", "wrist")
#: live viewer keys (GLFW key codes): F9 switches scene / hand-in-eye view, F10 toggles the hand-in-eye inset
KEY_SWITCH_VIEW, KEY_TOGGLE_INSET = 298, 299


def reach_distance(tcp_pos: np.ndarray, cube_pos: np.ndarray, target_xy: np.ndarray) -> float:
    """``d_reach`` of the reward: ``|tcp - push_point| + DETOUR_RADIUS * max(0, phi - DETOUR_FREE_ANGLE) * w``.

    ``phi`` in [0, pi] is the angle (about the cube centre, in the table plane) between the TCP and the pushing side
    of the cube; the second term is the extra way around the cube that the fingers need when they are on the wrong
    side (they cannot pass over it), so reducing ``d_reach`` leads around the cube instead of into its front face.
    ``w = min(1, d_goal / 0.02)`` fades it out as the cube reaches the target."""
    tcp_pos, cube_pos = np.asarray(tcp_pos, dtype=float), np.asarray(cube_pos, dtype=float)
    d_euclid = float(np.linalg.norm(tcp_pos - push_point(cube_pos, target_xy)))
    d = np.asarray(target_xy, dtype=float) - cube_pos[:2]
    v = tcp_pos[:2] - cube_pos[:2]
    n_d, n_v = float(np.linalg.norm(d)), float(np.linalg.norm(v))
    if n_d < 1e-9 or n_v < 1e-9:
        return d_euclid
    phi = math.acos(float(np.clip(-(v @ d) / (n_v * n_d), -1.0, 1.0)))
    return d_euclid + DETOUR_RADIUS * max(0.0, phi - DETOUR_FREE_ANGLE) * min(1.0, n_d / 0.02)


def pushing_angle(tcp_pos: np.ndarray, cube_pos: np.ndarray, target_xy: np.ndarray) -> float:
    """Angle ``phi`` in [0, pi] about the cube centre (table plane) between the TCP and the pushing side of the cube
    (0: the TCP is exactly behind the cube, seen from the target)."""
    d = np.asarray(target_xy, dtype=float) - np.asarray(cube_pos, dtype=float)[:2]
    v = np.asarray(tcp_pos, dtype=float)[:2] - np.asarray(cube_pos, dtype=float)[:2]
    n_d, n_v = float(np.linalg.norm(d)), float(np.linalg.norm(v))
    if n_d < 1e-9 or n_v < 1e-9:
        return 0.0
    return math.acos(float(np.clip(-(v @ d) / (n_v * n_d), -1.0, 1.0)))


# ------------------------------------------------------------------------------------------------ reward functions
@dataclass
class StepPhysics:
    """What happened physically during one control period (25 physics steps), measured by the environment from the
    simulation (``info["physics"]``). The defaults describe a period without motion and without any contact."""

    tcp_vel: tuple = (0.0, 0.0, 0.0)  # mean TCP velocity over the period [m/s]
    contact_force: float = 0.0     # peak robot-cube contact force [N], low-pass filtered (time constant 10 ms, like
    #                                a force sensor; the raw contact force of the simulation chatters at ~50 Hz)
    in_contact: bool = False       # the robot touched the cube
    recontact: bool = False        # ... and that contact started after an earlier contact had ended (tapping)
    joint_acc: float = 0.0         # RMS over physics steps and joints of (joint acceleration / Panda limit)
    cube_speed: float = 0.0        # mean speed of the cube over the period (table plane) [m/s]
    cube_runaway: float = 0.0      # how much faster the cube moved than the TCP in the cube's direction of motion
    #                                (period means) [m/s]: > 0 when the cube slides on by itself or is knocked away
    cube_tilt: float = 0.0         # peak tilt of the cube (angle of its most vertical axis to the vertical) [deg]
    cube_lift: float = 0.0         # peak height of the cube centre above its resting height [m] (bouncing, tipping)
    obstacle_contact: bool = False  # the robot or the cube touched an obstacle


def compute_reward(tcp_pos: np.ndarray, cube_pos: np.ndarray, target_xy: np.ndarray, action: np.ndarray,
                   success_radius: float, failed: bool, prev_action: np.ndarray | None = None,
                   physics: StepPhysics | None = None, cube_size: float = 0.05,
                   v_max: float = 0.3) -> tuple[float, dict[str, float]]:
    """The reward of one step, from the **true** state after the step and the measured physics of the step.

    Task terms (``d_reach`` = :func:`reach_distance`, ``d_goal = |cube_xy - target_xy|``, ``r_s`` success radius):

    * ``reach    =  0.3 (1 - tanh(10 d_reach))``, ``push = 1.0 (1 - tanh(5 d_goal))``
    * ``success  =  1.0 [d_goal <= r_s]``, ``precision = 0.5 [d_goal <= r_s] (1 - d_goal / r_s)``
    * ``failure  = -10 [failed]``

    Interaction and smoothness terms (``physics`` = :class:`StepPhysics`, all bounded):

    * ``contact   = +0.2`` if the robot touched the cube gently (force <= 5 N) on its pushing side
      (``phi <= pi/4``, :func:`pushing_angle`) and the cube is not yet at the target (``d_goal > r_s``)
    * ``force     = -1.0 clip((F - 5 N) / 15 N, 0, 1)`` with ``F`` the peak (filtered) robot-cube contact force
    * ``recontact = -0.2`` when a contact starts again after an earlier one had ended (tapping the cube)
    * ``approach  = -1.0 (max(0, v_toward - v_ok(gap)) / (v_max - 0.08 m/s))^2`` before contact: ``v_toward`` is
      the TCP speed towards the cube centre, ``gap = |tcp_xy - cube_xy| - cube_size / 2 - 0.0115 m`` (fingers to cube
      face) and ``v_ok(gap) = 0.08 m/s + (v_max - 0.08 m/s) clip(gap / 0.10 m, 0, 1)`` the gradual approach profile
    * ``cube      = -0.5 clip(max((speed - 0.15 m/s) / 0.15 m/s, (runaway - 0.02 m/s) / 0.1 m/s, (tilt - 1 deg) / 5 deg,
      (lift - 1 mm) / 5 mm), 0, 1)``: the cube moves too fast (gentle pushing: at most 0.15 m/s), runs away from the
      fingers (slides on by itself, is knocked away), tips or bounces
    * ``collision = -0.5 [robot or cube touched an obstacle]``
    * ``action = -0.01 |a|^2``, ``action_rate = -0.05 |a - a_prev|^2``, ``joint_acc = -0.2 min(1, joint_acc)^2``

    Returns ``(reward, terms)``. Without ``physics`` and ``prev_action`` (both ``None``) the interaction and
    smoothness terms other than ``action`` are 0."""
    tcp_pos, cube_pos = np.asarray(tcp_pos, dtype=float), np.asarray(cube_pos, dtype=float)
    target_xy, action = np.asarray(target_xy, dtype=float), np.asarray(action, dtype=float)
    ph = physics if physics is not None else StepPhysics()
    d_reach = reach_distance(tcp_pos, cube_pos, target_xy)
    d_goal = float(np.linalg.norm(cube_pos[:2] - target_xy))
    at_target = d_goal <= success_radius
    # approach speed towards the cube compared with the gradual approach profile v_ok(gap)
    rel = tcp_pos[:2] - cube_pos[:2]
    dist = float(np.linalg.norm(rel))
    gap = dist - cube_size / 2.0 - PUSHER_HALF[0]
    v_toward = -float(np.asarray(ph.tcp_vel, dtype=float)[:2] @ rel) / max(dist, 1e-9)
    v_allowed = V_GENTLE + (v_max - V_GENTLE) * float(np.clip(gap / APPROACH_DIST, 0.0, 1.0))
    excess = max(0.0, v_toward - v_allowed) / max(v_max - V_GENTLE, 1e-9)
    gentle = ph.in_contact and ph.contact_force <= F_SOFT
    on_push_side = pushing_angle(tcp_pos, cube_pos, target_xy) <= DETOUR_FREE_ANGLE
    unstable = max((ph.cube_speed - CUBE_SPEED[0]) / CUBE_SPEED[1],
                   (ph.cube_runaway - CUBE_RUNAWAY[0]) / CUBE_RUNAWAY[1], (ph.cube_tilt - CUBE_TILT[0]) / CUBE_TILT[1],
                   (ph.cube_lift - CUBE_LIFT[0]) / CUBE_LIFT[1])
    da = 0.0 if prev_action is None else float(np.sum(np.square(action - np.asarray(prev_action, dtype=float))))
    terms = {
        "reach": W_REACH * (1.0 - math.tanh(K_REACH * d_reach)),
        "push": W_PUSH * (1.0 - math.tanh(K_PUSH * d_goal)),
        "success": W_SUCCESS * float(at_target),
        "precision": W_PRECISION * float(at_target) * (1.0 - d_goal / success_radius),
        "contact": W_CONTACT * float(gentle and on_push_side and not at_target),
        "force": -W_FORCE * float(np.clip((ph.contact_force - F_SOFT) / (F_HARD - F_SOFT), 0.0, 1.0)),
        "recontact": -W_RECONTACT * float(ph.recontact),
        "approach": -W_APPROACH * float(not ph.in_contact) * excess ** 2,
        "cube": -W_CUBE * float(np.clip(unstable, 0.0, 1.0)),
        "collision": -W_COLLISION * float(ph.obstacle_contact),
        "action": -W_ACTION * float(np.sum(np.square(action))),
        "action_rate": -W_ACTION_RATE * da,
        "joint_acc": -W_JOINT_ACC * min(1.0, ph.joint_acc) ** 2,
        "failure": R_FAILURE * float(failed),
    }
    return float(sum(terms.values())), terms


# ------------------------------------------------------------------------------------------------ task sampling
def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from the point ``p`` to the segment ``a``-``b`` (2-D)."""
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-12 else float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def obstacle_conflicts(obstacles, task: dict, cfg: EnvConfig) -> list[str]:
    """Why the obstacle centres ``obstacles`` (k, 2) are not a valid placement for ``task`` (empty list = valid).

    Footprints are compared as enclosing circles (obstacle box, cube, closed fingers). Every obstacle must lie in
    ``obstacle_xy_low..high`` and at least ``obstacle_base_clearance`` from the robot base axis, and keep a free gap
    of ``obstacle_clearance`` to the cube, the target region (``success_radius``), the corridor from behind the cube
    (where the fingers push from) to the target, the start position of the fingers and every other obstacle."""
    obs_xy = np.asarray(obstacles, dtype=float).reshape(-1, 2)
    r_o = math.hypot(cfg.obstacle_half_size[0], cfg.obstacle_half_size[1])
    r_c = cfg.cube_size / math.sqrt(2.0)
    gap = cfg.obstacle_clearance
    cube, target = np.asarray(task["cube_xy"], dtype=float), np.asarray(task["target_xy"], dtype=float)
    tcp = np.asarray(task["tcp_start"], dtype=float)[:2]
    d = target - cube
    u = d / max(float(np.linalg.norm(d)), 1e-9)
    behind = cube - u * (r_c + 2.0 * PUSHER_RADIUS)
    lo, hi = np.asarray(cfg.obstacle_xy_low), np.asarray(cfg.obstacle_xy_high)
    out = []
    for i, p in enumerate(obs_xy):
        if not (np.all(p >= lo - 1e-6) and np.all(p <= hi + 1e-6)):
            out.append(f"obstacle {i} outside the obstacle region {tuple(lo)}..{tuple(hi)}")
        if np.linalg.norm(p) < cfg.obstacle_base_clearance:
            out.append(f"obstacle {i} closer than {cfg.obstacle_base_clearance} m to the robot base")
        if np.linalg.norm(p - cube) < r_o + r_c + gap:
            out.append(f"obstacle {i} too close to the cube")
        if np.linalg.norm(p - target) < r_o + cfg.success_radius + gap:
            out.append(f"obstacle {i} too close to the target region")
        if _segment_distance(p, behind, target) < r_o + r_c + gap:
            out.append(f"obstacle {i} blocks the cube-target corridor")
        if np.linalg.norm(p - tcp) < r_o + PUSHER_RADIUS + gap:
            out.append(f"obstacle {i} too close to the start position of the fingers")
        for j in range(i):
            if np.linalg.norm(p - obs_xy[j]) < 2.0 * r_o + gap:
                out.append(f"obstacles {j} and {i} too close to each other")
    return out


def sample_task(rng: np.random.Generator, cfg: EnvConfig, options: dict | None = None) -> dict[str, Any]:
    """Initial configuration of an episode (what :meth:`PandaPushEnv.reset` uses). The draw order is fixed
    (reproducibility); ``options`` override draws. Obstacles are placed last, by rejection sampling against the
    final cube / target / start TCP; an obstacle that finds no valid place in 500 draws is left out (rare)."""
    options = dict(options or {})
    c = cfg
    cube_xy = rng.uniform(c.cube_xy_low, c.cube_xy_high)
    cube_yaw = rng.uniform(-c.cube_yaw_range, c.cube_yaw_range)
    if "cube_xy" in options:
        cube_xy = np.asarray(options["cube_xy"], dtype=float)
    target_xy = None
    for _ in range(1000):
        cand = rng.uniform(c.target_xy_low, c.target_xy_high)
        if c.target_min_dist <= np.linalg.norm(cand - cube_xy) <= c.target_max_dist:
            target_xy = cand
            break
    if target_xy is None and "target_xy" not in options:
        raise RuntimeError(f"no target position {c.target_min_dist}-{c.target_max_dist} m from cube {cube_xy}")
    tcp_start = None
    lo, hi = np.asarray(c.tcp_low[:2]) + 0.01, np.asarray(c.tcp_high[:2]) - 0.01
    for _ in range(1000):          # random direction around the cube, inside the TCP box and the reach
        ang, rad = rng.uniform(-math.pi, math.pi), rng.uniform(*c.tcp_start_radius)
        cand = cube_xy + rad * np.array([math.cos(ang), math.sin(ang)])
        if np.all(cand >= lo) and np.all(cand <= hi) and np.linalg.norm(cand) <= c.tcp_max_radius - 0.01:
            tcp_start = np.array([cand[0], cand[1], rng.uniform(*c.tcp_start_z)])
            break
    if tcp_start is None and "tcp_start" not in options:
        raise RuntimeError(f"no start TCP position {c.tcp_start_radius} m from cube {cube_xy}")
    mass = rng.uniform(*c.cube_mass_range)
    friction = rng.uniform(*c.cube_friction_range)
    out = {"cube_xy": cube_xy, "cube_yaw": cube_yaw, "target_xy": target_xy, "tcp_start": tcp_start,
           "cube_mass": mass, "cube_friction": friction}
    for k, v in options.items():
        if k == "obstacles":
            continue
        if k not in out:
            raise KeyError(f"unknown reset option {k!r}; valid: {sorted(out) + ['obstacles']}")
        out[k] = float(v) if np.isscalar(v) else np.asarray(v, dtype=float)
    for k, n in (("cube_xy", 2), ("target_xy", 2), ("tcp_start", 3)):
        if np.shape(out[k]) != (n,):
            raise ValueError(f"reset option {k} must have shape ({n},)")
    if np.any(out["tcp_start"] < np.asarray(c.tcp_low) - 1e-6) or \
            np.any(out["tcp_start"] > np.asarray(c.tcp_high) + 1e-6):
        raise ValueError(f"reset option tcp_start {out['tcp_start'].tolist()} outside the TCP box "
                         f"{c.tcp_low}..{c.tcp_high} (the height band keeps the fingers at pushing height)")
    n_obstacles = int(rng.integers(c.obstacle_count_range[0], c.obstacle_count_range[1] + 1))
    if "obstacles" in options:
        placed = np.asarray(options["obstacles"], dtype=float).reshape(-1, 2) if len(options["obstacles"]) \
            else np.zeros((0, 2))
        if len(placed) > MAX_OBSTACLES:
            raise ValueError(f"at most {MAX_OBSTACLES} obstacles")
        bad = obstacle_conflicts(placed, out, c)
        if bad:
            raise ValueError("invalid reset option obstacles: " + "; ".join(bad))
    else:
        placed = np.zeros((0, 2))
        for _ in range(n_obstacles):
            for _ in range(500):
                cand = rng.uniform(c.obstacle_xy_low, c.obstacle_xy_high)
                trial = np.vstack([placed, cand])
                if not obstacle_conflicts(trial, out, c):
                    placed = trial
                    break
    out["obstacles"] = placed
    return out


# ------------------------------------------------------------------------------------------------ environment
def _tilt_of_quat(q) -> float:
    """Tilt of a cube [deg]: angle between the vertical and the cube axis closest to it (0 when it lies flat)."""
    w, x, y, z = q
    c = max(abs(2.0 * (x * z - w * y)), abs(2.0 * (y * z + w * x)), abs(1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(min(1.0, c)))


def _facing_error(tcp: np.ndarray, cube_pos: np.ndarray, hand_yaw: float) -> float:
    """Angle [deg] between the hand's camera side and the direction from the TCP to the (true) cube centre."""
    d = np.asarray(cube_pos, dtype=float)[:2] - np.asarray(tcp, dtype=float)[:2]
    a = math.atan2(d[1], d[0]) - hand_yaw
    return abs(math.degrees((a + math.pi) % (2.0 * math.pi) - math.pi))


def _yaw_of_quat(q: np.ndarray) -> float:
    """Yaw of a body's x axis about world z from a quaternion (w, x, y, z)."""
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class PandaPushEnv(gym.Env):
    """Push a cube into a target region with the Franka Panda (see the module docstring).

    ``config`` is an :class:`EnvConfig` or a dict of overrides (``None``: the standard task); ``render_mode``,
    ``render_width``, ``render_height``, ``camera`` and ``wrist_inset`` only affect rendering."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | dict | None = None, render_mode: str | None = None,
                 render_width: int = 640, render_height: int = 480, camera: str = "scene",
                 wrist_inset: bool = False) -> None:
        super().__init__()
        if isinstance(config, dict) or config is None:
            config = EnvConfig.from_dict(config)
        config.validate()
        self.cfg = config
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"render_mode must be one of {self.metadata['render_modes']} or None")
        self.render_mode = render_mode
        self.metadata = dict(self.metadata, render_fps=int(round(config.control_hz)))
        self._render_size = (render_height, render_width)
        self._renderer = None
        self._inset_renderer = None
        self._viewer = None
        self.camera, self.wrist_inset = "scene", False
        self.set_view(camera, wrist_inset)

        self.model = build_model(config.cube_size, config.physics_dt, config.obstacle_half_size)
        self.data = mujoco.MjData(self.model)
        self.ids = resolve_ids(self.model)
        self.controller = CartesianController(self.model, self.ids, config)
        self._nominal_mass = float(self.model.body_mass[self.ids.cube_body])
        self._nominal_inertia = self.model.body_inertia[self.ids.cube_body].copy()
        centre = np.array([0.45, 0.0, float(np.mean(config.tcp_start_z))])     # IK start guess for every reset
        self._q_start_guess, _ = self.controller.solve_ik(centre)

        self._q_scan, err = self.controller.solve_ik(np.asarray(config.scan_tcp), self._q_start_guess)
        if err > 1e-3:
            raise RuntimeError(f"scan pose {config.scan_tcp} not reachable (IK error {err:.2e})")

        h, w = config.camera_height, config.camera_width
        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-10.0, 10.0, shape=(STATE_DIM,), dtype=np.float32),
            "rgb": spaces.Box(0, 255, shape=(h, w, 3), dtype=np.uint8),
            "depth": spaces.Box(0.0, MAX_DEPTH, shape=(h, w), dtype=np.float32),
            "camera_pose": spaces.Box(-10.0, 10.0, shape=(4, 4), dtype=np.float32),
            "camera_matrix": spaces.Box(-1e4, 1e4, shape=(3, 3), dtype=np.float32),
            "scan": spaces.Discrete(2),
        })
        f = 0.5 * h / math.tan(math.radians(float(self.model.cam_fovy[self.ids.wrist_camera])) / 2.0)
        self._camera_matrix = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        self._sensor = None              # off-screen renderer of the wrist camera (created on first use)
        self._scene_objects: list = []   # keep-out footprints of the controller: the perceived cube and obstacles
        self._obstacle_objects: list = []   # ... the perceived obstacles alone (the hand does not turn into them)
        self._push_scene = None          # (cube xy, cube yaw, target xy) as perceived: the hand turns to the push
        #                                  direction from the cube to the target
        self._turn_pending = False       # the first step of the episode starts with the in-place turn

        self._target_xy = np.zeros(2)
        self._obstacles = np.zeros((0, 2))
        self._prev_action = np.zeros(ACT_DIM)
        self._prev_tcp = np.zeros(3)
        self._steps = 0
        # contact bookkeeping: pair type of every geom pair (1 robot-cube, 2 robot/cube-obstacle) for a vectorised
        # check of the contacts of every physics step
        robot, cube = sorted(self.ids.robot_geoms), self.ids.cube_geom
        self._pair_type = np.zeros((self.model.ngeom, self.model.ngeom), dtype=np.int8)
        self._pair_type[robot, cube] = self._pair_type[cube, robot] = 1
        for g in self.ids.obstacle_geoms:
            self._pair_type[g, robot + [cube]] = self._pair_type[robot + [cube], g] = 2
        self._qd_buf = np.zeros((config.n_substeps + 1, 7))
        self._force_buf = np.zeros(6)
        self._force_filt = 0.0           # low-pass filtered robot-cube contact force [N]
        self._was_in_contact = False     # robot touched the cube in the previous step
        self._had_contact = False        # ... at any earlier step of the episode
        self._episode: dict[str, Any] = {}
        #: private per-step summary of the true state (task, distances, contacts) for the provided evaluation code;
        #: never part of the observation or of info
        self._diagnostics: dict[str, Any] = {}
        self._needs_reset = True

    # ------------------------------------------------------------------ helpers
    def _cube_state(self) -> tuple[np.ndarray, np.ndarray]:
        """True cube position (3,) and orientation quaternion (4,, wxyz) from the simulator."""
        a = self.ids.cube_qpos
        return self.data.qpos[a:a + 3].copy(), self.data.qpos[a + 3:a + 7].copy()

    def _tcp(self) -> np.ndarray:
        """Measured TCP position (forward kinematics of the current joint positions)."""
        return self.controller.tcp_from_data(self.data)[0].copy()

    def _contacts(self, cube_pos: np.ndarray) -> tuple[bool, bool]:
        """(robot touches the cube's top face, robot or cube touches an obstacle) at the end of a step.

        A top contact is a robot-cube contact in the upper half of the cube whose normal is mostly vertical
        (|n_z| > 0.7); contacts on the side faces, including their top edges, are sideways pushes. :meth:`step` uses
        only the first value (``info["top_contact"]``); obstacle contacts are detected at every physics step by
        :meth:`_physics_contacts`."""
        ids, d = self.ids, self.data
        obstacles = set(ids.obstacle_geoms.tolist())
        top = hit = False
        for i in range(d.ncon):
            con = d.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if ids.cube_geom in (g1, g2) and (g1 in ids.robot_geoms or g2 in ids.robot_geoms) \
                    and con.pos[2] > cube_pos[2] and abs(con.frame[2]) > 0.7:
                top = True
            if (g1 in obstacles or g2 in obstacles) and (g1 in ids.robot_geoms or g2 in ids.robot_geoms
                                                          or ids.cube_geom in (g1, g2)):
                hit = True
        return top, hit

    def _physics_contacts(self) -> tuple[float, bool]:
        """(summed normal force of the robot-cube contacts [N], robot or cube touches an obstacle) at this instant."""
        d = self.data
        g = d.contact.geom
        kind = self._pair_type[g[:, 0], g[:, 1]]
        if not kind.any():
            return 0.0, False
        force = 0.0
        for i in np.nonzero(kind == 1)[0]:
            mujoco.mj_contactForce(self.model, d, int(i), self._force_buf)
            force += abs(float(self._force_buf[0]))
        return force, bool((kind == 2).any())

    def _hand_yaw(self) -> float:
        """Measured hand yaw (forward kinematics of the current joint positions)."""
        return hand_yaw_of(self.controller.tcp_from_data(self.data)[1])

    def _state(self, tcp: np.ndarray, hand_yaw: float) -> np.ndarray:
        """Proprioceptive state (:data:`STATE_LAYOUT`) for the measured TCP position ``tcp`` and hand yaw."""
        vel = (tcp - self._prev_tcp) / self.cfg.control_dt
        return np.concatenate([tcp, vel, self._prev_action, [hand_yaw]]).astype(np.float32)

    def _camera_pose(self) -> np.ndarray:
        """Camera -> base transform of the wrist camera now (OpenCV optical frame: x right, y down, z forward)."""
        cam = self.ids.wrist_camera
        T = np.eye(4)
        T[:3, :3] = self.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])   # MuJoCo: y up, looks along -z
        T[:3, 3] = self.data.cam_xpos[cam]
        return T.astype(np.float32)

    def _sensor_frame(self, scan: bool) -> dict[str, Any]:
        """The wrist camera's RGB-D frame of the current state with sensor noise, and its calibration.

        The sensor images are rendered without shadows; depth is the distance along the optical axis with Gaussian
        noise ``depth_noise[0] + depth_noise[1] * z^2`` and a fraction ``depth_dropout`` of pixels without a
        measurement (0); the colour has Gaussian noise ``rgb_noise``."""
        c = self.cfg
        if self._sensor is None:
            self._sensor = mujoco.Renderer(self.model, height=c.camera_height, width=c.camera_width)
        r, cam, rng = self._sensor, self.ids.wrist_camera, self.np_random
        r.update_scene(self.data, camera=cam)
        r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        rgb = r.render()
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cam)
        depth = r.render().astype(np.float64)
        r.disable_depth_rendering()
        if c.rgb_noise > 0:
            rgb = np.clip(rgb + rng.normal(0.0, c.rgb_noise, rgb.shape), 0, 255)
        depth = depth + rng.standard_normal(depth.shape) * (c.depth_noise[0] + c.depth_noise[1] * depth ** 2)
        if c.depth_dropout > 0:
            depth[rng.random(depth.shape) < c.depth_dropout] = 0.0
        depth[~np.isfinite(depth) | (depth < 0.0) | (depth > MAX_DEPTH)] = 0.0
        return {"rgb": np.ascontiguousarray(rgb, dtype=np.uint8), "depth": depth.astype(np.float32),
                "camera_pose": self._camera_pose(), "camera_matrix": self._camera_matrix.copy(), "scan": int(scan)}

    def _blank_frame(self) -> dict[str, Any]:
        """A frame without any measurement (after a simulation failure)."""
        c = self.cfg
        return {"rgb": np.zeros((c.camera_height, c.camera_width, 3), np.uint8),
                "depth": np.zeros((c.camera_height, c.camera_width), np.float32),
                "camera_pose": np.eye(4, dtype=np.float32), "camera_matrix": self._camera_matrix.copy(), "scan": 0}

    def _move_joints(self, q_to: np.ndarray, duration: float) -> None:
        """Scripted joint motion from the current joint set-point to ``q_to`` (quintic time scaling: zero velocity
        and acceleration at both ends) with the stiff position servos; used between the scan and the start."""
        m, d, ctl = self.model, self.data, self.controller
        q_from = ctl.q_des.copy()
        n = max(1, int(round(duration / self.cfg.physics_dt)))
        for k in range(1, n + 1):
            s = k / n
            ctl.q_des = q_from + (q_to - q_from) * (s ** 3 * (10.0 - 15.0 * s + 6.0 * s * s))
            ctl.hold(d)
            mujoco.mj_step(m, d)
            if self._viewer is not None and k % self.cfg.n_substeps == 0:
                self._viewer.sync()

    def _settle(self, n: int = SETTLE_SUBSTEPS) -> None:
        """Hold the current joint set-point for ``n`` physics steps."""
        for _ in range(n):
            self.controller.hold(self.data)
            mujoco.mj_step(self.model, self.data)

    def set_scene_estimate(self, cube_xy=None, cube_yaw: float = 0.0, obstacles=(), target_xy=None) -> None:
        """Tell the robot's controller where the perception believes the cube (centre xy, yaw), the obstacles
        (centres xy) and the target (centre xy) are: the gradual approach
        (:meth:`CartesianController.approach_limit`) slows down towards the cube and the obstacles, and the hand turns
        its camera side to the push direction from the cube to the target (without turning the fingers into an
        obstacle). ``cube_xy=None`` and no obstacles: no approach limit; without cube or target the hand keeps its
        yaw. Non-finite values are ignored. Called by ``PerceptionEnv`` after every
        perception update; cleared by :meth:`reset`."""
        c = self.cfg
        half_c, half_o = (c.cube_size / 2.0, c.cube_size / 2.0), tuple(c.obstacle_half_size[:2])
        objects, face = [], None
        if cube_xy is not None:
            xy = np.asarray(cube_xy, dtype=float).reshape(-1)[:2]
            if xy.shape == (2,) and np.all(np.isfinite(xy)) and math.isfinite(float(cube_yaw)):
                objects.append((xy, half_c, float(cube_yaw)))
                if target_xy is not None:
                    txy = np.asarray(target_xy, dtype=float).reshape(-1)[:2]
                    if txy.shape == (2,) and np.all(np.isfinite(txy)):
                        face = (xy.copy(), float(cube_yaw), txy.copy())
        obst = np.asarray(obstacles if obstacles is not None else (), dtype=float).reshape(-1, 2)[:MAX_OBSTACLES]
        obstacle_objects = [(o, half_o, 0.0) for o in obst if np.all(np.isfinite(o))]
        self._scene_objects = objects + obstacle_objects
        self._obstacle_objects = obstacle_objects
        self._push_scene = face

    def _turn_to_push(self) -> None:
        """The in-place turn at the start of the first step: from the home yaw to the controller's yaw target for
        the reported push direction (:meth:`CartesianController.yaw_target`), a scripted joint motion with the TCP
        held in place (quintic time scaling, peak yaw rate ``TURN_SPEED``), then settle. The start position is at
        least ``PUSHER_RADIUS`` plus a clearance away from the cube and the obstacles, so the fingers sweep freely."""
        ctl = self.controller
        p = ctl.p_set.copy()
        target = ctl.yaw_target(p[:2], self._push_scene)
        delta = target - ctl.yaw_set
        if abs(delta) < 1e-3:
            return
        q = ctl.q_des.copy()
        n = max(1, int(math.ceil(abs(delta) / TURN_IK_STEP)))
        for k in range(1, n + 1):        # in increments: a large rotation error has no useful IK gradient
            q, _ = ctl.solve_ik(p, q, iters=40 if k < n else 200, hand_yaw=ctl.yaw_set + delta * k / n)
        self._move_joints(q, max(TURN_MIN_TIME, 1.875 * abs(delta) / TURN_SPEED))
        self._settle(TURN_SETTLE_SUBSTEPS)
        ctl.reset(self.data)

    def _sample(self, options: dict) -> dict[str, Any]:
        """Initial configuration of the next episode (:func:`sample_task` with the environment's generator)."""
        return sample_task(self.np_random, self.cfg, options)

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Start an episode: sample or take the initial configuration, place robot, cube and obstacles,
        let everything settle. Returns ``(obs, info)`` with ``info = {"is_success", "task"}``."""
        super().reset(seed=seed)
        ep = self._sample(dict(options or {}))
        m, d, ids = self.model, self.data, self.ids
        # per-episode cube physics
        scale = ep["cube_mass"] / self._nominal_mass
        m.body_mass[ids.cube_body] = ep["cube_mass"]
        m.body_inertia[ids.cube_body] = self._nominal_inertia * scale
        m.geom_friction[ids.cube_geom, 0] = ep["cube_friction"]
        m.geom_pos[ids.target_geom, :2] = ep["target_xy"]
        m.geom_size[ids.target_geom, 0] = self.cfg.success_radius
        for i, g in enumerate(ids.obstacle_geoms):     # obstacles of the episode; unused slots parked under the table
            active = i < len(ep["obstacles"])
            m.geom_pos[g] = ([ep["obstacles"][i][0], ep["obstacles"][i][1], self.cfg.obstacle_half_size[2]]
                             if active else OBSTACLE_PARKING)
            m.geom_rgba[g] = OBSTACLE_RGBA if active else (0.0, 0.0, 0.0, 0.0)
        mujoco.mj_setConst(m, d)      # derived constants after the mass change (uses d as scratch: before the state)
        mujoco.mj_resetData(m, d)
        # inverse kinematics of the start position (from above it, so the descent is short and vertical)
        ctl = self.controller
        above = np.array([ep["tcp_start"][0], ep["tcp_start"][1], self.cfg.transfer_height])
        q_above, _ = ctl.solve_ik(above, self._q_start_guess)
        q_start, err = ctl.solve_ik(ep["tcp_start"], q_above)
        if err > 1e-3:
            raise RuntimeError(f"start TCP {ep['tcp_start']} not reachable (IK error {err:.2e})")
        # 1. the arm in the scan pose, fingers closed, the cube resting on the table; scan image
        d.qpos[ids.arm_qpos] = self._q_scan
        d.qpos[ids.finger_qpos] = 0.0
        a, h, yaw = ids.cube_qpos, self.cfg.cube_size / 2.0, ep["cube_yaw"]
        d.qpos[a:a + 3] = [ep["cube_xy"][0], ep["cube_xy"][1], h]
        d.qpos[a + 3:a + 7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        mujoco.mj_forward(m, d)
        ctl.reset(d)
        self._settle()
        frame = self._sensor_frame(scan=True)
        # 2. scripted transfer: above the start position, down to it, settle
        self._move_joints(q_above, self.cfg.transfer_time[0])
        self._move_joints(q_start, self.cfg.transfer_time[1])
        self._settle(TRANSFER_SETTLE_SUBSTEPS)
        ctl.reset(d)
        self._target_xy = np.asarray(ep["target_xy"], dtype=float).copy()
        self._obstacles = np.asarray(ep["obstacles"], dtype=float).reshape(-1, 2).copy()
        self._scene_objects = []
        self._obstacle_objects = []
        self._push_scene = None
        self._turn_pending = True
        self._prev_action = np.zeros(ACT_DIM)
        tcp = self._tcp()
        self._prev_tcp = tcp.copy()
        self._steps = 0
        self._was_in_contact = self._had_contact = False
        self._force_filt = 0.0
        self._needs_reset = False
        self._episode = {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in ep.items()}
        obs = {"state": self._state(tcp, self._hand_yaw()), **frame}
        cube_pos, _ = self._cube_state()
        success = bool(np.linalg.norm(cube_pos[:2] - self._target_xy) <= self.cfg.success_radius)
        self._diagnostics = {"task": dict(self._episode), "step": 0, "is_success": success}
        if self.render_mode == "human":
            self.render()
        return obs, {"is_success": success}

    def step(self, action):
        """Apply one action for one control period (25 physics steps). Returns ``(obs, reward, terminated, truncated,
        info)``."""
        if self._needs_reset:
            raise RuntimeError("call reset() before step() (and after an episode ended)")
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (ACT_DIM,):
            raise ValueError(f"action must have shape ({ACT_DIM},), got {np.shape(action)}")
        invalid = not bool(np.all(np.isfinite(a)))
        a = np.zeros(ACT_DIM) if invalid else np.clip(a, -1.0, 1.0)

        m, d, ids, c = self.model, self.data, self.ids, self.cfg
        if self._turn_pending:           # first step: turn the camera side to the reported push direction
            self._turn_pending = False
            if self._push_scene is not None:
                self._turn_to_push()
        # the controller slows the approach to what the robot knows: the cube and obstacles its perception reported;
        # the hand turns its camera side to the reported push direction (cube -> target)
        self.controller.set_target(d, a, objects=self._scene_objects, scene=self._push_scene,
                                   obstacles=self._obstacle_objects)
        # physics steps; measure the interaction on the way (StepPhysics)
        qd, dt, ca = self._qd_buf, c.physics_dt, ids.cube_qpos
        qd[0] = d.qvel[ids.arm_dof]
        cube_xy0, tcp0 = d.qpos[ca:ca + 2].copy(), self._prev_tcp
        alpha = dt / FORCE_FILTER_TAU
        rest_z = c.cube_size / 2.0
        f_peak, touched, hit, tilt, lift = 0.0, False, False, 0.0, 0.0
        for k in range(c.n_substeps):
            self.controller.apply(d, k)
            mujoco.mj_step(m, d)
            qd[k + 1] = d.qvel[ids.arm_dof]
            f, h = self._physics_contacts()
            hit |= h
            touched |= f > 0.0
            self._force_filt += alpha * (f - self._force_filt)
            f_peak = max(f_peak, self._force_filt)
            if k % 5 == 4:                     # every 10 ms
                tilt = max(tilt, _tilt_of_quat(d.qpos[ca + 3:ca + 7]))
                lift = max(lift, float(d.qpos[ca + 2]) - rest_z)
        self._steps += 1

        unstable = not bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)))
        tcp = self._tcp() if not unstable else self._prev_tcp.copy()
        cube_pos, _ = self._cube_state()
        out_of_area = bool(unstable or not (c.cube_xy_fail_low[0] <= cube_pos[0] <= c.cube_xy_fail_high[0]
                                            and c.cube_xy_fail_low[1] <= cube_pos[1] <= c.cube_xy_fail_high[1]
                                            and c.cube_z_fail_low <= cube_pos[2] <= c.cube_z_fail_high))
        failed = out_of_area
        v_cube = (cube_pos[:2] - cube_xy0) / c.control_dt
        v_tcp = (tcp[:2] - tcp0[:2]) / c.control_dt
        speed = float(np.linalg.norm(v_cube))
        runaway = max(0.0, speed - max(0.0, float(v_tcp @ v_cube) / speed)) if speed > 1e-9 else 0.0
        qdd = np.diff(qd, axis=0) / dt / QDD_LIMIT
        physics = StepPhysics(
            tcp_vel=tuple(((tcp - self._prev_tcp) / c.control_dt).tolist()), contact_force=f_peak,
            in_contact=touched, recontact=bool(touched and not self._was_in_contact and self._had_contact),
            joint_acc=float(np.sqrt(np.mean(np.square(qdd)))) if not unstable else 0.0,
            cube_speed=speed if not unstable else 0.0, cube_runaway=runaway if not unstable else 0.0,
            cube_tilt=tilt, cube_lift=max(lift, 0.0), obstacle_contact=hit)
        self._was_in_contact = touched
        self._had_contact |= touched
        if unstable:
            reward, terms = R_FAILURE, {"failure": R_FAILURE}
            dist, success = float("nan"), False
        else:
            reward, terms = compute_reward(tcp, cube_pos, self._target_xy, a, c.success_radius, failed,
                                           prev_action=self._prev_action, physics=physics, cube_size=c.cube_size,
                                           v_max=c.max_step * c.control_hz)
            dist = float(np.linalg.norm(cube_pos[:2] - self._target_xy))
            success = bool(dist <= c.success_radius and not failed)
        terminated = failed
        truncated = bool(not terminated and self._steps >= c.max_episode_steps)
        self._prev_action = a.copy()
        y = float(self.controller.yaw_set)
        hand_yaw = self._hand_yaw() if not unstable else math.atan2(math.sin(y), math.cos(y))
        state = self._state(tcp, hand_yaw)
        frame = self._sensor_frame(scan=False) if not unstable else self._blank_frame()
        obs = {"state": state, **frame}
        self._prev_tcp = tcp
        if terminated or truncated:
            self._needs_reset = True
        top_contact, _ = self._contacts(cube_pos) if not unstable else (False, False)
        self._diagnostics = {
            "is_success": success, "distance_to_target": dist,
            "tcp_to_cube": float(np.linalg.norm(tcp - cube_pos)) if not unstable else float("nan"),
            "cube_pos": cube_pos.tolist(), "cube_yaw": _yaw_of_quat(self._cube_state()[1]) if not unstable else 0.0,
            "hand_yaw": hand_yaw, "facing_error": _facing_error(tcp, cube_pos, hand_yaw) if not unstable else 0.0,
            "failure": failed, "unstable": unstable, "invalid_action": invalid, "top_contact": top_contact,
            "obstacle_contact": physics.obstacle_contact, "physics": asdict(physics), "reward_terms": terms,
            "step": self._steps, "task": dict(self._episode)}
        info = {"is_success": success, "invalid_action": invalid}
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ rendering
    def set_view(self, camera: str | None = None, wrist_inset: bool | None = None) -> None:
        """Choose the rendered view: ``camera`` ``"scene"`` (standard scene view) or ``"wrist"`` (the robot's
        hand-in-eye camera); ``wrist_inset`` shows the hand-in-eye image as a picture-in-picture in the scene view.
        Takes effect at the next frame, also in an open live viewer."""
        if camera is not None:
            if camera not in CAMERAS:
                raise ValueError(f"camera must be one of {CAMERAS}, got {camera!r}")
            self.camera = camera
        if wrist_inset is not None:
            self.wrist_inset = bool(wrist_inset)
        if self._viewer is not None:
            self._viewer.set_view(self.camera == "wrist", self.wrist_inset)

    def _key(self, keycode: int) -> None:
        """Live viewer keys: F9 switches scene / hand-in-eye view, F10 toggles the hand-in-eye inset."""
        if keycode == KEY_SWITCH_VIEW:
            self.set_view(camera="scene" if self.camera == "wrist" else "wrist")
        elif keycode == KEY_TOGGLE_INSET:
            self.set_view(wrist_inset=not self.wrist_inset)

    def _wrist_image(self, height: int, width: int) -> np.ndarray:
        """An off-screen image (height, width, 3) of the hand-in-eye camera (for the inset)."""
        if self._inset_renderer is None or (self._inset_renderer.height, self._inset_renderer.width) != (height, width):
            if self._inset_renderer is not None:
                self._inset_renderer.close()
            self._inset_renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._inset_renderer.update_scene(self.data, camera=self.ids.wrist_camera)
        return self._inset_renderer.render()

    def render(self):
        """``rgb_array``: the current view as an (H, W, 3) uint8 image; ``human``: update the live viewer."""
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                h, w = self._render_size
                self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            cam = self.ids.wrist_camera if self.camera == "wrist" else self.ids.scene_camera
            self._renderer.update_scene(self.data, camera=cam)
            frame = self._renderer.render()
            if self.wrist_inset and self.camera == "scene":
                h, w = self._render_size
                ih, iw = h // 3, w // 3
                frame = frame.copy()
                frame[6:ih + 10, w - iw - 10:w - 6] = 255                    # white frame around the inset
                frame[8:ih + 8, w - iw - 8:w - 8] = self._wrist_image(ih, iw)
            return frame
        if self.render_mode == "human":
            from .viewer import HumanViewer

            if self._viewer is None:
                self._viewer = HumanViewer(self.model, self.data, fps=self.cfg.control_hz,
                                           wrist_camera=self.ids.wrist_camera, inset_fn=self._wrist_image,
                                           key_fn=self._key)
                self._viewer.set_view(self.camera == "wrist", self.wrist_inset)
            self._viewer.sync()
        return None

    def close(self) -> None:
        """Release the renderers and close the live viewer."""
        if self._sensor is not None:
            self._sensor.close()
            self._sensor = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._inset_renderer is not None:
            self._inset_renderer.close()
            self._inset_renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

"""Configuration dataclasses and YAML loading.

* :class:`EnvConfig` - the push task. **Its defaults are the standard task**. The ``env:`` section of a
  training config may override fields for *training* (e.g. a curriculum); evaluation always uses the
  defaults.
* :class:`PPOConfig`, :class:`SACConfig` - your hyper-parameters (``configs/ppo.yaml``, ``configs/sac.yaml``).

Unknown keys are an error, so a typo in a YAML file does not silently fall back to a default.

The dataclass defaults of :class:`PPOConfig` / :class:`SACConfig` are only fallbacks for keys missing in a YAML
file; the tuned values of the reference runs are those in ``configs/*.yaml`` (e.g. ``init_log_std`` and, for SAC,
``total_steps``, ``gamma`` and ``normalize_observations`` differ).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


#: obstacle slots of the environment (fixed: the observation has one entry per slot)
MAX_OBSTACLES = 3
#: geometry of the closed Panda fingers / hand relative to the TCP (collision meshes of panda.xml) [m]
FINGERTIP_BELOW_TCP = 0.0098
HAND_ABOVE_TCP = 0.038


class ConfigError(ValueError):
    """A configuration file or dictionary is invalid."""


def _from_dict(cls, data: dict[str, Any] | None, where: str):
    """Build and validate the dataclass ``cls`` from ``data``; unknown keys raise :class:`ConfigError` naming
    ``where`` (the file or section)."""
    data = dict(data or {})
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; valid keys: {sorted(names)}")
    out = cls(**data)
    if hasattr(out, "validate"):
        out.validate()
    return out


def _resolve_device(device):
    """The configured PyTorch device, or ``"cpu"`` if this machine does not have it (:mod:`panda_rl.device`; imported
    only when a training config is created, so the environment's worker processes do not load PyTorch)."""
    from .device import resolve_device

    return resolve_device(device)


def _tuple(x) -> tuple:
    """A YAML list (or any sequence) as a tuple of floats."""
    return tuple(float(v) for v in x)


@dataclass
class EnvConfig:
    """The push task (units: metres, seconds, radians, kilograms; frame: robot base = world, z up, table at z = 0)."""

    # timing
    physics_dt: float = 0.002            # MuJoCo time step [s]
    control_hz: float = 20.0             # policy / controller rate [Hz]  -> 25 physics steps per action
    max_episode_steps: int = 200         # horizon [control steps] = 10 s; reaching it is a truncation
    # action -> Cartesian TCP velocity command
    max_step: float = 0.015              # set-point displacement per control step at full speed |a_i| = 1 [m]
    #                                      (speed v_max = max_step * control_hz = 0.3 m/s; also bounds the norm)
    max_accel: float = 2.0               # bound of the set-point acceleration [m/s^2]; below the cube's friction
    #                                      deceleration mu*g (>= 3.9 m/s^2), so a pushed cube stops with the fingers
    contact_speed: float = 0.12          # gradual approach: TCP speed towards the cube / an obstacle at contact [m/s],
    slowdown_distance: float = 0.10      # ... rising linearly to the full speed at this gap [m]
    max_lead: float = 0.005              # set-point at most this far ahead of the measured TCP [m] (anti wind-up:
    #                                      bounds the force of a blocked robot; free-motion tracking error ~0.1 mm)
    # TCP set-point box [m]. The height band 0.025..0.045 m is the SIDEWAYS-PUSHING constraint: the fingertips
    # (0.0098 m below the TCP) stay 1.5..3.5 cm above the table, always below the cube top (cube_size), and the
    # hand (0.038 m above the TCP) always above it, so the cube can only be nudged by the fingers from the side.
    tcp_low: tuple = (0.30, -0.32, 0.025)
    tcp_high: tuple = (0.75, 0.32, 0.045)
    tcp_max_radius: float = 0.76         # and at most this far from the base z axis (reach of the arm) [m]
    # initial state distribution. The start TCP is already at pushing height, at a random direction around the cube
    # (inside the TCP box): sometimes on the side it has to push from, sometimes where it has to go around the cube.
    tcp_start_radius: tuple = (0.09, 0.15)      # horizontal distance of the start TCP from the cube centre [m]
    tcp_start_z: tuple = (0.03, 0.04)           # start TCP height [m]
    cube_size: float = 0.05              # cube edge length [m]
    cube_xy_low: tuple = (0.45, -0.15)
    cube_xy_high: tuple = (0.62, 0.15)
    cube_yaw_range: float = 0.7853981633974483   # yaw ~ U(-r, r) [rad]
    target_xy_low: tuple = (0.40, -0.20)
    target_xy_high: tuple = (0.68, 0.20)
    target_min_dist: float = 0.10        # cube-to-target distance at reset [m]
    target_max_dist: float = 0.25
    cube_mass_range: tuple = (0.16, 0.24)        # [kg], uniform per episode
    cube_friction_range: tuple = (0.4, 0.6)      # sliding friction coefficient, uniform per episode
    # obstacles: immovable boxes at random positions, re-drawn every episode
    obstacle_count_range: tuple = (1, 3)         # number per episode ~ uniform integer in [min, max]; max <= 3
    obstacle_half_size: tuple = (0.03, 0.03, 0.025)   # box half extents [m] (top at 5 cm: below the hand)
    obstacle_xy_low: tuple = (0.32, -0.28)       # region of the obstacle centres (on the table, within reach)
    obstacle_xy_high: tuple = (0.72, 0.28)
    obstacle_clearance: float = 0.06     # free gap [m] (> the closed fingers' width) between an obstacle's footprint
    #                                      circle and the cube, the target region, the cube->target corridor, the
    #                                      start position of the fingers and the other obstacles
    obstacle_base_clearance: float = 0.25        # obstacle centres at least this far from the robot base axis [m]
    # task outcome
    success_radius: float = 0.05         # |cube_xy - target_xy| <= this [m]
    cube_xy_fail_low: tuple = (0.20, -0.45)      # cube centre outside this box -> failure (terminated)
    cube_xy_fail_high: tuple = (0.90, 0.45)
    cube_z_fail_low: float = -0.02
    cube_z_fail_high: float = 0.15
    # wrist camera (the hand-in-eye RGB-D camera "wrist_camera" of panda.xml): the only source of information about
    # the cube, the target and the obstacles
    camera_width: int = 160              # image size [pixels]
    camera_height: int = 160
    depth_noise: tuple = (0.001, 0.004)  # depth noise std = a + b * z^2 [m] (z = depth [m]): 1 mm at 0.1 m,
    #                                      2.2 mm at 0.55 m
    depth_dropout: float = 0.005         # fraction of depth pixels without a measurement (reported as 0)
    rgb_noise: float = 2.0               # std of the colour noise [0..255]
    # scan: every episode starts with the arm in the scan pose, where the wrist camera sees the whole workspace;
    # after the scan image the arm moves (scripted) above the start position and down to it
    scan_tcp: tuple = (0.54, 0.10, 0.54)          # TCP position of the scan pose (hand pointing down) [m]
    transfer_height: float = 0.15                 # TCP height above the start position before the descent [m]
    transfer_time: tuple = (0.8, 0.5)             # scan pose -> above the start -> start position [s]

    def validate(self) -> None:
        """Normalise sequences to tuples and check consistency (raises :class:`ConfigError`); among others, the TCP
        height band must keep the fingertips below and the hand above the cube top."""
        for name in ("tcp_low", "tcp_high", "tcp_start_radius", "tcp_start_z", "cube_xy_low", "cube_xy_high",
                     "target_xy_low", "target_xy_high", "cube_mass_range", "cube_friction_range",
                     "cube_xy_fail_low", "cube_xy_fail_high", "obstacle_count_range", "obstacle_half_size",
                     "obstacle_xy_low", "obstacle_xy_high", "depth_noise", "scan_tcp", "transfer_time"):
            setattr(self, name, _tuple(getattr(self, name)))
        n_sub = self.physics_dt * self.control_hz
        if self.physics_dt <= 0 or self.control_hz <= 0 or abs(round(1.0 / n_sub) - 1.0 / n_sub) > 1e-6:
            raise ConfigError("1 / (physics_dt * control_hz) must be a positive integer")
        if self.max_episode_steps < 1:
            raise ConfigError("max_episode_steps must be >= 1")
        if self.max_step <= 0.0 or self.max_lead <= 0.0:
            raise ConfigError("max_step and max_lead must be > 0")
        if self.max_accel <= 0.0:
            raise ConfigError("max_accel must be > 0")
        if not 0.0 < self.contact_speed <= self.max_step * self.control_hz or self.slowdown_distance <= 0.0:
            raise ConfigError("need 0 < contact_speed <= max_step * control_hz and slowdown_distance > 0")
        for lo, hi, n in ((self.tcp_low, self.tcp_high, 3), (self.cube_xy_low, self.cube_xy_high, 2),
                          (self.target_xy_low, self.target_xy_high, 2)):
            if len(lo) != n or len(hi) != n or any(a > b for a, b in zip(lo, hi)):
                raise ConfigError(f"invalid box {lo} .. {hi}")
        if not 0 < self.target_min_dist <= self.target_max_dist:
            raise ConfigError("need 0 < target_min_dist <= target_max_dist")
        lo, hi = self.obstacle_count_range if len(self.obstacle_count_range) == 2 else (-1, -1)
        if not (int(lo) == lo and int(hi) == hi and 0 <= lo <= hi <= MAX_OBSTACLES):
            raise ConfigError(f"obstacle_count_range must be two integers 0 <= min <= max <= {MAX_OBSTACLES}")
        self.obstacle_count_range = (int(lo), int(hi))
        if len(self.obstacle_half_size) != 3 or min(self.obstacle_half_size) <= 0:
            raise ConfigError("obstacle_half_size must be three positive half extents")
        if len(self.obstacle_xy_low) != 2 or len(self.obstacle_xy_high) != 2 or \
                any(a > b for a, b in zip(self.obstacle_xy_low, self.obstacle_xy_high)):
            raise ConfigError(f"invalid box {self.obstacle_xy_low} .. {self.obstacle_xy_high}")
        if self.obstacle_clearance < 0 or self.obstacle_base_clearance < 0:
            raise ConfigError("obstacle clearances must be >= 0")
        fingertip_top = self.tcp_high[2] - FINGERTIP_BELOW_TCP
        hand_bottom = self.tcp_low[2] + HAND_ABOVE_TCP
        if not (fingertip_top < self.cube_size < hand_bottom):
            raise ConfigError(f"TCP height band {self.tcp_low[2]}..{self.tcp_high[2]} m does not keep the fingertips "
                              f"({fingertip_top:.3f} m at most) below and the hand ({hand_bottom:.3f} m at least) "
                              f"above the cube top ({self.cube_size} m): the cube could be pushed from above")
        if len(self.tcp_start_z) != 2 or not self.tcp_low[2] <= self.tcp_start_z[0] <= self.tcp_start_z[1] <= \
                self.tcp_high[2]:
            raise ConfigError("tcp_start_z must be a range inside the TCP height band")
        min_start = self.cube_size / 2 ** 0.5 + 0.03     # cube half diagonal + the closed fingers' footprint
        if len(self.tcp_start_radius) != 2 or not min_start <= self.tcp_start_radius[0] <= self.tcp_start_radius[1]:
            raise ConfigError(f"tcp_start_radius must be a range starting at >= {min_start:.3f} m (clear of the cube)")
        if int(self.camera_width) != self.camera_width or int(self.camera_height) != self.camera_height or \
                min(self.camera_width, self.camera_height) < 32:
            raise ConfigError("camera_width and camera_height must be integers >= 32")
        self.camera_width, self.camera_height = int(self.camera_width), int(self.camera_height)
        if len(self.depth_noise) != 2 or min(self.depth_noise) < 0 or not 0.0 <= self.depth_dropout < 0.5 \
                or self.rgb_noise < 0:
            raise ConfigError("depth_noise must be two values >= 0, 0 <= depth_dropout < 0.5 and rgb_noise >= 0")
        if len(self.scan_tcp) != 3 or self.scan_tcp[2] <= self.transfer_height:
            raise ConfigError("scan_tcp must be a TCP position (x, y, z) above transfer_height")
        if not self.tcp_high[2] < self.transfer_height or len(self.transfer_time) != 2 or min(self.transfer_time) <= 0:
            raise ConfigError("transfer_height must lie above the TCP box and transfer_time be two durations > 0")

    @property
    def control_dt(self) -> float:
        """Control period [s]."""
        return 1.0 / self.control_hz

    @property
    def n_substeps(self) -> int:
        """Physics steps per control step."""
        return int(round(1.0 / (self.physics_dt * self.control_hz)))

    def to_dict(self) -> dict:
        """JSON/YAML-friendly dict (tuples as lists)."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict | None, where: str = "env") -> "EnvConfig":
        """Validated config from a dict of overrides of the defaults."""
        return _from_dict(cls, data, where)


@dataclass
class PPOConfig:
    """PPO hyper-parameters (``configs/ppo.yaml``)."""

    seed: int = 0
    total_steps: int = 2_000_000         # environment steps summed over all parallel environments
    num_envs: int = 8
    vec_env: str = "subproc"             # "sync" (one process) | "subproc" (one process per environment)
    rollout_steps: int = 256             # steps per environment per rollout -> batch = num_envs * rollout_steps
    update_epochs: int = 10
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    clip_value_loss: bool = False
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.03       # stop the update early once approx_kl > 1.5 * target_kl (None: never)
    normalize_advantages: bool = True
    normalize_observations: bool = True
    hidden_sizes: tuple = (256, 256)
    activation: str = "tanh"             # "tanh" | "relu" | "elu"
    init_log_std: float = -0.5
    eval_every: int = 100_000            # environment steps between evaluations
    eval_episodes: int = 20
    save_every: int = 500_000
    device: str = "cuda"                 # PyTorch device; "cpu" on a machine without a GPU (panda_rl.device)
    env: dict = field(default_factory=dict)   # EnvConfig overrides for TRAINING only

    def __post_init__(self) -> None:
        self.device = _resolve_device(self.device)

    def validate(self) -> None:
        """Check the values and the training ``env`` overrides (raises :class:`ConfigError`)."""
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        if self.vec_env not in ("sync", "subproc"):
            raise ConfigError("vec_env must be 'sync' or 'subproc'")
        if self.activation not in ("tanh", "relu", "elu"):
            raise ConfigError("activation must be tanh, relu or elu")
        batch = self.num_envs * self.rollout_steps
        if self.minibatch_size < 1 or batch % self.minibatch_size:
            raise ConfigError(f"minibatch_size must divide num_envs * rollout_steps = {batch}")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and self.clip_coef > 0):
            raise ConfigError("invalid gamma / gae_lambda / clip_coef")
        EnvConfig.from_dict(self.env, "ppo.env")

    def to_dict(self) -> dict:
        """JSON/YAML-friendly dict (``hidden_sizes`` as a list)."""
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, data: dict | None, where: str = "ppo") -> "PPOConfig":
        """Validated config from a dict (e.g. a loaded YAML file)."""
        return _from_dict(cls, data, where)


@dataclass
class SACConfig:
    """SAC hyper-parameters (``configs/sac.yaml``)."""

    seed: int = 0
    total_steps: int = 300_000           # environment steps summed over all parallel environments
    num_envs: int = 1
    vec_env: str = "sync"
    buffer_size: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 5_000         # uniformly random actions before this many steps; no updates before
    updates_per_step: float = 1.0        # gradient updates per environment step (summed over environments)
    gamma: float = 0.99
    tau: float = 0.005                   # Polyak coefficient of the target networks
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 3e-4
    init_alpha: float = 0.1
    autotune_alpha: bool = True
    target_entropy: float | None = None  # None: -act_dim
    actor_update_interval: int = 1       # delayed actor / temperature updates (every k critic updates)
    target_update_interval: int = 1
    normalize_observations: bool = False
    hidden_sizes: tuple = (256, 256)
    activation: str = "relu"
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    max_grad_norm: float | None = None
    eval_every: int = 20_000
    eval_episodes: int = 20
    save_every: int = 100_000
    device: str = "cuda"                 # PyTorch device; "cpu" on a machine without a GPU (panda_rl.device)
    env: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.device = _resolve_device(self.device)

    def validate(self) -> None:
        """Check the values and the training ``env`` overrides (raises :class:`ConfigError`)."""
        self.hidden_sizes = tuple(int(h) for h in self.hidden_sizes)
        if self.vec_env not in ("sync", "subproc"):
            raise ConfigError("vec_env must be 'sync' or 'subproc'")
        if self.activation not in ("tanh", "relu", "elu"):
            raise ConfigError("activation must be tanh, relu or elu")
        if not (0 < self.tau <= 1 and 0 < self.gamma <= 1):
            raise ConfigError("invalid tau / gamma")
        if self.log_std_min >= self.log_std_max:
            raise ConfigError("log_std_min must be < log_std_max")
        if self.batch_size < 1 or self.buffer_size < self.batch_size:
            raise ConfigError("need 1 <= batch_size <= buffer_size")
        EnvConfig.from_dict(self.env, "sac.env")

    def to_dict(self) -> dict:
        """JSON/YAML-friendly dict (``hidden_sizes`` as a list)."""
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_dict(cls, data: dict | None, where: str = "sac") -> "SACConfig":
        """Validated config from a dict (e.g. a loaded YAML file)."""
        return _from_dict(cls, data, where)


ALGO_CONFIGS = {"ppo": PPOConfig, "sac": SACConfig}


def load_yaml(path: str | Path) -> dict:
    """Read a YAML file whose top level is a mapping (an empty file gives ``{}``)."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping")
    return data


def load_algo_config(algo: str, path: str | Path | None = None, overrides: dict | None = None):
    """Load ``configs/<algo>.yaml`` (or ``path``) into a :class:`PPOConfig` / :class:`SACConfig`."""
    from .paths import CONFIG_DIR

    if algo not in ALGO_CONFIGS:
        raise ConfigError(f"unknown algorithm {algo!r}; use one of {sorted(ALGO_CONFIGS)}")
    data = load_yaml(path or CONFIG_DIR / f"{algo}.yaml")
    data.update(overrides or {})
    return ALGO_CONFIGS[algo].from_dict(data, str(path or f"configs/{algo}.yaml"))

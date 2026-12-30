"""Interfaces of the perception (provided): what the robot measures, what the perception reports, and what the
robot knows in advance about the objects it looks for.

A **frame** is the camera part of an environment observation (a dict):

* ``rgb`` (H, W, 3) uint8 - colour image of the wrist camera;
* ``depth`` (H, W) float32 - distance along the optical axis [m]; 0 where the sensor has no measurement;
* ``camera_pose`` (4, 4) - camera -> robot base transform ``[[R, t], [0, 1]]`` of this frame (OpenCV optical
  frame: x right, y down, z forward = viewing direction), from the arm's forward kinematics;
* ``camera_matrix`` (3, 3) - intrinsics ``K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``; pixel (row i, column j)
  has its centre at ``u = j + 0.5``, ``v = i + 0.5``;
* ``scan`` - 1 for the scan frame (taken in the scan pose at the start of the episode), 0 otherwise.

The **state** ``obs["state"]`` (10,) holds the measured TCP position, the TCP velocity, the previous action and the
measured hand yaw (:data:`STATE_LAYOUT`). All positions are in the robot base frame (z up, table surface at z = 0),
in metres; angles in radians.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import MAX_OBSTACLES, EnvConfig

_TASK = EnvConfig()

#: proprioceptive state ``obs["state"]``: name -> slice (robot base frame, metres / m/s)
STATE_LAYOUT: dict[str, slice] = {
    "tcp_pos": slice(0, 3),          # measured TCP position (forward kinematics of the joint encoders)
    "tcp_vel": slice(3, 6),          # finite difference of tcp_pos over one control period
    "prev_action": slice(6, 9),      # the previous (clipped) action, zeros after reset
    "hand_yaw": slice(9, 10),        # measured hand yaw: direction of the hand's camera side in the table plane
    #                                  (panda_rl.footprint), in (-pi, pi]
}
STATE_DIM = 10

#: segmentation labels (``detection.segment``)
BACKGROUND, CUBE, TARGET, OBSTACLE = 0, 1, 2, 3

# scene knowledge
# What the robot knows about the objects before it looks (a description of the task, not where the objects are).
#: edge length of the cube [m]; it rests on the table, so its top face is at z = CUBE_SIZE
CUBE_SIZE: float = _TASK.cube_size
#: half extents of an obstacle box [m]; obstacles are aligned with the base frame axes, their top faces at
#: z = 2 * OBSTACLE_HALF_SIZE[2]; there are at most MAX_OBSTACLES of them
OBSTACLE_HALF_SIZE: tuple = _TASK.obstacle_half_size
#: radius of the target marker [m] (a flat disc on the table; the cube must end within this radius of its centre)
TARGET_RADIUS: float = _TASK.success_radius
#: nominal colours (RGB in [0, 1]) of the scene geometry. In the images the colours look brighter or darker with the
#: lighting, the target marker is semi-transparent (mixed with the table colour: it looks about (0.33, 0.69, 0.32))
#: and every pixel has noise. The robot is white and black.
CUBE_RGBA = (0.85, 0.15, 0.12, 1.0)          # red
TARGET_RGBA = (0.1, 0.8, 0.2, 0.55)          # green, semi-transparent
OBSTACLE_RGBA = (0.20, 0.32, 0.55, 1.0)      # blue
TABLE_RGBA = (0.62, 0.55, 0.47, 1.0)         # light brown
FLOOR_RGBA = (0.25, 0.27, 0.30, 1.0)         # dark grey


@dataclass
class SceneEstimate:
    """What the perception believes about the scene (robot base frame, metres, radians).

    ``cube_pos`` (3,) cube centre; ``cube_yaw`` yaw of the cube about z (the cube looks the same every 90 degrees, so
    any representative is fine); ``target_xy`` (2,) centre of the target marker; ``obstacles`` (k, 2) obstacle
    centres, ``0 <= k <= MAX_OBSTACLES``; ``cube_visible`` whether the cube was measured in the latest frame (False:
    the estimate is a prediction)."""

    cube_pos: np.ndarray
    cube_yaw: float
    target_xy: np.ndarray
    obstacles: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    cube_visible: bool = True

    def checked(self) -> "SceneEstimate":
        """A copy with float arrays of the documented shapes; raises ``ValueError`` if a value is missing, has the
        wrong shape or is not finite."""
        try:
            cube = np.asarray(self.cube_pos, dtype=float).reshape(3)
            target = np.asarray(self.target_xy, dtype=float).reshape(2)
            obst = np.asarray(self.obstacles if self.obstacles is not None else np.zeros((0, 2)), dtype=float)
            obst = obst.reshape(-1, 2)
            yaw = float(self.cube_yaw)
        except (TypeError, ValueError) as err:
            raise ValueError(f"invalid SceneEstimate: {err}") from err
        if len(obst) > MAX_OBSTACLES:
            raise ValueError(f"invalid SceneEstimate: {len(obst)} obstacles (at most {MAX_OBSTACLES})")
        if not (np.all(np.isfinite(cube)) and np.all(np.isfinite(target)) and np.all(np.isfinite(obst))
                and math.isfinite(yaw)):
            raise ValueError("invalid SceneEstimate: values must be finite")
        return SceneEstimate(cube, yaw, target, obst, bool(self.cube_visible))

    def to_dict(self) -> dict:
        """JSON-friendly dict (lists and floats)."""
        e = self.checked()
        return {"cube_pos": e.cube_pos.tolist(), "cube_yaw": e.cube_yaw, "target_xy": e.target_xy.tolist(),
                "obstacles": e.obstacles.tolist(), "cube_visible": e.cube_visible}

    @classmethod
    def from_dict(cls, d: dict) -> "SceneEstimate":
        """Inverse of :meth:`to_dict` (checked)."""
        return cls(d["cube_pos"], d["cube_yaw"], d["target_xy"], d.get("obstacles", ()), d.get("cube_visible", True)
                   ).checked()

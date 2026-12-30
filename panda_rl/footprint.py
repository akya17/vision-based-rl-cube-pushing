"""Footprints on the table (provided): the closed Panda fingers, boxes such as the cube or an obstacle, and the
push point behind the cube.

The hand always points straight down; its **yaw** (rotation about the vertical) is the direction of the hand's x
axis in the table plane, the side on which the wrist camera sits. The controller turns the hand so that this side
faces the cube the perception reports (the camera leads the push); the measured yaw is ``obs["state"]
[STATE_LAYOUT["hand_yaw"]]``.

The robot's controller uses :func:`footprint_gap` to slow down before contact (with the cube and obstacles *your
perception* reports) and not to turn the fingers into them; you may use it in your perception, e.g. to tell whether
the fingers are pushing the cube.
"""
from __future__ import annotations

import math

import numpy as np

#: half extents of the closed fingers' footprint around the TCP [m], in the hand's axes: along the camera side
#: (hand x, the direction of the hand yaw) and along the finger axis (hand y, the direction in which the fingers
#: close). The finger collision geometry of panda.xml spans about +-10.5 x +-26.7 mm, rounded up with a small margin.
#: Facing the cube, the fingers therefore push with their 54 mm wide side and reach 11.5 mm in front of the TCP.
PUSHER_HALF = (0.0115, 0.027)
#: hand yaw of the scan pose and of the start of every episode (the 'home' orientation of panda.xml: camera side
#: towards the robot's +y, fingers closing along x) [rad]
HAND_YAW_HOME = math.pi / 2.0
#: [m] push point behind the cube centre: slightly less than half the cube edge plus the depth of the fingers in front
#: of the TCP (0.025 + 0.0115), so that the reach term is largest when the fingers press against the cube
PUSH_OFFSET = 0.035


def pusher_support(u: np.ndarray, hand_yaw: float) -> float:
    """How far the fingers' footprint reaches from the TCP along the unit vector ``u`` (table plane) at the hand
    yaw ``hand_yaw``."""
    c, s = math.cos(hand_yaw), math.sin(hand_yaw)
    return PUSHER_HALF[0] * abs(u[0] * c + u[1] * s) + PUSHER_HALF[1] * abs(-u[0] * s + u[1] * c)


def footprint_gap(p_xy: np.ndarray, hand_yaw: float, center_xy: np.ndarray, half_xy,
                  yaw: float = 0.0) -> tuple[float, np.ndarray]:
    """Gap between the closed fingers (TCP at ``p_xy``, hand yaw ``hand_yaw``) and a box footprint (centre, half
    extents, yaw) along the line between their centres, and the unit vector from the fingers towards the box. The
    support of each rectangle along that line is subtracted from the centre distance (exact for face-to-face
    approaches); a negative gap means the footprints overlap."""
    d = np.asarray(center_xy, dtype=float) - np.asarray(p_xy, dtype=float)
    n = float(np.linalg.norm(d))
    u = d / n if n > 1e-9 else np.array([1.0, 0.0])
    c, s = math.cos(yaw), math.sin(yaw)
    box = half_xy[0] * abs(u[0] * c + u[1] * s) + half_xy[1] * abs(-u[0] * s + u[1] * c)
    return n - box - pusher_support(u, hand_yaw), u


def push_point(cube_pos: np.ndarray, target_xy: np.ndarray) -> np.ndarray:
    """Where the fingers push from: ``PUSH_OFFSET`` behind the cube centre on the side facing away from the target
    (at the cube centre height). Towards the cube centre when the cube is within 2 cm of the target."""
    cube_pos = np.asarray(cube_pos, dtype=float)
    d = np.asarray(target_xy, dtype=float) - cube_pos[:2]
    u = d / max(float(np.linalg.norm(d)), 0.02)
    return np.array([cube_pos[0] - PUSH_OFFSET * u[0], cube_pos[1] - PUSH_OFFSET * u[1], cube_pos[2]])

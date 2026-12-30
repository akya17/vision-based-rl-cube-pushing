"""Pinhole camera geometry.

Conventions (see :mod:`panda_rl.perception.types`): the camera frame is the OpenCV optical frame (x right, y down,
z forward along the viewing direction); pixel (row ``i``, column ``j``) has its centre at ``u = j + 0.5``,
``v = i + 0.5``; ``depth`` is the distance along the optical axis (the camera frame's z), 0 where there is no
measurement; ``camera_pose`` is the 4x4 camera -> base transform of the frame.
"""
from __future__ import annotations

import numpy as np


def backproject(depth: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    """3-D points in the camera frame for every pixel of a depth image.

    Args:
        depth: (H, W) distances along the optical axis [m]; 0 or a non-finite value means "no measurement".
        camera_matrix: (3, 3) intrinsics ``[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]``.

    Returns:
        (H, W, 3) float64 array: for pixel (i, j) with ``z = depth[i, j]``, the point
        ``((u - cx) z / fx, (v - cy) z / fy, z)`` with ``u = j + 0.5``, ``v = i + 0.5``;
        all three coordinates NaN for pixels without a measurement.
    """
    z = np.array(depth, dtype=np.float64)          # a copy: the input must not change
    z[~np.isfinite(z) | (z <= 0.0)] = np.nan       # NaN spreads to x and y below
    K = np.asarray(camera_matrix, dtype=np.float64)
    h, w = z.shape
    u = np.arange(w) + 0.5                         # (W,) broadcasts over the rows
    v = (np.arange(h) + 0.5)[:, None]              # (H, 1) broadcasts over the columns
    return np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=-1)


def camera_to_base(points: np.ndarray, camera_pose: np.ndarray) -> np.ndarray:
    """Transform points from the camera frame to the robot base frame.

    Args:
        points: (..., 3) points in the camera frame (NaN entries stay NaN).
        camera_pose: (4, 4) camera -> base transform ``[[R, t], [0, 0, 0, 1]]``.

    Returns:
        (..., 3) float64 points in the base frame: ``R p + t``.
    """
    T = np.asarray(camera_pose, dtype=np.float64)
    return np.asarray(points, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def project(points: np.ndarray, camera_pose: np.ndarray, camera_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project base-frame points into the image (the inverse of :func:`backproject` + :func:`camera_to_base`).

    Args:
        points: (..., 3) points in the base frame.
        camera_pose: (4, 4) camera -> base transform.
        camera_matrix: (3, 3) intrinsics.

    Returns:
        ``(uv, z)``: (..., 2) pixel coordinates ``(u, v)`` (continuous; pixel (i, j) covers
        ``j <= u < j + 1``, ``i <= v < i + 1``) and (...,) depths along the optical axis. Points with ``z <= 0``
        are behind the camera; their ``uv`` is meaningless.
    """
    T = np.asarray(camera_pose, dtype=np.float64)
    K = np.asarray(camera_matrix, dtype=np.float64)
    p = (np.asarray(points, dtype=np.float64) - T[:3, 3]) @ T[:3, :3]     # R^T (p - t), row vectors
    z = p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):                  # z = 0: meaningless uv, no warning
        uv = np.stack([K[0, 0] * p[..., 0] / z + K[0, 2], K[1, 1] * p[..., 1] / z + K[1, 2]], axis=-1)
    return uv, z


def frame_points(frame: dict) -> np.ndarray:
    """(H, W, 3) base-frame points of every pixel of a frame (NaN where there is no depth measurement)."""
    return camera_to_base(backproject(frame["depth"], frame["camera_matrix"]), frame["camera_pose"])

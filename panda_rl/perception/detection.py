"""Finding the cube, the target marker and the obstacles in an RGB-D frame.

The objects are told apart by their colour (:mod:`panda_rl.perception.types`: a red cube, a green semi-transparent
target disc on the table, blue obstacle boxes; table light brown, robot white and black) and localised with the
depth image (:mod:`panda_rl.perception.geometry`). Top faces are found by their height above the table: the cube's
top face is at ``z = CUBE_SIZE``, an obstacle's at ``z = 2 * OBSTACLE_HALF_SIZE[2]``, the target marker lies on the
table (``z ~ 0``).
"""
from __future__ import annotations

import math

import numpy as np

from ..config import MAX_OBSTACLES
from .geometry import frame_points
from .types import BACKGROUND, CUBE, CUBE_SIZE, OBSTACLE, OBSTACLE_HALF_SIZE, TARGET, SceneEstimate

#: points within this distance [m] of a face's height count as that face
HEIGHT_TOLERANCE = 0.008
#: fewest points of a face that make a measurement
MIN_POINTS = 12
#: estimate returned when an object is not found at all (the middle of the workspace)
FALLBACK_XY = (0.535, 0.0)
#: smallest difference between the strongest and the weakest colour channel [0..1] of a coloured pixel
MIN_CHROMA = 0.05
#: label -> (lowest hue, highest hue [deg], lowest saturation); the table has hues of 10-60 deg at saturations < 0.35
_COLOURS = {CUBE: (-20.0, 20.0, 0.4), TARGET: (90.0, 165.0, 0.2), OBSTACLE: (195.0, 250.0, 0.25)}


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Hue, saturation and value of an (..., 3) uint8 RGB image.

    Returns:
        (..., 3) float64: hue in degrees [0, 360) (0 for grey pixels), saturation and value in [0, 1]
        (``value = max(r, g, b)``, ``saturation = (max - min) / max``, 0 for black pixels).
    """
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    value = c.max(axis=-1)
    chroma = value - c.min(axis=-1)
    d = np.where(chroma > 0.0, chroma, 1.0)        # no division by zero for grey pixels
    sector = np.where(value == r, ((g - b) / d) % 6.0, np.where(value == g, (b - r) / d + 2.0, (r - g) / d + 4.0))
    hue = np.where(chroma > 0.0, 60.0 * sector, 0.0) % 360.0
    saturation = chroma / np.where(value > 0.0, value, 1.0)
    return np.stack([hue, saturation, value], axis=-1)


def segment(rgb: np.ndarray) -> np.ndarray:
    """Label every pixel of an (H, W, 3) uint8 image by its colour.

    Returns:
        (H, W) uint8 labels: ``CUBE`` (red), ``TARGET`` (green), ``OBSTACLE`` (blue) or ``BACKGROUND`` (table,
        floor, robot). Shaded faces of the cube and the obstacles are darker but keep their hue; the target marker
        is a semi-transparent green over the table.
    """
    hsv = rgb_to_hsv(rgb)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # value * saturation = max - min: on almost black pixels the colour noise alone gives a high saturation
    coloured = value * saturation >= MIN_CHROMA
    labels = np.full(hue.shape, BACKGROUND, dtype=np.uint8)
    for label, (low, high, min_saturation) in _COLOURS.items():
        in_range = (hue - low) % 360.0 <= high - low           # modulo: the red range contains 0 degrees
        labels[coloured & in_range & (saturation >= min_saturation)] = label
    return labels


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Connected regions of a boolean image (4-connectivity: pixels that share an edge).

    Returns:
        ``(labels, n)``: (H, W) int32 with 0 outside ``mask`` and ``1..n`` for the ``n`` regions (numbered in the
        order of their first pixel in row-major order), and ``n``.
    """
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape
    # one row / column of zeros around the image: neighbours never leave the array
    todo = np.zeros((h + 2, w + 2), dtype=bool)
    todo[1:-1, 1:-1] = mask
    stride = w + 2
    open_pixels = todo.ravel().tolist()            # plain lists: much faster than arrays for single elements
    labels = np.zeros((h + 2) * stride, dtype=np.int32)
    n = 0
    for seed in np.flatnonzero(todo).tolist():     # row-major order
        if not open_pixels[seed]:
            continue
        n += 1
        open_pixels[seed] = False
        region = [seed]
        for p in region:                           # grows while it is processed
            for q in (p - stride, p - 1, p + 1, p + stride):
                if open_pixels[q]:
                    open_pixels[q] = False
                    region.append(q)
        labels[region] = n
    return labels.reshape(h + 2, stride)[1:-1, 1:-1].copy(), n


def face_points(points: np.ndarray, mask: np.ndarray, height: float, tol: float = HEIGHT_TOLERANCE) -> np.ndarray:
    """The (n, 3) points of ``mask`` (H, W) that have a measurement and lie within ``tol`` of the height ``height``
    (``points`` (H, W, 3) in the base frame)."""
    p = np.asarray(points)[np.asarray(mask, dtype=bool)]
    p = p[np.isfinite(p).all(axis=1)]
    return p[np.abs(p[:, 2] - height) <= tol]


def yaw_from_points(xy: np.ndarray) -> float:
    """Yaw of a square from points that fill it (its top face): the angle of the square's sides about z, in
    ``(-pi/4, pi/4]`` (a square looks the same every 90 degrees).

    Hint: relative to the centroid, the 4-fold symmetric moment ``sum((dx + i dy)^4)`` of a filled square points
    towards its corners."""
    d = np.asarray(xy, dtype=np.float64)[:, :2]
    d = d - d.mean(axis=0)
    moment = np.sum((d[:, 0] + 1j * d[:, 1]) ** 4)
    # the corners are at yaw + 45 degrees, so the phase of the moment is 4 yaw + 180 degrees
    yaw = math.atan2(-moment.imag, -moment.real) / 4.0
    return yaw if yaw > -math.pi / 4.0 else math.pi / 4.0


def cube_pose_from_points(points: np.ndarray, cube_size: float = CUBE_SIZE) -> tuple[np.ndarray, float]:
    """Cube centre (3,) and yaw from the points of its completely visible top face ((n, 3), base frame).

    The centre lies ``cube_size / 2`` below the top face."""
    centre = np.asarray(points, dtype=np.float64).mean(axis=0)
    centre[2] -= cube_size / 2.0
    return centre, yaw_from_points(points[:, :2])


def target_from_points(points: np.ndarray) -> np.ndarray:
    """Centre (2,) of the target marker from the (n, 3) points of the marker on the table."""
    return np.asarray(points, dtype=np.float64)[:, :2].mean(axis=0)


def obstacle_centres(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Centres (k, 2) of the obstacles in a frame, ``k <= MAX_OBSTACLES``.

    Args:
        points: (H, W, 3) base-frame points of the frame.
        mask: (H, W) bool, the obstacle pixels.

    Every connected region of ``mask`` with at least ``MIN_POINTS`` points on an obstacle's top face is one
    obstacle; its centre is the centroid of those top-face points. If there are more than ``MAX_OBSTACLES``
    regions, the ones with the most top-face points are kept.
    """
    labels, n = connected_components(mask)
    faces = [face_points(points, labels == i, 2.0 * OBSTACLE_HALF_SIZE[2]) for i in range(1, n + 1)]
    faces = sorted((f for f in faces if len(f) >= MIN_POINTS), key=len, reverse=True)[:MAX_OBSTACLES]
    return np.array([f[:, :2].mean(axis=0) for f in faces], dtype=np.float64).reshape(-1, 2)


def detect_scene(frame: dict) -> SceneEstimate:
    """Analyse a frame that shows the whole workspace (the scan frame): cube pose, target, obstacles.

    If the cube or the target is not found at all, its estimate is ``FALLBACK_XY`` (with ``cube_visible=False``
    for the cube) - a guess, so that the robot can still act.
    """
    labels, points = segment(frame["rgb"]), frame_points(frame)
    cube = face_points(points, labels == CUBE, CUBE_SIZE)
    marker = face_points(points, labels == TARGET, 0.0)
    cube_visible = len(cube) >= MIN_POINTS
    if cube_visible:
        cube_pos, cube_yaw = cube_pose_from_points(cube)
    else:
        cube_pos, cube_yaw = np.array([*FALLBACK_XY, CUBE_SIZE / 2.0]), 0.0
    target_xy = target_from_points(marker) if len(marker) >= MIN_POINTS else np.array(FALLBACK_XY)
    return SceneEstimate(cube_pos, cube_yaw, target_xy, obstacle_centres(points, labels == OBSTACLE), cube_visible)


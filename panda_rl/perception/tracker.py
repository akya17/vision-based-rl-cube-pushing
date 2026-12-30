"""Scan, then track: the perception of one episode.

:class:`ScenePerception` keeps the scene estimate of the running episode. The provided ``PerceptionEnv`` (training,
evaluation) and deployment call it like this::

    perception.reset()
    estimate = perception.scan(obs, obs["state"])        # after env.reset(): obs is the scan frame
    ...
    estimate = perception.track(obs, obs["state"])       # after every env.step(): a frame at pushing height

During the push the camera is ~10 cm above the table and sees only a few centimetres around the fingers. The
controller turns the hand so that the camera side faces the cube you report, so while the fingers push, the camera
looks over them at the cube; while the hand is still turning, when the cube was pushed off-centre and turned, or
when the wrist joint is at its limit, the cube's top face is cut off at the image border or not visible at all.
:meth:`ScenePerception.track` therefore combines

1. **prediction** - the fingers cannot overlap the cube: if, at the measured TCP position and hand yaw, the fingers'
   footprint overlaps the estimated cube footprint (:func:`panda_rl.footprint.footprint_gap` < 0), the fingers have
   pushed the cube - move the estimate along the line from the fingers to the cube until they just touch;
2. **correction** - with the points of the cube's top face that are visible in the frame (at least ``MIN_POINTS``).
   Express them in the cube's own axes (rotated by the estimated yaw) and look at how far they spread along each
   axis (``s`` = edge length):

   * spread >= ``FULL_FACE * s`` along both axes: the whole face is seen - take centre and yaw from it
     (:func:`detection.cube_pose_from_points`);
   * spread >= ``PARTIAL_FACE * s`` along both axes: a visible point at coordinate ``a`` along an axis means the
     centre lies in ``[a - s/2, a + s/2]``, so over all visible points the centre coordinate lies in
     ``[max(a) - s/2, min(a) + s/2]``: clip the predicted centre coordinate to this interval (if the interval is
     empty because of noise, take its midpoint); keep the yaw;
   * otherwise (a sliver of the face, e.g. at the image border): too little to trust - keep the prediction.

   ``cube_visible`` is True if the frame corrected the estimate. Expect errors of a few millimetres while the
   camera sees the face, and of 1-3 cm (growing) while the cube is out of view: the prediction does not model how a
   cube pushed off-centre turns or slides off the fingers.
"""
from __future__ import annotations

import math

import numpy as np

from ..footprint import footprint_gap
from .detection import MIN_POINTS, cube_pose_from_points, detect_scene, face_points, segment
from .geometry import frame_points
from .types import CUBE, CUBE_SIZE, STATE_LAYOUT, SceneEstimate

#: the top face counts as completely visible if the visible points span this fraction of the edge in both axes ...
FULL_FACE = 0.9
#: ... and as partly visible (enough to correct the centre) above this fraction
PARTIAL_FACE = 0.5


class ScenePerception:
    """The scene estimate of one episode: :meth:`scan` at the start, :meth:`track` after every step.

    Args:
        cube_size: Edge length ``s`` of the cube [m].

    Attributes:
        estimate: The current :class:`SceneEstimate` (``None`` before the first scan).
    """

    def __init__(self, cube_size: float = CUBE_SIZE) -> None:
        self.cube_size = float(cube_size)
        self.estimate: SceneEstimate | None = None

    def reset(self) -> None:
        """Forget the previous episode."""
        self.estimate = None

    def scan(self, frame: dict, state: np.ndarray) -> SceneEstimate:
        """Analyse the scan frame (the whole workspace) to detect the cube pose, the target and the obstacles.

        Args:
            frame: The scan frame: an environment observation with ``rgb``, ``depth``, ``camera_pose`` and
                ``camera_matrix`` (see :mod:`panda_rl.perception.types`).
            state: ``(10,)`` current robot state (``STATE_LAYOUT``).

        Returns:
            The new scene estimate, also stored in ``self.estimate``.
        """
        self.estimate = detect_scene(frame)
        return self.estimate

    def track(self, frame: dict, state: np.ndarray) -> SceneEstimate:
        """Update the cube estimate with a frame taken at pushing height and the current robot state.

        First predicts the cube position from the robot's movement, then corrects it with the frame (see the module
        docstring). The measured TCP position is ``state[STATE_LAYOUT["tcp_pos"]]`` and the hand yaw
        ``state[STATE_LAYOUT["hand_yaw"]][0]``. The target and the obstacles stay as scanned.

        Args:
            frame: The latest environment observation with ``rgb``, ``depth``, ``camera_pose`` and ``camera_matrix``
                (see :mod:`panda_rl.perception.types`).
            state: ``(10,)`` current robot state (``STATE_LAYOUT``).

        Returns:
            The updated scene estimate, also stored in ``self.estimate``.

        Raises:
            RuntimeError: If called before :meth:`scan`.
        """
        if self.estimate is None:
            raise RuntimeError("track() before scan()")
        state = np.asarray(state, dtype=np.float64)
        tcp_xy = state[STATE_LAYOUT["tcp_pos"]][:2]
        hand_yaw = float(state[STATE_LAYOUT["hand_yaw"]][0])
        old = self.estimate
        predicted = self._predict(old.cube_pos, old.cube_yaw, tcp_xy, hand_yaw)
        face = face_points(frame_points(frame), segment(frame["rgb"]) == CUBE, self.cube_size)
        cube_pos, cube_yaw, visible = self._correct(predicted, old.cube_yaw, face)
        self.estimate = SceneEstimate(cube_pos, cube_yaw, old.target_xy, old.obstacles, visible)
        return self.estimate

    def _predict(self, cube_pos: np.ndarray, cube_yaw: float, tcp_xy: np.ndarray, hand_yaw: float) -> np.ndarray:
        """The cube centre (3,) after the fingers pushed it out of their footprint (unchanged without overlap)."""
        pos = np.array(cube_pos, dtype=np.float64)                        # a copy: the old estimate stays as it is
        half = self.cube_size / 2.0
        gap, direction = footprint_gap(tcp_xy, hand_yaw, pos[:2], (half, half), cube_yaw)
        if gap < 0.0:
            pos[:2] -= gap * direction
        return pos

    def _correct(self, cube_pos: np.ndarray, cube_yaw: float, face: np.ndarray) -> tuple[np.ndarray, float, bool]:
        """Correct a predicted cube pose with the visible points (n, 3) of its top face.

        Returns ``(cube_pos, cube_yaw, corrected)``; the prediction itself if too little of the face is visible."""
        if len(face) < MIN_POINTS:
            return cube_pos, cube_yaw, False
        spread, limited = self._limit_centre(cube_pos, cube_yaw, face)
        if spread >= FULL_FACE:
            # close to the camera the points are denser, which pulls their mean a few mm towards it: limit it as well
            pos, yaw = cube_pose_from_points(face, self.cube_size)
            return self._limit_centre(pos, yaw, face)[1], yaw, True
        if spread >= PARTIAL_FACE:
            return limited, cube_yaw, True
        return cube_pos, cube_yaw, False

    def _limit_centre(self, cube_pos: np.ndarray, cube_yaw: float, face: np.ndarray) -> tuple[float, np.ndarray]:
        """``(spread, centre)``: the spread of the face points along the cube axis that is seen less (fraction of the
        edge length), and the cube centre (3,) moved to the closest position at which the cube covers all points."""
        c, s = math.cos(cube_yaw), math.sin(cube_yaw)
        axes = np.array([[c, s], [-s, c]])                                # rows: the cube's own axes
        local = face[:, :2] @ axes.T
        low, high = local.min(axis=0), local.max(axis=0)
        half = self.cube_size / 2.0
        first, last = high - half, low + half                             # the centre lies between these two
        centre = np.where(first <= last, np.clip(axes @ cube_pos[:2], first, last), (first + last) / 2.0)
        return float((high - low).min()) / self.cube_size, np.array([*(centre @ axes), cube_pos[2]])

"""Perception: from the wrist camera's RGB-D frames to a scene estimate (Part P - yours).

The robot learns where the cube, the target and the obstacles are **only from its camera**:

1. **Scan.** At the start of every episode the arm is in the scan pose, ~0.6 m above the table, and the wrist camera
   sees the whole workspace (the scan frame, ``obs["scan"] == 1``). :meth:`tracker.ScenePerception.scan` finds the
   cube (position and yaw), the target marker and the obstacles in it.
2. **Track.** During the push the camera is ~10 cm above the table and sees only a few centimetres around the
   fingers. :meth:`tracker.ScenePerception.track` keeps the cube estimate up to date: it corrects it with the part of
   the cube's top face that is visible and, when the cube cannot be seen, moves it with the fingers while they push
   it. The target and the obstacles do not move.

Your modules (the docstrings are their specification):

* :mod:`panda_rl.perception.geometry` - pinhole camera model: back-projection, frame transforms, projection;
* :mod:`panda_rl.perception.detection` - colour segmentation, connected components, cube / target / obstacle
  localisation, :func:`detection.detect_scene` (the analysis of a scan frame);
* :mod:`panda_rl.perception.tracker` - :class:`tracker.ScenePerception` (scan, then track).

Provided: :mod:`panda_rl.perception.types` (frames, :class:`types.SceneEstimate`, labels, what the robot knows
about the objects) and :mod:`panda_rl.footprint` (the fingers' footprint). ``panda_rl.envs.PerceptionEnv`` runs your
perception after every environment step and builds the policy observation from its estimate
(:mod:`panda_rl.observation`); deployment does the same.

This package imports nothing of your code by itself; import the modules you need explicitly.
"""

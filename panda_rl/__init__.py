"""Ex3: Reinforcement Learning - PPO and SAC for pushing a cube with a Franka Panda (MuJoCo), seen through the
robot's wrist camera."""
import os as _os
import sys as _sys

# The environment renders the wrist camera off-screen at every step. On Linux without a display use EGL unless the
# user chose a backend (MUJOCO_GL); this must happen before MuJoCo is imported anywhere.
if _sys.platform.startswith("linux") and not _os.environ.get("DISPLAY") and "MUJOCO_GL" not in _os.environ:
    _os.environ["MUJOCO_GL"] = "egl"

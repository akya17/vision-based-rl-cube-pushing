"""Live MuJoCo viewer for ``render_mode="human"`` (needs a display; on macOS run the script with ``mjpython``).

The viewer shows the whole simulation, including the true cube pose: use it to understand what your policy does,
never as a policy input.

Views: the standard scene view (free camera; drag with the mouse to orbit) or the robot's hand-in-eye camera
(``wrist_camera`` of ``panda.xml``), optionally with the hand-in-eye image as a picture-in-picture in the top right
corner. Keys: **F9** switches scene / hand-in-eye view, **F10** toggles the inset (the current state is shown in the
bottom left corner); MuJoCo's own ``[`` / ``]`` cycle through all cameras and ``Esc`` returns to the free camera.
"""
from __future__ import annotations

import time
import warnings

#: size of the hand-in-eye inset in the live viewer [pixels] (height, width)
INSET_SIZE = (216, 288)


class HumanViewer:
    """A passive MuJoCo viewer window on ``(model, data)``, synchronised at most ``fps`` times per second.

    ``wrist_camera`` (camera id) and ``inset_fn(height, width) -> image`` enable the hand-in-eye views; ``key_fn``
    is MuJoCo's key callback. Without a display the viewer warns once and does nothing."""

    def __init__(self, model, data, fps: float = 20.0, wrist_camera: int | None = None, inset_fn=None,
                 key_fn=None) -> None:
        import mujoco
        import mujoco.viewer

        self._mujoco = mujoco
        self._period = 1.0 / fps
        self._last = None
        self._wrist_camera, self._inset_fn = wrist_camera, inset_fn
        self._wrist_main, self._inset, self._inset_ok, self._dirty = False, False, True, True
        try:
            self._handle = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False,
                                                        key_callback=key_fn)
        except Exception as err:  # noqa: BLE001 - no display, macOS without mjpython, ...
            warnings.warn(f"MuJoCo viewer unavailable ({err}); continuing without a window", stacklevel=2)
            self._handle = None

    def set_view(self, wrist_main: bool, inset: bool) -> None:
        """Main view from the hand-in-eye camera (``True``) or the free scene camera; hand-in-eye inset on/off.
        Safe to call from the viewer's key callback: the change is applied by the next :meth:`sync`."""
        self._wrist_main, self._inset, self._dirty = bool(wrist_main), bool(inset), True

    def _apply_view(self) -> None:
        self._dirty = False
        h = self._handle
        if self._wrist_camera is not None:
            fixed = self._mujoco.mjtCamera.mjCAMERA_FIXED
            with h.lock():
                cam = h.cam
                if self._wrist_main:
                    cam.type, cam.fixedcamid = fixed, self._wrist_camera
                elif cam.type == fixed and cam.fixedcamid == self._wrist_camera:
                    cam.type, cam.fixedcamid = self._mujoco.mjtCamera.mjCAMERA_FREE, -1
        if not self._show_inset() and hasattr(h, "clear_images"):
            h.clear_images()
        if hasattr(h, "set_texts"):   # status line; MuJoCo draws overlay images only together with overlay text
            h.set_texts((self._mujoco.mjtFontScale.mjFONTSCALE_100, self._mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                         "View\nHand-in-eye inset",
                         f"{'hand-in-eye camera' if self._wrist_main else 'scene'}   [F9]\n"
                         f"{'on' if self._inset else 'off'}   [F10]"))

    def _show_inset(self) -> bool:
        return self._inset and not self._wrist_main and self._inset_fn is not None and self._inset_ok

    def _update_inset(self) -> None:
        if not self._show_inset() or not hasattr(self._handle, "set_images"):
            return
        vp = self._handle.viewport
        if vp is None or vp.width <= 0:
            return
        h, w = INSET_SIZE
        try:
            img = self._inset_fn(h, w)
        except Exception as err:  # noqa: BLE001 - no off-screen OpenGL context on this machine
            warnings.warn(f"hand-in-eye inset unavailable ({err}); use F9 for the hand-in-eye view", stacklevel=2)
            self._inset_ok = False
            return
        rect = self._mujoco.MjrRect(vp.width - w - 10, vp.height - h - 10, w, h)
        self._handle.set_images((rect, img))

    def sync(self) -> None:
        """Apply a pending view change, update the inset, show the current state and wait for the next frame."""
        if self._handle is None or not self._handle.is_running():
            return
        if self._dirty:
            self._apply_view()
        self._update_inset()
        self._handle.sync()
        now = time.perf_counter()
        if self._last is not None:
            wait = self._period - (now - self._last)
            if wait > 0:
                time.sleep(wait)
        self._last = time.perf_counter()

    def close(self) -> None:
        """Close the window (idempotent)."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

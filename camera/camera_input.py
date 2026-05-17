"""Unified camera/video input.

`CameraInput` accepts three kinds of sources:

* An integer index (built-in webcam or external camera, e.g. ``0``, ``2``).
* A string path to an ``.mp4`` (or other OpenCV-supported video) file.
* A V4L2 device path like ``/dev/video4``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np

SourceType = Union[int, str]

# OS detection idiom taken from /home/snorlix/camera_calibration/06_apply_calib.py:9-10
op_sys = os.name


class CameraInput:
    """Thin wrapper around ``cv2.VideoCapture`` with a friendlier interface."""

    def __init__(
        self,
        source: SourceType,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
    ) -> None:
        self.source: SourceType = source
        self.width: int = width
        self.height: int = height
        self.fps: int = fps
        self._cap: Optional[cv2.VideoCapture] = None
        self._is_file: bool = isinstance(source, str) and Path(source).is_file()

    def open(self) -> None:
        """Opens the underlying video capture."""
        if self._is_file:
            self._cap = cv2.VideoCapture(self.source)
        else:
            # OS-aware camera backend selection taken from
            # /home/snorlix/camera_calibration/06_apply_calib.py:25-28
            if op_sys == "nt":
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            elif op_sys == "posix":
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_V4L2)
            else:
                self._cap = cv2.VideoCapture(self.source)

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source!r}")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads the next frame; returns ``(success, frame)``."""
        if self._cap is None:
            raise RuntimeError("CameraInput is not open. Call open() first.")
        return self._cap.read()

    def release(self) -> None:
        """Releases the underlying capture."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def capture_until_key(
        self,
        window_name: str = "Capture (Space/Enter to save, Q to quit)",
    ) -> Optional[np.ndarray]:
        """Shows a live preview and returns the frame captured when the user
        presses Space or Enter.  Returns ``None`` if the user pressed Q."""
        if self._cap is None:
            self.open()

        captured: Optional[np.ndarray] = None
        while True:
            success, frame = self.read()
            if not success:
                # End of file or read error
                break

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            # 13 = Enter, 32 = Space
            if key in (13, 32):
                captured = frame.copy()
                break
            if key in (ord("q"), 27):  # 27 = ESC
                break

        cv2.destroyWindow(window_name)
        return captured

    def __enter__(self) -> "CameraInput":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


if __name__ == "__main__":
    # Quick smoke test: try to open camera index 0 and read one frame.
    cam = CameraInput(0)
    try:
        cam.open()
        ok, frame = cam.read()
        if ok:
            print("Read a frame, shape:", frame.shape)
        else:
            print("Could not read frame (camera may not be available).")
    except RuntimeError as err:
        print("Camera not available:", err)
    finally:
        cam.release()

"""Simple image-processing helpers (grayscale conversion, resizing, undistort)."""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


class ImageProcessor:
    """Stateless image transformations used through the pipeline."""

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Converts a BGR image to single-channel grayscale.

        If the image already has a single channel it is returned unchanged.
        """
        if image is None:
            raise ValueError("Cannot convert a None image to grayscale.")
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
        """Returns a resized copy of the image."""
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def undistort(
        frame: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> np.ndarray:
        """Returns an undistorted copy of ``frame``."""
        # Undistortion call taken from /home/snorlix/camera_calibration/06_apply_calib.py:32
        return cv2.undistort(frame, camera_matrix, dist_coeffs, None, camera_matrix)

    @staticmethod
    def compute_optimal_new_camera_matrix(
        frame_shape: Tuple[int, int],
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Returns ``(new_camera_matrix, roi)`` for the given frame size."""
        h, w = frame_shape[:2]
        # getOptimalNewCameraMatrix call taken from
        # /home/snorlix/camera_calibration/07_apply_calib_roi.py:31
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, dist_coeffs, (h, w), 0, (h, w)
        )
        return new_camera_matrix, roi

    @staticmethod
    def undistort_with_roi(
        frame: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        new_camera_matrix: np.ndarray,
        roi: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Undistorts ``frame`` and crops to the valid ROI."""
        # Undistort + ROI crop block taken from
        # /home/snorlix/camera_calibration/07_apply_calib_roi.py:42-50
        x, y, w1, h1 = roi
        yh1 = y + h1
        xw1 = x + w1
        dst = cv2.undistort(frame, camera_matrix, dist_coeffs, None, new_camera_matrix)
        dst = dst[y:yh1, x:xw1]
        return dst


if __name__ == "__main__":
    dummy = np.full((100, 200, 3), 127, dtype=np.uint8)
    gray = ImageProcessor.to_grayscale(dummy)
    resized = ImageProcessor.resize(dummy, 50, 25)
    print("Original shape:", dummy.shape)
    print("Grayscale shape:", gray.shape)
    print("Resized shape:", resized.shape)

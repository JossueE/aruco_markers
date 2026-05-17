"""Estimate the distance to an ArUco marker.

When camera calibration data is available, the distance is recovered via
``cv2.solvePnP``.  Otherwise we fall back to a rough pixel-ratio estimate
that assumes a 60 degree horizontal field of view.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


class DistanceEstimator:
    """Computes the distance from the camera to a square planar marker."""

    def __init__(
        self,
        marker_length_mm: float = 50.0,
        calibration_path: str | Path = "calibration/calibration.npz",
    ) -> None:
        self.marker_length_mm = marker_length_mm
        self.calibration_path = Path(calibration_path)
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        self._object_points = self._build_object_points(marker_length_mm)

        self._load_calibration()

    @staticmethod
    def _build_object_points(marker_length_mm: float) -> np.ndarray:
        """3D corner coordinates in the marker's own reference frame.

        The origin is the marker centre.  Z is zero because the marker is flat.
        """
        half = marker_length_mm / 2.0
        return np.array(
            [
                [-half,  half, 0.0],
                [ half,  half, 0.0],
                [ half, -half, 0.0],
                [-half, -half, 0.0],
            ],
            dtype=np.float32,
        )

    def _load_calibration(self) -> None:
        """Loads ``camera_matrix`` and ``dist_coeffs`` if the file exists."""
        if not self.calibration_path.exists():
            print(
                f"[DistanceEstimator] No calibration file at "
                f"{self.calibration_path}. Using rough fallback estimate."
            )
            return
        with np.load(self.calibration_path) as data:
            self.camera_matrix = data["camera_matrix"]
            self.dist_coeffs = data["dist_coeffs"]
            if "reprojection_error" in data:
                print(
                    f"[DistanceEstimator] Loaded calibration "
                    f"(reprojection error {float(data['reprojection_error']):.4f} px)."
                )

    @property
    def is_calibrated(self) -> bool:
        return self.camera_matrix is not None and self.dist_coeffs is not None

    def estimate(self, corners: np.ndarray, frame_width: int) -> float:
        """Returns the distance in millimetres to the marker.

        ``corners`` is the (1, 4, 2) array returned by the detector for a
        single marker.
        """
        image_points = corners.reshape(4, 2).astype(np.float32)

        if self.is_calibrated:
            success, _rvec, tvec = cv2.solvePnP(
                self._object_points,
                image_points,
                self.camera_matrix,
                self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            if success:
                return float(np.linalg.norm(tvec))

        # Fallback: assume horizontal FOV of ~60 degrees.
        focal_guess = frame_width / 1.15
        side_lengths = [
            np.linalg.norm(image_points[i] - image_points[(i + 1) % 4])
            for i in range(4)
        ]
        side_px = float(np.mean(side_lengths))
        if side_px <= 0:
            return 0.0
        return (focal_guess * self.marker_length_mm) / side_px


if __name__ == "__main__":
    # Build a fake marker centred on a 640x480 frame to verify the fallback path.
    estimator = DistanceEstimator(marker_length_mm=50.0)
    fake_corners = np.array(
        [[[270, 220], [370, 220], [370, 320], [270, 320]]],
        dtype=np.float32,
    )
    distance_mm = estimator.estimate(fake_corners, frame_width=640)
    print(f"Estimated distance (fallback): {distance_mm:.1f} mm")
    print("Calibrated:", estimator.is_calibrated)

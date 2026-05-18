"""ArUco detection wrapper.

Uses the modern ``cv2.aruco.ArucoDetector`` API (OpenCV >= 4.7).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    from .aruco_dictionary import ArucoDictionary
except ImportError:
    from aruco_dictionary import ArucoDictionary


class ArucoDetector:
    """Detects ArUco markers in an image."""

    def __init__(self, aruco_dictionary: ArucoDictionary) -> None:
        self.dictionary = aruco_dictionary
        self._params = cv2.aruco.DetectorParameters()
        self._detector = cv2.aruco.ArucoDetector(
            self.dictionary.opencv_dictionary(),
            self._params,
        )

    def detect(
        self, image: np.ndarray
    ) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
        """Detects markers in ``image``.

        Returns ``(corners, ids)``:
          * corners: list of arrays, each shaped (1, 4, 2) with the corner pixels.
          * ids: ndarray of shape (N, 1), or None when no markers are found.
        """
        if image is None:
            raise ValueError("Cannot detect markers on a None image.")
        corners, ids, _ = self._detector.detectMarkers(image)
        return list(corners), ids


if __name__ == "__main__":
    try:
        from .aruco_generator import ArucoGenerator
    except ImportError:
        from aruco_generator import ArucoGenerator

    dictionary = ArucoDictionary("DICT_6X6_100")

    # Build a board that we know contains markers, then detect them back.
    board = ArucoGenerator(dictionary).generate_board()

    detector = ArucoDetector(dictionary)
    corners, ids = detector.detect(board)

    if ids is not None:
        print(f"Detected {len(ids)} markers with IDs: {sorted(ids.flatten().tolist())}")
    else:
        print("No markers detected.")

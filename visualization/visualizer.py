"""Drawing helpers for ArUco detections.

Each method takes an image and a detection result and returns a copy of the
image with overlays drawn on top.  Keeping these functions separate from the
detector makes it easy to disable overlays or replace them later.
"""
from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np


class Visualizer:
    """Draws marker centres, IDs and estimated distances on frames."""

    def __init__(
        self,
        color_marker: tuple = (0, 255, 0),
        color_center: tuple = (0, 0, 255),
        color_text: tuple = (0, 255, 0),
        font_scale: float = 0.6,
        thickness: int = 2,
    ) -> None:
        self.color_marker = color_marker
        self.color_center = color_center
        self.color_text = color_text
        self.font_scale = font_scale
        self.thickness = thickness
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    @staticmethod
    def _marker_center(corner: np.ndarray) -> tuple[int, int]:
        """Returns the (x, y) center pixel of a marker."""
        points = corner.reshape(4, 2)
        cx = float(np.mean(points[:, 0]))
        cy = float(np.mean(points[:, 1]))
        return int(cx), int(cy)

    def draw_centers_and_ids(
        self,
        image: np.ndarray,
        corners: List[np.ndarray],
        ids: Optional[np.ndarray],
    ) -> np.ndarray:
        """Draws marker outlines, centres and ID labels."""
        out = image.copy()
        if ids is None or len(corners) == 0:
            return out

        cv2.aruco.drawDetectedMarkers(out, corners, ids, self.color_marker)

        for corner, marker_id in zip(corners, ids.flatten()):
            cx, cy = self._marker_center(corner)
            cv2.circle(out, (cx, cy), 4, self.color_center, -1)
            cv2.putText(
                out,
                f"ID {int(marker_id)}",
                (cx + 8, cy - 8),
                self.font,
                self.font_scale,
                self.color_text,
                self.thickness,
            )
        return out

    def draw_distances(
        self,
        image: np.ndarray,
        corners: List[np.ndarray],
        ids: Optional[np.ndarray],
        distances_mm: List[float],
    ) -> np.ndarray:
        """Adds a distance label above each detected marker."""
        out = image.copy()
        if ids is None or len(corners) == 0:
            return out

        for corner, marker_id, distance in zip(
            corners, ids.flatten(), distances_mm
        ):
            top_left = corner.reshape(4, 2)[0]
            x = int(top_left[0])
            y = int(top_left[1]) - 10
            cv2.putText(
                out,
                f"{distance:.1f} mm",
                (x, y),
                self.font,
                self.font_scale,
                self.color_text,
                self.thickness,
            )
        return out


if __name__ == "__main__":
    # Build a synthetic frame and check that drawing does not crash.
    frame = np.full((300, 300, 3), 50, dtype=np.uint8)
    fake_corners = [
        np.array(
            [[[100, 100], [200, 100], [200, 200], [100, 200]]],
            dtype=np.float32,
        )
    ]
    fake_ids = np.array([[7]])

    viz = Visualizer()
    out = viz.draw_centers_and_ids(frame, fake_corners, fake_ids)
    out = viz.draw_distances(out, fake_corners, fake_ids, [432.1])
    print("Visualizer test output shape:", out.shape)

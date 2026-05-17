"""Simple image-processing helpers (grayscale conversion, resizing)."""
from __future__ import annotations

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


if __name__ == "__main__":
    dummy = np.full((100, 200, 3), 127, dtype=np.uint8)
    gray = ImageProcessor.to_grayscale(dummy)
    resized = ImageProcessor.resize(dummy, 50, 25)
    print("Original shape:", dummy.shape)
    print("Grayscale shape:", gray.shape)
    print("Resized shape:", resized.shape)

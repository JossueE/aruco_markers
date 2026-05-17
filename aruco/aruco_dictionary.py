"""ArUco dictionary wrapper.

Centralises the selection and loading of an ArUco dictionary so the rest of the
codebase does not need to know about OpenCV's constants directly.
"""
from __future__ import annotations

import cv2


class ArucoDictionary:
    """Holds the configuration and the OpenCV dictionary object."""

    # Subset of dictionaries that are most commonly used.
    SUPPORTED = {
        "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
        "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
        "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
        "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
        "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
        "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
        "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
        "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
    }

    def __init__(self, name: str = "DICT_6X6_100") -> None:
        if name not in self.SUPPORTED:
            raise ValueError(
                f"Unsupported dictionary '{name}'. "
                f"Choose one of: {sorted(self.SUPPORTED.keys())}"
            )
        self.name: str = name
        self._aruco_id: int = self.SUPPORTED[name]
        self._dictionary = cv2.aruco.getPredefinedDictionary(self._aruco_id)

    @property
    def opencv_dictionary(self):
        """Returns the underlying OpenCV dictionary object."""
        return self._dictionary

    def __repr__(self) -> str:
        return f"ArucoDictionary(name={self.name!r})"


if __name__ == "__main__":
    aruco_dict = ArucoDictionary("DICT_6X6_100")
    print("Loaded:", aruco_dict)
    print("OpenCV dictionary object:", aruco_dict.opencv_dictionary)
    print("Supported dictionaries:")
    for key in ArucoDictionary.SUPPORTED:
        print("  -", key)

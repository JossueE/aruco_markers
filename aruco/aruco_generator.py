"""Generate a 2x2 board of four ArUco markers in a single image.

The board layout is:

    +-----------------------------+
    |  ID 0          ID 1         |   <- top row
    |                             |
    |  ID 2          ID 3         |   <- bottom row
    +-----------------------------+

All three sizes (marker, inter-marker spacing, outer margin) are configurable.
"""
from __future__ import annotations

from pathlib import Path
import zlib

import cv2
import numpy as np

try:
    from .aruco_dictionary import ArucoDictionary
except ImportError:
    from aruco_dictionary import ArucoDictionary


class ArucoGenerator:
    """Creates marker images using an :class:`ArucoDictionary`."""

    NUM_MARKERS: int = 4  # fixed 2x2 board

    def __init__(
        self,
        aruco_dictionary: ArucoDictionary,
        marker_size: int = 250,
        marker_spacing: int = 80,
        outer_margin: int = 60,
    ) -> None:
        if marker_size <= 0:
            raise ValueError("marker_size must be positive.")
        if marker_spacing < 0 or outer_margin < 0:
            raise ValueError("marker_spacing and outer_margin must be >= 0.")

        self.dictionary = aruco_dictionary
        self.marker_size = marker_size
        self.marker_spacing = marker_spacing
        self.outer_margin = outer_margin

    def generate_marker(self, marker_id: int) -> np.ndarray:
        """Returns a single marker as a grayscale image."""
        return cv2.aruco.generateImageMarker(
            self.dictionary.opencv_dictionary,
            marker_id,
            self.marker_size,
        )

    def generate_board(self) -> np.ndarray:
        """Returns a single image holding the 4 markers in a 2x2 layout."""
        side = (
            2 * self.outer_margin
            + 2 * self.marker_size
            + self.marker_spacing
        )
        # White background so the marker quiet zone is preserved.
        canvas = np.full((side, side), 255, dtype=np.uint8)

        # Top-left, top-right, bottom-left, bottom-right (IDs 0..3).
        positions = [
            (self.outer_margin, self.outer_margin),
            (self.outer_margin, self.outer_margin + self.marker_size + self.marker_spacing),
            (self.outer_margin + self.marker_size + self.marker_spacing, self.outer_margin),
            (
                self.outer_margin + self.marker_size + self.marker_spacing,
                self.outer_margin + self.marker_size + self.marker_spacing,
            ),
        ]

        for marker_id, (y0, x0) in enumerate(positions):
            marker = self.generate_marker(marker_id)
            canvas[y0 : y0 + self.marker_size, x0 : x0 + self.marker_size] = marker

        return canvas

    def save_board(
        self,
        output_path: str | Path = "outputs/aruco_marker_board.pdf",
    ) -> Path:
        """Generates and writes the 2x2 board to disk; returns the final path."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image = self.generate_board()
        if output_path.suffix.lower() == ".pdf":
            self._write_pdf(image, output_path)
        else:
            cv2.imwrite(str(output_path), image)
        return output_path

    @staticmethod
    def _write_pdf(image: np.ndarray, output_path: Path) -> None:
        """Writes a single grayscale image as a minimal PDF."""
        height, width = image.shape[:2]
        compressed = zlib.compress(image.tobytes())
        content = f"q {width} 0 0 {height} 0 0 cm /Im0 Do Q\n".encode("ascii")

        objects = [
            b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] "
                f"/Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
            ).encode("ascii"),
            (
                f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                f"/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode "
                f"/Length {len(compressed)} >>\nstream\n"
            ).encode("ascii") + compressed + b"\nendstream",
            (
                f"<< /Length {len(content)} >>\nstream\n"
            ).encode("ascii") + content + b"endstream",
        ]

        pdf = bytearray(b"%PDF-1.4\n")
        offsets = []
        for index, obj in enumerate(objects, start=1):
            offsets.append(len(pdf))
            pdf.extend(f"{index} 0 obj\n".encode("ascii"))
            pdf.extend(obj)
            pdf.extend(b"\nendobj\n")

        xref_offset = len(pdf)
        pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        pdf.extend(b"0000000000 65535 f \n")
        for offset in offsets:
            pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
        pdf.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
                f"startxref\n{xref_offset}\n%%EOF\n"
            ).encode("ascii")
        )

        output_path.write_bytes(pdf)

    def show_board(self) -> None:
        """Displays the 2x2 board in an OpenCV window (press any key to close)."""
        image = self.generate_board()
        cv2.imshow("ArUco marker board (2x2)", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    generator = ArucoGenerator(
        ArucoDictionary("DICT_6X6_100"),
        marker_size=250,
        marker_spacing=80,
        outer_margin=60,
    )
    saved_to = generator.save_board()
    image = generator.generate_board()
    print(f"Saved 4 markers (2x2) to: {saved_to.resolve()}")
    print(f"Board image size: {image.shape[1]} x {image.shape[0]} px")

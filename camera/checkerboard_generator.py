"""Generate a printable checkerboard PDF for camera calibration.

Class wrapper around the standalone script ``02_draw_checkerboard.py``.

A checkerboard with ``rows`` x ``cols`` SQUARES has
``(rows - 1)`` x ``(cols - 1)`` inner corners. ``cv2.findChessboardCorners``
detects only the inner corners, so the calibration step has to be configured
with ``--rows (rows - 1) --cols (cols - 1)`` to match the printed pattern.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Inch/centimetre conversion taken from 02_draw_checkerboard.py:6
cm = 1 / 2.54

# Matplotlib rcParams block taken verbatim from 02_draw_checkerboard.py:7-22
DEFAULT_PARAMS = {
    "figure.titlesize": "large",
    "figure.titleweight": "normal",
    "figure.figsize": [30 * cm, 22 * cm],
    "figure.dpi": 100,
    "figure.facecolor": "black",
    "lines.linewidth": 5,
    "font.family": "sans-serif",
    "font.weight": "normal",
    "font.size": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "axes.grid": False,
    "axes.grid.axis": "both",
    "axes.grid.which": "major",
    "text.usetex": False,
    "legend.fontsize": "medium",
}


class CheckerboardGenerator:
    """Builds and saves a checkerboard pattern as a PDF (or PNG)."""

    def __init__(self, rows: int = 7, cols: int = 10) -> None:
        # The original 02_draw_checkerboard.py uses (rows, cols) = (7, 10)
        # squares. Inner corners detected by findChessboardCorners would be
        # (rows - 1, cols - 1) = (6, 9).
        if rows < 2 or cols < 2:
            raise ValueError("rows and cols must be >= 2 to form a checkerboard.")
        self.rows = rows
        self.cols = cols

    @property
    def inner_corners(self) -> tuple[int, int]:
        """Inner-corner count expected by ``cv2.findChessboardCorners``."""
        return self.rows - 1, self.cols - 1

    def build_pattern(self) -> np.ndarray:
        """Returns the 0/1 checkerboard as a numpy array."""
        # Pattern construction taken verbatim from 02_draw_checkerboard.py:28-30
        checkerboard = np.zeros((self.rows, self.cols))
        checkerboard[1::2, 0::2] = 1
        checkerboard[0::2, 1::2] = 1
        return checkerboard

    def save(
        self,
        output_path: str | Path | None = None,
        output_dir: str | Path = "outputs",
        show: bool = False,
    ) -> Path:
        """Renders the checkerboard and writes it to disk; returns the path.

        ``output_path`` overrides ``output_dir``. When neither is given an
        explicit value, the file is written to
        ``outputs/checkerboard_<rows>_<cols>.pdf``.
        """
        if output_path is None:
            # Filename pattern taken from 02_draw_checkerboard.py:37
            name_file = f"checkerboard_{self.rows}_{self.cols}.pdf"
            output_path = Path(output_dir) / name_file
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        checkerboard = self.build_pattern()

        # Render block adapted from 02_draw_checkerboard.py:32-40
        fig = plt.figure()
        plt.rcParams.update(DEFAULT_PARAMS)
        plt.imshow(checkerboard, cmap="binary")
        # Remove the axis so findChessboardCorners only sees the squares
        plt.axis("off")
        if show:
            fig.show()
        plt.savefig(output_path)
        if show:
            time.sleep(5)
        plt.close("all")

        return output_path


if __name__ == "__main__":
    generator = CheckerboardGenerator(rows=7, cols=10)
    saved_to = generator.save()
    inner_r, inner_c = generator.inner_corners
    print(f"Saved checkerboard ({generator.rows}x{generator.cols} squares) to: "
          f"{saved_to.resolve()}")
    print(f"For calibration use: --rows {inner_r} --cols {inner_c}")

# ArUco Marker Toolkit

Small OpenCV toolkit for generating ArUco markers, calibrating a camera and
detecting marker distance in real time.

The pipeline supports webcam/external-camera input and recorded video files.
Distances are reported in millimetres.

## Repository layout

| Path | Responsibility |
|------|----------------|
| `main.py` | Pipeline entry point. |
| `aruco/` | ArUco dictionary, marker generation and marker detection. |
| `camera/` | Camera input, scanner, checkerboard generator and calibration. |
| `processing/` | Image helpers and distance estimation. |
| `visualization/` | Drawing overlays. |
| `calibration/` | Generated camera intrinsics (`calibration.npz`). |
| `outputs/` | Generated marker boards, checkerboard PDFs and saved frames. |

Most modules include a small `if __name__ == "__main__":` block for quick
sanity checks.

## Install

```bash
cd
git clone https://github.com/JossueE/aruco_markers.git aruco-markers
cd ~/aruco-markers

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Typical workflow

```bash
cd ~/aruco-markers
source .venv/bin/activate
```

### 1. Generate Markers

```bash
python main.py --generate-markers \
  --dictionary DICT_6X6_100 \
  --marker-size 250 \
  --marker-spacing 80 \
  --outer-margin 60
```

This saves the printable 2x2 marker board to:

```text
outputs/aruco_marker_board.pdf
```

### 2. Generate Checkerboard for Calibration

```bash
python main.py --generate-checkerboard \
  --checkerboard-rows 8 \
  --checkerboard-cols 11
```

This saves a printable checkerboard PDF to:

```text
outputs/checkerboard_<rows>_<cols>.pdf
```

Print it on a flat, rigid surface (no curling) and measure one square in
millimetres for `--square-size` in step 4.

> Note on rows/cols: `--checkerboard-rows` / `--checkerboard-cols` count
> SQUARES. `cv2.findChessboardCorners` detects only *inner* corners, so
> calibration must be invoked with `--rows (squares_rows - 1)` and
> `--cols (squares_cols - 1)`. The command above prints the exact calibration
> command to run.

### 3. Find Camera Index

```bash
python camera/available_cams.py
```

Use the camera number shown in the preview window for calibration and detection.

### 4. Calibrate Camera

```bash
python camera/camera_calibration.py \
  --camera 0 \
  --rows 7 \
  --cols 10 \
  --square-size 23.0
```

The calibration values above mean:

* `--camera 0`: camera index.
* `--rows 7`: inner chessboard corners per row (squares_rows - 1).
* `--cols 10`: inner chessboard corners per column (squares_cols - 1).
* `--square-size 23.0`: physical square size in millimetres.

During calibration:

* Press `SPACE` to capture a valid chessboard view.
* Capture at least 10 different views.
* Press `C` to calculate and save calibration.
* Press `Q` or `ESC` to quit.

Calibration is saved to:

```text
calibration/calibration.npz
```

### 5. Detect Markers

```bash
python main.py --source 0 --marker-length-mm 50.0
```

`--marker-length-mm` must match the real side length of the printed marker.

If `calibration/calibration.npz` exists, it is loaded automatically. If not, the
program still runs and falls back to a rough distance estimate.

## Other Inputs

Recorded video:

```bash
python main.py --source path/to/video.mp4
```

Single frame capture:

```bash
python main.py --source 0 --single-shot --save-output outputs/result.png
```

Press `q` (or `ESC`) in any live window to quit.

## Notes

* `--rows` and `--cols` are inner chessboard corners, not the number of printed
  squares.
* Without calibration, distance estimation assumes an approximate 60 degree
  horizontal field of view.
* Several blocks were re-used verbatim from `camera_calibration` provided by PhD. David Balderas.
  Each one is annotated in the code with a comment pointing back to the
  original file and line numbers.

# ArUco Marker Toolkit

Small OpenCV pipeline that:

1. Generates a printable 2x2 board of 4 ArUco markers.
2. Calibrates a camera with a chessboard pattern.
3. Detects markers in real time (webcam, external camera, or `.mp4` video),
   labels them with their ID and estimated distance.

## Repository layout

| File | Responsibility |
|------|----------------|
| `main.py` | Pipeline entry point. |
| `camera_input.py` | `CameraInput` — webcam / external camera / video file. |
| `image_processor.py` | `ImageProcessor` — grayscale / resize helpers. |
| `aruco_dictionary.py` | `ArucoDictionary` — loads an OpenCV dictionary. |
| `aruco_generator.py` | `ArucoGenerator` — builds the 2x2 marker board. |
| `aruco_detector.py` | `ArucoDetector` — detects markers in a frame. |
| `distance_estimator.py` | `DistanceEstimator` — distance via `solvePnP`. |
| `visualizer.py` | `Visualizer` — draws overlays. |
| `camera_calibration.py` | Stand-alone interactive calibrator. |
| `calibration/` | Camera intrinsics (`calibration.npz`). |
| `outputs/` | Generated markers and saved frames. |

Each class file has a small `if __name__ == "__main__":` block so you can run it
directly to sanity-check the module.

## Install

```bash
pip install -r requirements.txt
```

## Typical workflow

```bash
# 1. Generate the 2x2 marker board -> outputs/aruco_marker_board.png
python main.py --generate-markers
#   Optional knobs (defaults shown):
#     --marker-size 250  --marker-spacing 80  --outer-margin 60

# 2. Calibrate the camera (capture >=10 chessboard views, then press C).
python camera_calibration.py --camera 0

# 3. Run detection on the webcam.
python main.py --source 0 --calibration calibration/calibration.npz

# Or on a recorded video.
python main.py --source path/to/video.mp4

# Or capture one still frame on press of Space/Enter.
python main.py --source 0 --single-shot --save-output outputs/result.png
```

Press `q` (or `ESC`) in any live window to quit.

## Notes

* Distances are returned in millimetres.  Without calibration the script falls
  back to a rough estimate that assumes a 60 deg horizontal FOV.
* `--marker-length-mm` must match the physical size of the printed marker.

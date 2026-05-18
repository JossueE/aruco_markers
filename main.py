"""End-to-end ArUco pipeline.

Run examples:

    # Built-in webcam (index 0)
    python main.py --source 0

    # External camera at /dev/video4
    python main.py --source 4

    # Pre-recorded video file
    python main.py --source path/to/video.mp4

    # Process a single frame captured with Space/Enter
    python main.py --source 0 --single-shot

    # Generate a printable checkerboard PDF for camera calibration
    python main.py --generate-checkerboard --checkerboard-rows 7 --checkerboard-cols 10

Press ``q`` (or ESC) in the live view to quit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from aruco.aruco_detector import ArucoDetector
from aruco.aruco_dictionary import ArucoDictionary
from aruco.aruco_generator import ArucoGenerator
from camera.camera_input import CameraInput
from processing.distance_estimator import DistanceEstimator
from processing.image_processor import ImageProcessor
from visualization.visualizer import Visualizer


def parse_source(raw: str) -> int | str:
    """Turns ``"0"`` into ``0`` while leaving file paths and device paths alone."""
    if raw.isdigit():
        return int(raw)
    return raw


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ArUco detection pipeline.")
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), /dev/video* path, or .mp4 file.",
    )
    parser.add_argument(
        "--dictionary",
        default="DICT_6X6_100",
        help="ArUco dictionary name (see ArucoDictionary.SUPPORTED).",
    )
    parser.add_argument(
        "--marker-length-mm",
        type=float,
        default=50.0,
        help="Real-world side length of the printed marker, in millimetres.",
    )
    parser.add_argument(
        "--calibration",
        default="calibration/calibration.npz",
        help="Path to the calibration .npz file.",
    )
    parser.add_argument(
        "--generate-markers",
        action="store_true",
        help="Save a 2x2 board of 4 markers to outputs/aruco_marker_board.pdf and exit.",
    )
    parser.add_argument(
        "--marker-size",
        type=int,
        default=250,
        help="Marker side in pixels (used with --generate-markers).",
    )
    parser.add_argument(
        "--marker-spacing",
        type=int,
        default=80,
        help="White gap between markers in pixels (used with --generate-markers).",
    )
    parser.add_argument(
        "--outer-margin",
        type=int,
        default=60,
        help="White margin around the whole board in pixels (used with --generate-markers).",
    )
    parser.add_argument(
        "--generate-checkerboard",
        action="store_true",
        help="Save a printable checkerboard PDF for camera calibration and exit.",
    )
    parser.add_argument(
        "--checkerboard-rows",
        type=int,
        default=7,
        help="Number of checkerboard SQUARES per row "
             "(inner corners = rows - 1). Used with --generate-checkerboard.",
    )
    parser.add_argument(
        "--checkerboard-cols",
        type=int,
        default=10,
        help="Number of checkerboard SQUARES per column "
             "(inner corners = cols - 1). Used with --generate-checkerboard.",
    )
    parser.add_argument(
        "--checkerboard-output",
        default=None,
        help="Override output path for the checkerboard PDF "
             "(default: outputs/checkerboard_<rows>_<cols>.pdf).",
    )
    parser.add_argument(
        "--single-shot",
        action="store_true",
        help="Capture a single frame (Space/Enter to confirm) instead of streaming.",
    )
    parser.add_argument(
        "--save-output",
        default=None,
        help="Optional path to save the last processed frame.",
    )
    return parser.parse_args()


def process_frame(
    frame,
    detector: ArucoDetector,
    estimator: DistanceEstimator,
    visualizer: Visualizer,
):
    """Runs the per-frame pipeline and returns the annotated frame."""
    gray = ImageProcessor.to_grayscale(frame)
    corners, ids = detector.detect(gray)

    distances = []
    if ids is not None:
        for corner in corners:
            distances.append(estimator.estimate(corner, frame_width=frame.shape[1]))

    annotated = visualizer.draw_centers_and_ids(frame, corners, ids)
    annotated = visualizer.draw_distances(annotated, corners, ids, distances)
    return annotated, corners, ids, distances


def run_streaming(
    camera: CameraInput,
    detector: ArucoDetector,
    estimator: DistanceEstimator,
    visualizer: Visualizer,
    save_output: str | None,
):
    """Live preview loop; quits with ``q`` or ESC."""
    window = "ArUco detection (q to quit)"
    last_frame = None

    with camera:
        while True:
            success, frame = camera.read()
            if not success:
                break

            annotated, _corners, _ids, _distances = process_frame(
                frame,
                detector,
                estimator,
                visualizer,
            )
            cv2.imshow(window, annotated)
            last_frame = annotated

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

    cv2.destroyAllWindows()

    if save_output and last_frame is not None:
        Path(save_output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(save_output, last_frame)
        print(f"Saved last annotated frame to {save_output}")


def run_single_shot(
    camera: CameraInput,
    detector: ArucoDetector,
    estimator: DistanceEstimator,
    visualizer: Visualizer,
    save_output: str | None,
):
    """Captures one frame, processes it and shows the result."""
    with camera:
        frame = camera.capture_until_key()

    if frame is None:
        print("No frame captured.")
        return

    annotated, _corners, ids, distances = process_frame(
        frame,
        detector,
        estimator,
        visualizer,
    )

    if ids is not None:
        for marker_id, distance in zip(ids.flatten(), distances):
            print(f"  ID {int(marker_id):>3d}: {distance:.1f} mm")
    else:
        print("No markers detected in the captured frame.")

    cv2.imshow("Result (press any key to close)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    output_path = save_output or "outputs/last_capture.png"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, annotated)
    print(f"Saved annotated frame to {output_path}")


def main() -> None:
    args = parse_arguments()

    dictionary = ArucoDictionary(args.dictionary)

    if args.generate_markers:
        generator = ArucoGenerator(
            dictionary,
            marker_size=args.marker_size,
            marker_spacing=args.marker_spacing,
            outer_margin=args.outer_margin,
        )
        saved_to = generator.save_board()
        print(f"Saved 4-marker 2x2 board to {saved_to.resolve()}")
        return

    if args.generate_checkerboard:
        from camera.checkerboard_generator import CheckerboardGenerator

        checker = CheckerboardGenerator(
            rows=args.checkerboard_rows,
            cols=args.checkerboard_cols,
        )
        saved_to = checker.save(output_path=args.checkerboard_output)
        inner_r, inner_c = checker.inner_corners()
        print(
            f"Saved checkerboard ({checker.rows}x{checker.cols} squares) "
            f"to {saved_to.resolve()}"
        )
        print(
            f"For calibration use: "
            f"python camera/camera_calibration.py --rows {inner_r} --cols {inner_c}"
        )
        return

    source = parse_source(args.source)
    camera = CameraInput(source)
    detector = ArucoDetector(dictionary)
    estimator = DistanceEstimator(
        marker_length_mm=args.marker_length_mm,
        calibration_path=args.calibration,
    )
    visualizer = Visualizer()

    if args.single_shot:
        run_single_shot(camera, detector, estimator, visualizer, args.save_output)
    else:
        run_streaming(camera, detector, estimator, visualizer, args.save_output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Camera Calibration Script

Captures images of a chessboard pattern to calculate the camera's intrinsic 
matrix and distortion coefficients. Includes a bandwidth-limiting configuration 
to prevent 'select() timeout' errors on constrained USB buses.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_arguments() -> argparse.Namespace:
    """Parses command-line arguments for the calibration process."""
    parser = argparse.ArgumentParser(description="Calibrate camera using a chessboard.")
    parser.add_argument("--output", "-o", default="calibration/calibration.npz", help="Output file path.")
    parser.add_argument("--rows", type=int, default=7, help="Number of inner corners per row.")
    parser.add_argument("--cols", type=int, default=10, help="Number of inner corners per column.")
    parser.add_argument("--square-size", type=float, default=23.0, help="Square size in mm.")
    parser.add_argument("--camera", type=int, default=4, help="Camera device index.")
    return parser.parse_args()


def create_object_points(rows: int, cols: int, square_size: float) -> np.ndarray:
    """
    Generates the 3D coordinates of the chessboard corners in the real world.
    We assume the chessboard is flat, so the Z coordinate is always 0.
    """
    # Object points pattern taken from /home/snorlix/camera_calibration/05_calib_camera.py:27-28
    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ...., (6,4,0), (6,5,0)
    object_points = np.zeros((cols * rows, 3), np.float32)
    object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    # Scale by the actual physical size of the squares (mm)
    return object_points * square_size


def calibrate_camera_and_save(
    object_points: list[np.ndarray], 
    image_points: list[np.ndarray], 
    image_size: tuple[int, int], 
    output_path: Path
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """
    Calculates the camera matrix and distortion coefficients, then saves them to disk.
    """
    if len(object_points) < 3:
        raise ValueError(f"Need at least 3 views to calibrate. Found: {len(object_points)}")

    # Calibrate Camera - taken from /home/snorlix/camera_calibration/05_calib_camera.py:70
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )

    # Compute reprojection error to evaluate calibration quality
    total_error = 0.0
    for i in range(len(object_points)):
        projected_points, _ = cv2.projectPoints(
            object_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(image_points[i], projected_points, cv2.NORM_L2) / len(projected_points)
        total_error += error
        
    mean_error = total_error / len(object_points)

    # Save the computed data to a compressed numpy file
    np.savez(
        output_path,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        reprojection_error=mean_error,
    )

    return ret, camera_matrix, dist_coeffs, mean_error


def main() -> None:
    """Main execution loop for capturing frames and running calibration."""
    args = parse_arguments()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pattern_size = (args.cols, args.rows)
    base_object_points = create_object_points(args.rows, args.cols, args.square_size)

    accumulated_object_points = []
    accumulated_image_points = []

    # Initialize camera with specific settings to prevent USB bandwidth timeouts
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))

    if not cap.isOpened():
        print(f"Critical Error: Could not open camera at index {args.camera}.")
        sys.exit(1)

    print("--- Calibration Mode Active ---")
    print("Press [SPACE] to capture a view.")
    print("Press [C] to calculate calibration and save.")
    print("Press [Q] to quit.")

    while True:
        success, frame = cap.read()
        if not success:
            continue

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # findChessboardCorners flags taken from /home/snorlix/camera_calibration/05_calib_camera.py:50
        # If desired number of corners are found in the image then ret = True
        corners_found, corners = cv2.findChessboardCorners(
            gray_frame,
            pattern_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_FAST_CHECK + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )

        display_frame = frame.copy()
        if corners_found:
            # Draw and display the corners - taken from /home/snorlix/camera_calibration/05_calib_camera.py:58
            cv2.drawChessboardCorners(display_frame, pattern_size, corners, corners_found)

        # Update UI
        cv2.putText(
            display_frame, 
            f"Valid Captures: {len(accumulated_object_points)}", 
            (20, 40), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (0, 255, 0), 
            2
        )
        cv2.imshow("Camera Calibration", display_frame)

        # Handle user input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("q") or key == 27:  # 27 is the ESC key
            break
            
        elif key == ord(" ") and corners_found:
            # termination criteria taken from /home/snorlix/camera_calibration/05_calib_camera.py:20
            termination_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            # refining pixel coordinates for given 2d points - taken from /home/snorlix/camera_calibration/05_calib_camera.py:55
            refined_corners = cv2.cornerSubPix(
                gray_frame, corners, (11, 11), (-1, -1), termination_criteria
            )

            accumulated_object_points.append(base_object_points.copy())
            accumulated_image_points.append(refined_corners)
            print(f"Success: Captured view #{len(accumulated_object_points)}")
            
        elif key == ord("c"):
            if len(accumulated_object_points) < 10:
                print("Warning: Please capture at least 10 views for a stable calibration.")
                continue
                
            print("Processing calibration data... Please wait.")
            image_size = (frame.shape[1], frame.shape[0])
            
            try:
                rms, matrix, dist, error = calibrate_camera_and_save(
                    accumulated_object_points, accumulated_image_points, image_size, output_path
                )
                print("\n--- Calibration Successful ---")
                print(f"RMS Error:          {rms:.4f}")
                print(f"Reprojection Error: {error:.4f} pixels")
                print(f"Data saved to:      {output_path.absolute()}")
                break
            except Exception as e:
                print(f"Error during calibration: {e}")

    # Cleanup resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
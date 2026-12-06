#!/usr/bin/env python3
"""Capture Basler views of charuco_v2_board.pdf and fit camera intrinsics."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np
from pypylon import genicam, pylon
import yaml


BOARD_SIZE = (7, 6)  # Columns and rows of squares.
SQUARE_MM = 25.0
MARKER_MM = 18.0
MIN_CORNERS = 6
MIN_VIEWS = 3
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "landing.yaml"


def make_board(square_mm=SQUARE_MM):
    aruco = getattr(cv2, "aruco", None)
    if not hasattr(aruco, "CharucoDetector"):
        raise RuntimeError("OpenCV with cv2.aruco.CharucoDetector is required")
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_5X5_100)
    square_m = square_mm / 1000
    board = aruco.CharucoBoard(BOARD_SIZE, square_m, square_m * MARKER_MM / SQUARE_MM, dictionary)
    board.setLegacyPattern(False)
    return board


def capture_views(params, board, directory):
    device = pylon.DeviceInfo()
    if params.get("camera_serial"):
        device.SetSerialNumber(params["camera_serial"])
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice(device))
    detector = cv2.aruco.CharucoDetector(board)
    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_Mono8
    object_points, image_points = [], []

    camera.Open()
    try:
        size = (camera.Width.Value, camera.Height.Value)
        offset = [camera.OffsetX.Value, camera.OffsetY.Value]
        expected_size = (params.get("image_width_px", size[0]), params.get("image_height_px", size[1]))
        expected_offset = params.get("camera_roi_offset_px", [-1, -1])
        if size != expected_size or (expected_offset != [-1, -1] and offset != expected_offset):
            raise ValueError(f"Camera ROI {size} at offset {offset} differs from the capture config")

        if "exposure_us" in params:
            camera.ExposureAuto.SetValue("Off")
            camera.ExposureTime.SetValue(float(params["exposure_us"]))
        if "gain_db" in params:
            gain = float(params["gain_db"])
            if gain == -1:
                camera.AutoFunctionROISelector.SetValue("ROI1")
                camera.AutoFunctionROIUseBrightness.SetValue(True)
                camera.GainAuto.SetValue("Continuous")
            else:
                camera.GainAuto.SetValue("Off")
                camera.Gain.SetValue(gain)

        directory.mkdir(parents=True, exist_ok=False)
        print(f"Saving {size[0]} x {size[1]} frames to {directory}", file=sys.stderr)
        frame_number = 0
        while True:
            print("Enter to capture, q then Enter to calibrate. ", end="", file=sys.stderr, flush=True)
            entry = sys.stdin.readline()
            if not entry:
                break
            command = entry.strip().lower()
            if command == "q":
                if len(image_points) >= MIN_VIEWS:
                    break
                print(f"Capture at least {MIN_VIEWS} valid views before calibrating.", file=sys.stderr)
            if command:
                continue

            try:
                grab = camera.GrabOne(3000)
            except genicam.TimeoutException:
                print("Camera timed out. Press Enter to retry.", file=sys.stderr)
                continue
            with grab:
                if not grab.GrabSucceeded():
                    print(f"Grab failed: {grab.ErrorDescription}", file=sys.stderr)
                    continue
                converted = converter.Convert(grab)
                gray = converted.GetArray()
                if gray.shape != (size[1], size[0]):
                    raise ValueError("Captured image dimensions differ from the camera ROI")
                frame_number += 1
                path = directory / f"frame_{frame_number:03d}.png"
                if not cv2.imwrite(str(path), gray):
                    raise OSError(f"Could not write {path}")
                corners, ids, _, _ = detector.detectBoard(gray)

            count = 0 if ids is None else len(ids)
            if count < MIN_CORNERS or board.checkCharucoCornersCollinear(ids):
                print(f"{path.name}: {count} corners, view excluded. Reposition the board and retry.",
                      file=sys.stderr)
                continue
            points_3d, points_2d = board.matchImagePoints(corners, ids)
            object_points.append(points_3d)
            image_points.append(points_2d)
            print(f"{path.name}: {count} corners, {len(image_points)} accepted views.", file=sys.stderr)
    finally:
        camera.Close()
    return object_points, image_points, size, offset


def fit_intrinsics(object_points, image_points, size, offset):
    if len(image_points) < MIN_VIEWS:
        raise ValueError(f"At least {MIN_VIEWS} valid views are needed for calibration")
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
    if (not np.isfinite(np.r_[rms, matrix.ravel(), distortion.ravel()]).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0):
        raise ValueError("Calibration produced invalid intrinsics. Collect more varied board views.")
    params = {
        "image_width_px": size[0],
        "image_height_px": size[1],
        "camera_roi_offset_px": offset,
        "camera_matrix": matrix.ravel().tolist(),
        "distortion_coefficients": distortion.ravel().tolist(),
    }
    data = yaml.safe_dump({"/**": {"ros__parameters": params}}, sort_keys=False)
    return f"# Fit RMS reprojection error: {rms:.3f} px from {len(image_points)} views\n{data}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="ROS YAML with camera serial, ROI, exposure time, and gain")
    parser.add_argument("--output-dir", type=Path, help="New directory for PNGs and intrinsics.yaml")
    parser.add_argument("--square-mm", type=float, default=SQUARE_MM,
                        help=f"Measured length of a printed square in mm (default: {SQUARE_MM:g})")
    args = parser.parse_args()
    if not np.isfinite(args.square_mm) or args.square_mm <= 0:
        parser.error("--square-mm must be positive and finite")

    directory = args.output_dir or Path(datetime.now().strftime("charuco_calibration_%Y%m%d_%H%M%S"))
    params = yaml.safe_load(args.config.read_text(encoding="utf-8"))["/**"]["ros__parameters"]
    board = make_board(args.square_mm)
    result = fit_intrinsics(*capture_views(params, board, directory))
    path = directory / "intrinsics.yaml"
    path.write_text(result, encoding="utf-8")
    print(result, end="")
    print(f"Saved {path}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, RuntimeError, cv2.error, genicam.GenericException, yaml.YAMLError) as exc:
        sys.exit(f"Calibration failed: {exc}")

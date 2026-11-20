"""Capture ChArUco views over SSH and fit the OpenCV pinhole calibration."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from generate_charuco_board import make_board


def detect(board, detector, image):
    corners, ids, _, _ = detector.detectBoard(image)
    if ids is None or len(ids) < 8 or board.checkCharucoCornersCollinear(ids):
        return None
    return board.matchImagePoints(corners, ids)


def capture(directory, serial):
    """One Enter per settled, distinct board pose. Store native-resolution images."""
    from pypylon import genicam, pylon

    factory = pylon.TlFactory.GetInstance()
    devices = [d for d in factory.EnumerateDevices() if not serial or d.GetSerialNumber() == serial]
    if len(devices) != 1:
        raise ValueError("Select one connected Basler camera using --serial")
    board = make_board()
    detector = cv2.aruco.CharucoDetector(board)
    cam = pylon.InstantCamera(factory.CreateDevice(devices[0]))
    cam.Open()
    try:
        geometry = {"serial": devices[0].GetSerialNumber(), "model": devices[0].GetModelName()}
        for key in ("Width", "Height", "OffsetX", "OffsetY", "ReverseX", "ReverseY", "PixelFormat",
                    "BinningHorizontal", "BinningVertical", "DecimationHorizontal", "DecimationVertical"):
            feature = cam.GetNodeMap().GetNode(key)
            if feature is not None and genicam.IsReadable(feature):
                geometry[key] = feature.ToString()
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / "camera.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != geometry:
                raise ValueError("Camera or stream geometry changed. Start another capture directory.")
        elif any(directory.glob("*.png")):
            raise ValueError("Choose a new directory or resume a session with its camera.json")
        else:
            manifest.write_text(json.dumps(geometry, indent=2) + "\n")
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        index = 1
        while True:
            try:
                response = input("Move and steady the board. Enter to capture, q to finish: ")
            except EOFError:
                break
            if response.strip().lower() == "q":
                break
            # Grab on demand so a buffered frame cannot precede the operator's prompt.
            grab = cam.GrabOne(3000)
            try:
                if not grab.GrabSucceeded():
                    print("Grab failed. Try again.")
                    continue
                bgr = converter.Convert(grab)
                gray = cv2.cvtColor(bgr.GetArray(), cv2.COLOR_BGR2GRAY)
            finally:
                grab.Release()
            matched = detect(board, detector, gray)
            if matched is None:
                print("Too few identifiable board corners. Reposition or improve the lighting.")
                continue
            while (directory / f"view-{index:04d}.png").exists():
                index += 1
            path = directory / f"view-{index:04d}.png"
            if not cv2.imwrite(str(path), gray):
                raise OSError(f"Could not write {path}")
            print(f"{path}   {len(matched[0])} corners")
    finally:
        cam.Close()


def fit(directory, output):
    board = make_board()
    detector = cv2.aruco.CharucoDetector(board)
    samples = []
    footprints = []
    size = None
    # Project the same four board points for every view, including partial views.
    cols = board.getChessboardSize()[0] - 1
    anchors = board.getChessboardCorners()[[0, cols - 1, -1, -cols], :2].reshape(-1, 1, 2)
    for path in sorted(directory.glob("*.png")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Unreadable image: {path}")
        if size is None:
            size = gray.shape[::-1]
        if size != gray.shape[::-1]:
            raise ValueError(f"Mixed image sizes: {path}")
        matched = detect(board, detector, gray)
        if matched is None:
            print(f"Skipping {path.name}: insufficient board corners")
            continue
        obj, img = matched
        H, _ = cv2.findHomography(obj.reshape(-1, 3)[:, :2], img.reshape(-1, 2))
        if H is None:
            continue
        footprint = cv2.perspectiveTransform(anchors, H).reshape(4, 2)
        # A stationary board can yield hundreds of near-identical frames.
        if any(np.linalg.norm(footprint - other, axis=1).mean() < 0.025 * np.hypot(*size)
               for other in footprints):
            print(f"Skipping {path.name}: duplicate viewpoint")
            continue
        footprints.append(footprint)
        samples.append((path.name, obj, img))

    if len(samples) < 10:
        raise ValueError(f"Found {len(samples)} distinct usable views. Capture at least 10, including tilted views.")
    train = [v for i, v in enumerate(samples) if i % 5 != 4]
    validation = samples[4::5]
    rms, K, D, rotations, _ = cv2.calibrateCamera(
        [v[1] for v in train], [v[2] for v in train], size, None, None)
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    spread_deg = np.degrees(np.arccos(np.clip(np.min(normals @ normals.T), -1, 1)))
    if (not np.isfinite(np.r_[rms, K.ravel(), D.ravel(), spread_deg]).all()
            or min(K[0, 0], K[1, 1]) <= 0 or not 0 < K[0, 2] < size[0]
            or not 0 < K[1, 2] < size[1] or spread_deg < 15):
        raise ValueError("Implausible fit or insufficient change in board tilt. Collect more varied views.")
    errors = []
    for name, obj, img in validation:
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, D)
        if not ok:
            raise ValueError(f"Could not fit held-out pose: {name}")
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        squared = ((projected.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(axis=1)
        errors.extend(squared)
        print(f"Held-out {name}: {np.sqrt(squared.mean()):.3f} px RMS")
    held_out = np.sqrt(np.mean(errors))
    if not np.isfinite(held_out):
        raise ValueError("Non-finite held-out reprojection error")
    summary = (f"{len(train)} fit views, {len(validation)} held out; "
               f"training RMS {rms:.3f} px, held-out RMS {held_out:.3f} px")
    # This is an intrinsics-only ROS parameter overlay. Preserve the landing file.
    with output.open("x") as out:
        out.write(f"# {summary}\n/**:\n  ros__parameters:\n")
        out.write(f"    image_width_px: {size[0]}\n    image_height_px: {size[1]}\n")
        out.write(f"    camera_matrix: {json.dumps(K.ravel().tolist())}\n")
        out.write(f"    distortion_coefficients: {json.dumps(D.ravel().tolist())}\n")
    print(summary, f"\nWrote {output}. Review residuals and check an independent measured pose.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="Capture views interactively from the Basler camera")
    cap.add_argument("directory", type=Path)
    cap.add_argument("--serial", help="Camera serial number (optional for one connected camera)")
    solve = sub.add_parser("fit", help="Fit saved PNG views and write a new intrinsics YAML")
    solve.add_argument("directory", type=Path)
    solve.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "capture":
            capture(args.directory, args.serial)
        else:
            fit(args.directory, args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

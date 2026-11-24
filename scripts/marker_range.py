#!/usr/bin/env python3
"""Measure detection coverage on the nested ID 8 / ID 14 print with a Basler camera."""
import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import select
import sys

import cv2
import numpy as np
from pypylon import pylon
import yaml

from aruco_uav_landing.vision import PadCamera


@dataclass
class Coverage:
    decoded: int = 0
    accepted: int = 0
    max_x: float = 0.
    max_y: float = 0.
    max_xy: float = 0.
    min_height: float = float("inf")

    def record(self, camera_position):
        x, y, height = np.abs(camera_position)
        self.max_x = max(self.max_x, x)
        self.max_y = max(self.max_y, y)
        self.max_xy = max(self.max_xy, np.hypot(x, y))
        self.min_height = min(self.min_height, height)
        self.accepted += 1


def measure_frame(camera, image, squares, stats):
    if image.shape[1::-1] != camera.size:
        raise ValueError("Image dimensions differ from calibrated ROI")
    gray = camera.clahe.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    corners, ids, _ = camera.detector.detectMarkers(gray)
    if ids is None:
        return
    for marker, square in squares.items():
        matches = np.flatnonzero(ids.ravel() == marker)
        if not len(matches):
            continue
        stats[marker].decoded += 1
        if len(matches) != 1:
            continue
        pixels = corners[matches[0]].reshape(4, 2)
        try:
            ok, r, t = cv2.solvePnP(square, pixels, camera.K, camera.D,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok or not np.isfinite(np.r_[r, t]).all():
                continue
            rotation = cv2.Rodrigues(r)[0]
            projected, _ = cv2.projectPoints(square, r, t, camera.K, camera.D)
        except cv2.error:
            continue
        error = projected.reshape(4, 2) - pixels
        rms = np.sqrt(np.mean(np.sum(error**2, axis=1)))
        if rms <= camera.rms_limit and np.all(square @ rotation[2] + t[2, 0] > 0):
            # Invert marker-to-camera pose to measure camera travel in pad axes.
            stats[marker].record(-rotation.T @ t.ravel())


def run(camera, squares, stats):
    cam = camera.configured_device()
    cam.Open()
    frames = 0
    try:
        camera.configure_acquisition(cam)
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        print("Move the camera over the print. Press Enter to finish.", flush=True)
        while not select.select([sys.stdin], [], [], 0)[0]:
            grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
            if grab is None:
                continue
            try:
                if grab.GrabSucceeded():
                    frames += 1
                    measure_frame(camera, converter.Convert(grab).GetArray(), squares, stats)
            finally:
                grab.Release()
        sys.stdin.readline()
    except KeyboardInterrupt:
        pass
    finally:
        cam.Close()
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config/landing.yaml")
    parser.add_argument("--outer-mm", type=float, default=254., help="ID 8 black-square side in mm")
    parser.add_argument("--inner-mm", type=float, default=20.32, help="ID 14 black-square side in mm")
    args = parser.parse_args()
    sizes = {8: args.outer_mm / 1000, 14: args.inner_mm / 1000}
    if not all(np.isfinite(side) and side > 0 for side in sizes.values()):
        parser.error("Marker side lengths must be positive and finite")
    params = yaml.safe_load(args.config.read_text())["/**"]["ros__parameters"]
    params["marker_length_m"] = sizes[8]
    camera = PadCamera(params.get, params["camera_fps"], logging.getLogger(__name__))
    squares = {marker: camera.square * (side / sizes[8]) for marker, side in sizes.items()}
    stats = {marker: Coverage() for marker in sizes}
    frames = run(camera, squares, stats)
    print(f"Processed {frames} frames. Distances in metres, relative to each printed marker.")
    for marker, s in stats.items():
        print(f"ID {marker} ({1000*sizes[marker]:g} mm): decoded {s.decoded}, accepted {s.accepted}")
        if s.accepted:
            print(f"  max |x| {s.max_x:.4f}, max |y| {s.max_y:.4f}, "
                  f"max horizontal distance {s.max_xy:.4f}, lowest height {s.min_height:.4f}")
        else:
            print("  No valid pose; distances unavailable.")


if __name__ == "__main__":
    main()

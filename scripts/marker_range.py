#!/usr/bin/env python3
"""Measure nested ID 8 / ID 14 coverage with ArUco3 at a minimum marker-length ratio of 0.01."""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import select
import sys
from time import perf_counter_ns, time_ns

import cv2
import numpy as np
from pypylon import pylon
import yaml

from aruco_uav_landing.vision import PadCamera


CORNER_FIELDS = [f"corner{i}_{axis}_px" for i in range(4) for axis in ("u", "v")]
CSV_FIELDS = ["frame", "host_receive_unix_ns", "marker_id", "status", *CORNER_FIELDS,
              "marker_in_camera_x_m", "marker_in_camera_y_m", "marker_in_camera_z_m",
              "camera_in_marker_x_m", "camera_in_marker_y_m", "camera_in_marker_z_m",
              "reprojection_rms_px", "camera_grab_ms", "marker_detection_ms", "pose_estimation_ms"]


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
    started = perf_counter_ns()
    corners, ids, _ = camera.detector.detectMarkers(gray)
    detection_ms = (perf_counter_ns() - started) / 1e6
    rows = []
    if ids is None:
        return rows
    for marker, square in squares.items():
        matches = np.flatnonzero(ids.ravel() == marker)
        if not len(matches):
            continue
        stats[marker].decoded += 1
        for index in matches:
            pixels = corners[index].reshape(4, 2)
            row = dict(zip(CORNER_FIELDS, pixels.ravel()))
            row.update(marker_id=marker, status="ambiguous_id", marker_detection_ms=detection_ms)
            rows.append(row)
            if len(matches) > 1:
                continue
            row["status"] = "solver_failed"
            started = perf_counter_ns()
            try:
                ok, r, t = cv2.solvePnP(square, pixels, camera.K, camera.D,
                                        flags=cv2.SOLVEPNP_IPPE_SQUARE)
            except cv2.error:
                continue
            finally:
                row["pose_estimation_ms"] = (perf_counter_ns() - started) / 1e6
            try:
                if not ok or r is None or t is None or not np.isfinite(np.r_[r, t]).all():
                    continue
                rotation = cv2.Rodrigues(r)[0]
                projected, _ = cv2.projectPoints(square, r, t, camera.K, camera.D)
            except cv2.error:
                continue
            error = projected.reshape(4, 2) - pixels
            rms = np.sqrt(np.mean(np.sum(error**2, axis=1)))
            camera_position = -rotation.T @ t.ravel()
            for axis, translation, position in zip("xyz", t.ravel(), camera_position):
                row[f"marker_in_camera_{axis}_m"] = translation
                row[f"camera_in_marker_{axis}_m"] = position
            row["reprojection_rms_px"] = rms
            row["status"] = "rejected"
            if rms <= camera.rms_limit and np.all(square @ rotation[2] + t[2, 0] > 0):
                # Invert marker-to-camera pose to measure camera travel in pad axes.
                stats[marker].record(camera_position)
                row["status"] = "accepted"
    return rows


def run(camera, squares, stats, writer):
    cam = camera.configured_device()
    cam.Open()
    frames = 0
    height_bins = defaultdict(Counter)
    try:
        camera.configure_acquisition(cam)
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        print("Move the camera over the print. Press Enter to finish.", flush=True)
        print("Cumulative accepted poses by camera height in cm (lower bound inclusive).")
        while not select.select([sys.stdin], [], [], 0)[0]:
            started = perf_counter_ns()
            grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
            grab_ms = (perf_counter_ns() - started) / 1e6
            if grab is not None:
                try:
                    if grab.GrabSucceeded():
                        received_ns = time_ns()
                        frames += 1
                        rows = measure_frame(camera, converter.Convert(grab).GetArray(), squares, stats)
                        for row in rows:
                            writer.writerow(dict(frame=frames, host_receive_unix_ns=received_ns,
                                                 camera_grab_ms=grab_ms, **row))
                            if row["status"] == "accepted":
                                bin_index = int(abs(row["camera_in_marker_z_m"]) * 10)
                                height_bins[bin_index][row["marker_id"]] += 1
                finally:
                    grab.Release()
            summary = []
            for index, counts in sorted(height_bins.items()):
                by_id = ", ".join(f"ID {marker}={counts[marker]}" for marker in squares)
                summary.append(f"[{index * 10},{(index + 1) * 10}) cm: {by_id}")
            print(f"Frames {frames} | " + (" | ".join(summary) or "No accepted poses yet"), flush=True)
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
    parser.add_argument("--csv", type=Path, default=Path(f"marker_range_{time_ns()}.csv"),
                        help="New CSV file for raw detections (default: timestamped file in current directory)")
    args = parser.parse_args()
    sizes = {8: args.outer_mm / 1000, 14: args.inner_mm / 1000}
    if not all(np.isfinite(side) and side > 0 for side in sizes.values()):
        parser.error("Marker side lengths must be positive and finite")
    params = yaml.safe_load(args.config.read_text())["/**"]["ros__parameters"]
    params["marker_length_m"] = sizes[8]
    camera = PadCamera(params.get, params["camera_fps"], logging.getLogger(__name__))
    detector_params = camera.detector.getDetectorParameters()
    detector_params.useAruco3Detection = True
    detector_params.minSideLengthCanonicalImg = 32
    detector_params.minMarkerLengthRatioOriginalImg = 0.01
    camera.detector.setDetectorParameters(detector_params)
    squares = {marker: camera.square * (side / sizes[8]) for marker, side in sizes.items()}
    stats = {marker: Coverage() for marker in sizes}
    try:
        output = args.csv.open("x", newline="", encoding="utf-8", buffering=1)
    except OSError as exc:
        parser.error(str(exc))
    with output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        print(f"Writing detections to {args.csv.resolve()}", flush=True)
        frames = run(camera, squares, stats, writer)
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

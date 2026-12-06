#!/usr/bin/env python3
"""Print each marker's estimate of drone position relative to the shared pad centre.

Positions are in PX4 body-frame metres: x forward (image up), y right, z down.
"""
import logging
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from pypylon import pylon
import yaml

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from aruco_uav_landing.vision import PadCamera


def capture_pad_positions(camera):
    cam = camera.configured_device()
    cam.Open()
    try:
        camera.configure_acquisition(cam)
        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
            if grab is None:
                continue
            with grab:
                if grab.GrabSucceeded():
                    image = converter.Convert(grab).GetArray()
                    pad_positions = camera.locate_pad_positions(image)
                    if pad_positions:
                        return pad_positions
    finally:
        cam.Close()
    return {}


def main():
    config = REPO_DIR / "config" / "landing.yaml"
    params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    camera = PadCamera(params.get, params["camera_fps"], logging.getLogger(__name__))
    pad_positions = capture_pad_positions(camera)
    if not pad_positions:
        raise SystemExit("No valid ArUco marker pose found within 5 seconds.")

    mount = np.reshape(params["camera_to_body"], (3, 3))
    camera_offset = np.asarray(params["camera_offset_body_m"])
    lines = []
    for marker, pad_centre in pad_positions.items():
        # Reverse the vehicle-to-pad vector to express the vehicle relative to the pad.
        x, y, z = -(mount @ pad_centre + camera_offset)
        lines.append(f"id={marker}  x={x:.3f} m  y={y:.3f} m  z={z:.3f} m")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Print one live drone position relative to the median visible marker centre."""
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


def capture_marker_median(camera):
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
                    median = camera.locate_marker_median(image)
                    if median is not None:
                        return median
    finally:
        cam.Close()
    return None


def main():
    config = REPO_DIR / "config" / "landing.yaml"
    params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    camera = PadCamera(params.get, params["camera_fps"], logging.getLogger(__name__))
    median = capture_marker_median(camera)
    if median is None:
        raise SystemExit("No valid ArUco marker pose found within 5 seconds.")

    mount = np.reshape(params["camera_to_body"], (3, 3))
    camera_offset = np.asarray(params["camera_offset_body_m"])
    # Add the vehicle-to-camera offset, then reverse the vector to get vehicle position.
    forward, right, down = -(mount @ median + camera_offset)
    print(f"forward={forward:.3f} m  right={right:.3f} m  down={down:.3f} m")


if __name__ == "__main__":
    main()

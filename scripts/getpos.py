#!/usr/bin/env python3
"""Print drone positions relative to each solved ArUco marker in one live frame."""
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


def capture_marker_positions(camera):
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
                    marker_centres = camera.locate_marker_positions(image)
                    if marker_centres:
                        return marker_centres
    finally:
        cam.Close()
    return {}


def main():
    config = REPO_DIR / "config" / "landing.yaml"
    params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    camera = PadCamera(params.get, params["camera_fps"], logging.getLogger(__name__))
    marker_centres = capture_marker_positions(camera)
    if not marker_centres:
        raise SystemExit("No valid ArUco marker pose found within 5 seconds.")

    mount = np.reshape(params["camera_to_body"], (3, 3))
    camera_offset = np.asarray(params["camera_offset_body_m"])
    lines = []
    for marker, centre in marker_centres.items():
        # Reverse the vehicle-to-marker vector to express the vehicle relative to the marker.
        forward, right, down = -(mount @ centre + camera_offset)
        lines.append(f"id={marker}  forward={forward:.3f} m  right={right:.3f} m  down={down:.3f} m")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

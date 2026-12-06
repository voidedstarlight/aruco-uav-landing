"""Save frames from the configured Basler camera until Ctrl+C."""
import argparse
from math import ceil, isfinite
from pathlib import Path
from tempfile import mkdtemp

import cv2
import yaml
from pypylon import pylon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fps", type=float, metavar="HZ",
                        help="Capture rate in frames per second (defaults to landing.yaml camera_fps)")
    parser.add_argument("--preserve", action="store_true",
                        help="Keep every saved JPEG in a new directory under scripts/captures")
    args = parser.parse_args()

    directory = Path(__file__).resolve().parent
    config = directory.parent / "config" / "landing.yaml"
    params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    fps = float(params["camera_fps"]) if args.fps is None else args.fps
    if not isfinite(fps) or fps <= 0:
        parser.error("capture rate must be finite and positive")
    device = pylon.DeviceInfo()
    if params.get("camera_serial"):
        device.SetSerialNumber(params["camera_serial"])
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice(device))
    pending = None

    camera.Open()
    try:
        camera.ExposureAuto.SetValue("Off")
        camera.ExposureTime.SetValue(float(params["exposure_us"]))
        camera.AcquisitionFrameRateEnable.SetValue(True)
        camera.AcquisitionFrameRate.SetValue(fps)
        gain = float(params["gain_db"])
        if gain == -1:
            camera.AutoFunctionROISelector.SetValue("ROI1")
            camera.AutoFunctionROIUseBrightness.SetValue(True)
            camera.GainAuto.SetValue("Continuous")
        else:
            camera.GainAuto.SetValue("Off")
            camera.Gain.SetValue(gain)

        converter = pylon.ImageFormatConverter()
        converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        timeout_ms = max(5000, ceil(2000 / fps))
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        output_dir = directory
        if args.preserve:
            captures = directory / "captures"
            captures.mkdir(exist_ok=True)
            output_dir = Path(mkdtemp(prefix="session-", dir=captures))
            print(f"Saving images to {output_dir}", flush=True)
        pending = output_dir / ".latest.tmp.jpg"
        frame_number = 1
        while camera.IsGrabbing():
            with camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException) as grab:
                if not grab.GrabSucceeded():
                    raise RuntimeError(f"Grab failed: {grab.ErrorDescription}")
                frame = converter.Convert(grab)
                if not cv2.imwrite(str(pending), frame.GetArray()):
                    raise OSError(f"Cannot write {pending}")
                output = output_dir / (f"{frame_number:06d}.jpg" if args.preserve else "latest.jpg")
                pending.replace(output)
                frame_number += 1
    finally:
        camera.Close()
        if pending is not None:
            pending.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

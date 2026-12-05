"""Refresh scripts/latest.jpg from the configured Basler camera until Ctrl+C."""
from pathlib import Path

import cv2
import yaml
from pypylon import pylon


def main():
    directory = Path(__file__).resolve().parent
    config = directory.parent / "config" / "landing.yaml"
    params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
    device = pylon.DeviceInfo()
    if params.get("camera_serial"):
        device.SetSerialNumber(params["camera_serial"])
    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice(device))
    output = directory / "latest.jpg"
    pending = directory / ".latest.tmp.jpg"

    camera.Open()
    try:
        camera.ExposureAuto.SetValue("Off")
        camera.ExposureTime.SetValue(float(params["exposure_us"]))
        camera.AcquisitionFrameRateEnable.SetValue(True)
        camera.AcquisitionFrameRate.SetValue(float(params["camera_fps"]))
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
        camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        while camera.IsGrabbing():
            with camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException) as grab:
                if not grab.GrabSucceeded():
                    raise RuntimeError(f"Grab failed: {grab.ErrorDescription}")
                frame = converter.Convert(grab)
                if not cv2.imwrite(str(pending), frame.GetArray()):
                    raise OSError(f"Cannot write {pending}")
                pending.replace(output)
    finally:
        camera.Close()
        pending.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

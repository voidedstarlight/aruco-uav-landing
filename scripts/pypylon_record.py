from pypylon import pylon
import cv2
import sys

FPS = 30
DURATION_SEC = 30

try:
    DURATION_SEC = float(sys.argv[1])
except: pass

camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.Open()
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

converter = pylon.ImageFormatConverter()
converter.OutputPixelFormat = pylon.PixelType_BGR8packed
converter.OutputBitAlignment.SetValue(pylon.OutputBitAlignment_MsbAligned)

grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
height, width, _ = converter.Convert(grab_result).GetArray().shape
grab_result.Release()

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("output.mp4", fourcc, FPS, (width, height))

camera.AcquisitionFrameRateEnable.SetValue(True)
camera.AcquisitionFrameRate.SetValue(FPS)
camera.ExposureTime.SetValue(5000)
camera.GainAuto.SetValue("Continuous")

frame_number = 0

try:
    print("Started recording")
    while camera.IsGrabbing():
        grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
        
        if grab_result.GrabSucceeded():
            pylon_image = converter.Convert(grab_result)
            image = pylon_image.GetArray()

            out.write(image)
            
        grab_result.Release()

        frame_number += 1
        if frame_number >= FPS * DURATION_SEC: break
finally:
    camera.StopGrabbing()
    camera.Close()
    out.release()

from pypylon import pylon

import cv2
import numpy as np

if not hasattr(cv2, "aruco"):
    raise RuntimeError("This OpenCV installation does not include ArUco.")

DICTIONARY_NAME = "DICT_4X4_50"

dictionary = cv2.aruco.getPredefinedDictionary(
    getattr(cv2.aruco, DICTIONARY_NAME)
)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, parameters)

clahe = cv2.createCLAHE(
    clipLimit=2.0,
    tileGridSize=(8, 8)
)

camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
camera.Open()
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

camera.AcquisitionFrameRateEnable.SetValue(True)
camera.AcquisitionFrameRate.SetValue(10)
camera.ExposureTime.SetValue(50000)

converter = pylon.ImageFormatConverter()
converter.OutputPixelFormat = pylon.PixelType_BGR8packed

def detect_markers(image):
    if image is None:
        raise ValueError("Upload an image before running detection.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = clahe.apply(gray)

    corners, ids, rejected = detector.detectMarkers(enhanced)

    markers = []

    if ids is not None:
        for marker_id, marker_corners in zip(ids.flatten(), corners):
            points = marker_corners.reshape(4, 2)

            markers.append({
                "id": int(marker_id),
                "corners": points.tolist()
            })

    return {
        "markers": markers,
        "rejected_candidate_count": len(rejected)
    }

try:
    while camera.IsGrabbing():
        grab_result = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
        
        if grab_result.GrabSucceeded():
            pylon_image = converter.Convert(grab_result)
            image = pylon_image.GetArray()

            results = detect_markers(image)

            if results["markers"]:
                # only accounts for first marker in array

                corners = results["markers"][0]["corners"]

                avg_x = (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]) / 4
                avg_y = (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]) / 4

                print(f"ID {results["markers"][0]["id"]} ({avg_x}, {avg_y})")
            else:
                print("No marker detected")
            
        grab_result.Release()
finally:
    # 4. Clean up resources
    camera.StopGrabbing()
    camera.Close()

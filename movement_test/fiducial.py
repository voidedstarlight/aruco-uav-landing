"""Basler acquisition and metric pad observations, independent of the ROS timer."""
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np
from pypylon import pylon


class PadDetector:
    def __init__(self, image_size, camera_matrix, distortion, marker_id, side, max_rms):
        self.image_size = tuple(image_size)
        self.K = np.asarray(camera_matrix, dtype=float).reshape(3, 3)
        self.D = np.asarray(distortion, dtype=float)
        if (min(self.image_size) <= 0 or not np.isfinite(self.K).all()
                or min(self.K[0, 0], self.K[1, 1]) <= 0
                or not np.allclose(self.K[2], [0, 0, 1])
                or not np.allclose([self.K[0, 1], self.K[1, 0]], 0)):
            raise ValueError("Supply calibrated image dimensions and a pinhole camera_matrix")
        if self.D.size not in (4, 5, 8, 12, 14) or not np.isfinite(self.D).all():
            raise ValueError("Supply the OpenCV pinhole distortion_coefficients")
        if not 0 <= marker_id < 50 or not np.isfinite(side) or side <= 0:
            raise ValueError("Supply a DICT_4X4_50 marker_id and measured marker_length_m > 0")
        if not np.isfinite(max_rms) or max_rms <= 0:
            raise ValueError("max_reprojection_rms_px must be finite and positive")
        self.marker_id = marker_id
        self.max_rms = max_rms
        self.square = (side / 2) * np.array(
            [[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], dtype=float)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def translation(self, bgr):
        if bgr.shape[1::-1] != self.image_size:
            raise ValueError(f"Frame size {bgr.shape[1::-1]} differs from calibration {self.image_size}")
        gray = self.clahe.apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        corners, ids, _ = self.detector.detectMarkers(gray)
        matches = np.flatnonzero(ids.ravel() == self.marker_id) if ids is not None else []
        if len(matches) != 1:
            return None
        points = corners[matches[0]].reshape(4, 2).astype(float)
        ok, rotation, translation = cv2.solvePnP(
            self.square, points, self.K, self.D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.isfinite(translation).all() or not np.isfinite(rotation).all():
            return None
        depths = self.square @ cv2.Rodrigues(rotation)[0][2] + translation[2, 0]
        projected, _ = cv2.projectPoints(self.square, rotation, translation, self.K, self.D)
        rms = np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - points) ** 2, axis=1)))
        if np.min(depths) > 0 and rms <= self.max_rms:
            return translation.ravel()
        return None


class BaslerWorker:
    def __init__(self, detector, fps, exposure_us, logger):
        self.detector = detector
        self.fps = fps
        self.exposure_us = exposure_us
        self.logger = logger
        self.stop = Event()
        self.lock = Lock()
        self.frame = None
        self.thread = Thread(target=self.run, name="basler-aruco", daemon=True)

    def latest(self):
        with self.lock:
            return self.frame

    def store(self, frame):
        with self.lock:
            self.frame = frame

    def run(self):
        while not self.stop.is_set():
            try:
                self.grab()
            except Exception as exc:
                self.logger.error(f"Basler acquisition failed: {exc}", throttle_duration_sec=5.0)
            self.store(None)
            self.stop.wait(1.0)

    def grab(self):
        camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        camera.Open()
        try:
            camera.AcquisitionFrameRateEnable.SetValue(True)
            camera.AcquisitionFrameRate.SetValue(self.fps)
            camera.ExposureTime.SetValue(self.exposure_us)
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            while camera.IsGrabbing() and not self.stop.is_set():
                result = camera.RetrieveResult(250, pylon.TimeoutHandling_Return)
                if result is None:
                    self.store(None)
                    continue
                try:
                    stamp = monotonic()
                    if result.GrabSucceeded():
                        converted = converter.Convert(result)
                        self.store((stamp, self.detector.translation(converted.GetArray())))
                    else:
                        self.store(None)
                finally:
                    result.Release()
        finally:
            camera.Close()  # pylon also stops grabbing on close.

    def close(self):
        self.stop.set()
        self.thread.join()

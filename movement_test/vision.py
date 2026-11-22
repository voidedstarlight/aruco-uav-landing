"""Metric pad observations from the calibrated downward Basler camera."""
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np
from pypylon import pylon


class PadCamera:
    def __init__(self, param, fps, logger):
        self.fps = fps
        self.exposure = param("exposure_us", 30000.0)
        self.size = (param("image_width_px", 1920), param("image_height_px", 1200))
        self.K = np.array(param("camera_matrix", [0.] * 9)).reshape(3, 3)
        self.D = np.array(param("distortion_coefficients", [0.] * 5))
        side = param("marker_length_m", 0.0)
        self.marker = param("marker_id", 8)
        self.rms_limit = param("max_reprojection_rms_px", 2.0)
        if (not np.isfinite(np.r_[self.K.ravel(), self.D, side, self.rms_limit,
                                  self.exposure]).all() or min(self.size) <= 0
                or min(self.K[0, 0], self.K[1, 1], side, self.rms_limit, self.exposure) <= 0
                or not np.allclose(self.K[2], [0, 0, 1]) or not 0 <= self.marker < 50):
            raise ValueError("Invalid camera intrinsics, acquisition settings or marker geometry")
        self.square = side / 2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.detector = cv2.aruco.ArucoDetector(dictionary, params)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.lock = Lock()
        self.observation = None
        self.stop = Event()
        self.logger = logger
        self.worker = Thread(target=self.run, daemon=True)

    def locate(self, image):
        if image.shape[1::-1] != self.size:
            raise ValueError("Image dimensions differ from calibrated ROI")
        gray = self.clahe.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        corners, ids, _ = self.detector.detectMarkers(gray)
        matches = [] if ids is None else np.flatnonzero(ids.ravel() == self.marker)
        if len(matches) != 1:
            return None
        pixels = corners[matches[0]].reshape(4, 2)
        ok, r, t = cv2.solvePnP(self.square, pixels, self.K, self.D,
                                flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.isfinite(np.r_[r, t]).all():
            return None
        projected, _ = cv2.projectPoints(self.square, r, t, self.K, self.D)
        residual = projected.reshape(4, 2) - pixels
        depths = self.square @ cv2.Rodrigues(r)[0][2] + t[2, 0]
        if min(depths) > 0 and np.sqrt(np.mean(np.sum(residual**2, axis=1))) <= self.rms_limit:
            return t.ravel()
        return None

    def store(self, observation):
        with self.lock:
            self.observation = observation

    def latest(self):
        with self.lock:
            return self.observation

    def run(self):
        while not self.stop.is_set():
            try:
                self.capture()
            except Exception as exc:
                self.store(None)
                self.logger.error(f"Basler acquisition: {exc}", throttle_duration_sec=5)
                self.stop.wait(1)

    def configure_acquisition(self, cam):
        cam.ExposureAuto.SetValue("Off")
        cam.ExposureTime.SetValue(self.exposure)
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(self.fps)
        cam.AutoFunctionROISelector.SetValue("ROI1")
        cam.AutoFunctionROIUseBrightness.SetValue(True)
        cam.GainAuto.SetValue("Continuous")

    def capture(self):
        cam = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        cam.Open()
        try:
            self.configure_acquisition(cam)
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            while not self.stop.is_set():
                grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
                if grab is None:
                    self.store(None)
                    continue
                try:
                    # Host-side exposure midpoint estimate; USB transfer latency remains.
                    stamp = monotonic() - self.exposure / 2e6
                    pose = self.locate(converter.Convert(grab).GetArray()) if grab.GrabSucceeded() else None
                    self.store((stamp, pose))
                finally:
                    grab.Release()
        finally:
            cam.Close()

    def close(self):
        self.stop.set()
        if self.worker.is_alive():
            self.worker.join()

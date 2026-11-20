"""Basler frame acquisition and asynchronous delivery of processing results."""
from threading import Event, Lock, Thread
from time import monotonic

from pypylon import pylon


class BaslerWorker:
    def __init__(self, process_frame, fps, exposure_us, logger):
        self.process_frame = process_frame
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
                        self.store((stamp, self.process_frame(converted.GetArray())))
                    else:
                        self.store(None)
                finally:
                    result.Release()
        finally:
            camera.Close()  # pylon also stops grabbing on close.

    def close(self):
        self.stop.set()
        self.thread.join()

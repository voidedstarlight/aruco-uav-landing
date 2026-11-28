"""Metric pad observations from the calibrated downward Basler camera."""
from threading import Event, Lock, Thread
from typing import NamedTuple

import cv2
import numpy as np
from pypylon import pylon

from .debug import DebugFrameWriter, MarkerLossWriter
from .timing import StageTimings


class PadPose(NamedTuple):
    centre_camera_m: np.ndarray
    top_axis_camera: np.ndarray  # Unit vector towards the printed top edge (marker +Y).


def make_detector(backend):
    if backend == "aruco2":
        try:
            import aruco2_bench
        except ImportError as exc:
            raise ImportError(
                "aruco_detector=aruco2 requires the native aruco2_bench module and its "
                f"shared libraries in the landing node's environment ({exc})"
            ) from exc
        aruco2_bench.set_threads(cv2.getNumThreads())
        return aruco2_bench
    if backend == "opencv":
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        return cv2.aruco.ArucoDetector(dictionary, params)
    raise ValueError(f"Unknown aruco_detector {backend!r}. Use 'aruco2' or 'opencv'.")


class PadCamera:
    def __init__(self, param, fps, logger):
        self.fps = fps
        self.serial = param("camera_serial", "")
        self.roi_offset = param("camera_roi_offset_px", [-1, -1])
        self.exposure = param("exposure_us", 800.0)
        self.gain_db = param("gain_db", -1.)
        if (type(self.gain_db) not in (int, float) or not np.isfinite(self.gain_db)
                or (self.gain_db < 0 and self.gain_db != -1)):
            raise ValueError("gain_db must be -1 for continuous auto gain or a nonnegative gain in dB")

        self.size = (param("image_width_px", 1920), param("image_height_px", 1200))
        self.K = np.array(param("camera_matrix", [0.] * 9)).reshape(3, 3)
        self.D = np.array(param("distortion_coefficients", [0.] * 5))
        side = param("marker_length_m", 0.0)
        self.marker = param("marker_id", 8)
        self.rms_limit = param("max_reprojection_rms_px", 4.0)
        if (not np.isfinite(np.r_[self.K.ravel(), self.D, side, self.rms_limit,
                                  self.exposure]).all() or min(self.size) <= 0
                or min(self.K[0, 0], self.K[1, 1], side, self.rms_limit, self.exposure) <= 0
                or not np.allclose(self.K[2], [0, 0, 1]) or not 0 <= self.marker < 50):
            raise ValueError("Invalid camera intrinsics, acquisition settings or marker geometry")
        # IPPE_SQUARE requires this marker-centered order, matching ArUco's decoded corners.
        self.square = side / 2 * np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]])
        # Try the outer marker first for its wider corner spacing.
        self.marker_centres = {}
        self.squares = {self.marker: self.square}
        inner = param("nested_marker_id", -1)  # Existing single-marker configs remain single-marker.
        inner_side = param("nested_marker_length_m", 0.02032)
        if inner != -1:
            if not 0 <= inner < 50 or inner == self.marker or not np.isfinite(inner_side) or inner_side <= 0:
                raise ValueError("Invalid nested marker ID or length")
            self.squares[inner] = self.square * (inner_side / side)
            offset_xy = np.asarray(param("nested_marker_offset_xy_m", [0., 0.]), dtype=float)
            if offset_xy.shape != (2,) or not np.isfinite(offset_xy).all():
                raise ValueError("Invalid nested marker offset in pad coordinates")
            self.marker_centres[inner] = np.r_[offset_xy, 0.]
        if param("corner_markers_enabled", False):
            corner_side = param("corner_marker_length_m", 0.02032)
            gap = param("corner_marker_gap_m", 0.006)
            if not np.isfinite([corner_side, gap]).all() or corner_side <= 0 or gap < 0:
                raise ValueError("Invalid corner marker length or gap")
            offset = side / 2 + gap + corner_side / 2
            corner_square = self.square * (corner_side / side)
            # All prints are upright. Board +X points right and +Y points up.
            for marker, (x, y) in ((20, (-1, 1)), (21, (1, 1)), (22, (1, -1)), (23, (-1, -1))):
                if marker in self.squares:
                    raise ValueError(f"Corner marker ID {marker} is already in use")
                self.squares[marker] = corner_square
                self.marker_centres[marker] = np.array([x * offset, y * offset, 0.])
        backend = param("aruco_detector", "opencv")
        self.detector = make_detector(backend)
        logger.info(f"Marker detector={backend} dictionary=DICT_4X4_50 acquisition_hz={fps:g}")
        self.clahe = cv2.createCLAHE(1.0, (8, 8))
        self.lock = Lock()
        self.observation = None
        self.sequence = 0
        self.stop = Event()
        self.logger = logger
        self.rejected_frames = DebugFrameWriter(param("rejected_frame_dir", "~/debug_frames/rejected"), logger)
        self.loss_frames = MarkerLossWriter(param("loss_frame_dir", "~/debug_frames/marker_loss"), logger)
        self.worker = Thread(target=self.run, daemon=True)

    def configure_acquisition(self, cam):
        if list(self.roi_offset) != [-1, -1]:
            offset = [cam.OffsetX.Value, cam.OffsetY.Value]
            if offset != list(self.roi_offset):
                raise ValueError(f"Camera ROI offset {offset} differs from calibration {self.roi_offset}")
        cam.ExposureAuto.SetValue("Off")
        cam.ExposureTime.SetValue(self.exposure)
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(self.fps)
        if self.gain_db == -1:
            cam.AutoFunctionROISelector.SetValue("ROI1")
            cam.AutoFunctionROIUseBrightness.SetValue(True)
            cam.GainAuto.SetValue("Continuous")
        else:
            cam.GainAuto.SetValue("Off")
            cam.Gain.SetValue(float(self.gain_db))

    def configured_device(self):
        factory = pylon.TlFactory.GetInstance()
        device = pylon.DeviceInfo()
        if self.serial:
            device.SetSerialNumber(self.serial)
        return pylon.InstantCamera(factory.CreateFirstDevice(device))

    def locate(self, image, stamp=None, timing=None):
        pose = self.locate_pose(image, stamp, timing)
        return None if pose is None else pose.centre_camera_m

    def locate_pose(self, image, stamp=None, timing=None):
        if timing is None:
            timing = StageTimings()
        if image.shape[1::-1] != self.size:
            raise ValueError("Image dimensions differ from calibrated ROI")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        timing.mark("grayscale")
        gray = self.clahe.apply(gray)
        timing.mark("clahe")
        corners, ids, _ = self.detector.detectMarkers(gray)
        timing.mark("detect")
        decoded = [] if ids is None else ids.ravel().tolist()
        timing.mark("select_target")
        outcome, details, pose = "target_absent", "", None
        target, matches = self.marker, 0
        attempts = []
        for marker, square in self.squares.items():
            count = decoded.count(marker)
            if not count:
                continue
            target, matches = marker, count
            if count == 1:
                pixels = corners[decoded.index(marker)].reshape(4, 2)
                pose, outcome, details = self.solve_pose(square, pixels, timing, self.marker_centres.get(marker))
            else:
                outcome, details = "ambiguous_target", ""
            attempts.append(f"{marker}:{outcome}")
            if pose is not None:
                break

        if stamp is not None:
            self.logger.info(f"vision frame_s={stamp:.9f} ids={decoded} target={target} "
                             f"matches={matches} outcome={outcome}{details} attempts={','.join(attempts)}")
            timing.mark("vision_report")
            self.loss_frames.observe(image, stamp, outcome)
            timing.mark("loss_capture")
            if decoded and pose is None:
                self.rejected_frames.submit(image, stamp, outcome)
                timing.mark("debug_enqueue")
        return pose

    def solve_pose(self, square, pixels, timing, marker_centre=None):
        try:
            ok, r, t = cv2.solvePnP(square, pixels, self.K, self.D,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error as exc:
            timing.mark("ippe")
            return None, "solver_failed", f" error={exc}"
        timing.mark("ippe")
        if not ok or r is None or t is None or not np.isfinite(np.r_[r, t]).all():
            timing.mark("validate")
            return None, "solver_failed", ""
        try:
            projected, _ = cv2.projectPoints(square, r, t, self.K, self.D)
            rotation = cv2.Rodrigues(r)[0]
            depths = square @ rotation[2] + t[2, 0]
        except cv2.error as exc:
            timing.mark("validate")
            return None, "validation_failed", f" error={exc}"
        residual = projected.reshape(4, 2) - pixels
        rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
        pad = t.ravel()
        if marker_centre is not None:
            # IPPE returns the small marker's centre. Translate back to ID 8's origin.
            pad = pad - rotation @ marker_centre
        accepted = min(depths) > 0 and pad[2] > 0 and rms <= self.rms_limit
        timing.mark("validate")
        details = (f" t_camera_m={t.ravel().tolist()} rvec_camera_rad={r.ravel().tolist()}"
                   f" reprojection_rms_px={rms:.4f} min_depth_m={min(depths):.4f}")
        if marker_centre is not None:
            details += f" pad_center_camera_m={pad.tolist()}"
        if accepted:
            return PadPose(pad, rotation[:, 1]), "accepted", details
        return None, "rejected", details

    def store(self, observation, skipped=0):
        with self.lock:
            self.sequence += 1 + skipped
            self.observation = observation

    def latest(self):
        return self.latest_with_sequence()[1]

    def latest_with_sequence(self):
        sequence, frame = self.latest_pose_with_sequence()
        if frame is None:
            return sequence, None
        stamp, pose = frame
        return sequence, (stamp, None if pose is None else pose.centre_camera_m)

    def latest_pose_with_sequence(self):
        with self.lock:
            return self.sequence, self.observation

    def run(self):
        while not self.stop.is_set():
            try:
                self.capture()
            except Exception as exc:
                self.store(None)
                self.logger.error(f"Basler acquisition: {exc}", throttle_duration_sec=5)
                self.stop.wait(1)

    def capture(self):
        cam = self.configured_device()
        cam.Open()
        try:
            self.configure_acquisition(cam)
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
            while not self.stop.is_set():
                self.capture_frame(cam, converter)
        finally:
            cam.Close()

    def capture_frame(self, cam, converter):
        timing = StageTimings()
        grab = None
        stamp = stored = None
        try:
            grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
            retrieved = timing.mark("grab_wait")
            if grab is None:
                self.store(None)
                timing.mark("store")
                self.logger.info("vision outcome=grab_timeout")
                timing.mark("vision_report")
                return
            # Host-side exposure midpoint estimate; USB transfer latency remains.
            stamp = retrieved - self.exposure / 2e6
            if grab.GrabSucceeded():
                image = converter.Convert(grab).GetArray()
                timing.mark("convert")
                pose = self.locate_pose(image, stamp, timing)
            else:
                pose = None
                self.logger.warning(f"vision frame_s={stamp:.9f} outcome=grab_failed code={grab.ErrorCode}")
                timing.mark("vision_report")
            self.store((stamp, pose), grab.GetNumberOfSkippedImages())
            stored = timing.mark("store")
        except Exception:
            timing.mark("failed_stage")
            raise
        finally:
            if grab is not None:
                grab.Release()
                timing.mark("release")
            timing.mark("finish")
            source = "" if stamp is None else f" frame_s={stamp:.9f}"
            ready = "" if stored is None else (
                f" stored_s={stored:.9f} retrieve_to_store_ms={(stored-retrieved)*1000:.3f}")
            self.logger.info(f"camera_timing{source}{ready} {timing.fields()}")

    def close(self):
        self.stop.set()
        if self.worker.is_alive():
            self.worker.join()
        self.rejected_frames.close()
        self.loss_frames.close()

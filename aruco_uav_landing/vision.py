"""Metric pad observations from the calibrated downward Basler camera."""
from functools import partial
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace
from typing import NamedTuple

import cv2
import numpy as np
from pypylon import pylon

from .debug import DebugFrameWriter, MarkerLossWriter


class PadPose(NamedTuple):
    centre_camera_m: np.ndarray
    top_axis_camera: np.ndarray  # Unit vector towards the printed top edge, or NaN if indeterminate.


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
        detect = partial(aruco2_bench.detectMarkers, errorCorrectionRate=0.6,
                         maxErroneousBitsInBorderRate=0.35)
        return SimpleNamespace(detectMarkers=detect)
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
            # Older configs use a common side length and symmetric gaps.
            offset = side / 2 + gap + corner_side / 2
            lengths = np.asarray(param("corner_marker_lengths_m", [corner_side] * 4), dtype=float)
            offsets = np.asarray(param("corner_marker_offsets_xy_m",
                                       [-offset, offset, offset, offset,
                                        offset, -offset, -offset, -offset]), dtype=float)
            if (lengths.shape != (4,) or offsets.shape != (8,)
                    or not np.isfinite(np.r_[lengths, offsets]).all() or not (lengths > 0).all()):
                raise ValueError("Expected four positive corner marker lengths and four finite right/up offsets")
            for marker, length, centre in zip(range(20, 24), lengths, offsets.reshape(4, 2)):
                if marker in self.squares:
                    raise ValueError(f"Corner marker ID {marker} is already in use")
                self.squares[marker] = self.square * (length / side)
                self.marker_centres[marker] = np.r_[centre, 0.]
        backend = param("aruco_detector", "opencv")
        self.detector = make_detector(backend)
        self.grayscale_fallback = param("aruco_grayscale_fallback", False)
        if not isinstance(self.grayscale_fallback, bool):
            raise ValueError("aruco_grayscale_fallback must be a boolean")
        self.camera_fault = None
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

    def locate(self, image, stamp=None):
        pose = self.locate_pose(image, stamp)
        return None if pose is None else pose.centre_camera_m

    def locate_pose(self, image, stamp=None):
        poses, decoded, outcome = self._detect_poses(image, self.marker_centres)
        pose = None
        if poses:
            pose, outcome = poses[0][1], "accepted"
            if len(poses) > 1:
                # Each estimate already refers to the common pad origin.
                centre, top = np.median([pose for _, pose in poses], axis=0)
                length = np.linalg.norm(top)
                # Opposing directions can cancel while the centre is still usable.
                top = top / length if length > 1e-6 else np.full(3, np.nan)
                pose = PadPose(centre, top)

        if stamp is not None:
            self.loss_frames.observe(image, stamp, outcome)
            if decoded and pose is None:
                self.rejected_frames.submit(image, stamp, outcome)
        return pose

    def locate_marker_positions(self, image):
        """Return valid marker centres by ID in camera metres."""
        poses, _, _ = self._detect_poses(image, {})
        return {marker: pose.centre_camera_m for marker, pose in poses}

    def locate_pad_positions(self, image):
        """Return each marker's estimate of the shared pad origin in camera metres."""
        poses, _, _ = self._detect_poses(image, self.marker_centres)
        return {marker: pose.centre_camera_m for marker, pose in poses}

    def locate_marker_median(self, image):
        """Return the coordinate-wise median of valid marker centres in camera metres."""
        centres = self.locate_marker_positions(image)
        if not centres:
            return None
        return np.median(list(centres.values()), axis=0)

    def prepare_marker_images(self, image):
        if image.shape[1::-1] != self.size:
            raise ValueError("Image dimensions differ from calibrated ROI")
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return self.clahe.apply(gray), gray

    def detect_markers(self, enhanced, gray, target_ids):
        """Decode the enhanced image, retrying on plain gray if the requested IDs are absent."""
        corners, ids, _ = self.detector.detectMarkers(enhanced)
        decoded = [] if ids is None else ids.ravel().tolist()
        if self.grayscale_fallback and not any(marker in target_ids for marker in decoded):
            gray_corners, gray_ids, _ = self.detector.detectMarkers(gray)
            if gray_ids is not None and gray_ids.size:
                corners, decoded = gray_corners, gray_ids.ravel().tolist()
        return corners, decoded

    def _detect_poses(self, image, marker_centres):
        enhanced, gray = self.prepare_marker_images(image)
        corners, decoded = self.detect_markers(enhanced, gray, self.squares)
        outcome, poses = "target_absent", []
        for marker, square in self.squares.items():
            count = decoded.count(marker)
            if not count:
                continue
            if count == 1:
                pixels = corners[decoded.index(marker)].reshape(4, 2)
                pose, outcome = self.solve_pose(square, pixels, marker_centres.get(marker))
            else:
                outcome = "ambiguous_target"
                continue
            if pose is not None:
                poses.append((marker, pose))
        return poses, decoded, outcome

    def solve_pose(self, square, pixels, marker_centre=None):
        try:
            ok, r, t = cv2.solvePnP(square, pixels, self.K, self.D,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error:
            return None, "solver_failed"
        if not ok or r is None or t is None or not np.isfinite(np.r_[r, t]).all():
            return None, "solver_failed"
        try:
            projected, _ = cv2.projectPoints(square, r, t, self.K, self.D)
            rotation = cv2.Rodrigues(r)[0]
            depths = square @ rotation[2] + t[2, 0]
        except cv2.error:
            return None, "validation_failed"
        residual = projected.reshape(4, 2) - pixels
        rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
        pad = t.ravel()
        if marker_centre is not None:
            # IPPE returns the small marker's centre. Translate back to ID 8's origin.
            pad = pad - rotation @ marker_centre
        accepted = min(depths) > 0 and pad[2] > 0 and rms <= self.rms_limit
        if accepted:
            return PadPose(pad, rotation[:, 1]), "accepted"
        return None, "rejected"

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

    def set_camera_fault(self, fault):
        if fault != self.camera_fault:
            self.camera_fault = fault
            if fault is None:
                self.logger.info("Camera recovered")
            else:
                self.logger.error(fault)

    def run(self):
        while not self.stop.is_set():
            try:
                self.capture()
            except Exception as exc:
                self.store(None)
                message = str(exc).partition("\n")[0] or type(exc).__name__
                self.set_camera_fault(f"Camera: {message[:120]}")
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
        grab = None
        try:
            grab = cam.RetrieveResult(250, pylon.TimeoutHandling_Return)
            retrieved = monotonic()
            if grab is None:
                self.store(None)
                self.set_camera_fault("Grab timeout")
                return
            # Host-side exposure midpoint estimate; USB transfer latency remains.
            stamp = retrieved - self.exposure / 2e6
            if grab.GrabSucceeded():
                image = converter.Convert(grab).GetArray()
                pose = self.locate_pose(image, stamp)
                self.set_camera_fault(None)
            else:
                pose = None
                self.set_camera_fault(f"Grab error {grab.ErrorCode}")
            self.store((stamp, pose), grab.GetNumberOfSkippedImages())
        finally:
            if grab is not None:
                grab.Release()

    def close(self):
        self.stop.set()
        if self.worker.is_alive():
            self.worker.join()
        self.rejected_frames.close()
        self.loss_frames.close()

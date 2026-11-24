from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from aruco_uav_landing.vision import PadCamera


class TestSquarePose(TestCase):
    def make_camera(self, **overrides):
        params = {
            "image_width_px": 640, "image_height_px": 480, "marker_length_m": .2,
            "camera_matrix": [600., 0., 320., 0., 600., 240., 0., 0., 1.],
        }
        params.update(overrides)
        return PadCamera(params.get, 5., MagicMock())

    def test_rejection_images_match_logged_frame_and_original_pixels(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        cases = [
            ([], None, None),
            ([8], None, None),
            ([7], None, "target_absent"),
            ([8, 8], None, "ambiguous_target"),
            ([8], patch.object(cv2, "solvePnP", return_value=(False, None, None)), "solver_failed"),
            ([8], patch.object(cv2, "solvePnP", side_effect=cv2.error("solver")), "solver_failed"),
            ([8], patch.object(cv2, "projectPoints", side_effect=cv2.error("projection")), "validation_failed"),
            ([8], patch.object(cv2, "projectPoints", return_value=(np.zeros((4, 1, 2)), None)), "rejected"),
        ]
        for ids, operation, expected in cases:
            with self.subTest(ids=ids, expected=expected), TemporaryDirectory() as tmp:
                camera = self.make_camera(rejected_frame_dir=tmp)
                image = np.full((480, 640, 3), 255, np.uint8)
                for i, marker_id in enumerate(ids):
                    x = 80 + 250 * i
                    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, 160)
                    image[160:320, x:x + 160] = marker[:, :, None]
                original = image.copy()
                try:
                    with operation or nullcontext():
                        pose = camera.locate(image, 12.25)
                    self.assertEqual(pose is not None, ids == [8] and expected is None)
                    image.fill(0)  # Simulate reuse of the camera buffer.
                finally:
                    camera.close()
                files = list(Path(tmp).rglob("*.png"))
                if expected is None:
                    self.assertFalse(files)
                else:
                    saved, = files
                    self.assertEqual(saved.name, f"12.250000000_{expected}.png")
                    np.testing.assert_array_equal(cv2.imread(str(saved)), original)

    def test_capture_timing_matches_stored_frame_and_executed_stages(self):
        camera = self.make_camera()
        cam, converter = MagicMock(), MagicMock()
        grab = cam.RetrieveResult.return_value
        grab.GrabSucceeded.return_value = True
        grab.GetNumberOfSkippedImages.return_value = 0
        image = np.full((480, 640, 3), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 8, 160)
        image[160:320, 240:400] = marker[:, :, None]
        converter.Convert.return_value.GetArray.return_value = image
        camera.capture_frame(cam, converter)
        stamp, pose = camera.latest()
        self.assertIsNotNone(pose)
        self.assertEqual(camera.latest_with_sequence()[0], 1)
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(f"camera_timing frame_s={stamp:.9f}", timing)
        for field in ("grab_wait", "convert", "grayscale", "clahe", "detect", "select_target",
                      "ippe", "validate", "vision_report", "store", "release", "retrieve_to_store"):
            self.assertIn(f" {field}_ms=", timing)

        image.fill(255)
        grab.GetNumberOfSkippedImages.return_value = 2
        camera.capture_frame(cam, converter)
        self.assertEqual(camera.latest_with_sequence()[0], 4)
        self.assertIsNone(camera.latest()[1])
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(" detect_ms=", timing)
        self.assertNotIn(" ippe_ms=", timing)

        grab.GrabSucceeded.return_value = False
        grab.GetNumberOfSkippedImages.return_value = 0
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest()[1])
        self.assertNotIn(" convert_ms=", camera.logger.info.call_args.args[0])
        self.assertEqual(grab.Release.call_count, 3)

        cam.RetrieveResult.return_value = None
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest())
        self.assertEqual(camera.latest_with_sequence()[0], 6)
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(" grab_wait_ms=", timing)
        self.assertNotIn(" frame_s=", timing)

    def test_low_frames_include_first_close_pose_and_subsequent_blank_images(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        image = np.full((480, 640, 3), 255, np.uint8)
        image[60:420, 140:500] = cv2.aruco.generateImageMarker(dictionary, 8, 360)[:, :, None]
        cam, converter = MagicMock(), MagicMock()
        cam.RetrieveResult.return_value.GetNumberOfSkippedImages.return_value = 0
        converter.Convert.return_value.GetArray.return_value = image
        with TemporaryDirectory() as tmp:
            camera = self.make_camera(low_frame_dir=tmp)
            try:
                camera.capture_frame(cam, converter)
                self.assertLess(camera.visual_height, .4)
                image.fill(255)
                camera.capture_frame(cam, converter)
                self.assertIsNone(camera.latest()[1])
                camera.range_sample = (camera.latest()[0], .4)
                camera.capture_frame(cam, converter)
                camera.range_sample = (camera.latest()[0], .39)
                camera.visual_height = None
                camera.capture_frame(cam, converter)
            finally:
                camera.close()
            saved = sorted(Path(tmp).rglob("*_low_height.png"))
            self.assertEqual(len(saved), 3)
            self.assertEqual(cv2.imread(str(saved[0])).min(), 0)
            for path in saved[1:]:
                np.testing.assert_array_equal(cv2.imread(str(path)), image)

    def test_nested_markers_share_metric_centre_and_prefer_valid_outer_pose(self):
        camera = self.make_camera(marker_length_m=.254, nested_marker_id=14, nested_marker_length_m=.02032)
        translation = np.array([.03, -.02, .55])
        rotation = np.array([2.8, .15, -.2])
        pixels = {marker: cv2.projectPoints(square, rotation, translation, camera.K, camera.D)[0]
                  .reshape(1, 4, 2).astype(np.float32)
                  for marker, square in camera.squares.items()}
        camera.detector = MagicMock()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        for ids, expected in [([14], 14), ([14, 8], 8), ([8, 8, 14], 14)]:
            camera.detector.detectMarkers.return_value = ([pixels[i] for i in ids], np.array(ids), [])
            np.testing.assert_allclose(camera.locate(image, 12.), translation, atol=1e-5)
            self.assertIn(f"target={expected} matches=1 outcome=accepted", camera.logger.info.call_args.args[0])

        bad_outer = pixels[8].copy()
        bad_outer[0, 0] += [50., -45.]
        camera.detector.detectMarkers.return_value = ([bad_outer, pixels[14]], np.array([8, 14]), [])
        np.testing.assert_allclose(camera.locate(image, 13.), translation, atol=1e-5)
        self.assertIn("attempts=8:rejected,14:accepted", camera.logger.info.call_args.args[0])

    def test_tilted_marker_translation(self):
        camera = self.make_camera()
        # Project the four decoded corners independently of the solver's model.
        square = np.array([[-.1, .1, 0], [.1, .1, 0], [.1, -.1, 0], [-.1, -.1, 0]])
        translation = np.array([.12, -.06, 1.3])
        pixels, _ = cv2.projectPoints(square, np.array([2.8, .15, -.2]),
                                      translation, camera.K, camera.D)
        camera.detector = MagicMock()
        camera.detector.detectMarkers.return_value = (
            [pixels.reshape(1, 4, 2).astype(np.float32)], np.array([[8]]), [])
        with patch.object(cv2, "solvePnP", wraps=cv2.solvePnP) as solve:
            pose = camera.locate(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(solve.call_args.kwargs["flags"], cv2.SOLVEPNP_IPPE_SQUARE)
        np.testing.assert_allclose(pose, translation, atol=1e-5, rtol=0)

        # Impose known corner residuals on the projection used for validation.
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        projected = camera.detector.detectMarkers.return_value[0][0].reshape(4, 1, 2).astype(float)
        for error in (3.535, 4.0, 4.01):
            with self.subTest(error=error), patch.object(
                    cv2, "projectPoints", return_value=(projected + [error, 0.], None)):
                self.assertEqual(camera.locate(image) is not None, error <= 4.0)

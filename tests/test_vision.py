from unittest import TestCase
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from movement_test.vision import PadCamera


class TestSquarePose(TestCase):
    def make_camera(self):
        params = {
            "image_width_px": 640, "image_height_px": 480, "marker_length_m": .2,
            "camera_matrix": [600., 0., 320., 0., 600., 240., 0., 0., 1.],
        }
        return PadCamera(params.get, 5., MagicMock())

    def test_capture_timing_matches_stored_frame_and_executed_stages(self):
        camera = self.make_camera()
        cam, converter = MagicMock(), MagicMock()
        grab = cam.RetrieveResult.return_value
        grab.GrabSucceeded.return_value = True
        image = np.full((480, 640, 3), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, 8, 160)
        image[160:320, 240:400] = marker[:, :, None]
        converter.Convert.return_value.GetArray.return_value = image
        camera.capture_frame(cam, converter)
        stamp, pose = camera.latest()
        self.assertIsNotNone(pose)
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(f"camera_timing frame_s={stamp:.9f}", timing)
        for field in ("grab_wait", "convert", "grayscale", "clahe", "detect", "select_target",
                      "ippe", "validate", "vision_report", "store", "release", "retrieve_to_store"):
            self.assertIn(f" {field}_ms=", timing)

        image.fill(255)
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest()[1])
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(" detect_ms=", timing)
        self.assertNotIn(" ippe_ms=", timing)

        grab.GrabSucceeded.return_value = False
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest()[1])
        self.assertNotIn(" convert_ms=", camera.logger.info.call_args.args[0])
        self.assertEqual(grab.Release.call_count, 3)

        cam.RetrieveResult.return_value = None
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest())
        timing = camera.logger.info.call_args.args[0]
        self.assertIn(" grab_wait_ms=", timing)
        self.assertNotIn(" frame_s=", timing)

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

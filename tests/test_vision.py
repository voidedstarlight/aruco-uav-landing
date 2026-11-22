from unittest import TestCase
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from movement_test.vision import PadCamera


class TestSquarePose(TestCase):
    def test_tilted_marker_translation(self):
        params = {
            "image_width_px": 640, "image_height_px": 480, "marker_length_m": .2,
            "camera_matrix": [600., 0., 320., 0., 600., 240., 0., 0., 1.],
        }
        camera = PadCamera(params.get, 5., MagicMock())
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

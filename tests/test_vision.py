from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

from aruco_uav_landing.vision import PadCamera, PadPose


class TestSquarePose(TestCase):
    def make_camera(self, **overrides):
        params = {
            "image_width_px": 640, "image_height_px": 480, "marker_length_m": .2,
            "camera_matrix": [600., 0., 320., 0., 600., 240., 0., 0., 1.],
        }
        params.update(overrides)
        return PadCamera(params.get, 5., MagicMock())

    @skipUnless(find_spec("aruco2_bench"), "requires the native ArUco2 adapter")
    def test_aruco2_detects_each_marker_at_its_metric_scale(self):
        camera = self.make_camera(aruco_detector="aruco2", marker_length_m=.2,
                                  nested_marker_id=14, nested_marker_length_m=.04)
        self.addCleanup(camera.close)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for marker, width in ((8, 200), (14, 40)):
            image = np.full((480, 640, 3), 255, np.uint8)
            left, top = 320 - width // 2, 240 - width // 2
            image[top:top + width, left:left + width] = (
                cv2.aruco.generateImageMarker(dictionary, marker, width)[:, :, None])
            with self.subTest(marker=marker):
                np.testing.assert_allclose(camera.locate(image), [0, 0, .6], atol=.025)
        self.assertIsNone(camera.locate(np.full_like(image, 255)))

    def test_requested_aruco2_requires_its_native_module(self):
        with patch.dict("sys.modules", aruco2_bench=None):
            with self.assertRaisesRegex(ImportError, "aruco_detector=aruco2"):
                self.make_camera(aruco_detector="aruco2")

    def test_plain_grayscale_can_recover_a_miss_without_reprocessing_a_hit(self):
        image = np.full((480, 640, 3), [40, 90, 160], dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced = np.full_like(gray, 200)
        read = (np.zeros((1, 4, 2)), np.array([[8]]), [])
        other_id = (np.zeros((1, 4, 2)), np.array([[7]]), [])
        pose = PadPose(np.array([0., 0., 1.]), np.array([0., 1., 0.]))
        for enabled, detections, inputs, accepted in (
                (True, [other_id, read], [enhanced, gray], True),
                (True, [read], [enhanced], True),
                (False, [other_id], [enhanced], False)):
            with self.subTest(enabled=enabled, passes=len(inputs)):
                camera = self.make_camera(aruco_grayscale_fallback=enabled)
                self.addCleanup(camera.close)
                camera.detector = MagicMock()
                camera.clahe = MagicMock()
                camera.loss_frames = MagicMock(wraps=camera.loss_frames)
                camera.detector.detectMarkers.side_effect = detections
                camera.clahe.apply.return_value = enhanced
                with patch.object(camera, "solve_pose", return_value=(pose, "accepted")) as solve:
                    self.assertIs(camera.locate_pose(image, 1.0), pose if accepted else None)
                self.assertEqual(solve.call_count, int(accepted))
                outcome = "accepted" if accepted else "target_absent"
                camera.loss_frames.observe.assert_called_once_with(image, 1.0, outcome)
                camera.clahe.apply.assert_called_once()
                calls = camera.detector.detectMarkers.call_args_list
                self.assertEqual(len(calls), len(inputs))
                for call, expected in zip(calls, inputs):
                    np.testing.assert_array_equal(call.args[0], expected)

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

    def test_marker_loss_captures_only_transitions_and_original_pixels(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        with TemporaryDirectory() as tmp:
            camera = self.make_camera(nested_marker_id=14, loss_frame_dir=tmp,
                                      rejected_frame_dir=str(Path(tmp) / "rejected"))
            image = np.empty((480, 640, 3), np.uint8)
            # Leave room for both bursts even if the disk thread has not run yet.
            camera.loss_frames.queue = Queue(maxsize=8)
            expected = {}
            try:
                for stamp, marker in enumerate([None, 8, 14, None, None, None, None, 8, 7, 14]):
                    image.fill(230 + stamp)
                    if marker is not None:
                        image[160:320, 240:400] = cv2.aruco.generateImageMarker(
                            dictionary, marker, 160)[:, :, None]
                    camera.locate(image, float(stamp))
                    if stamp in (2, 3, 4, 5, 7, 8):
                        expected[stamp] = image.copy()
            finally:
                camera.close()
            saved = list(Path(tmp).glob("*/loss_*/*.png"))
            self.assertEqual(len(saved), len(expected))
            for path in saved:
                stamp = int(float(path.name.split("_")[0]))
                np.testing.assert_array_equal(cv2.imread(str(path)), expected.pop(stamp))
                start = 3 if stamp < 7 else 8
                self.assertEqual(path.parent.name, f"loss_{start:.9f}")
                label = "accepted" if stamp < start else f"target_absent_{stamp - start + 1}"
                self.assertEqual(path.name, f"{stamp:.9f}_{label}.png")
            self.assertFalse(expected)

    def test_capture_logs_only_grab_fault_transitions(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        camera = self.make_camera(loss_frame_dir=tmp.name)
        self.addCleanup(camera.close)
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
        camera.logger.info.assert_not_called()

        image.fill(255)
        grab.GetNumberOfSkippedImages.return_value = 2
        camera.capture_frame(cam, converter)
        self.assertEqual(camera.latest_with_sequence()[0], 4)
        self.assertIsNone(camera.latest()[1])
        camera.logger.info.assert_not_called()

        grab.GrabSucceeded.return_value = False
        grab.GetNumberOfSkippedImages.return_value = 0
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest()[1])
        camera.logger.error.assert_called_once()
        self.assertEqual(grab.Release.call_count, 3)

        cam.RetrieveResult.return_value = None
        camera.capture_frame(cam, converter)
        self.assertIsNone(camera.latest())
        self.assertEqual(camera.latest_with_sequence()[0], 6)
        camera.capture_frame(cam, converter)
        self.assertEqual(camera.logger.error.call_count, 2)
        self.assertEqual(camera.logger.error.call_args.args, ("Grab timeout",))
        cam.RetrieveResult.return_value = grab
        grab.GrabSucceeded.return_value = True
        camera.capture_frame(cam, converter)
        camera.logger.info.assert_called_once_with("Camera recovered")

    def test_nested_markers_share_metric_centre(self):
        camera = self.make_camera(marker_length_m=.254, nested_marker_id=14, nested_marker_length_m=.02032)
        self.addCleanup(camera.close)
        translation = np.array([.03, -.02, .55])
        rotation = np.array([2.8, .15, -.2])
        pixels = {marker: cv2.projectPoints(square, rotation, translation, camera.K, camera.D)[0]
                  .reshape(1, 4, 2).astype(np.float32)
                  for marker, square in camera.squares.items()}
        camera.detector = MagicMock()
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        camera.solve_pose = MagicMock(wraps=camera.solve_pose)
        for ids, estimated in [([14], [14]), ([14, 8], [8, 14]), ([8, 8, 14], [14])]:
            camera.solve_pose.reset_mock()
            camera.detector.detectMarkers.return_value = ([pixels[i] for i in ids], np.array(ids), [])
            np.testing.assert_allclose(camera.locate(image, 12.), translation, atol=1e-5)
            self.assertEqual(camera.solve_pose.call_count, len(estimated))
            for call, marker in zip(camera.solve_pose.call_args_list, estimated):
                self.assertIs(call.args[0], camera.squares[marker])

        bad_outer = pixels[8].copy()
        bad_outer[0, 0] += [50., -45.]
        camera.detector.detectMarkers.return_value = ([bad_outer, pixels[14]], np.array([8, 14]), [])
        np.testing.assert_allclose(camera.locate(image, 13.), translation, atol=1e-5)
        self.assertIs(camera.solve_pose.call_args_list[-2].args[0], camera.squares[8])
        self.assertIs(camera.solve_pose.call_args.args[0], camera.squares[14])

    def test_pad_origin_and_marker_positions_on_a_tilted_board(self):
        camera = self.make_camera(marker_length_m=.23076, nested_marker_id=14, corner_markers_enabled=True,
                                  nested_marker_offset_xy_m=[0., -.10], corner_marker_gap_m=.002)
        self.addCleanup(camera.close)
        rotation = np.array([2.7, .24, -.31])
        pad = np.array([.012, -.019, .65])
        # Independent layout measured in mm, with the marker axes upright.
        centres = {8: (0, 0), 14: (0, -100), 20: (-127.54, 127.54), 21: (127.54, 127.54),
                   22: (127.54, -127.54), 23: (-127.54, -127.54)}
        pixels = {}
        for marker, (x, y) in centres.items():
            half = 115.38 if marker == 8 else 10.16
            points = np.array([[x-half, y+half, 0], [x+half, y+half, 0],
                               [x+half, y-half, 0], [x-half, y-half, 0]]) / 1000.
            pixels[marker] = cv2.projectPoints(points, rotation, pad, camera.K, camera.D)[0]
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        camera.detector = MagicMock()
        camera.solve_pose = MagicMock(wraps=camera.solve_pose)
        rotation_matrix = cv2.Rodrigues(rotation)[0]
        for ids in [[i] for i in centres] + [list(centres), [22, 20, 14], [21, 8], [20, 20, 23]]:
            with self.subTest(ids=ids):
                camera.solve_pose.reset_mock()
                camera.detector.detectMarkers.return_value = ([pixels[i] for i in ids], np.array(ids), [])
                pose = camera.locate_pose(image, 1.)
                np.testing.assert_allclose(pose.centre_camera_m, pad, atol=1e-6)
                np.testing.assert_allclose(pose.top_axis_camera, rotation_matrix[:, 1], atol=1e-6)
                estimated = [i for i in centres if ids.count(i) == 1]
                self.assertEqual(camera.solve_pose.call_count, len(estimated))
                for call, marker in zip(camera.solve_pose.call_args_list, estimated):
                    np.testing.assert_array_equal(call.args[1], pixels[marker].reshape(4, 2))
                marker_positions = [pad + rotation_matrix @ np.r_[centres[i], 0] / 1000.
                                    for i in estimated]
                located = camera.locate_marker_positions(image)
                self.assertEqual(located.keys(), set(estimated))
                for marker, position in zip(estimated, marker_positions):
                    np.testing.assert_allclose(located[marker], position, atol=1e-6)
                np.testing.assert_allclose(camera.locate_marker_median(image),
                                           np.median(marker_positions, axis=0), atol=1e-6)
                pad_positions = camera.locate_pad_positions(image)
                self.assertEqual(pad_positions.keys(), set(estimated))
                for position in pad_positions.values():
                    np.testing.assert_allclose(position, pad, atol=1e-6)

    def test_default_board_corners_match_the_measured_printout(self):
        config = Path(__file__).resolve().parents[1] / "config" / "landing.yaml"
        params = yaml.safe_load(config.read_text())["/**"]["ros__parameters"]
        camera = self.make_camera(**{**params, "aruco_detector": "opencv"})
        self.addCleanup(camera.close)
        # Top-left and bottom-right black corners from data/marker_coordinates_06_12.csv.
        measured_inches = {
            8: [(0.844, 0.844), (9.578, 9.578)],
            14: [(8.609, 4.828), (9.375, 5.625)],
            20: [(0., 0.), (0.766, 0.766)],
            21: [(0., 9.641), (0.766, 10.406)],
            22: [(9.641, 9.641), (10.406, 10.406)],
            23: [(9.641, 0.), (10.406, 0.766)],
        }
        self.assertEqual(camera.squares.keys(), measured_inches.keys())
        origin = camera.squares[20][0] + camera.marker_centres[20]
        for marker, measured in measured_inches.items():
            with self.subTest(marker=marker):
                top_left_cm, bottom_right_cm = np.array(measured) * 2.54
                centre_cm = (top_left_cm + bottom_right_cm) / 2
                half_side_cm = (bottom_right_cm - top_left_cm).mean() / 2
                expected = [centre_cm - half_side_cm, centre_cm + half_side_cm]
                corners = camera.squares[marker][[0, 2]] + camera.marker_centres.get(marker, 0.) - origin
                down_right_cm = np.column_stack((-corners[:, 1], corners[:, 0])) * 100
                np.testing.assert_allclose(down_right_cm, expected, atol=1e-10)

    def test_median_uses_each_accepted_pad_pose(self):
        camera = self.make_camera(nested_marker_id=14, corner_markers_enabled=True)
        self.addCleanup(camera.close)
        camera.detector = MagicMock()
        camera.loss_frames = MagicMock()
        camera.rejected_frames = MagicMock()
        camera.detector.detectMarkers.return_value = (
            np.zeros((7, 4, 2)), np.array([8, 14, 20, 21, 22, 22, 7]), [])
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(camera, "solve_pose", side_effect=[
                (PadPose([.10, .05, .70], [.6, .8, 0.]), "accepted"),
                (PadPose([.01, -.03, .60], [0., .6, .8]), "accepted"),
                (PadPose([.02, .04, .65], [.8, 0., .6]), "accepted"),
                (None, "rejected"),
        ]) as solve:
            pose = camera.locate_pose(image, 1.)
        self.assertEqual(solve.call_count, 4)
        np.testing.assert_allclose(pose.centre_camera_m, [.02, .04, .65])
        np.testing.assert_allclose(pose.top_axis_camera, np.full(3, 1 / np.sqrt(3)))
        self.assertEqual(camera.loss_frames.observe.call_args.args[2], "accepted")
        camera.rejected_frames.submit.assert_not_called()

    def test_opposing_top_axes_preserve_the_median_centre(self):
        camera = self.make_camera(nested_marker_id=14)
        self.addCleanup(camera.close)
        camera.detector = MagicMock()
        camera.detector.detectMarkers.return_value = (np.zeros((2, 4, 2)), np.array([8, 14]), [])
        with patch.object(camera, "solve_pose", side_effect=[
                (PadPose([.02, .06, .50], [0., 1., 0.]), "accepted"),
                (PadPose([.04, .02, .60], [0., -1., 0.]), "accepted"),
        ]):
            pose = camera.locate_pose(np.zeros((480, 640, 3), dtype=np.uint8))
        np.testing.assert_allclose(pose.centre_camera_m, [.03, .04, .55])
        self.assertTrue(np.isnan(pose.top_axis_camera).all())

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

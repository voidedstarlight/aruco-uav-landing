"""Run from src/aerosentinel with python -m unittest discover -s tests -v."""
from contextlib import ExitStack
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from movement_test.fiducial import PadDetector
from movement_test import movement as m


def marker_image(marker_id):
    image = np.full((480, 640), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    image[150:250, 300:400] = cv2.aruco.generateImageMarker(dictionary, marker_id, 100)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.detector = PadDetector((640, 480), [600., 0, 320, 0, 600., 240, 0, 0, 1],
                                    [0.] * 5, 7, 0.2, 2.0)

    def test_metric_scale_and_signed_offsets(self):
        observed = self.detector.translation(marker_image(7))
        np.testing.assert_allclose(observed, [0.059, -0.081, 1.20], atol=0.01)

    def test_identity_and_calibration_gates(self):
        other = marker_image(3)
        self.assertIsNone(self.detector.translation(other))
        both = marker_image(7)
        both[:, :200] = both[:, 240:440].copy()
        self.assertIsNone(self.detector.translation(both))
        with self.assertRaises(ValueError):
            self.detector.translation(other[:360])

    def test_distorted_quadrilateral_fails_quality_gate(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tag = cv2.aruco.generateImageMarker(dictionary, 7, 100)
        transform = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [99, 0], [99, 99], [0, 99]]),
            np.float32([[200, 160], [380, 160], [380, 260], [200, 260]]))
        gray = cv2.warpPerspective(tag, transform, (640, 480), borderValue=255)
        self.assertIn(7, self.detector.detector.detectMarkers(gray)[1])
        self.assertIsNone(self.detector.translation(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)))


class ControlTest(unittest.TestCase):
    def setUp(self):
        # Replace only ROS infrastructure and the camera worker. Construct the
        # actual controller, declare its settings and drive its real callbacks.
        config = dict(image_width_px=640, image_height_px=480, marker_length_m=0.2,
                      camera_matrix=[600., 0., 320., 0., 600., 240., 0., 0., 1.])
        self.now = 100.0
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(m, "monotonic", side_effect=lambda: self.now))
        stack.enter_context(patch.object(m.Node, "__init__", return_value=None))
        stack.enter_context(patch.object(m.Node, "declare_parameter", side_effect=lambda n, d, desc:
                                      SimpleNamespace(value=config.get(n, d))))
        for name in ("create_timer", "create_subscription", "get_logger"):
            stack.enter_context(patch.object(m.Node, name))
        stack.enter_context(patch.object(m.Node, "create_publisher", side_effect=lambda *a: Mock()))
        clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=round(self.now * 1e9)))
        stack.enter_context(patch.object(m.Node, "get_clock", return_value=clock))
        stack.enter_context(patch.object(m, "BaslerWorker"))
        self.node = m.FiducialLanding()
        self.xy_reset = 0
        self.pos = [12., -4., -2.]
        self.attitude = [1., 0., 0., 0.]
        self.status = SimpleNamespace(arming_state=m.VehicleStatus.ARMING_STATE_ARMED,
                                      nav_state=m.VehicleStatus.NAVIGATION_STATE_OFFBOARD,
                                      failsafe=False, system_id=1, component_id=1)
        self.tick(None)

    def tick(self, translation, age=0., position_valid=True):
        self.now += 0.101
        stamp = round(self.now * 1e6)
        self.status.timestamp = stamp
        self.node.on_status(self.status)
        self.node.on_position(SimpleNamespace(timestamp=stamp, x=self.pos[0], y=self.pos[1],
                                              z=self.pos[2], xy_valid=position_valid, z_valid=True,
                                              xy_reset_counter=self.xy_reset, z_reset_counter=0))
        self.node.on_attitude(SimpleNamespace(timestamp=stamp, q=self.attitude, quat_reset_counter=0))
        self.node.camera.latest.return_value = (self.now - age, translation)
        self.node.tick()

    @property
    def msg(self):
        return self.node.trajectory_pub.publish.call_args.args[0]

    def test_rotated_mount_lever_arm_and_cap(self):
        self.attitude = [math.sqrt(0.5), 0., 0., math.sqrt(0.5)]
        self.node.offset = np.array([0.10, 0., 0.])
        self.tick([0.25, 0.10, 2.])
        np.testing.assert_allclose(self.msg.position, [11.875, -4., -2.])
        self.tick([2., 1., 2.])
        step = np.array(self.msg.position[:2]) - self.pos[:2]
        # PX4 serializes absolute NED coordinates as float32 before subtraction.
        position_ulp = np.spacing(np.float32(np.max(np.abs(self.pos[:2]))))
        self.assertAlmostEqual(np.linalg.norm(step), self.node.xy_step, delta=position_ulp)
        for field in (self.msg.velocity, self.msg.acceleration, self.msg.jerk):
            self.assertTrue(np.isnan(field).all())
        self.assertTrue(np.isnan(self.msg.yaw))

    def test_descent_loss_reacquisition_and_stale_frame(self):
        for _ in range(7):
            self.tick([0., 0., 2.])
        self.assertAlmostEqual(self.msg.position[2], -1.88)
        self.tick(None)
        np.testing.assert_allclose(self.msg.position, self.pos)
        self.pos[0] += 0.03
        self.tick(None)
        self.assertAlmostEqual(self.msg.position[0], 12.)
        self.tick([0., 0., 2.])
        self.assertEqual(self.msg.position[2], -2.)
        for _ in range(8):
            self.tick([0., 0., 2.], age=0.45)
        np.testing.assert_allclose(self.msg.position, self.pos)
        self.node.command_pub.publish.assert_not_called()

    def test_repeated_image_cannot_authorize_land(self):
        stamp = self.now
        for _ in range(15):
            self.tick([0., 0., 0.56], age=self.now + 0.101 - stamp)
        self.node.command_pub.publish.assert_not_called()

    def test_terminal_handoff_and_mode_exit(self):
        for _ in range(8):
            self.tick([0., 0., 2.])
        self.tick([0., 0., 0.56])
        self.node.command_pub.publish.assert_not_called()
        for _ in range(5):
            self.tick([0., 0., 0.56])
        self.node.command_pub.publish.assert_called_once()
        self.assertEqual(self.node.command_pub.publish.call_args.args[0].command,
                         m.VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.status.nav_state = m.VehicleStatus.NAVIGATION_STATE_AUTO_LAND
        self.node.trajectory_pub.publish.reset_mock()
        self.tick([0., 0., 0.56])
        self.node.trajectory_pub.publish.assert_not_called()

    def test_climb_anchor_and_telemetry_loss(self):
        self.node.acquisition_complete = False
        self.pos = [12., -4., -0.1]
        self.tick(None)
        np.testing.assert_allclose(self.msg.position, [12., -4., -2.])
        self.node.mode_pub.publish.reset_mock()
        self.node.trajectory_pub.publish.reset_mock()
        self.tick(None, position_valid=False)
        self.node.mode_pub.publish.assert_not_called()
        self.now += 2.0
        self.node.tick()
        self.node.trajectory_pub.publish.assert_not_called()

    def test_stale_status_resets_setpoint_and_disarm_gates_output(self):
        self.tick([0., 0., 2.])
        self.node.status_stamp = self.now - 2.0
        self.node.mode_pub.publish.reset_mock()
        self.node.tick()
        self.node.mode_pub.publish.assert_not_called()
        self.assertIsNone(self.node.setpoint)
        self.status.arming_state = m.VehicleStatus.ARMING_STATE_DISARMED
        self.node.trajectory_pub.publish.reset_mock()
        self.tick([0., 0., 2.])
        self.node.trajectory_pub.publish.assert_not_called()
        self.node.mode_pub.publish.assert_called_once()

    def test_estimator_reset_invalidates_old_frame(self):
        self.tick([0.4, 0., 2.])
        self.xy_reset += 1
        self.pos[0] += 10.0
        self.tick([0.4, 0., 2.], age=0.10)
        np.testing.assert_allclose(self.msg.position, self.pos)

    def test_rendered_pad_to_land_request(self):
        detector = PadDetector(
            (640, 480), [600., 0, 320, 0, 600., 240, 0, 0, 1], [0.] * 5, 7, 0.2, 2.0)
        tile = marker_image(7)[150:250, 300:400]
        source = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
        pad = np.array([12.3, -3.65, 0.])
        corners = np.array([[0.1, -0.1, 0], [0.1, 0.1, 0],
                            [-0.1, 0.1, 0], [-0.1, -0.1, 0]])
        for _ in range(100):
            offsets = pad + corners - self.pos
            # Independent level, north-facing pinhole camera. Image right =
            # east, image down = south. The synthetic pad stays fixed in NED.
            pixels = np.column_stack((320 + 600 * offsets[:, 1] / offsets[:, 2],
                                      240 - 600 * offsets[:, 0] / offsets[:, 2]))
            warp = cv2.getPerspectiveTransform(source, pixels.astype(np.float32))
            frame = cv2.warpPerspective(tile, warp, (640, 480), borderValue=(255, 255, 255))
            translation = detector.translation(frame)
            self.assertIsNotNone(translation)
            self.tick(translation)
            step = np.array(self.msg.position) - self.pos
            self.assertLessEqual(np.linalg.norm(step[:2]), self.node.xy_step + 1e-6)
            self.assertLessEqual(step[2], self.node.down_step + 1e-6)
            self.pos = np.asarray(self.pos) + 0.5 * step
            if self.node.command_pub.publish.called:
                break
        self.node.command_pub.publish.assert_called_once()
        self.assertLess(np.linalg.norm((pad - self.pos)[:2]), self.node.align_radius)
        self.assertAlmostEqual((pad - self.pos)[2], self.node.handoff, delta=0.06)

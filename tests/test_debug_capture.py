from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from px4_msgs.msg import VehicleStatus

from movement_test.debug_capture import DebugCapture


class TestDebugCapture(TestCase):
    def test_arm_mode_change_and_disarm(self):
        node = MagicMock()
        node.root = Path("/tmp")
        node.session = None
        node.deadline = node.last_status = 0
        node.get_clock().now.return_value.nanoseconds = 2_000_000_000
        msg = VehicleStatus()
        msg.timestamp = 2_000_000
        msg.arming_state = VehicleStatus.ARMING_STATE_ARMED
        msg.nav_state = VehicleStatus.NAVIGATION_STATE_MANUAL
        DebugCapture.status_update(node, msg)
        session = node.session
        self.assertIsNotNone(session)
        msg.timestamp += 1
        msg.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        DebugCapture.status_update(node, msg)
        self.assertEqual(node.session, session)
        node.deadline = 0
        node.stop.is_set.return_value = False
        self.assertFalse(DebugCapture.active(node, session))
        msg.timestamp += 1
        msg.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        DebugCapture.status_update(node, msg)
        self.assertIsNone(node.session)

    def test_writes_frame_and_releases_camera(self):
        node = MagicMock()
        node.active.side_effect = [True, True, True, False]
        cam = node.camera.configured_device.return_value
        grab = cam.RetrieveResult.return_value
        with TemporaryDirectory() as tmp, patch("movement_test.debug_capture.pylon.ImageFormatConverter") as conv:
            conv.return_value.Convert.return_value.GetArray.return_value = np.zeros((60, 80, 3), np.uint8)
            DebugCapture.capture(node, Path(tmp))
            saved, = Path(tmp).glob("*.jpg")
            self.assertEqual(cv2.imread(str(saved)).shape, (60, 80, 3))
        grab.Release.assert_called_once()
        cam.Close.assert_called_once()

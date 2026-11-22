import unittest
from time import monotonic
from unittest.mock import MagicMock, patch

import numpy as np
import rclpy
from px4_msgs.msg import VehicleStatus
from rclpy.parameter import Parameter

from movement_test.landing import LandingNode, pad_relative_position
from tests.test_model import initial_prior


class TestLanding(unittest.TestCase):
    def test_body_to_pad_sign_at_quarter_turn(self):
        mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        q = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
        # Tag at image top -> forward; yaw east -> tag east of aircraft.
        np.testing.assert_allclose(pad_relative_position([0, -1, 2], mount, [0, 0, 0], q),
                                   [0, -1], atol=1e-12)

    def test_arming_offboard_loss_and_stale_vision(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        params = [Parameter("initial_weights", value=initial_prior().ravel().tolist())]
        original = rclpy.node.Node.__init__
        def node_init(node, name):
            original(node, name, parameter_overrides=params)
        with patch.object(rclpy.node.Node, "__init__", node_init), patch("movement_test.landing.PadCamera"):
            node = LandingNode()
        self.addCleanup(node.destroy_node)
        node.mode = MagicMock()
        node.trajectory = MagicMock()
        status = VehicleStatus()
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        status.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        now = monotonic()
        node.status = now, status
        node.velocities.append((now, np.zeros(2)))
        node.tick()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_MANUAL
        node.tick()
        node.trajectory.publish.assert_not_called()
        self.assertTrue(node.mode.publish.call_args.args[0].velocity)
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        node.land = now, False
        node.camera.latest.return_value = None
        node.tick()
        for i in range(3):
            stamp = now + node.period * (i + 1)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            node.camera.latest.return_value = stamp, np.array([0., -1., 2.])
            with patch("movement_test.landing.monotonic", return_value=stamp):
                node.tick()
        msg = node.trajectory.publish.call_args.args[0]
        self.assertTrue(np.isnan(msg.position).all())
        self.assertGreater(msg.velocity[0], 0)
        self.assertAlmostEqual(msg.velocity[2], .2)
        with patch("movement_test.landing.monotonic", return_value=stamp + 1.5 * node.period + .01):
            node.tick()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, [0, 0, 0])
        node.trajectory.publish.reset_mock()
        status.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        node.tick()
        node.trajectory.publish.assert_not_called()

import math
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from movement_test import unaided_landing as u


class UnaidedLandingTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(u.Node, "__init__", return_value=None))
        for method in ("create_timer", "create_subscription", "get_logger"):
            stack.enter_context(patch.object(u.Node, method))
        stack.enter_context(patch.object(u.Node, "create_publisher", side_effect=lambda *a: Mock()))
        stack.enter_context(patch.object(u.Node, "declare_parameter",
                                         side_effect=lambda n, d, desc: Mock(value=d)))
        self.node = u.UnaidedLanding()
        self.now = 50_000_000
        self.node.now_us = lambda: self.now

    def step(self, vz=0., armed=True, offboard=True, landed=False, failsafe=False, valid=True):
        self.now += 100_000
        status = u.VehicleStatus(timestamp=self.now, failsafe=failsafe, system_id=1, component_id=1)
        if armed:
            status.arming_state = status.ARMING_STATE_ARMED
        if offboard:
            status.nav_state = status.NAVIGATION_STATE_OFFBOARD
        self.node.on_status(status)
        self.node.on_position(u.VehicleLocalPosition(timestamp=self.now, vz=vz,
                                                      v_z_valid=valid, v_xy_valid=True))
        self.node.on_land(u.VehicleLandDetected(timestamp=self.now, landed=landed))
        self.node.tick()

    def test_activation_and_telemetry_loss(self):
        self.step(armed=False)
        self.step(offboard=False)
        self.assertEqual(self.node.mode_pub.publish.call_count, 2)
        self.step(failsafe=True)
        self.step(valid=False)
        self.node.trajectory_pub.publish.assert_not_called()
        self.step()
        sp = self.node.trajectory_pub.publish.call_args.args[0]
        self.assertTrue(all(math.isnan(x) for x in sp.position))
        self.assertAlmostEqual(sp.velocity[2], 0.30)
        self.assertEqual(list(sp.velocity[:2]), [0., 0.])
        self.now += 2_000_000
        self.node.tick()
        self.node.trajectory_pub.publish.assert_called_once()
        self.node.command_pub.publish.assert_not_called()

    def test_touchdown_dwell_and_normal_disarm(self):
        for _ in range(10):
            self.step()
        self.node.command_pub.publish.assert_not_called()
        self.step(vz=-0.2, landed=True)
        for _ in range(5):
            self.step(landed=True)
        self.node.command_pub.publish.assert_not_called()
        self.step(landed=True)
        cmd = self.node.command_pub.publish.call_args.args[0]
        self.assertEqual(cmd.command, cmd.VEHICLE_CMD_COMPONENT_ARM_DISARM)
        self.assertEqual((cmd.param1, cmd.param2), (0., 0.))
        self.step(landed=True)
        self.step(armed=False, landed=True)
        self.node.command_pub.publish.assert_called_once()

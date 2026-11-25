import json
import re
import unittest
from time import monotonic
from unittest.mock import MagicMock, patch

import numpy as np
import rclpy
from px4_msgs.msg import VehicleCommand, VehicleLocalPosition, VehicleStatus
from rclpy.parameter import Parameter

from aruco_uav_landing.landing import LandingNode, pad_heading, pad_relative_position
from aruco_uav_landing.vision import PadPose
from tests.test_model import initial_prior


class TestLanding(unittest.TestCase):
    def test_heading_uses_horizontal_projection_and_short_arc(self):
        yaw, pitch, roll = np.deg2rad([179., 23., -14.])
        c, p, r = np.cos([yaw/2, pitch/2, roll/2])
        s, t, u = np.sin([yaw/2, pitch/2, roll/2])
        q = np.array([c*p*r+s*t*u, c*p*u-s*t*r, c*t*r+s*p*u, s*p*r-c*t*u])
        cy, cp, cr = np.cos([yaw, pitch, roll])
        sy, sp, sr = np.sin([yaw, pitch, roll])
        body_rotation = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array(
            [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        for target_deg, error_deg in [(-176., 5.), (160., -19.), (179., 0.)]:
            target = np.deg2rad(target_deg)
            direction = mount.T @ body_rotation.T @ [np.cos(target), np.sin(target), 0.]
            np.testing.assert_allclose(np.rad2deg(pad_heading(direction, mount, -q)),
                                       [target_deg, error_deg], atol=1e-8)

    def test_body_to_pad_sign_at_quarter_turn(self):
        mount = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        q = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
        # Tag at image top -> forward; yaw east -> tag east of aircraft.
        np.testing.assert_allclose(pad_relative_position([0, -1, 2], mount, [0, 0, 0], q),
                                   [0, -1], atol=1e-12)

    def make_node(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        params = [Parameter("initial_weights", value=initial_prior().ravel().tolist())]
        original = rclpy.node.Node.__init__
        def node_init(node, name):
            original(node, name, parameter_overrides=params)
        with patch.object(rclpy.node.Node, "__init__", node_init), patch("aruco_uav_landing.landing.PadCamera"):
            node = LandingNode()
        self.addCleanup(node.destroy_node)
        node.mode = MagicMock()
        node.trajectory = MagicMock()
        node.command_pub = MagicMock()
        node.camera.latest_pose_with_sequence.return_value = (0, None)
        return node

    def test_terminal_logs_signed_pad_error_and_live_velocity_through_marker_loss(self):
        node = self.make_node()
        start = monotonic()
        node.active = True
        node.descent_start = start
        node.range_height = .15
        status = VehicleStatus()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        node.status, node.land = (start, status), (start, False)
        node.attitudes.append((start, [1., 0., 0., 0.]))
        # With the configured mount, printed top points east, right points south.
        pose = PadPose(np.array([-.2, .1, .15]), np.array([1., 0., 0.]))
        node.camera.latest_pose_with_sequence.return_value = 1, (start, pose)

        def tick(offset, velocity):
            node.velocities.append((start + offset, np.array(velocity)))
            node.velocity_down = .08
            with patch.object(node, "get_logger") as logger, patch(
                    "aruco_uav_landing.landing.monotonic", return_value=start + offset):
                node.tick()
            return logger.return_value.info.call_args.args[0]

        def vector(log, field):
            return json.loads(re.search(rf"\b{field}=(\[[^\]]+\])", log)[1])

        entry = tick(.05, [.4, -.2])
        self.assertIn("action=terminal_descent", entry)
        self.assertIn("terminal_entry=1", entry)
        self.assertIn("pad_error_source=current_frame", entry)
        np.testing.assert_allclose(vector(entry, "pad_error_xy_m"), [-.1, .2])
        np.testing.assert_allclose(vector(entry, "velocity_pad_xy_mps"), [-.4, -.2])
        self.assertIn("velocity_down_mps=0.0800", entry)
        node.camera.latest_pose_with_sequence.return_value = 2, (start + .10, None)
        missing = tick(.15, [-.3, .1])
        self.assertIn("terminal_entry=0", missing)
        self.assertIn("pose_status=no_pose", missing)
        self.assertIn("pad_error_source=last_valid", missing)
        self.assertIn("pad_pose_age_ms=150.0", missing)
        np.testing.assert_allclose(vector(missing, "pad_error_xy_m"), [-.1, .2])
        np.testing.assert_allclose(vector(missing, "velocity_pad_xy_mps"), [.3, .1])
        node.restart()
        self.assertIn("pad_error_source=unavailable", node.terminal_measurements(start + .15, None))

    def test_arming_offboard_loss_and_stale_vision(self):
        node = self.make_node()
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
        node.camera.latest_pose_with_sequence.return_value = (0, None)
        node.tick()
        self.assertTrue(np.isnan(node.trajectory.publish.call_args.args[0].yaw))
        for i in range(3):
            stamp = now + node.period * (i + 1)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            pose = PadPose(np.array([0., -.4, 2.]), np.array([1., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = i + 1, (stamp, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
            self.assertAlmostEqual(node.trajectory.publish.call_args.args[0].yaw, np.pi / 2)
        msg = node.trajectory.publish.call_args.args[0]
        self.assertTrue(np.isnan(msg.position).all())
        self.assertGreater(msg.velocity[0], 0)
        self.assertAlmostEqual(msg.velocity[2], .2)
        self.assertTrue(np.isnan(msg.yawspeed))
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .309):
            node.tick()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, msg.velocity)
        self.assertEqual(node.trajectory.publish.call_args.args[0].yaw, msg.yaw)
        self.assertEqual(node.last_frame, stamp)
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .331):
            node.tick()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, [0, 0, 0])
        self.assertEqual(node.last_frame, stamp)
        node.velocities.append((stamp + .53, np.zeros(2)))
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .531):
            node.tick()
        self.assertIsNone(node.last_frame)
        self.assertEqual(node.trajectory.publish.call_args.args[0].yaw, msg.yaw)
        node.restart()
        self.assertTrue(np.isnan(node.pad_yaw))
        node.trajectory.publish.reset_mock()
        status.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        node.tick()
        node.trajectory.publish.assert_not_called()

    def test_resume_after_one_miss_and_warm_up_after_two(self):
        node = self.make_node()
        status = VehicleStatus()
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        start = monotonic()
        position = np.array([0., -.2, 1.])

        def tick(sequence, pose, poll_delay=0.):
            stamp = start + sequence * node.period
            now = stamp + poll_delay
            node.status = now, status
            node.land = now, False
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = sequence, (stamp, None if pose is None else PadPose(pose, np.array([0., -1., 0.])))
            with patch("aruco_uav_landing.landing.monotonic", return_value=now):
                node.tick()
            return node.command

        for sequence in range(1, 5):
            tick(sequence, position)
        self.assertAlmostEqual(node.command[2], .2)
        weights = node.model.weights.copy()
        self.assertFalse(np.array_equal(weights, node.model.initial))

        for delay in (0., .05, .10, .15):
            np.testing.assert_array_equal(tick(5, None, delay), [0., 0., 0.])
        self.assertIsNone(node.descent_start)
        self.assertAlmostEqual(tick(6, position)[2], .2)
        np.testing.assert_array_equal(node.model.weights, weights)
        features, _ = node.model.pending
        np.testing.assert_array_equal(features[12:14], [0., 0.])  # Previous applied command was hold.

        # A single skipped capture between polls also preserves the model.
        self.assertAlmostEqual(tick(8, position)[2], .2)
        np.testing.assert_array_equal(node.model.weights, weights)
        # A valid recovery pose outside the radius permits lateral guidance only.
        tick(9, None)
        self.assertEqual(tick(10, np.array([0., -.5, 1.]))[2], 0.)
        self.assertIsNotNone(node.model.pending)

        tick(11, None)
        tick(12, None)
        np.testing.assert_array_equal(node.model.weights, node.model.initial)
        self.assertIsNone(node.last_frame)
        self.assertEqual([tick(i, position)[2] for i in (13, 14, 15)], [0., 0., .2])
        # When two results were missed between polls, consume the fresh frame
        # immediately as the first warmup sample, including on subsequent polls.
        self.assertEqual(tick(18, position)[2], 0.)
        self.assertEqual(tick(18, position, .05)[2], 0.)
        self.assertEqual([tick(i, position)[2] for i in (19, 20)], [0., .2])

    def test_blind_descent_requires_prior_alignment_and_live_height(self):
        node = self.make_node()
        status = VehicleStatus()
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        start = monotonic()

        def observe(offset, pose, z):
            stamp = start + offset
            node.status = stamp, status
            node.land = stamp, False
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            node.local_z.append((stamp, z))
            frame = None if pose is None else (stamp, PadPose(np.array(pose), np.array([-1., 0., 0.])))
            node.camera.latest_pose_with_sequence.return_value = node.iteration + 1, frame
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
            return node.command

        node.range_height = .1
        np.testing.assert_allclose(observe(0., None, -1.), [0, 0, 0])
        node.range_height = None
        for i in range(1, 4):
            command = observe(.2 * i, [.1, 0., .25], -1.)
        self.assertAlmostEqual(command[2], .2)
        # Pad was at local z = -0.75. Updated vehicle z implies 0.15 m clearance.
        np.testing.assert_allclose(observe(.65, None, -.90), [0, 0, .2])
        self.assertAlmostEqual(node.trajectory.publish.call_args.args[0].yaw, -np.pi / 2)
        node.range_height = .2
        np.testing.assert_allclose(observe(.70, None, -.90), [0, 0, 0])
        node.range_height = .1
        np.testing.assert_allclose(observe(.75, None, -.90), [0, 0, 0])

    def test_touchdown_confirmation_dwell_and_retry(self):
        node = self.make_node()
        start = monotonic()
        node.active = True
        node.descent_start = start
        node.range_height = .1
        status = VehicleStatus()
        status.system_id, status.component_id = 2, 1
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        node.status = start, status
        local = VehicleLocalPosition()
        local.v_xy_valid = local.v_z_valid = True
        local.dist_bottom_valid = True
        local.dist_bottom = .1
        node.resets[type(local)] = (0, 0, 0, 0, 0)

        def sample(offset, vz=0.):
            stamp = start + offset
            local.vz = vz
            with patch.object(node, "timestamp", return_value=stamp), patch(
                    "aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.on_velocity(local)
                node.tick()

        node.land = start, False
        for t in (.1, .3, .5, .7):
            sample(t)
        node.command_pub.publish.assert_not_called()
        node.land = start, True  # Cached report from before (or at) descent entry
        sample(.75)
        node.command_pub.publish.assert_not_called()
        node.land = start + .8, True
        sample(.8, .08)
        for t in (.9, 1.1, 1.3):
            sample(t)
        node.command_pub.publish.assert_not_called()
        sample(1.45)
        cmd = node.command_pub.publish.call_args.args[0]
        self.assertEqual((cmd.command, cmd.param1, cmd.param2),
                         (VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 0., 0.))
        self.assertEqual((cmd.target_system, cmd.target_component), (2, 1))
        node.status = start + 1.5, status
        node.land = start + 1.5, True
        for t in (1.6, 1.8, 2., 2.2, 2.4):
            sample(t)
        self.assertEqual(node.command_pub.publish.call_count, 1)
        sample(2.5)
        self.assertEqual(node.command_pub.publish.call_count, 2)

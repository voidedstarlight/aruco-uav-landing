import unittest
from threading import Event, Thread
from time import monotonic
from unittest.mock import MagicMock, patch

import numpy as np
import rclpy
from px4_msgs.msg import VehicleCommand, VehicleLocalPosition, VehicleStatus
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

from aruco_uav_landing.landing import COMMAND_TIMEOUT_S, LandingNode, pad_heading, pad_relative_position
from aruco_uav_landing.model import DESCENT_RATE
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

    def make_node(self, **overrides):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        params = [Parameter("initial_weights", value=initial_prior().ravel().tolist())]
        params.extend(Parameter(name, value=value) for name, value in overrides.items())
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

    def test_steady_terminal_ticks_log_once_and_refresh_command(self):
        node = self.make_node()
        start = monotonic()
        node.active = True
        node.terminal = True
        node.land_request_at = start
        node.range_height = .15
        status = VehicleStatus()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        node.status, node.land = (start, status), (start, False)
        node.attitudes.append((start, [1., 0., 0., 0.]))
        # With the configured mount, printed top points east, right points south.
        pose = PadPose(np.array([-.02, .01, .15]), np.array([1., 0., 0.]))
        node.camera.latest_pose_with_sequence.return_value = 1, (start, pose)

        with patch.object(node, "get_logger") as logger:
            for offset in (.05, .10, .15):
                node.velocities.append((start + offset, np.zeros(2)))
                with patch("aruco_uav_landing.landing.monotonic", return_value=start + offset):
                    node.tick()
                self.assertAlmostEqual(node.cached_command[0], start + offset + COMMAND_TIMEOUT_S)
            logger.return_value.info.assert_called_once_with("land pending")

    def test_speed_taper_and_low_height_entry_gates(self):
        node = self.make_node()
        limits = [node.approach_speed_limit(h) for h in (.1, .2, .6, 1., 2.)]
        np.testing.assert_allclose(limits, [.05, .05, .275, .5, .5])
        status = VehicleStatus()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        start = monotonic()
        node.active = True

        def observe(k, offset, speed, height):
            stamp = start + k * node.period
            node.status, node.land = (stamp, status), (stamp, False)
            node.velocities.append((stamp, np.array([0., speed])))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            pose = PadPose(np.array([offset, 0., height]), np.array([1., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = k, (stamp, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
            return node.command

        # Vision supplies height here because ranging is unavailable.
        for k in range(3):
            cmd = observe(k, .12, 0., .21)
        self.assertFalse(node.terminal)
        self.assertFalse(node.rejection_active)
        self.assertEqual(cmd[2], DESCENT_RATE)
        self.assertGreater(np.linalg.norm(cmd[:2]), 0.)
        self.assertLessEqual(np.linalg.norm(cmd[:2]), node.approach_speed_limit(.21) + 1e-6)
        observe(3, .04, .12, .21)
        node.command_pub.publish.assert_not_called()
        np.testing.assert_array_equal(observe(4, .04, .12, .20), [0., 0., 0.])
        self.assertTrue(node.terminal)
        command = node.command_pub.publish.call_args.args[0]
        self.assertEqual(command.command, VehicleCommand.VEHICLE_CMD_NAV_LAND)
        self.assertTrue(np.isnan([command.param4, command.param5, command.param6, command.param7]).all())

    def test_repeat_respects_new_range_limit(self):
        node = self.make_node()
        now = monotonic()
        status = VehicleStatus()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        node.status, node.land = (now, status), (now, False)
        node.active = True
        node.descent_start = now
        node.last_frame, node.last_sequence = now, 3
        node.range_height = .60
        node.command = [.24, .18, DESCENT_RATE]
        node.model.commands.appendleft(np.array(node.command[:2]))
        node.model.states.appendleft((now, np.array([.15, 0.]), np.zeros(2)))
        node.velocities.append((now, np.zeros(2)))
        node.camera.latest_pose_with_sequence.return_value = 3, (now, MagicMock())
        node.tick()
        np.testing.assert_allclose(node.command, [.22, .165, DESCENT_RATE])
        np.testing.assert_allclose(node.model.commands[0], node.command[:2])
        self.assertFalse(node.terminal)

    def test_range_crossing_enters_terminal_with_latest_valid_pose(self):
        node = self.make_node(px4_land_handoff_enabled=False)
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        pose = PadPose(np.array([.04, 0., .21]), np.array([1., 0., 0.]))
        node.active = True

        for sequence in (1, 2, 3):
            stamp = start + sequence * node.period
            node.status, node.land = (stamp, status), (stamp, False)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = sequence, (stamp, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
        self.assertGreater(np.linalg.norm(node.command[:2]), 0.)
        self.assertFalse(node.terminal)

        node.range_height = float(np.float32(.20))
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .03):
            node.tick()
            node.publish_output()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, [0., 0., DESCENT_RATE])
        self.assertTrue(node.terminal)
        self.assertFalse(node.rejection_active)
        node.command_pub.publish.assert_not_called()

    def test_disabled_land_handoff_finishes_terminal_descent_in_offboard(self):
        node = self.make_node(px4_land_handoff_enabled=False, camera_offset_body_m=[0., 0., -.11])
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        pose = PadPose(np.array([.02, 0., .31]), np.array([1., 0., 0.]))
        node.active = True

        def cycle(sequence, observation):
            stamp = start + sequence * node.period
            node.status, node.land = (stamp, status), (stamp, False)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = sequence, (stamp, observation)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
                node.publish_output()
            return node.trajectory.publish.call_args.args[0].velocity

        np.testing.assert_allclose(cycle(1, pose), [0., 0., DESCENT_RATE])
        self.assertTrue(node.terminal)
        self.assertIsNotNone(node.descent_start)
        np.testing.assert_allclose(cycle(2, None), [0., 0., DESCENT_RATE])
        close_pose = PadPose(np.array([.02, 0., .14]), np.array([1., 0., 0.]))
        for sequence in (3, 4, 5, 6):
            np.testing.assert_allclose(cycle(sequence, close_pose), [0., 0., DESCENT_RATE])
        np.testing.assert_allclose(cycle(7, close_pose), [0., 0., .40])

        off_centre = PadPose(np.array([.0401, 0., .14]), np.array([1., 0., 0.]))
        np.testing.assert_array_equal(cycle(8, off_centre), [0., 0., 0.])
        self.assertTrue(node.rejection_active)
        self.assertFalse(node.terminal)
        node.command_pub.publish.assert_not_called()

    def test_disabled_low_altitude_xy_stop_tracks_until_close_camera_latch(self):
        node = self.make_node(px4_land_handoff_enabled=False, low_altitude_xy_stop_enabled=False,
                              camera_offset_body_m=[0., 0., -.11], prediction_steps=10)
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        node.active = True

        def cycle(sequence, lens_height):
            stamp = start + sequence * node.period
            node.status, node.land = (stamp, status), (stamp, False)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            pose = None if lens_height is None else PadPose(
                np.array([.035, 0., lens_height]), np.array([1., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = sequence, (stamp, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
                node.publish_output()
            return node.trajectory.publish.call_args.args[0].velocity

        cycle(1, .40)
        cycle(2, .40)
        for sequence, lens_height in enumerate((.31, .14, .14, .14, .14), start=3):
            command = cycle(sequence, lens_height)
            self.assertGreater(np.linalg.norm(command[:2]), 0.)
            self.assertEqual(command[2], DESCENT_RATE)
            self.assertFalse(node.terminal)

        np.testing.assert_allclose(cycle(8, .14), [0., 0., .40])
        self.assertTrue(node.terminal)
        np.testing.assert_allclose(cycle(9, None), [0., 0., .40])

    def test_terminal_speed_increase_requires_five_consecutive_low_camera_frames(self):
        node = self.make_node(px4_land_handoff_enabled=False, camera_fps=8.,
                              camera_offset_body_m=[0., 0., -.11])
        start = monotonic()
        node.active = node.terminal = True
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)

        def cycle(sequence, height, delay=0.):
            exposure = start + sequence * node.period
            now = exposure + delay
            node.status, node.land = (now, status), (now, False)
            node.velocities.append((now, np.zeros(2)))
            node.attitudes.append((exposure, [1., 0., 0., 0.]))
            pose = None if height is None else PadPose(np.array([0., 0., height]), np.array([1., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = sequence, (exposure, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=now):
                node.tick()
                node.publish_output()
            return node.trajectory.publish.call_args.args[0].velocity

        for sequence in range(1, 6):
            # The gear-relative height is only 5 cm, but the lens is above 15 cm.
            np.testing.assert_allclose(cycle(sequence, .16), [0., 0., DESCENT_RATE])
        cycle(6, .14)
        for delay in (.02, .04, .06, .08, .10):
            np.testing.assert_allclose(cycle(6, .14, delay), [0., 0., DESCENT_RATE])
        self.assertEqual(node.close_camera_frames, 1)
        cycle(7, None)
        self.assertEqual(node.close_camera_frames, 0)
        cycle(8, .14)
        cycle(10, .14)  # A skipped capture breaks the streak.
        self.assertEqual(node.close_camera_frames, 1)
        for sequence in (11, 12, 13):
            np.testing.assert_allclose(cycle(sequence, .14), [0., 0., DESCENT_RATE])
        np.testing.assert_allclose(cycle(14, .14), [0., 0., .40])
        np.testing.assert_allclose(cycle(15, None), [0., 0., .40])

        landed_at = start + 15 * node.period
        node.land = landed_at, True
        with patch("aruco_uav_landing.landing.monotonic", return_value=landed_at):
            node.publish_output()
        np.testing.assert_array_equal(node.trajectory.publish.call_args.args[0].velocity, [0., 0., 0.])

    def test_landing_rejection_climbs_one_metre_then_requires_a_new_pose(self):
        node = self.make_node(px4_land_handoff_enabled=False, low_altitude_xy_stop_enabled=False)
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        pose = PadPose(np.array([.0401, 0., .21]), np.array([1., 0., 0.]))
        local = VehicleLocalPosition(v_xy_valid=True, v_z_valid=True, z_valid=True,
                                     dist_bottom_valid=True)
        node.active = True

        def cycle(offset, z, height, vz=0., sequence=1, frame=(start, pose)):
            stamp = start + offset
            node.status, node.land = (stamp, status), (stamp, False)
            local.z, local.vz, local.dist_bottom = z, vz, height
            with patch.object(node, "timestamp", return_value=stamp), patch(
                    "aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.on_velocity(local)
                node.attitudes.append((stamp, [1., 0., 0., 0.]))
                node.camera.latest_pose_with_sequence.return_value = sequence, frame
                node.tick()
                node.publish_output()
            return node.trajectory.publish.call_args.args[0].velocity

        node.resets[type(local)] = (0, 0, 0, 0, 0)
        cycle(0., -2., .2001)
        self.assertFalse(node.rejection_active)
        self.assertFalse(node.terminal)
        # A fresh range sample crosses the floor while the last pose is still valid.
        np.testing.assert_array_equal(cycle(.05, -2.02, float(np.float32(.20))), [0., 0., 0.])
        self.assertTrue(node.rejection_active)
        self.assertFalse(node.terminal)
        self.assertAlmostEqual(node.retry_target[0], -3.02)
        node.command_pub.publish.assert_not_called()

        np.testing.assert_allclose(cycle(.10, -2.02, .29, frame=None), [0., 0., -.30])
        local.z_valid = False
        np.testing.assert_array_equal(cycle(.20, -2.05, .32, frame=None), [0., 0., 0.])
        local.z_valid = True
        np.testing.assert_allclose(cycle(.30, -2.70, .98, frame=None), [0., 0., -.30])
        np.testing.assert_array_equal(cycle(.40, -3.02, 1.29, vz=-.10, frame=None), [0., 0., 0.])
        self.assertTrue(node.rejection_active)
        np.testing.assert_array_equal(cycle(.50, -3.02, 1.29, frame=None), [0., 0., 0.])
        self.assertFalse(node.rejection_active)
        self.assertIsNone(node.retry_target)
        self.assertFalse(node.model.states)

        np.testing.assert_array_equal(cycle(.55, -3.02, 1.29, sequence=2, frame=(start + .49, pose)),
                                      [0., 0., 0.])
        self.assertFalse(node.model.states)
        cycle(.60, -3.02, 1.29, sequence=3, frame=(start + .60, pose))
        self.assertEqual(len(node.model.states), 1)

    def test_arming_offboard_loss_and_stale_vision(self):
        node = self.make_node()
        status = VehicleStatus()
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        status.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        now = monotonic()
        node.status = now, status
        node.velocities.append((now, np.zeros(2)))
        node.tick()
        node.publish_output()
        status.arming_state = VehicleStatus.ARMING_STATE_ARMED
        status.nav_state = VehicleStatus.NAVIGATION_STATE_MANUAL
        node.tick()
        node.publish_output()
        node.trajectory.publish.assert_not_called()
        self.assertTrue(node.mode.publish.call_args.args[0].velocity)
        status.nav_state = VehicleStatus.NAVIGATION_STATE_OFFBOARD
        node.land = now, False
        node.camera.latest_pose_with_sequence.return_value = (0, None)
        node.tick()
        node.publish_output()
        self.assertTrue(np.isnan(node.trajectory.publish.call_args.args[0].yaw))
        for i in range(3):
            stamp = now + node.period * (i + 1)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            pose = PadPose(np.array([0., -.4, 2.]), np.array([1., 0., 0.]))
            node.camera.latest_pose_with_sequence.return_value = i + 1, (stamp, pose)
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
                node.publish_output()
            self.assertAlmostEqual(node.trajectory.publish.call_args.args[0].yaw, np.pi / 2)
        msg = node.trajectory.publish.call_args.args[0]
        self.assertTrue(np.isnan(msg.position).all())
        self.assertGreater(msg.velocity[0], 0)
        self.assertAlmostEqual(msg.velocity[2], DESCENT_RATE)
        self.assertTrue(np.isnan(msg.yawspeed))
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .309):
            node.tick()
            node.publish_output()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, msg.velocity)
        self.assertEqual(node.trajectory.publish.call_args.args[0].yaw, msg.yaw)
        self.assertEqual(node.last_frame, stamp)
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .331):
            node.tick()
            node.publish_output()
        np.testing.assert_allclose(node.trajectory.publish.call_args.args[0].velocity, [0, 0, 0])
        self.assertEqual(node.last_frame, stamp)
        node.velocities.append((stamp + .53, np.zeros(2)))
        with patch("aruco_uav_landing.landing.monotonic", return_value=stamp + .531):
            node.tick()
            node.publish_output()
        self.assertIsNone(node.last_frame)
        self.assertEqual(node.trajectory.publish.call_args.args[0].yaw, msg.yaw)
        node.restart()
        self.assertTrue(np.isnan(node.pad_yaw))
        node.trajectory.publish.reset_mock()
        status.arming_state = VehicleStatus.ARMING_STATE_DISARMED
        node.tick()
        node.publish_output()
        node.trajectory.publish.assert_not_called()

    def test_output_watchdog_expires_motion_and_heartbeats_during_failsafe(self):
        node = self.make_node()
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        node.status, node.land = (start, status), (start, False)
        node.velocities.append((start, np.zeros(2)))
        node.cached_command = (start + COMMAND_TIMEOUT_S, (.03, 0., DESCENT_RATE), .2)
        with patch("aruco_uav_landing.landing.monotonic", return_value=start + .10):
            node.publish_output()
        active = node.trajectory.publish.call_args.args[0]
        np.testing.assert_allclose(active.velocity, [.03, 0., DESCENT_RATE])
        self.assertEqual(active.timestamp, node.mode.publish.call_args.args[0].timestamp)
        with patch("aruco_uav_landing.landing.monotonic", return_value=start + COMMAND_TIMEOUT_S + .01):
            node.publish_output()
            np.testing.assert_array_equal(node.trajectory.publish.call_args.args[0].velocity, [0, 0, 0])
            self.assertTrue(node.output_interrupted)
            status.failsafe = True
            node.publish_output()
        self.assertEqual(node.mode.publish.call_count, 3)
        self.assertEqual(node.trajectory.publish.call_count, 2)
        with patch("aruco_uav_landing.landing.monotonic", return_value=start + .36):
            node.publish_output()
        self.assertEqual(node.mode.publish.call_count, 3)

    def test_output_runs_while_guidance_waits_for_vision(self):
        node = self.make_node()
        entered, release, output = Event(), Event(), Event()

        def blocked_vision():
            entered.set()
            release.wait(2.)
            return 0, None

        def observe_output(_):
            if entered.is_set() and not release.is_set():
                output.set()

        node.camera.latest_pose_with_sequence.side_effect = blocked_vision
        node.trajectory.publish.side_effect = observe_output
        stamp = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        node.status, node.land = (stamp, status), (stamp, False)
        node.velocities.append((stamp, np.zeros(2)))
        executor = MultiThreadedExecutor(num_threads=2)
        executor.add_node(node)
        spinner = Thread(target=executor.spin)
        spinner.start()
        try:
            self.assertTrue(entered.wait(1.))
            self.assertTrue(output.wait(.25))
        finally:
            release.set()
            executor.shutdown()
            spinner.join()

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
        self.assertAlmostEqual(node.command[2], DESCENT_RATE)
        weights = node.model.weights.copy()
        self.assertFalse(np.array_equal(weights, node.model.initial))

        for delay in (0., .05, .10, .15):
            np.testing.assert_array_equal(tick(5, None, delay), [0., 0., 0.])
        self.assertIsNone(node.descent_start)
        self.assertAlmostEqual(tick(6, position)[2], DESCENT_RATE)
        np.testing.assert_array_equal(node.model.weights, weights)
        features, _ = node.model.pending
        np.testing.assert_array_equal(features[12:14], [0., 0.])  # Previous applied command was hold.

        # A single skipped capture between polls also preserves the model.
        self.assertAlmostEqual(tick(8, position)[2], DESCENT_RATE)
        np.testing.assert_array_equal(node.model.weights, weights)
        # A valid recovery pose outside the radius permits lateral guidance only.
        tick(9, None)
        self.assertEqual(tick(10, np.array([0., -.5, 1.]))[2], 0.)
        self.assertIsNotNone(node.model.pending)

        tick(11, None)
        tick(12, None)
        np.testing.assert_array_equal(node.model.weights, node.model.initial)
        self.assertIsNone(node.last_frame)
        self.assertEqual([tick(i, position)[2] for i in (13, 14, 15)], [0., 0., DESCENT_RATE])
        # When two results were missed between polls, consume the fresh frame
        # immediately as the first warmup sample, including on subsequent polls.
        self.assertEqual(tick(18, position)[2], 0.)
        self.assertEqual(tick(18, position, .05)[2], 0.)
        self.assertEqual([tick(i, position)[2] for i in (19, 20)], [0., DESCENT_RATE])

    def test_pending_land_holds_until_px4_status_confirms_handoff(self):
        node = self.make_node()
        start = monotonic()
        status = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                               nav_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        node.active = True

        def observe(offset, height=.15):
            stamp = start + offset
            node.status, node.land = (stamp, status), (stamp, False)
            node.velocities.append((stamp, np.zeros(2)))
            node.attitudes.append((stamp, [1., 0., 0., 0.]))
            frame = None if height is None else (stamp, PadPose(np.array([.02, 0., height]),
                                                                np.array([-1., 0., 0.])))
            node.camera.latest_pose_with_sequence.return_value = node.camera.latest_pose_with_sequence.call_count + 1, frame
            with patch("aruco_uav_landing.landing.monotonic", return_value=stamp):
                node.tick()
                node.publish_output()
            return node.trajectory.publish.call_args.args[0].velocity

        observe(0.)
        self.assertTrue(node.terminal)
        np.testing.assert_array_equal(observe(.65, None), [0., 0., 0.])
        node.restart()  # Estimator reset while still in Offboard.
        np.testing.assert_array_equal(observe(1.8, .35), [0., 0., 0.])
        self.assertTrue(node.land_request_timed_out)
        self.assertEqual(node.command_pub.publish.call_count, 1)

        landed_mode = VehicleStatus(arming_state=VehicleStatus.ARMING_STATE_ARMED,
                                    nav_state=VehicleStatus.NAVIGATION_STATE_AUTO_LAND)
        with patch.object(node, "timestamp", return_value=start + 1.82), patch(
                "aruco_uav_landing.landing.monotonic", return_value=start + 1.82):
            node.on_status(landed_mode)
            node.mode.publish.reset_mock()
            node.trajectory.publish.reset_mock()
            node.tick()
            node.publish_output()
        self.assertFalse(node.terminal)
        node.mode.publish.assert_not_called()
        node.trajectory.publish.assert_not_called()
        self.assertEqual(node.command_pub.publish.call_count, 1)

    def test_touchdown_confirmation_dwell_and_retry(self):
        node = self.make_node()
        start = monotonic()
        node.active = True
        node.descent_start = start
        node.terminal = True
        node.land_request_at = start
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

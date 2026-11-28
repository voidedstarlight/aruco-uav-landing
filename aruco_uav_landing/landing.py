"""ArUco-relative NLMS horizontal guidance and constant-rate NED descent."""
from collections import deque
from math import nan
from threading import Lock
from time import monotonic

import numpy as np
import rclpy
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleCommand,
                          VehicleLandDetected, VehicleLocalPosition, VehicleStatus)
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .model import DESCENT_RADIUS, DESCENT_RATE, MAX_XY_SPEED, LandingModel, ModelMismatch
from .vision import PadCamera

OUTPUT_PERIOD_S = 0.05
COMMAND_TIMEOUT_S = 0.20
STATUS_TIMEOUT_S = 1.5
VELOCITY_TIMEOUT_S = 0.35
LAND_CONFIRM_TIMEOUT_S = 1.0
CLOSE_DESCENT_RATE_MPS = 0.40
CLOSE_CAMERA_HEIGHT_M = 0.15
CLOSE_CAMERA_FRAMES = 5
RETRY_CLIMB_SPEED_MPS = 0.30
RETRY_HEIGHT_TOLERANCE_M = 0.03
RETRY_SETTLED_SPEED_MPS = 0.05
ZERO_VELOCITY = (0., 0., 0.)
PX4_LANDING_MODES = (VehicleStatus.NAVIGATION_STATE_AUTO_LAND, VehicleStatus.NAVIGATION_STATE_DESCEND)


def topic(path, message):
    version = getattr(message, "MESSAGE_VERSION", 0)
    return f"/fmu/{path}_v{version}" if version else f"/fmu/{path}"


def armed_offboard(status):
    return (status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)


def body_to_ned(vector, q):
    """Rotate FRD vectors into local NED using the exposure-time attitude."""
    norm = np.linalg.norm(q)
    if not 0.99 <= norm <= 1.01:
        raise ValueError("Invalid attitude quaternion")
    w, x, y, z = np.asarray(q) / norm
    axis = np.array([x, y, z])
    return vector + 2 * np.cross(axis, np.cross(axis, vector) + w * vector)


def pad_vector_ned(translation, mount, lever, q):
    """Vector from vehicle to fixed pad, NED metres."""
    ned = body_to_ned(lever + mount @ translation, q)
    if not np.isfinite(ned).all() or ned[2] <= 0:
        raise ValueError("Pad must be below aircraft")
    return ned


def pad_relative_position(translation, mount, lever, q):
    return -pad_vector_ned(translation, mount, lever, q)[:2]


def pad_heading(top_axis_camera, mount, q):
    """Return absolute printed-top azimuth and signed nose-to-top error, radians."""
    top, nose = body_to_ned(np.array([mount @ top_axis_camera, [1., 0., 0.]]), q)
    if not np.isfinite(top).all() or np.hypot(top[0], top[1]) < 1e-6:
        return nan, nan
    heading = np.arctan2(top[1], top[0])
    if np.hypot(nose[0], nose[1]) < 1e-6:
        return heading, nan
    difference = heading - np.arctan2(nose[1], nose[0])
    return heading, np.arctan2(np.sin(difference), np.cos(difference))


class LandingNode(Node):
    def __init__(self):
        self.camera = None
        super().__init__("lms_landing")

        def param(name, default):
            descriptor = ParameterDescriptor(read_only=True, dynamic_typing=name == "gain_db")
            return self.declare_parameter(name, default, descriptor).value

        fps = param("camera_fps", 5.)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("camera_fps must be positive")
        self.period = 1 / fps
        self.px4_land_handoff_enabled = param("px4_land_handoff_enabled", True)
        self.terminal_height = param("terminal_height_m", 0.20)
        self.taper_start = param("xy_taper_start_height_m", 1.0)
        self.taper_floor = param("xy_taper_min_speed_mps", 0.05)
        self.terminal_radius = param("terminal_entry_radius_m", 0.05)
        self.terminal_speed = param("terminal_entry_max_speed_mps", 0.05)
        self.terminal_dwell = param("terminal_entry_dwell_s", 0.40)
        self.terminal_alignment_hold_enabled = param("terminal_alignment_hold_enabled", True)
        self.reject_height = param("reject_height_m", 0.30)
        self.reject_radius = param("reject_radius_m", 0.20)
        self.retry_climb = param("retry_climb_m", 1.0)
        if not (0 < self.terminal_height < self.taper_start < np.inf
                and 0 < self.taper_floor <= MAX_XY_SPEED
                and 0 < self.terminal_radius <= DESCENT_RADIUS
                and 0 < self.terminal_speed <= MAX_XY_SPEED
                and 0 < self.terminal_dwell < np.inf):
            raise ValueError("Invalid approach taper or terminal entry parameters")
        if not (self.terminal_height <= self.reject_height < np.inf
                and self.terminal_radius <= self.reject_radius < np.inf
                and 0 < self.retry_climb < np.inf):
            raise ValueError("Invalid landing rejection thresholds or retry climb")
        self.max_frame_age = param("max_frame_age_s", 0.330)
        if not np.isfinite(self.max_frame_age) or self.max_frame_age <= 0:
            raise ValueError("max_frame_age_s must be positive and finite")
        values = param("initial_weights", [0.0] * 68)
        if len(values) != 68:
            raise ValueError("initial_weights must contain four consecutive rows of 17 values")
        weights = np.asarray(values).reshape(4, 17)
        mu = param("nlms_mu", 0.04)
        self.model = LandingModel(weights, self.period, mu, mu_max=param("nlms_mu_max", mu),
                                  prediction_steps=param("prediction_steps", 0),
                                  command_regularization=param("xy_command_regularization", 0.05),
                                  approach_time_s=param("xy_approach_time_s", 1.5))
        self.mount = np.array(param("camera_to_body", [0., -1., 0., 1., 0., 0., 0., 0., 1.])).reshape(3, 3)
        self.lever = np.array(param("camera_offset_body_m", [0., 0., 0.]))
        if (not np.allclose(self.mount.T @ self.mount, np.eye(3))
                or not np.isclose(np.linalg.det(self.mount), 1)
                or self.lever.shape != (3,) or not np.isfinite(self.lever).all()):
            raise ValueError("Invalid camera mounting transform")

        self.camera = PadCamera(param, fps, self.get_logger())
        self.mode = self.create_publisher(OffboardControlMode, topic("in/offboard_control_mode", OffboardControlMode), 1)
        self.trajectory = self.create_publisher(TrajectorySetpoint, topic("in/trajectory_setpoint", TrajectorySetpoint), 1)
        self.command_pub = self.create_publisher(VehicleCommand, topic("in/vehicle_command", VehicleCommand), 1)
        self.status = self.land = None
        self.range_height = None
        self.local_altitude = None  # (sample time, NED Z, estimator reset counter)
        self.velocities = deque(maxlen=128)
        self.velocity_down = nan
        self.attitudes = deque(maxlen=128)
        self.resets = {}
        self.seen = {}
        self.active = self.fault = False
        self.terminal = False
        self.rejection_active = False
        self.retry_target = None  # (NED Z target, estimator reset counter)
        self.land_request_at = None
        self.land_request_timed_out = False
        self.control_state = None
        self.output_lock = Lock()
        self.cached_command = None
        self.output_interrupted = False
        self.restart()
        for name, kind, callback in [
            ("/fmu/out/vehicle_status_v4", VehicleStatus, self.on_status),
            (topic("out/vehicle_land_detected", VehicleLandDetected), VehicleLandDetected, self.on_land),
            (topic("out/vehicle_local_position", VehicleLocalPosition), VehicleLocalPosition, self.on_velocity),
            (topic("out/vehicle_attitude", VehicleAttitude), VehicleAttitude, self.on_attitude),
        ]:
            self.create_subscription(kind, name, callback, qos_profile_sensor_data)
        # Guidance and its telemetry callbacks share the default group. Output
        # has its own worker and never waits for a vision read or a model solve.
        self.output_group = MutuallyExclusiveCallbackGroup()
        self.create_timer(OUTPUT_PERIOD_S, self.publish_output, callback_group=self.output_group,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.create_timer(min(OUTPUT_PERIOD_S, self.period / 4), self.tick)
        self.camera.worker.start()

    def restart(self, accept_after=None, *, keep_heading=False):
        with self.output_lock:
            self.cached_command = None
        self.model.reset()
        # Terminal entry stays latched across estimator resets until Offboard exit.
        if not self.terminal:
            self.descent_start = None
        self.low_since = self.last_request = None
        self.handoff_since = None
        self.close_camera_frames = 0
        self.last_close_frame = None
        self.accept_after = monotonic() if accept_after is None else accept_after
        self.last_frame = None
        self.last_sequence = None
        self.frame_hold = False
        self.command = [0., 0., 0.]
        if not keep_heading:
            self.pad_yaw = nan

    def timestamp(self, message, max_age):
        # PX4 bridge synchronizes publication time. Recover the sample time
        # using the sample-to-publication lag in the PX4 clock domain.
        publication = message.timestamp
        key = type(message)
        if publication <= self.seen.get(key, 0):
            return None
        now_us = self.get_clock().now().nanoseconds / 1000
        age = (now_us - publication) / 1e6
        if not -0.05 <= age <= max_age:
            return None
        self.seen[key] = publication
        return monotonic() - max(0., age)

    def on_status(self, msg):
        stamp = self.timestamp(msg, STATUS_TIMEOUT_S)
        if stamp is not None:
            gap = self.status is not None and stamp - self.status[0] > STATUS_TIMEOUT_S
            with self.output_lock:
                self.status = stamp, msg
            if not armed_offboard(msg):
                if self.land_request_at is not None:
                    if msg.nav_state == VehicleStatus.NAVIGATION_STATE_AUTO_LAND:
                        self.get_logger().info("PX4 Land")
                    elif msg.nav_state == VehicleStatus.NAVIGATION_STATE_DESCEND:
                        self.get_logger().warning("PX4 Descend")
                    else:
                        self.get_logger().info(f"Land exit nav={msg.nav_state}")
                self.terminal = False
                self.rejection_active = False
                self.retry_target = None
                self.land_request_at = None
                self.land_request_timed_out = False
            if not armed_offboard(msg) or msg.failsafe:
                self.fault = False
            if gap or not armed_offboard(msg) or msg.failsafe:
                self.active = False
                self.restart()

    def on_land(self, msg):
        stamp = self.timestamp(msg, STATUS_TIMEOUT_S)
        if stamp is not None:
            if self.land and self.land[1] and not msg.landed:
                self.restart()
            changed = self.land is None or self.land[1] != msg.landed
            with self.output_lock:
                self.land = stamp, msg.landed
            if changed:
                self.get_logger().info(f"PX4 landed={int(msg.landed)}")

    def record(self, history, msg, reset, value):
        stamp = self.timestamp(msg, 0.35)
        if stamp is None:
            return
        # Some custom bridges translate timestamp but leave timestamp_sample
        # in the FC clock. Only use the raw lag if both clocks agree.
        lag = (msg.timestamp - msg.timestamp_sample) / 1e6
        if 0 <= lag <= 0.35 and msg.timestamp_sample:
            stamp -= lag
        key = type(msg)
        gap = history and stamp - history[-1][0] > 0.35
        if value is None or self.resets.get(key) != reset or gap:
            history.clear()
            self.restart()
        self.resets[key] = reset
        if value is not None and (not history or stamp > history[-1][0]):
            history.append((stamp, value))
            return stamp

    def on_velocity(self, msg):
        velocity = np.array([msg.vx, msg.vy])
        valid = msg.v_xy_valid and msg.v_z_valid and np.isfinite(np.r_[velocity, msg.vz]).all()
        resets = (msg.vxy_reset_counter, msg.vz_reset_counter, msg.heading_reset_counter,
                  msg.z_reset_counter, msg.dist_bottom_reset_counter)
        stamp = self.record(self.velocities, msg, resets, velocity if valid else None)
        if stamp is None:
            return
        self.velocity_down = msg.vz
        self.local_altitude = ((stamp, msg.z, msg.z_reset_counter)
                               if msg.z_valid and np.isfinite(msg.z) else None)
        if self.rejection_active and self.local_altitude is None:
            with self.output_lock:
                self.cached_command = None
        self.range_height = (msg.dist_bottom if msg.dist_bottom_valid and
                             np.isfinite(msg.dist_bottom) and msg.dist_bottom >= 0 else None)
        if self.descent_start is None or stamp <= self.descent_start or abs(msg.vz) > 0.05:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = stamp

    def on_attitude(self, msg):
        q = np.asarray(msg.q, dtype=float)
        self.record(self.attitudes, msg, msg.quat_reset_counter,
                    q if 0.99 <= np.linalg.norm(q) <= 1.01 else None)

    def paired(self, history, stamp):
        limit = min(0.1, self.period * 0.75)
        earlier = None
        for t, value in history:
            if t == stamp:
                return value
            if t < stamp:
                earlier = (t, value)
                continue
            if t - stamp <= limit:
                if earlier is None or stamp - earlier[0] > limit:
                    return value
                t0, v0 = earlier
                fraction = (stamp - t0) / (t - t0)
                if history is self.attitudes:
                    # q and -q denote the same rotation. Blend on the short arc.
                    value = np.asarray(value)
                    if np.dot(v0, value) < 0:
                        value = -value
                    q = (1 - fraction) * np.asarray(v0) + fraction * value
                    return q / np.linalg.norm(q)
                return (1 - fraction) * v0 + fraction * value
            break
        if earlier is not None and stamp - earlier[0] <= limit:
            return earlier[1]
        return None

    def publish_output(self):
        with self.output_lock:
            now = monotonic()
            status, land = self.status, self.land
            # A telemetry callback may clear this deque on an estimator reset.
            try:
                velocity_stamp, _ = self.velocities[-1]
            except IndexError:
                velocity_stamp = -np.inf
            telemetry_fresh = (status is not None and now - status[0] <= STATUS_TIMEOUT_S
                               and now - velocity_stamp <= VELOCITY_TIMEOUT_S)
            offboard = telemetry_fresh and armed_offboard(status[1]) and not status[1].failsafe
            cached = self.cached_command
            if cached is not None and (not offboard or now >= cached[0]):
                self.cached_command = None
                self.output_interrupted |= cached[1] != ZERO_VELOCITY
                cached = None
            if not telemetry_fresh:
                return
            if (status[1].arming_state == VehicleStatus.ARMING_STATE_ARMED
                    and status[1].nav_state in PX4_LANDING_MODES):
                return

            timestamp = self.get_clock().now().nanoseconds // 1000
            mode = OffboardControlMode()
            mode.timestamp = timestamp
            mode.velocity = True
            self.mode.publish(mode)
            if not offboard:
                return

            velocity, yaw = ZERO_VELOCITY, nan
            if cached is not None and land is not None and now - land[0] <= STATUS_TIMEOUT_S:
                if not land[1] or cached[1] == ZERO_VELOCITY:
                    _, velocity, yaw = cached
            self.publish_setpoint(timestamp, velocity, yaw)

    def publish_setpoint(self, timestamp, velocity, yaw):
        msg = TrajectorySetpoint()
        msg.timestamp = timestamp
        msg.position = msg.acceleration = msg.jerk = [nan] * 3
        msg.velocity = list(velocity)
        msg.yaw = yaw
        msg.yawspeed = nan
        self.trajectory.publish(msg)

    def send_vehicle_command(self, command, *, param1=0., current_position=False):
        status = self.status[1]
        cmd = VehicleCommand()
        cmd.timestamp = self.get_clock().now().nanoseconds // 1000
        cmd.command = command
        cmd.param1 = param1
        if current_position:
            cmd.param4 = cmd.param5 = cmd.param6 = cmd.param7 = nan
        cmd.target_system = cmd.source_system = status.system_id
        cmd.target_component = status.component_id
        cmd.source_component = 191
        cmd.from_external = True
        self.command_pub.publish(cmd)

    def request_disarm(self, now):
        if (self.descent_start is None or self.land[0] <= self.descent_start
                or self.low_since is None or self.velocities[-1][0] - self.low_since < 0.5):
            return
        if self.last_request is not None and (now - self.last_request < 1.
                                             or self.status[0] <= self.last_request):
            return
        self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM)
        if self.last_request is None:
            self.get_logger().info("Disarm requested")
        self.last_request = now

    def approach_speed_limit(self, height):
        t = np.clip((height - self.terminal_height) / (self.taper_start - self.terminal_height), 0., 1.)
        return self.taper_floor + (MAX_XY_SPEED - self.taper_floor) * t**2 * (3. - 2. * t)

    def terminal_aligned(self, position):
        return (np.linalg.norm(position) <= self.terminal_radius
                and np.linalg.norm(self.velocities[-1][1]) <= self.terminal_speed)

    def terminal_down_command(self, now, sequence, frame):
        if self.close_camera_frames >= CLOSE_CAMERA_FRAMES:
            return CLOSE_DESCENT_RATE_MPS
        if (frame is None or frame[1] is None or frame[0] < self.accept_after
                or not 0. <= now - frame[0] <= self.max_frame_age):
            self.close_camera_frames = 0
            self.last_close_frame = None
            return DESCENT_RATE
        stamp, pose = frame
        previous = self.last_close_frame
        if previous is not None and sequence == previous[0]:
            return DESCENT_RATE

        attitude = self.paired(self.attitudes, stamp)
        camera_height = nan
        if attitude is not None:
            # Lens-to-pad height, with the vehicle-reference lever arm omitted.
            camera_height = body_to_ned(self.mount @ pose.centre_camera_m, attitude)[2]
        if not 0. < camera_height < CLOSE_CAMERA_HEIGHT_M:
            self.close_camera_frames = 0
            self.last_close_frame = None
            return DESCENT_RATE
        if previous is not None and (sequence != previous[0] + 1
                                     or not 0. < stamp - previous[1] <= 1.5 * self.period):
            self.close_camera_frames = 0
        self.last_close_frame = sequence, stamp
        self.close_camera_frames += 1
        if self.close_camera_frames == CLOSE_CAMERA_FRAMES:
            self.get_logger().info(f"Descent {CLOSE_DESCENT_RATE_MPS:g} m/s")
            return CLOSE_DESCENT_RATE_MPS
        return DESCENT_RATE

    def tick(self):
        now = monotonic()
        frame = None
        staged = None

        with self.output_lock:
            interrupted = self.output_interrupted
            self.output_interrupted = False
        if interrupted:
            self.command = list(ZERO_VELOCITY)
            self.handoff_since = None
            if not self.terminal and not self.frame_hold:
                self.model.record_hold()
                self.frame_hold = True
                self.descent_start = self.low_since = self.last_request = None

        def finish(state=None):
            if staged is not None:
                with self.output_lock:
                    if not self.output_interrupted and monotonic() < staged[0]:
                        self.cached_command = staged
                    elif staged[1] != ZERO_VELOCITY:
                        self.output_interrupted = True
            if state is not None and state != self.control_state:
                self.control_state = state
                self.get_logger().info(state)

        def stage_command(xy, down):
            nonlocal staged
            self.command = [float(xy[0]), float(xy[1]), float(down)]
            deadline = now + COMMAND_TIMEOUT_S
            if frame is not None and not self.terminal and tuple(self.command) != ZERO_VELOCITY:
                deadline = min(deadline, frame[0] + self.max_frame_age)
            staged = (deadline, tuple(self.command), float(self.pad_yaw))

        if self.status is None or now - self.status[0] > STATUS_TIMEOUT_S:
            gate = "status_unavailable_or_stale"
        elif self.status[1].failsafe:
            gate = "failsafe"
        elif not self.velocities or now - self.velocities[-1][0] > VELOCITY_TIMEOUT_S:
            gate = "velocity_unavailable_or_stale"
        else:
            gate = None
        if gate:
            if self.active:
                self.restart()
                self.active = False
            finish(gate)
            return
        if not armed_offboard(self.status[1]):
            finish("standby")
            return
        if not self.active:
            self.restart()
            self.active = True

        def hold(reason, *, preserve_model=False):
            self.handoff_since = None
            if not preserve_model and (self.last_frame is not None or self.descent_start is not None):
                self.restart(keep_heading=True)
            stage_command(ZERO_VELOCITY[:2], 0.)
            if preserve_model and not self.frame_hold:
                self.model.record_hold()
                self.frame_hold = True
                self.descent_start = self.low_since = self.last_request = None
            finish(f"hold {reason}")

        if self.fault:
            return hold("model_fault")
        if self.land is None or now - self.land[0] > STATUS_TIMEOUT_S:
            return hold("land_status_unavailable_or_stale")
        if self.land[1]:
            self.rejection_active = False
            self.retry_target = None
            stage_command(ZERO_VELOCITY[:2], 0.)
            self.request_disarm(now)
            finish("landed")
            return

        def reject_approach(height, position):
            error = np.linalg.norm(position)
            if height >= self.reject_height or error <= self.reject_radius:
                return False
            self.restart(keep_heading=True)
            self.rejection_active = True
            if self.local_altitude is not None:
                altitude_stamp, z, reset_counter = self.local_altitude
                if monotonic() - altitude_stamp <= VELOCITY_TIMEOUT_S:
                    self.retry_target = z - self.retry_climb, reset_counter
            stage_command(ZERO_VELOCITY[:2], 0.)
            finish("retry rejected")
            return True

        if self.rejection_active:
            if self.local_altitude is None or now - self.local_altitude[0] > VELOCITY_TIMEOUT_S:
                return hold("retry_altitude_unavailable_or_stale")
            _, z, reset_counter = self.local_altitude
            if self.retry_target is None:
                # Local NED Z decreases when climbing.
                self.retry_target = z - self.retry_climb, reset_counter
            target_z, target_reset = self.retry_target
            if reset_counter != target_reset:
                return hold("retry_altitude_frame_reset")
            remaining = z - target_z
            if remaining <= RETRY_HEIGHT_TOLERANCE_M:
                if abs(self.velocity_down) <= RETRY_SETTLED_SPEED_MPS:
                    self.rejection_active = False
                    self.retry_target = None
                    self.restart(accept_after=now, keep_heading=True)
                    stage_command(ZERO_VELOCITY[:2], 0.)
                    finish("retry complete")
                    return
                down = 0.
            else:
                down = -min(RETRY_CLIMB_SPEED_MPS, remaining)
            stage_command(ZERO_VELOCITY[:2], down)
            finish("retry climb")
            return

        sequence, frame = self.camera.latest_pose_with_sequence()
        if self.terminal:
            if not self.px4_land_handoff_enabled:
                down = self.terminal_down_command(monotonic(), sequence, frame)
                stage_command(ZERO_VELOCITY[:2], down)
                finish("terminal descent")
                return
            stage_command(ZERO_VELOCITY[:2], 0.)
            if not self.land_request_timed_out and now - self.land_request_at >= LAND_CONFIRM_TIMEOUT_S:
                self.land_request_timed_out = True
                self.get_logger().warning("Land timeout; pilot takeover")
            finish("land pending")
            return
        elapsed_frames = 0 if self.last_sequence is None else sequence - self.last_sequence

        def hold_for_frame(reason):
            # Polling the same frame at 20 Hz does not consume more camera frames.
            # If the camera stops delivering, expire the second missing result
            # one acquisition period after the first freshness deadline.
            preserve = (self.last_frame is not None and elapsed_frames <= 1
                        and now - self.last_frame <= self.max_frame_age + self.period)
            return hold(reason, preserve_model=preserve)

        if frame is None or frame[1] is None:
            return hold_for_frame("no_valid_pose")
        if frame[0] < self.accept_after:
            return hold("frame_before_reset")
        if now - frame[0] > self.max_frame_age:
            return hold_for_frame("stale_frame")
        stamp, pose = frame
        if stamp == self.last_frame:
            xy, down = self.command[:2], self.command[2]
            if self.range_height is not None:
                if reject_approach(self.range_height, self.model.states[0][1]):
                    return
                limit = self.approach_speed_limit(self.range_height)
                speed = np.linalg.norm(xy)
                if speed > limit + 1e-6:
                    xy = np.asarray(xy) * (limit / speed)
                    self.model.revise_command(xy)
                if self.range_height > self.terminal_height:
                    self.handoff_since = None
                elif self.terminal_alignment_hold_enabled:
                    down = 0.
                    self.descent_start = self.low_since = self.last_request = None
            if np.linalg.norm(self.velocities[-1][1]) > self.terminal_speed:
                self.handoff_since = None
            stage_command(xy, down)
            finish()
            return
        velocity = self.paired(self.velocities, stamp)
        attitude = self.paired(self.attitudes, stamp)
        if velocity is None or attitude is None:
            return hold_for_frame("unpaired_velocity" if velocity is None else "unpaired_attitude")
        try:
            pad = pad_vector_ned(pose.centre_camera_m, self.mount, self.lever, attitude)
            heading, _ = pad_heading(pose.top_axis_camera, self.mount, attitude)
            position = -pad[:2]
        except ValueError as exc:
            return hold_for_frame(str(exc))
        # Use contemporaneous vision when PX4 has no valid distance to ground.
        approach_height = self.range_height if self.range_height is not None else pad[2]
        if reject_approach(approach_height, position):
            return
        speed_limit = self.approach_speed_limit(approach_height)
        hold_for_alignment = self.terminal_alignment_hold_enabled and approach_height <= self.terminal_height
        aligned = (0. < approach_height <= self.terminal_height
                   and self.terminal_aligned(position) and np.linalg.norm(velocity) <= self.terminal_speed)

        def stage_model_command(xy, down):
            stage_command(xy, 0. if hold_for_alignment else down)

        try:
            if elapsed_frames > 2:
                # Two or more observations passed between control reads. This
                # fresh frame can be the first sample of the new warmup.
                self.restart(accept_after=stamp, keep_heading=True)
            if np.isfinite(heading):
                self.pad_yaw = heading
            frame_gap = self.last_frame is not None and stamp - self.last_frame > 1.5 * self.period
            if elapsed_frames > 1 or frame_gap or not aligned:
                self.handoff_since = None
            if aligned and self.handoff_since is None:
                self.handoff_since = stamp
            if self.handoff_since is not None and stamp - self.handoff_since >= self.terminal_dwell:
                request_time = monotonic()
                input_deadline = min(now + COMMAND_TIMEOUT_S, stamp + self.max_frame_age,
                                     self.status[0] + STATUS_TIMEOUT_S, self.land[0] + STATUS_TIMEOUT_S,
                                     self.velocities[-1][0] + VELOCITY_TIMEOUT_S)
                if request_time >= input_deadline:
                    return hold_for_frame("stale_land_handoff_inputs")
                self.terminal = True
                # Drop any queued lateral approach command at terminal entry.
                with self.output_lock:
                    self.cached_command = None
                if self.px4_land_handoff_enabled:
                    self.land_request_at = request_time
                    stage_command(ZERO_VELOCITY[:2], 0.)
                    self.send_vehicle_command(VehicleCommand.VEHICLE_CMD_NAV_LAND, current_position=True)
                    action = "land pending"
                else:
                    self.descent_start = request_time
                    down = self.terminal_down_command(request_time, sequence, frame)
                    stage_command(ZERO_VELOCITY[:2], down)
                    action = "terminal descent"
                finish(action)
                return
            self.model.step(stamp, position, velocity, stage_model_command, skipped_frame=elapsed_frames == 2,
                            speed_limit=speed_limit)
            if self.command[2] > 0:
                if self.descent_start is None:
                    self.descent_start = monotonic()
            else:
                self.descent_start = self.low_since = self.last_request = None
            self.last_frame = stamp
            self.last_sequence = sequence
            self.frame_hold = False
            finish("warmup" if self.model.pending is None else "tracking")
        except (ModelMismatch, np.linalg.LinAlgError) as exc:
            self.fault = True
            self.get_logger().error(f"LMS fault: {exc}")
            hold("model_error")

    def destroy_node(self):
        if self.camera is not None:
            self.camera.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    try:
        node = LandingNode()
        executor = MultiThreadedExecutor(num_threads=2)
        try:
            executor.add_node(node)
            executor.spin()
        finally:
            executor.shutdown()
            node.destroy_node()
    finally:
        rclpy.shutdown()

#!/usr/bin/env python3
"""Position-mode Offboard controller for one stationary ArUco landing pad."""
from collections import deque
from math import nan
from time import monotonic

import numpy as np
import rclpy
from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleCommand,
    VehicleLocalPosition, VehicleStatus,
)
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .basler_camera import BaslerWorker
from .fiducial import PadDetector


FRAME_AGE = 0.35       # seconds, including vision processing
POSE_SKEW = 0.12       # largest image-to-PX4 sample separation, seconds
STATUS_AGE = 1.5       # status is slower than the local pose streams
ALIGN_TIME = 0.5       # seconds of alignment on distinct frames
LAND_DWELL = 0.3       # additional seconds inside the height band before handoff
DOWN_CAMERA = [0., -1., 0., 1., 0., 0., 0., 0., 1.]


def topic(path, msg_type):
    version = getattr(msg_type, "MESSAGE_VERSION", 0)
    return f"/fmu/{path}_v{version}" if version else f"/fmu/{path}"


def body_to_ned(q):
    """PX4 Hamilton quaternion, ordered w, x, y, z."""
    norm = np.linalg.norm(q)
    if not 0.99 <= norm <= 1.01:
        return None
    w, x, y, z = np.asarray(q) / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def nearest(history, stamp):
    if history:
        t, value = min(history, key=lambda sample: abs(sample[0] - stamp))
        if abs(t - stamp) <= POSE_SKEW:
            return value
    return None


def gradient_step(error_xy, gain, limit):
    """Negative gradient of half squared horizontal distance, capped in metres."""
    step = gain * error_xy
    length = np.linalg.norm(step)
    return step * (limit / length) if length > limit else step


class FiducialLanding(Node):
    def __init__(self):
        super().__init__("px4_movement_node")

        def param(name, default):
            return self.declare_parameter(
                name, default, ParameterDescriptor(read_only=True)).value

        def positive(name, default):
            value = param(name, default)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            return value

        detector = PadDetector(
            (param("image_width_px", 0), param("image_height_px", 0)),
            param("camera_matrix", [0.] * 9), param("distortion_coefficients", [0.] * 5),
            param("marker_id", 0), param("marker_length_m", 0.),
            positive("max_reprojection_rms_px", 2.0))
        self.mount = np.array(param("camera_to_body", DOWN_CAMERA)).reshape(3, 3)
        self.offset = np.array(param("camera_offset_body_m", [0., 0., 0.])).reshape(3)
        if (not np.allclose(self.mount.T @ self.mount, np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(self.mount), 1., atol=1e-5)
                or not np.isfinite(self.offset).all()):
            raise ValueError("Supply a proper camera_to_body rotation and finite camera offset")
        self.target_alt = param("target_altitude", -2.)
        self.gain = positive("gradient_gain", 0.5)
        if not np.isfinite(self.target_alt) or self.target_alt > 0 or self.gain > 1:
            raise ValueError("target_altitude must be finite and <= 0; gradient_gain must be <= 1")
        self.xy_step = positive("max_horizontal_step_m", 0.25)
        self.down_step = positive("max_down_step_m", 0.12)
        self.align_radius = positive("align_radius_m", 0.12)
        self.handoff = positive("handoff_height_m", 0.55)

        self.camera = BaslerWorker(detector.translation, positive("camera_fps", 10.),
                                   positive("exposure_us", 50000.), self.get_logger())
        self.positions = deque(maxlen=128)
        self.attitudes = deque(maxlen=128)
        self.position_reset = self.attitude_reset = None
        self.status = None
        self.status_stamp = -np.inf
        self.acquisition_complete = False
        self.phase = "Waiting for telemetry"
        self.clear_guidance()

        self.mode_pub = self.create_publisher(
            OffboardControlMode, topic("in/offboard_control_mode", OffboardControlMode), 1)
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, topic("in/trajectory_setpoint", TrajectorySetpoint), 1)
        self.command_pub = self.create_publisher(
            VehicleCommand, topic("in/vehicle_command", VehicleCommand), 1)
        self.create_subscription(VehicleStatus, topic("out/vehicle_status", VehicleStatus),
                                 self.on_status, qos_profile_sensor_data)
        self.create_subscription(VehicleLocalPosition, topic("out/vehicle_local_position", VehicleLocalPosition),
                                 self.on_position, qos_profile_sensor_data)
        self.create_subscription(VehicleAttitude, topic("out/vehicle_attitude", VehicleAttitude),
                                 self.on_attitude, qos_profile_sensor_data)
        self.timer = self.create_timer(0.1, self.tick)
        self.camera.thread.start()

    def clear_guidance(self):
        self.setpoint = None
        self.last_frame = -np.inf
        self.accept_after = monotonic()
        self.aligned_since = None
        self.last_land_request = -np.inf

    def set_phase(self, phase):
        if phase != self.phase:
            self.get_logger().info(phase)
            self.phase = phase

    def sample_time(self, msg, max_age):
        # DDS maps PX4 publication times to ROS time. Use host monotonic time
        # for pairing with camera delivery and for subsequent freshness checks.
        age = (self.get_clock().now().nanoseconds // 1000 - msg.timestamp) / 1e6
        if -0.05 <= age <= max_age:
            return monotonic() - max(0., age)
        return None

    def on_status(self, msg):
        stamp = self.sample_time(msg, STATUS_AGE)
        if stamp is None or stamp <= self.status_stamp:
            return
        self.status, self.status_stamp = msg, stamp
        if msg.arming_state != VehicleStatus.ARMING_STATE_ARMED:
            self.acquisition_complete = False
        if (msg.arming_state != VehicleStatus.ARMING_STATE_ARMED
                or msg.nav_state != VehicleStatus.NAVIGATION_STATE_OFFBOARD):
            self.clear_guidance()

    def on_position(self, msg):
        stamp = self.sample_time(msg, FRAME_AGE)
        if stamp is None or (self.positions and stamp <= self.positions[-1][0]):
            return
        position = np.array([msg.x, msg.y, msg.z])
        reset = (msg.xy_reset_counter, msg.z_reset_counter)
        valid = msg.xy_valid and msg.z_valid and np.isfinite(position).all()
        if reset != self.position_reset or not valid:
            self.positions.clear()
            self.clear_guidance()
        self.position_reset = reset
        if valid:
            self.positions.append((stamp, position))

    def on_attitude(self, msg):
        stamp = self.sample_time(msg, FRAME_AGE)
        if stamp is None or (self.attitudes and stamp <= self.attitudes[-1][0]):
            return
        rotation = body_to_ned(msg.q)
        if msg.quat_reset_counter != self.attitude_reset or rotation is None:
            self.attitudes.clear()
            self.clear_guidance()
        self.attitude_reset = msg.quat_reset_counter
        if rotation is not None:
            self.attitudes.append((stamp, rotation))

    def hold(self, position, phase):
        if self.setpoint is None or self.phase != phase:
            self.setpoint = position.copy()
        self.aligned_since = None
        self.set_phase(phase)

    def guide(self, position, frame, now):
        if frame is None or now - frame[0] > FRAME_AGE or frame[0] < self.accept_after:
            self.hold(position, "Holding: waiting for a fresh image")
            return
        stamp, translation = frame
        if not self.acquisition_complete:
            if self.target_alt < 0 and position[2] > self.target_alt + 0.10:
                self.hold(position, "Climbing to acquisition altitude")
                self.setpoint[2] = self.target_alt
                return
            self.acquisition_complete = True

        capture_position = nearest(self.positions, stamp)
        rotation = nearest(self.attitudes, stamp)
        if translation is None or capture_position is None or rotation is None:
            self.hold(position, "Holding: waiting for the pad and a matched vehicle pose")
            return
        if stamp == self.last_frame:
            return
        if stamp - self.last_frame > FRAME_AGE:
            self.aligned_since = None
        self.last_frame = stamp
        pad_ned = capture_position + rotation @ (self.offset + self.mount @ translation)
        error = pad_ned - position
        if not np.isfinite(error).all() or error[2] <= 0:
            self.hold(position, "Holding: pad must be below the aircraft")
            return

        if np.linalg.norm(error[:2]) > self.align_radius:
            self.aligned_since = None
        elif self.aligned_since is None:
            self.aligned_since = stamp
        aligned = self.aligned_since is not None and stamp - self.aligned_since >= ALIGN_TIME
        if aligned and error[2] <= self.handoff + 0.05:
            if self.phase != "Holding for PX4 Land" or self.setpoint is None:
                self.setpoint = position.copy()
                self.low_since = stamp
            self.set_phase("Holding for PX4 Land")
            return (stamp - self.low_since >= LAND_DWELL
                    and now - self.last_land_request >= 1.0
                    and self.status_stamp > self.last_land_request)

        # During alignment latch z once. A lost lock cancels the preceding down step.
        if aligned:
            step_down = min(self.down_step, self.gain * (error[2] - self.handoff))
            z = position[2] + step_down
            self.set_phase("Descending over pad")
        else:
            z = self.setpoint[2] if self.phase == "Aligning" and self.setpoint is not None else position[2]
            self.set_phase("Aligning")
        self.setpoint = position.copy()
        self.setpoint[:2] += gradient_step(error[:2], self.gain, self.xy_step)
        self.setpoint[2] = z

    def tick(self):
        now = monotonic()
        if (now - self.status_stamp > STATUS_AGE or not self.positions
                or now - self.positions[-1][0] > FRAME_AGE or self.status.failsafe):
            self.clear_guidance()
            self.set_phase("Waiting for valid PX4 position and status")
            return
        frame = self.camera.latest()
        active = (self.status.arming_state == VehicleStatus.ARMING_STATE_ARMED
                  and self.status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)
        if not active and (frame is None or now - frame[0] > FRAME_AGE):
            self.set_phase("Waiting for camera")
            return
        timestamp = self.get_clock().now().nanoseconds // 1000
        mode = OffboardControlMode()
        mode.timestamp = timestamp
        mode.position = True
        self.mode_pub.publish(mode)
        if not active:
            self.set_phase("Ready for armed Offboard")
            return

        request_land = self.guide(self.positions[-1][1], frame, now)
        msg = TrajectorySetpoint()
        msg.timestamp = timestamp
        msg.position = self.setpoint.tolist()
        msg.velocity = [nan] * 3
        msg.acceleration = [nan] * 3
        msg.jerk = [nan] * 3
        msg.yaw = msg.yawspeed = nan
        self.trajectory_pub.publish(msg)
        if request_land:
            self.request_land()
            self.last_land_request = now

    def request_land(self):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = VehicleCommand.VEHICLE_CMD_NAV_LAND
        msg.param4 = msg.param5 = msg.param6 = msg.param7 = nan
        msg.target_system = self.status.system_id
        msg.target_component = self.status.component_id
        msg.source_system = self.status.system_id
        msg.source_component = 191  # MAV_COMP_ID_ONBOARD_COMPUTER
        msg.from_external = True
        self.command_pub.publish(msg)

    def destroy_node(self):
        self.camera.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = FiducialLanding()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

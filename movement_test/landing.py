"""ArUco-relative NLMS horizontal guidance and constant-rate NED descent."""
from collections import deque
from math import nan
from time import monotonic

import numpy as np
import rclpy
from px4_msgs.msg import (OffboardControlMode, TrajectorySetpoint, VehicleAttitude,
                          VehicleLandDetected, VehicleLocalPosition, VehicleStatus)
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .model import LandingModel, ModelMismatch
from .vision import PadCamera


def topic(path, message):
    version = getattr(message, "MESSAGE_VERSION", 0)
    return f"/fmu/{path}_v{version}" if version else f"/fmu/{path}"


def armed_offboard(status):
    return (status.arming_state == VehicleStatus.ARMING_STATE_ARMED
            and status.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD)


def pad_relative_position(translation, mount, lever, q):
    """Vehicle relative to fixed pad, NED metres. q rotates FRD into NED."""
    norm = np.linalg.norm(q)
    if not 0.99 <= norm <= 1.01:
        raise ValueError("Invalid attitude quaternion")
    w, x, y, z = np.asarray(q) / norm
    axis = np.array([x, y, z])
    body = lever + mount @ translation
    ned = body + 2 * np.cross(axis, np.cross(axis, body) + w * body)
    if not np.isfinite(ned).all() or ned[2] <= 0:
        raise ValueError("Pad must be below aircraft")
    return -ned[:2]


class LandingNode(Node):
    def __init__(self):
        self.camera = None
        super().__init__("lms_landing")

        def param(name, default):
            return self.declare_parameter(name, default, ParameterDescriptor(read_only=True)).value

        fps = param("camera_fps", 5.)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("camera_fps must be positive")
        self.period = 1 / fps
        values = param("initial_weights", [0.0] * 68)
        if len(values) != 68:
            raise ValueError("initial_weights must contain four consecutive rows of 17 values")
        weights = np.asarray(values).reshape(4, 17)
        self.model = LandingModel(weights, self.period, param("nlms_mu", 0.04))
        self.mount = np.array(param("camera_to_body", [0., -1., 0., 1., 0., 0., 0., 0., 1.])).reshape(3, 3)
        self.lever = np.array(param("camera_offset_body_m", [0., 0., 0.]))
        if (not np.allclose(self.mount.T @ self.mount, np.eye(3))
                or not np.isclose(np.linalg.det(self.mount), 1)
                or self.lever.shape != (3,) or not np.isfinite(self.lever).all()):
            raise ValueError("Invalid camera mounting transform")

        self.camera = PadCamera(param, fps, self.get_logger())
        self.mode = self.create_publisher(OffboardControlMode, topic("in/offboard_control_mode", OffboardControlMode), 1)
        self.trajectory = self.create_publisher(TrajectorySetpoint, topic("in/trajectory_setpoint", TrajectorySetpoint), 1)
        self.status = self.land = None
        self.velocities = deque(maxlen=128)
        self.attitudes = deque(maxlen=128)
        self.resets = {}
        self.seen = {}
        self.active = self.fault = False
        self.iteration = 0
        self.restart()
        for name, kind, callback in [
            ("/fmu/out/vehicle_status_v4", VehicleStatus, self.on_status),
            (topic("out/vehicle_land_detected", VehicleLandDetected), VehicleLandDetected, self.on_land),
            (topic("out/vehicle_local_position", VehicleLocalPosition), VehicleLocalPosition, self.on_velocity),
            (topic("out/vehicle_attitude", VehicleAttitude), VehicleAttitude, self.on_attitude),
        ]:
            self.create_subscription(kind, name, callback, qos_profile_sensor_data)
        self.create_timer(min(0.05, self.period / 4), self.tick)
        self.camera.worker.start()

    def restart(self):
        self.model.reset()
        self.accept_after = monotonic()
        self.last_frame = None
        self.command = [0., 0., 0.]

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
        stamp = self.timestamp(msg, 1.5)
        if stamp is not None:
            self.status = stamp, msg
            if not armed_offboard(msg) or msg.failsafe:
                self.active = self.fault = False
                self.restart()

    def on_land(self, msg):
        stamp = self.timestamp(msg, 2.)
        if stamp is not None:
            self.land = stamp, msg.landed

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
        if value is None or self.resets.get(key) != reset:
            history.clear()
            self.restart()
        self.resets[key] = reset
        if value is not None and (not history or stamp > history[-1][0]):
            history.append((stamp, value))

    def on_velocity(self, msg):
        velocity = np.array([msg.vx, msg.vy])
        valid = msg.v_xy_valid and msg.v_z_valid and np.isfinite(np.r_[velocity, msg.vz]).all()
        self.record(self.velocities, msg, (msg.vxy_reset_counter, msg.heading_reset_counter),
                    velocity if valid else None)

    def on_attitude(self, msg):
        q = np.asarray(msg.q, dtype=float)
        self.record(self.attitudes, msg, msg.quat_reset_counter,
                    q if 0.99 <= np.linalg.norm(q) <= 1.01 else None)

    def paired(self, history, stamp):
        if history:
            t, value = min(history, key=lambda item: abs(item[0] - stamp))
            if abs(t - stamp) <= min(0.1, self.period * 0.75):
                return value
        return None

    def send(self, xy, down):
        msg = TrajectorySetpoint()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.position = msg.acceleration = msg.jerk = [nan] * 3
        msg.velocity = [float(xy[0]), float(xy[1]), down]
        msg.yaw = msg.yawspeed = nan
        self.trajectory.publish(msg)
        self.command = list(msg.velocity)

    def hold(self):
        if self.last_frame is not None:
            self.restart()
        self.send([0., 0.], 0.)

    def tick(self):
        now = monotonic()
        self.iteration += 1
        frame = None

        def report(action, details=""):
            source = "" if frame is None else f" frame_s={frame[0]:.9f} age_ms={(now-frame[0])*1000:.1f}"
            self.get_logger().info(f"control tick={self.iteration} action={action}{source}{details}")

        if self.status is None or now - self.status[0] > 1.5:
            gate = "status_unavailable_or_stale"
        elif self.status[1].failsafe:
            gate = "failsafe"
        elif not self.velocities or now - self.velocities[-1][0] > 0.35:
            gate = "velocity_unavailable_or_stale"
        else:
            gate = None
        if gate:
            if self.active:
                self.restart()
                self.active = False
            report("idle", f" reason={gate}")
            return
        mode = OffboardControlMode()
        mode.timestamp = self.get_clock().now().nanoseconds // 1000
        mode.velocity = True
        self.mode.publish(mode)
        if not armed_offboard(self.status[1]):
            report("heartbeat_only", f" arming_state={self.status[1].arming_state}"
                   f" nav_state={self.status[1].nav_state}")
            return
        if not self.active:
            self.restart()
            self.active = True
        frame = self.camera.latest()
        def hold(reason):
            self.hold()
            report("hold", f" reason={reason} command_ned_mps={self.command}")

        if self.fault:
            return hold("model_fault")
        if self.land is None or now - self.land[0] > 2.:
            return hold("land_status_unavailable_or_stale")
        if self.land[1]:
            return hold("landed")
        if frame is None or frame[1] is None:
            return hold("no_valid_pose")
        if frame[0] < self.accept_after:
            return hold("frame_before_reset")
        if now - frame[0] > 1.5 * self.period:
            return hold("stale_frame")
        stamp, translation = frame
        if stamp == self.last_frame:
            self.send(self.command[:2], self.command[2])
            report("repeat", f" command_ned_mps={self.command}")
            return
        velocity = self.paired(self.velocities, stamp)
        attitude = self.paired(self.attitudes, stamp)
        if velocity is None or attitude is None:
            return hold("unpaired_velocity" if velocity is None else "unpaired_attitude")
        try:
            position = pad_relative_position(translation, self.mount, self.lever, attitude)
        except ValueError as exc:
            return hold(str(exc))
        try:
            self.model.step(stamp, position, velocity, self.send)
            self.last_frame = stamp
            details = (f" position_ne_m={position.tolist()} velocity_ne_mps={velocity.tolist()}"
                       f" command_ned_mps={self.command}")
            if self.model.pending is None:
                report("warmup", details)
            else:
                prediction = self.model.pending[1] * self.model.yscale
                report("update", details + f" predicted_delta_ne_m={prediction[:2].tolist()}"
                       f" predicted_velocity_ne_mps={prediction[2:].tolist()}")
        except (ModelMismatch, np.linalg.LinAlgError) as exc:
            self.fault = True
            self.get_logger().error(f"LMS disabled until Offboard exit: {exc}")
            hold("model_error")

    def destroy_node(self):
        if self.camera is not None:
            self.camera.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    try:
        node = LandingNode()
        try:
            rclpy.spin(node)
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()

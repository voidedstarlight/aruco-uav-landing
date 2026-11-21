"""Descend at constant NED velocity and request normal disarm at touchdown."""
from math import isfinite, nan

import rclpy
from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleLandDetected,
    VehicleLocalPosition, VehicleStatus,
)
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from .px4 import VEHICLE_STATUS_TOPIC, armed_offboard, topic

# PX4 timestamps and these intervals are in microseconds.
STATUS_AGE = 1_500_000
VELOCITY_AGE = 350_000
LAND_AGE = 1_500_000  # The land detector also publishes on a 1 s heartbeat.
DWELL = 500_000


class UnaidedLanding(Node):
    def __init__(self):
        super().__init__("unaided_landing")
        self.verified_connection = False

        desc = ParameterDescriptor(read_only=True)
        self.speed = self.declare_parameter("descent_rate_m_s", 0.30, desc).value
        self.threshold = self.declare_parameter("disarm_vz_threshold_m_s", 0.05, desc).value
        if not (isfinite(self.speed) and 0 < self.threshold < self.speed):
            raise ValueError("Require 0 < disarm_vz_threshold_m_s < finite descent_rate_m_s")

        self.status = self.position = self.land = None
        self.descent_start = self.low_since = self.last_request = None
        self.mode_pub = self.create_publisher(
            OffboardControlMode, topic("in/offboard_control_mode", OffboardControlMode), 1)
        self.trajectory_pub = self.create_publisher(
            TrajectorySetpoint, topic("in/trajectory_setpoint", TrajectorySetpoint), 1)
        self.command_pub = self.create_publisher(
            VehicleCommand, topic("in/vehicle_command", VehicleCommand), 1)
        for path, msg_type, callback in (
            (VEHICLE_STATUS_TOPIC, VehicleStatus, self.on_status),
            (topic("out/vehicle_local_position", VehicleLocalPosition), VehicleLocalPosition, self.on_position),
            (topic("out/vehicle_land_detected", VehicleLandDetected), VehicleLandDetected, self.on_land),
        ):
            self.create_subscription(msg_type, path, callback, qos_profile_sensor_data)
        self.create_timer(0.1, self.tick)

    def now_us(self):
        return self.get_clock().now().nanoseconds // 1000

    @staticmethod
    def fresh(msg, now, max_age):
        return msg is not None and -50_000 <= now - msg.timestamp <= max_age

    def newer(self, msg, previous, max_age):
        return (self.fresh(msg, self.now_us(), max_age)
                and (previous is None or msg.timestamp > previous.timestamp))

    def reset(self):
        self.descent_start = self.low_since = self.last_request = None

    def on_status(self, msg):
        if not self.verified_connection:
            self.verified_connection = True
            self.get_logger().info("connection verified")

        if self.newer(msg, self.status, STATUS_AGE):
            if (msg.failsafe or not armed_offboard(msg)
                    or not self.fresh(self.status, msg.timestamp, STATUS_AGE)):
                self.reset()
            self.status = msg

    def on_land(self, msg):
        if self.newer(msg, self.land, LAND_AGE):
            self.land = msg

    @staticmethod
    def valid_velocity(msg):
        return (msg.v_xy_valid and msg.v_z_valid
                and all(isfinite(v) for v in (msg.vx, msg.vy, msg.vz)))

    def on_position(self, msg):
        if not self.newer(msg, self.position, VELOCITY_AGE):
            return
        previous = self.position
        self.position = msg
        if (not self.valid_velocity(msg) or not self.fresh(previous, msg.timestamp, VELOCITY_AGE)
                or msg.vz_reset_counter != previous.vz_reset_counter):
            self.reset()
        if (self.descent_start is None or msg.timestamp <= self.descent_start
                or abs(msg.vz) > self.threshold):
            self.low_since = None
        elif self.low_since is None:
            self.low_since = msg.timestamp

    def tick(self):
        now = self.now_us()
        if (not self.fresh(self.status, now, STATUS_AGE) or self.status.failsafe
                or not self.fresh(self.position, now, VELOCITY_AGE)
                or not self.valid_velocity(self.position)):
            self.reset()
            return

        mode = OffboardControlMode()
        mode.timestamp = now
        mode.velocity = True
        self.mode_pub.publish(mode)
        if not armed_offboard(self.status):
            return

        sp = TrajectorySetpoint()
        sp.timestamp = now
        sp.position = sp.acceleration = sp.jerk = [nan] * 3
        sp.velocity = [0., 0., self.speed]
        sp.yaw = sp.yawspeed = nan
        self.trajectory_pub.publish(sp)
        if self.descent_start is None:
            self.descent_start = now
            self.get_logger().info("Starting constant-rate descent")

        if (self.low_since is not None and self.position.timestamp - self.low_since >= DWELL
                and self.fresh(self.land, now, LAND_AGE) and self.land.landed
                and self.land.timestamp > self.descent_start
                and (self.last_request is None or (now - self.last_request >= 1_000_000
                     and self.status.timestamp > self.last_request))):
            command = VehicleCommand()
            command.timestamp = now
            command.command = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
            command.param1 = 0.0
            command.target_system = command.source_system = self.status.system_id
            command.target_component = self.status.component_id
            command.source_component = 191  # MAV_COMP_ID_ONBOARD_COMPUTER
            command.from_external = True
            self.command_pub.publish(command)
            self.last_request = now
            self.get_logger().info("Touchdown confirmed, requesting disarm")


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = UnaidedLanding()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

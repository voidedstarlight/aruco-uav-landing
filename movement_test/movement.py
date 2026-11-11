#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, HistoryPolicy

from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus

import os

class PX4OffboardTakeoff(Node):
    def __init__(self):
        super().__init__("px4_movement_node")

        self.is_ready = False

        self.is_offboard_mode = False
        self.is_armed_state = False

        self.declare_parameter("target_altitude", -2.0)
        self.target_alt = self.get_parameter("target_altitude").get_parameter_value().double_value

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.offboard_control_mode_pub = self.create_publisher(
            OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
        self.trajectory_setpoint_pub = self.create_publisher(
            TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)

        # /vehicle_status_v4 is a unique identifier for the specific HEAD version of PX4
        # running on our hardware. Release versions appear to simply use /vehicle_status
        self.vehicle_status_sub = self.create_subscription(
            VehicleStatus, "/fmu/out/vehicle_status_v4", self.vehicle_status_callback, qos_profile)

        self.offboard_setpoint_counter = 0

        self.timer = self.create_timer(0.1, self.timer_callback)
        
        self.get_logger().info(f"PX4 Offboard Node initialized with target altitude: {-self.target_alt}m")

    def vehicle_status_callback(self, msg: VehicleStatus):
        if not self.is_ready:
            self.get_logger().info("Received vehicle status message, ready to send offboard signals")
            os.system("/home/console/movement_test_ws/src/movement_test/venv/bin/python /home/console/movement_test_ws/src/movement_test/scripts/pypylon_record.py 360 &")
            self.is_ready = True

        self.is_offboard_mode = msg.nav_state == VehicleStatus.NAVIGATION_STATE_OFFBOARD
        self.is_armed_state = msg.arming_state == VehicleStatus.ARMING_STATE_ARMED
        self.get_logger().info(f"-------- vehicle status: offboard {self.is_offboard_mode}, armed {self.is_armed_state}")

    def timer_callback(self):
        if not self.is_ready: return

        self.publish_offboard_control_mode()

        if not self.is_armed_state or not self.is_offboard_mode:
            self.get_logger().info("++++++++ publishing idle trajectory")
            self.publish_idle_trajectory_setpoint()
            return
    
        self.publish_trajectory_setpoint()

    def publish_offboard_control_mode(self):
        msg = OffboardControlMode()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = True
        msg.velocity = False
        msg.acceleration = False
        msg.attitude = False
        msg.body_rate = False
        self.offboard_control_mode_pub.publish(msg)

    def publish_idle_trajectory_setpoint(self):
        msg = TrajectorySetpoint()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        msg.position = [float("nan"), float("nan"), float("nan")]
        msg.velocity = [0, 0, 0]
        self.trajectory_setpoint_pub.publish(msg)

    def publish_trajectory_setpoint(self):
        self.get_logger().info("Publishing real setpoint")
        msg = TrajectorySetpoint()
        msg.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        
        msg.position = [0, 0, self.target_alt]
        
        self.trajectory_setpoint_pub.publish(msg)


def main():
    rclpy.init()
    node = PX4OffboardTakeoff()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Offboard Controller safely")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

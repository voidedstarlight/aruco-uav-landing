from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="movement_test", executable="unaided_landing", output="screen"),
    ])

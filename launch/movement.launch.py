import os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    package_name = "movement_test"

    return LaunchDescription([
        Node(
            package=package_name,
            executable="px4_movement_node",
            name="px4_movement",
            output='screen',
            emulate_tty=True,
            parameters=[
                {'target_altitude': -6.0},
            ]
        )
    ])

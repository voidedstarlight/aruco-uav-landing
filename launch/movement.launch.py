kimport os
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    package_name = "movemnt"

    return LaunchDescription([
        Node(
            package=package_name,
            executable="movement",
            name="px4_movement",
            output='screen',
            emulate_tty=True,
            parameters=[
                {'target_altitude': -2.0},
            ]
        )
    ])

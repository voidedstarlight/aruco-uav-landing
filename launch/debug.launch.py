from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = [FindPackageShare("movement_test"), "config"]
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution(config + ["landing.yaml"])),
        Node(package="movement_test", executable="debug_capture", output="screen",
             parameters=[LaunchConfiguration("params_file")]),
    ])

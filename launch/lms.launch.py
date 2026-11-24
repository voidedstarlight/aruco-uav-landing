from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = [FindPackageShare("aruco_uav_landing"), "config"]
    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=PathJoinSubstitution(config + ["landing.yaml"])),
        DeclareLaunchArgument("model_file", default_value=PathJoinSubstitution(config + ["lms.yaml"])),
        Node(package="aruco_uav_landing", executable="lms_landing", output="screen",
             parameters=[LaunchConfiguration("params_file"), LaunchConfiguration("model_file")]),
    ])

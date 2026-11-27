from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gimbal_mode', default_value='sweep'),
        Node(
            package='rm_vision_autoaim',
            executable='fps_monitor',
            name='s0_fps_monitor',
            output='screen',
        ),
        Node(
            package='rm_vision_autoaim',
            executable='manual_gimbal',
            name='s0_manual_gimbal',
            output='screen',
            parameters=[{'mode': LaunchConfiguration('gimbal_mode')}],
        ),
    ])

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_cfg = PathJoinSubstitution([
        FindPackageShare('rm_vision_autoaim'),
        'config',
        'autoaim.yaml',
    ])

    return LaunchDescription([
        DeclareLaunchArgument('params_file', default_value=default_cfg),
        DeclareLaunchArgument('target_color', default_value='blue'),
        DeclareLaunchArgument('detector_backend', default_value='traditional'),
        DeclareLaunchArgument('metrics_json_path', default_value='results/daedalus_live_metrics.json'),
        Node(
            package='rm_vision_autoaim',
            executable='autoaim_node',
            name='autoaim_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'target_color': LaunchConfiguration('target_color'),
                    'detector_backend': LaunchConfiguration('detector_backend'),
                    'metrics_json_path': LaunchConfiguration('metrics_json_path'),
                },
            ],
        ),
    ])

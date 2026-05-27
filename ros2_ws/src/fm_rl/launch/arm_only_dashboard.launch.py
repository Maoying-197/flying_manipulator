from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('host', default_value='127.0.0.1'),
        DeclareLaunchArgument('port', default_value='8766'),
        DeclareLaunchArgument(
            'metrics_dir',
            default_value='/home/chris/project/flying_manipulator/logs/ppo_arm_only_grasp',
        ),
        DeclareLaunchArgument(
            'dashboard_dir',
            default_value='/home/chris/project/flying_manipulator/logs/arm_only_dashboard',
        ),
        DeclareLaunchArgument('home_world_x', default_value='-0.35'),
        DeclareLaunchArgument('home_world_y', default_value='0.0'),
        DeclareLaunchArgument('home_world_z', default_value='0.435'),
        DeclareLaunchArgument('target_x', default_value='-0.35'),
        DeclareLaunchArgument('target_y', default_value='0.0'),
        DeclareLaunchArgument('target_z', default_value='0.035'),
        DeclareLaunchArgument('hover_above_target_m', default_value='0.215'),
        Node(
            package='fm_rl',
            executable='project_dashboard',
            output='screen',
            parameters=[{
                'host': LaunchConfiguration('host'),
                'port': ParameterValue(LaunchConfiguration('port'), value_type=int),
                'metrics_dir': LaunchConfiguration('metrics_dir'),
                'dashboard_dir': LaunchConfiguration('dashboard_dir'),
                'home_world_x': ParameterValue(LaunchConfiguration('home_world_x'), value_type=float),
                'home_world_y': ParameterValue(LaunchConfiguration('home_world_y'), value_type=float),
                'home_world_z': ParameterValue(LaunchConfiguration('home_world_z'), value_type=float),
                'target_x': ParameterValue(LaunchConfiguration('target_x'), value_type=float),
                'target_y': ParameterValue(LaunchConfiguration('target_y'), value_type=float),
                'target_z': ParameterValue(LaunchConfiguration('target_z'), value_type=float),
                'hover_above_target_m': ParameterValue(
                    LaunchConfiguration('hover_above_target_m'),
                    value_type=float,
                ),
            }],
        ),
    ])

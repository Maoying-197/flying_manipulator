from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target_x', default_value='-0.35'),
        DeclareLaunchArgument('target_y', default_value='0.0'),
        DeclareLaunchArgument('target_z', default_value='0.035'),
        DeclareLaunchArgument('home_world_x', default_value='1.20'),
        DeclareLaunchArgument('home_world_y', default_value='-0.80'),
        DeclareLaunchArgument('home_world_z', default_value='0.0'),
        DeclareLaunchArgument('transit_above_target_m', default_value='1.00'),
        DeclareLaunchArgument('transit_settle_sec', default_value='8.0'),
        DeclareLaunchArgument('hover_above_target_m', default_value='0.20'),
        DeclareLaunchArgument('force_arm_in_sim', default_value='true'),
        Node(
            package='fm_task_manager',
            executable='hover_arm_task',
            parameters=[{
                'target_x': ParameterValue(LaunchConfiguration('target_x'), value_type=float),
                'target_y': ParameterValue(LaunchConfiguration('target_y'), value_type=float),
                'target_z': ParameterValue(LaunchConfiguration('target_z'), value_type=float),
                'home_world_x': ParameterValue(LaunchConfiguration('home_world_x'), value_type=float),
                'home_world_y': ParameterValue(LaunchConfiguration('home_world_y'), value_type=float),
                'home_world_z': ParameterValue(LaunchConfiguration('home_world_z'), value_type=float),
                'transit_above_target_m': ParameterValue(
                    LaunchConfiguration('transit_above_target_m'),
                    value_type=float,
                ),
                'transit_settle_sec': ParameterValue(
                    LaunchConfiguration('transit_settle_sec'),
                    value_type=float,
                ),
                'hover_above_target_m': ParameterValue(
                    LaunchConfiguration('hover_above_target_m'),
                    value_type=float,
                ),
                'force_arm_in_sim': ParameterValue(
                    LaunchConfiguration('force_arm_in_sim'),
                    value_type=bool,
                ),
            }],
            output='screen',
        ),
    ])

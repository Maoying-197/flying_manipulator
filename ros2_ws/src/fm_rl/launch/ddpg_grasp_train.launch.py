from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('episodes', default_value='300'),
        DeclareLaunchArgument('target_x_min', default_value='-0.35'),
        DeclareLaunchArgument('target_x_max', default_value='-0.35'),
        DeclareLaunchArgument('target_z', default_value='0.035'),
        DeclareLaunchArgument('hover_above_target_m', default_value='0.20'),
        DeclareLaunchArgument('wait_for_hover_stable', default_value='true'),
        DeclareLaunchArgument('reward_success_bonus', default_value='50.0'),
        DeclareLaunchArgument('reward_no_motion_penalty', default_value='0.35'),
        DeclareLaunchArgument('safety_xy_limit_m', default_value='0.35'),
        DeclareLaunchArgument('safety_z_limit_m', default_value='0.30'),
        DeclareLaunchArgument('safety_speed_limit_mps', default_value='0.80'),
        DeclareLaunchArgument('safety_ignore_px4_failsafe', default_value='true'),
        DeclareLaunchArgument('safety_require_armed', default_value='true'),
        DeclareLaunchArgument('pre_training_unfold_enabled', default_value='true'),
        Node(
            package='fm_rl',
            executable='ddpg_grasp_train',
            parameters=[{
                'episodes': ParameterValue(LaunchConfiguration('episodes'), value_type=int),
                'target_x_min': ParameterValue(LaunchConfiguration('target_x_min'), value_type=float),
                'target_x_max': ParameterValue(LaunchConfiguration('target_x_max'), value_type=float),
                'target_z': ParameterValue(LaunchConfiguration('target_z'), value_type=float),
                'hover_above_target_m': ParameterValue(
                    LaunchConfiguration('hover_above_target_m'),
                    value_type=float,
                ),
                'wait_for_hover_stable': ParameterValue(
                    LaunchConfiguration('wait_for_hover_stable'),
                    value_type=bool,
                ),
                'reward_success_bonus': ParameterValue(
                    LaunchConfiguration('reward_success_bonus'),
                    value_type=float,
                ),
                'reward_no_motion_penalty': ParameterValue(
                    LaunchConfiguration('reward_no_motion_penalty'),
                    value_type=float,
                ),
                'safety_xy_limit_m': ParameterValue(
                    LaunchConfiguration('safety_xy_limit_m'),
                    value_type=float,
                ),
                'safety_z_limit_m': ParameterValue(
                    LaunchConfiguration('safety_z_limit_m'),
                    value_type=float,
                ),
                'safety_speed_limit_mps': ParameterValue(
                    LaunchConfiguration('safety_speed_limit_mps'),
                    value_type=float,
                ),
                'safety_ignore_px4_failsafe': ParameterValue(
                    LaunchConfiguration('safety_ignore_px4_failsafe'),
                    value_type=bool,
                ),
                'safety_require_armed': ParameterValue(
                    LaunchConfiguration('safety_require_armed'),
                    value_type=bool,
                ),
                'pre_training_unfold_enabled': ParameterValue(
                    LaunchConfiguration('pre_training_unfold_enabled'),
                    value_type=bool,
                ),
                'pre_training_unfold_deg': [0.0, -20.0, 45.0, -20.0],
                'pre_training_unfold_duration_sec': 0.60,
            }],
            output='screen',
        ),
    ])

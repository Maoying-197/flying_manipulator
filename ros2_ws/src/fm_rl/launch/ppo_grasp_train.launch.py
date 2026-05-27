from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('episodes', default_value='300'),
        DeclareLaunchArgument('max_steps', default_value='40'),
        DeclareLaunchArgument('target_x_min', default_value='-0.35'),
        DeclareLaunchArgument('target_x_max', default_value='-0.35'),
        DeclareLaunchArgument('target_z', default_value='0.035'),
        DeclareLaunchArgument('hover_above_target_m', default_value='0.20'),
        DeclareLaunchArgument('wait_for_hover_stable', default_value='true'),
        DeclareLaunchArgument('reward_success_bonus', default_value='100.0'),
        DeclareLaunchArgument('reward_no_motion_penalty', default_value='0.60'),
        DeclareLaunchArgument('ppo_epochs', default_value='8'),
        DeclareLaunchArgument('ppo_rollout_episodes', default_value='8'),
        DeclareLaunchArgument('ppo_lr', default_value='0.0002'),
        DeclareLaunchArgument('ppo_entropy_coef', default_value='0.006'),
        DeclareLaunchArgument('ppo_initial_std', default_value='0.35'),
        DeclareLaunchArgument('ppo_min_std', default_value='0.06'),
        DeclareLaunchArgument('ppo_max_std', default_value='0.55'),
        DeclareLaunchArgument('safety_xy_limit_m', default_value='0.35'),
        DeclareLaunchArgument('safety_z_limit_m', default_value='0.30'),
        DeclareLaunchArgument('safety_speed_limit_mps', default_value='0.80'),
        DeclareLaunchArgument('safety_ignore_px4_failsafe', default_value='true'),
        DeclareLaunchArgument('safety_require_armed', default_value='true'),
        DeclareLaunchArgument('pre_training_unfold_enabled', default_value='true'),
        Node(
            package='fm_rl',
            executable='ppo_grasp_train',
            parameters=[{
                'episodes': ParameterValue(LaunchConfiguration('episodes'), value_type=int),
                'max_steps': ParameterValue(LaunchConfiguration('max_steps'), value_type=int),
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
                'ppo_epochs': ParameterValue(LaunchConfiguration('ppo_epochs'), value_type=int),
                'ppo_rollout_episodes': ParameterValue(
                    LaunchConfiguration('ppo_rollout_episodes'),
                    value_type=int,
                ),
                'ppo_lr': ParameterValue(LaunchConfiguration('ppo_lr'), value_type=float),
                'ppo_entropy_coef': ParameterValue(
                    LaunchConfiguration('ppo_entropy_coef'),
                    value_type=float,
                ),
                'ppo_initial_std': ParameterValue(
                    LaunchConfiguration('ppo_initial_std'),
                    value_type=float,
                ),
                'ppo_min_std': ParameterValue(
                    LaunchConfiguration('ppo_min_std'),
                    value_type=float,
                ),
                'ppo_max_std': ParameterValue(
                    LaunchConfiguration('ppo_max_std'),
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
                'action_delta_rad': 0.14,
                'move_duration_sec': 0.06,
                'pre_training_unfold_deg': [0.0, -20.0, 45.0, -20.0],
                'pre_training_unfold_duration_sec': 0.60,
                'near_close_probe_probability': 0.55,
                'reward_progress_weight': 7.0,
                'reward_distance_weight': 0.35,
                'reward_xy_distance_weight': 1.2,
                'reward_z_distance_weight': 0.8,
                'reward_action_weight': 0.004,
                'reward_near_no_close_penalty': 0.5,
                'reward_far_close_penalty': 2.0,
                'reward_joint_progress_weight': 2.2,
                'reward_finger_enclosure_bonus': 1.8,
                'reward_close_enclosed_bonus': 4.0,
                'success_threshold_m': 0.075,
                'near_threshold_m': 0.18,
                'grasp_stable_steps_required': 3,
                'grasp_follow_motion_m': 0.015,
                'random_start_min_deg': [-35.0, -50.0, -5.0, -55.0],
                'random_start_max_deg': [35.0, 15.0, 75.0, 55.0],
            }],
            output='screen',
        ),
    ])

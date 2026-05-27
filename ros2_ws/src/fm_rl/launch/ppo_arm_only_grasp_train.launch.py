from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('episodes', default_value='500'),
        DeclareLaunchArgument('max_steps', default_value='50'),
        DeclareLaunchArgument('fixed_base_world_x', default_value='-0.35'),
        DeclareLaunchArgument('fixed_base_world_y', default_value='0.0'),
        DeclareLaunchArgument('fixed_base_world_z', default_value='0.435'),
        DeclareLaunchArgument('target_x_min', default_value='-0.35'),
        DeclareLaunchArgument('target_x_max', default_value='-0.35'),
        DeclareLaunchArgument('target_z', default_value='0.035'),
        DeclareLaunchArgument('reward_success_bonus', default_value='120.0'),
        DeclareLaunchArgument('ppo_epochs', default_value='10'),
        DeclareLaunchArgument('ppo_rollout_episodes', default_value='10'),
        DeclareLaunchArgument('ppo_lr', default_value='0.00025'),
        DeclareLaunchArgument('ppo_entropy_coef', default_value='0.008'),
        DeclareLaunchArgument('ppo_initial_std', default_value='0.42'),
        DeclareLaunchArgument('ppo_min_std', default_value='0.08'),
        DeclareLaunchArgument('ppo_max_std', default_value='0.65'),
        Node(
            package='fm_rl',
            executable='ppo_grasp_train',
            parameters=[{
                'episodes': ParameterValue(LaunchConfiguration('episodes'), value_type=int),
                'max_steps': ParameterValue(LaunchConfiguration('max_steps'), value_type=int),
                'fixed_base_training': True,
                'fixed_base_world_x': ParameterValue(
                    LaunchConfiguration('fixed_base_world_x'),
                    value_type=float,
                ),
                'fixed_base_world_y': ParameterValue(
                    LaunchConfiguration('fixed_base_world_y'),
                    value_type=float,
                ),
                'fixed_base_world_z': ParameterValue(
                    LaunchConfiguration('fixed_base_world_z'),
                    value_type=float,
                ),
                'target_x_min': ParameterValue(LaunchConfiguration('target_x_min'), value_type=float),
                'target_x_max': ParameterValue(LaunchConfiguration('target_x_max'), value_type=float),
                'target_y': 0.0,
                'target_z': ParameterValue(LaunchConfiguration('target_z'), value_type=float),
                'reset_target_each_episode': True,
                'wait_for_hover_stable': False,
                'safety_recovery_enabled': False,
                'reward_success_bonus': ParameterValue(
                    LaunchConfiguration('reward_success_bonus'),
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
                'ppo_min_std': ParameterValue(LaunchConfiguration('ppo_min_std'), value_type=float),
                'ppo_max_std': ParameterValue(LaunchConfiguration('ppo_max_std'), value_type=float),
                'imitation_enabled': True,
                'imitation_reference_file': (
                    '/home/chris/project/flying_manipulator/logs/'
                    'ppo_arm_only_grasp_success_refs/success_references.jsonl'
                ),
                'imitation_max_samples': 5000,
                'imitation_batch_size': 96,
                'imitation_coef': 0.16,
                'action_delta_rad': 0.22,
                'move_duration_sec': 0.08,
                'random_start_duration_sec': 0.80,
                'near_close_probe_probability': 0.65,
                'reward_progress_weight': 7.5,
                'reward_joint_progress_weight': 2.8,
                'reward_distance_weight': 0.30,
                'reward_xy_distance_weight': 1.0,
                'reward_z_distance_weight': 1.0,
                'reward_action_weight': 0.003,
                'reward_no_motion_penalty': 0.70,
                'reward_near_no_close_penalty': 0.7,
                'reward_far_close_penalty': 2.5,
                'reward_finger_enclosure_bonus': 2.5,
                'reward_close_enclosed_bonus': 5.0,
                'success_threshold_m': 0.075,
                'near_threshold_m': 0.20,
                'grasp_stable_steps_required': 3,
                'grasp_follow_motion_m': 0.010,
                'gazebo_follow_on_logical_grasp': True,
                'gazebo_follow_update_period_steps': 1,
                'random_start_min_deg': [-170.0, -80.0, -120.0, 40.0],
                'random_start_max_deg': [170.0, 40.0, 100.0, 140.0],
                'checkpoint_dir': '/home/chris/project/flying_manipulator/models/ppo_arm_only_grasp',
                'metrics_dir': '/home/chris/project/flying_manipulator/logs/ppo_arm_only_grasp',
                'success_reference_dir': (
                    '/home/chris/project/flying_manipulator/logs/'
                    'ppo_arm_only_grasp_success_refs'
                ),
            }],
            output='screen',
        ),
    ])

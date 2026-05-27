from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('initial_x_m', default_value='0.0'),
        DeclareLaunchArgument('initial_y_m', default_value='0.0'),
        DeclareLaunchArgument('initial_z_m', default_value='-0.65'),
        DeclareLaunchArgument('flight_step_m', default_value='0.10'),
        DeclareLaunchArgument('arm_step_deg', default_value='5.0'),
        DeclareLaunchArgument('force_arm_in_sim', default_value='true'),
        Node(
            package='fm_task_manager',
            executable='manual_flight_arm_teleop',
            parameters=[{
                'initial_x_m': ParameterValue(LaunchConfiguration('initial_x_m'), value_type=float),
                'initial_y_m': ParameterValue(LaunchConfiguration('initial_y_m'), value_type=float),
                'initial_z_m': ParameterValue(LaunchConfiguration('initial_z_m'), value_type=float),
                'flight_step_m': ParameterValue(LaunchConfiguration('flight_step_m'), value_type=float),
                'arm_step_deg': ParameterValue(LaunchConfiguration('arm_step_deg'), value_type=float),
                'force_arm_in_sim': ParameterValue(
                    LaunchConfiguration('force_arm_in_sim'),
                    value_type=bool,
                ),
            }],
            output='screen',
            emulate_tty=True,
        ),
    ])

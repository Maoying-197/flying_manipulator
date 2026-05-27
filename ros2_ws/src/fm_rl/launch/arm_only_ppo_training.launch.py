from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    arm_control_launch = PathJoinSubstitution([
        FindPackageShare('fm_arm_control'),
        'launch',
        'arm_control.launch.py',
    ])
    arm_only_model = PathJoinSubstitution([
        FindPackageShare('fm_description'),
        'urdf',
        'arm_only_fixed.urdf.xacro',
    ])
    ppo_launch = PathJoinSubstitution([
        FindPackageShare('fm_rl'),
        'launch',
        'ppo_arm_only_grasp_train.launch.py',
    ])

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arm_control_launch),
            launch_arguments={'model': arm_only_model}.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(ppo_launch),
        ),
    ])

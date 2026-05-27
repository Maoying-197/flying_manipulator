from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    model_name = LaunchConfiguration('model_name')
    model_spawn_z = LaunchConfiguration('model_spawn_z')
    arm_mount_z = LaunchConfiguration('arm_mount_z')
    model = LaunchConfiguration('model')

    arm_control_launch = PathJoinSubstitution([
        FindPackageShare('fm_arm_control'),
        'launch',
        'arm_control.launch.py',
    ])

    return LaunchDescription([
        DeclareLaunchArgument(
            'model_name',
            default_value='x500_arm_0',
            description='Gazebo model instance that owns the arm joints.',
        ),
        DeclareLaunchArgument(
            'model',
            default_value=PathJoinSubstitution([
                FindPackageShare('fm_description'),
                'urdf',
                'flying_manipulator.urdf.xacro',
            ]),
            description='URDF/xacro model used by ros2_control.',
        ),
        DeclareLaunchArgument(
            'model_spawn_z',
            default_value='0.24',
            description='Approximate base_link world z used by the logical grasp gate.',
        ),
        DeclareLaunchArgument(
            'arm_mount_z',
            default_value='-0.08',
            description='Arm mount z relative to base_link.',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arm_control_launch),
            launch_arguments={'model': model}.items(),
        ),
        Node(
            package='fm_gz_bridge',
            executable='joint_state_to_gz',
            parameters=[{
                'model_name': model_name,
                'model_spawn_z': ParameterValue(model_spawn_z, value_type=float),
                'arm_mount_z': ParameterValue(arm_mount_z, value_type=float),
            }],
            output='screen',
        ),
    ])

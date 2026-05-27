from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    model = LaunchConfiguration('model')
    use_gui = LaunchConfiguration('use_gui')

    robot_description = {
        'robot_description': Command([
            FindExecutable(name='xacro'),
            ' ',
            model,
        ])
    }

    return LaunchDescription([
        DeclareLaunchArgument(
            'model',
            default_value=PathJoinSubstitution([
                FindPackageShare('fm_description'),
                'urdf',
                'flying_manipulator.urdf.xacro',
            ]),
        ),
        DeclareLaunchArgument('use_gui', default_value='true'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[robot_description],
            output='screen',
        ),
        Node(
            package='joint_state_publisher_gui',
            executable='joint_state_publisher_gui',
            condition=None,
            parameters=[{'use_gui': use_gui}],
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', PathJoinSubstitution([
                FindPackageShare('fm_description'),
                'rviz',
                'display_arm.rviz',
            ])],
            output='screen',
        ),
    ])

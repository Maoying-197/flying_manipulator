from launch import LaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    params = PathJoinSubstitution([
        FindPackageShare('fm_task_manager'),
        'config',
        'task_params.yaml',
    ])

    return LaunchDescription([
        Node(
            package='fm_task_manager',
            executable='fast_mvp_task',
            parameters=[params],
            output='screen',
        ),
    ])

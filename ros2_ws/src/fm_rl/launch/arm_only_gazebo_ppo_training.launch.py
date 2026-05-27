from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


PX4_GZ_ROOT = '/home/chris/project/flying_manipulator/px4_ws/PX4-Autopilot/Tools/simulation/gz'


def generate_launch_description():
    arm_gz_control_launch = PathJoinSubstitution([
        FindPackageShare('fm_gz_bridge'),
        'launch',
        'arm_gz_control.launch.py',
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

    world = f'{PX4_GZ_ROOT}/worlds/default.sdf'
    model_sdf = f'{PX4_GZ_ROOT}/models/fm_arm_only_fixed/model.sdf'

    return LaunchDescription([
        SetEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            f'{PX4_GZ_ROOT}/models',
        ),
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', world],
            output='screen',
        ),
        ExecuteProcess(
            cmd=[
                'bash',
                '-lc',
                (
                    'sleep 2; '
                    'gz service -s /world/default/remove '
                    '--reqtype gz.msgs.Entity '
                    '--reptype gz.msgs.Boolean '
                    '--timeout 1000 '
                    '--req \'name: "fm_arm_only_fixed", type: MODEL\'; '
                    'sleep 0.5; '
                    'gz service -s /world/default/create '
                    '--reqtype gz.msgs.EntityFactory '
                    '--reptype gz.msgs.Boolean '
                    '--timeout 3000 '
                    f'--req \'sdf_filename: "{model_sdf}" '
                    'name: "fm_arm_only_fixed"\''
                ),
            ],
            output='screen',
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arm_gz_control_launch),
            launch_arguments={
                'model': arm_only_model,
                'model_name': 'fm_arm_only_fixed',
                'model_spawn_z': '0.435',
                'arm_mount_z': '-0.08',
            }.items(),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(ppo_launch),
        ),
    ])

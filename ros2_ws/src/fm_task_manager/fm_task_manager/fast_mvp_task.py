import sys
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from fm_arm_control.presets import JOINT_NAMES, load_presets, pose_to_radians


class FastMvpTask(Node):
    def __init__(self):
        super().__init__('fast_mvp_task')
        default_preset_file = (
            get_package_share_directory('fm_arm_control')
            + '/config/arm_preset_poses.yaml'
        )
        default_taught_preset_file = (
            str(Path.home())
            + '/project/flying_manipulator/ros2_ws/src/fm_arm_control/config/taught_grasp_sequence.yaml'
        )
        self.declare_parameter('preset_file', default_preset_file)
        self.declare_parameter('prefer_taught_preset_file', True)
        self.declare_parameter('taught_preset_file', default_taught_preset_file)
        self.declare_parameter('arm_sequence', [
            'stowed_pose',
            'deploy_pose',
            'pre_grasp_pose',
            'grasp_pose',
            'retract_pose',
        ])
        self.declare_parameter('simulated_pick', True)
        self.declare_parameter('target_name', 'target_box')
        self.declare_parameter('target_position_m', [-0.35, 0.0, 0.035])
        self.declare_parameter('grasp_distance_threshold_m', 0.08)
        self.declare_parameter('gazebo_attach_enabled', True)
        self.declare_parameter('gazebo_attach_topic', '/target_box/attach')
        self.declare_parameter('gazebo_detach_topic', '/target_box/detach')
        self.declare_parameter('gripper_command_topic', '/fm_gripper/command')
        self.declare_parameter('attach_after_pose', 'grasp_pose')
        self.declare_parameter('arm_controller_action', '/arm_controller/follow_joint_trajectory')
        self._client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('arm_controller_action').value,
        )
        self._gripper_pub = self.create_publisher(
            String,
            self.get_parameter('gripper_command_topic').value,
            10,
        )

    def _preset_file(self):
        taught_file = Path(self.get_parameter('taught_preset_file').value).expanduser()
        if self.get_parameter('prefer_taught_preset_file').value and taught_file.exists():
            self.get_logger().info(f'MVP task: using taught preset file {taught_file}')
            return str(taught_file)

        preset_file = self.get_parameter('preset_file').value
        self.get_logger().info(f'MVP task: using default preset file {preset_file}')
        return preset_file

    def _build_pose_goal(self, pose_name, presets):
        if pose_name not in presets:
            raise RuntimeError(f'Unknown pose "{pose_name}". Available: {", ".join(presets)}')

        pose = presets[pose_name]
        point = JointTrajectoryPoint()
        point.positions = pose_to_radians(pose)
        duration = float(pose.get('duration_sec', 2.0))
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]
        return goal

    def _build_arm_goal(self):
        presets = load_presets(self._preset_file())
        elapsed = 0.0
        points = []
        for name in list(self.get_parameter('arm_sequence').value):
            if name not in presets:
                raise RuntimeError(f'Unknown pose "{name}". Available: {", ".join(presets)}')
            pose = presets[name]
            elapsed += float(pose.get('duration_sec', 2.0))
            point = JointTrajectoryPoint()
            point.positions = pose_to_radians(pose)
            point.time_from_start.sec = int(elapsed)
            point.time_from_start.nanosec = int((elapsed - int(elapsed)) * 1e9)
            points.append(point)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = points
        return goal

    def _publish_gripper_command(self, command):
        msg = String()
        msg.data = command
        self._gripper_pub.publish(msg)
        self.get_logger().info(
            f'MVP task: published gripper command {command} on '
            f'{self.get_parameter("gripper_command_topic").value}'
        )

    def _send_pose_and_wait(self, pose_name, presets):
        self.get_logger().info(f'MVP task: sending arm pose {pose_name}')
        future = self._client.send_goal_async(self._build_pose_goal(pose_name, presets))
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            raise RuntimeError(f'Arm pose "{pose_name}" was rejected')

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info(f'MVP task: arm pose {pose_name} complete')

    def _apply_gripper(self, pose_name, pose, current_state):
        desired_state = str(pose.get('gripper', current_state)).lower()
        if desired_state not in ('open', 'close'):
            self.get_logger().warn(
                f'MVP task: unsupported gripper state "{desired_state}" in {pose_name}'
            )
            return current_state

        if desired_state == current_state:
            return current_state

        if desired_state == 'open':
            self._publish_gripper_command('open')
        else:
            self._publish_gripper_command('close')

        self.get_logger().info(f'MVP task: gripper {desired_state} at {pose_name}')
        return desired_state

    def run(self):
        self.get_logger().info('MVP task: waiting for arm controller')
        self._client.wait_for_server()
        self.get_logger().info('MVP task: sending preset arm sequence')

        gazebo_attach_enabled = self.get_parameter('gazebo_attach_enabled').value
        if gazebo_attach_enabled:
            self._publish_gripper_command('open')

        presets = load_presets(self._preset_file())
        gripper_state = 'open'
        for pose_name in list(self.get_parameter('arm_sequence').value):
            self._send_pose_and_wait(pose_name, presets)
            if gazebo_attach_enabled:
                pose = presets.get(pose_name, {})
                gripper_state = self._apply_gripper(pose_name, pose, gripper_state)

        if self.get_parameter('simulated_pick').value:
            threshold = self.get_parameter('grasp_distance_threshold_m').value
            target_name = self.get_parameter('target_name').value
            target_position = list(self.get_parameter('target_position_m').value)
            self.get_logger().info(
                f'MVP task: logical grasp check enabled, threshold={threshold:.3f} m'
            )
            self.get_logger().info(
                'MVP task: target %s at [%.3f, %.3f, %.3f] m'
                % (target_name, target_position[0], target_position[1], target_position[2])
            )
            if gazebo_attach_enabled:
                self.get_logger().info(
                    'MVP task: contact-gated grasp is enforced by fm_gz_bridge; '
                    'check GRASP_ACCEPTED or GRASP_DENIED in the bridge log'
                )
        self.get_logger().info('MVP task: sequence complete')


def main(args=None):
    rclpy.init(args=args)
    node = FastMvpTask()
    try:
        node.run()
    except Exception as exc:
        node.get_logger().error(str(exc))
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()

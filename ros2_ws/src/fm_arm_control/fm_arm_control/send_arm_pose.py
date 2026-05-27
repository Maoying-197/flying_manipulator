import sys

import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectoryPoint

from .presets import JOINT_NAMES, load_presets, pose_to_radians


class ArmPoseSender(Node):
    def __init__(self):
        super().__init__('send_arm_pose')
        default_config = (
            get_package_share_directory('fm_arm_control')
            + '/config/arm_preset_poses.yaml'
        )
        self.declare_parameter('preset_file', default_config)
        self.declare_parameter('pose_name', 'stowed_pose')
        self.declare_parameter('controller_action', '/arm_controller/follow_joint_trajectory')
        self._client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('controller_action').value,
        )

    def send(self):
        preset_file = self.get_parameter('preset_file').value
        pose_name = self.get_parameter('pose_name').value
        presets = load_presets(preset_file)
        if pose_name not in presets:
            raise RuntimeError(f'Unknown pose "{pose_name}". Available: {", ".join(presets)}')

        pose = presets[pose_name]
        point = JointTrajectoryPoint()
        point.positions = pose_to_radians(pose)
        point.time_from_start.sec = int(float(pose.get('duration_sec', 2.0)))

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]

        self.get_logger().info(f'Waiting for {self._client._action_name}')
        self._client.wait_for_server()
        self.get_logger().info(f'Sending arm pose: {pose_name}')
        return self._client.send_goal_async(goal)


def main(args=None):
    rclpy.init(args=args)
    node = ArmPoseSender()
    try:
        future = node.send()
        rclpy.spin_until_future_complete(node, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            node.get_logger().error('Arm pose goal was rejected')
            sys.exit(1)
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future)
        node.get_logger().info('Arm pose goal finished')
    finally:
        node.destroy_node()
        rclpy.shutdown()

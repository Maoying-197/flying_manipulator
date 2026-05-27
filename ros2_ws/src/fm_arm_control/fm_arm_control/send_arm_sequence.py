import sys

import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectoryPoint

from .presets import JOINT_NAMES, load_presets, pose_to_radians


DEFAULT_SEQUENCE = [
    'stowed_pose',
    'deploy_pose',
    'pre_grasp_pose',
    'grasp_pose',
    'retract_pose',
]


class ArmSequenceSender(Node):
    def __init__(self):
        super().__init__('send_arm_sequence')
        default_config = (
            get_package_share_directory('fm_arm_control')
            + '/config/arm_preset_poses.yaml'
        )
        self.declare_parameter('preset_file', default_config)
        self.declare_parameter('sequence', DEFAULT_SEQUENCE)
        self.declare_parameter('controller_action', '/arm_controller/follow_joint_trajectory')
        self._client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('controller_action').value,
        )

    def build_goal(self):
        presets = load_presets(self.get_parameter('preset_file').value)
        sequence = list(self.get_parameter('sequence').value)
        elapsed = 0.0
        points = []

        for name in sequence:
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

    def send(self):
        goal = self.build_goal()
        self.get_logger().info(f'Waiting for {self._client._action_name}')
        self._client.wait_for_server()
        self.get_logger().info(f'Sending {len(goal.trajectory.points)} arm preset points')
        return self._client.send_goal_async(goal)


def main(args=None):
    rclpy.init(args=args)
    node = ArmSequenceSender()
    try:
        future = node.send()
        rclpy.spin_until_future_complete(node, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            node.get_logger().error('Arm sequence goal was rejected')
            sys.exit(1)
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future)
        node.get_logger().info('Arm sequence goal finished')
    finally:
        node.destroy_node()
        rclpy.shutdown()

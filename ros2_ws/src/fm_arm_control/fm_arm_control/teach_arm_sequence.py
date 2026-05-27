import math
import select
import sys
import termios
import tty
from pathlib import Path

import rclpy
import yaml
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from .presets import JOINT_NAMES


POSE_NAMES = [
    'stowed_pose',
    'deploy_pose',
    'pre_grasp_pose',
    'grasp_pose',
    'retract_pose',
]


HELP = """
Manual arm teach mode

  z/Z : joint_0 base yaw +/-
  q/a : joint_1 shoulder pitch +/-
  w/x : joint_2 elbow pitch +/-
  e/d : joint_3 wrist pitch +/-
  +/- : step size +/- 1 deg
  o/c : gripper open/close in Gazebo
  space: resend current command
  0..4 : record current pose as stowed/deploy/pre_grasp/grasp/retract
  p   : record current pose as pose_N
  S   : save YAML
  h   : help
  Ctrl+C: quit
"""


class ArmSequenceTeacher(Node):
    def __init__(self):
        super().__init__('teach_arm_sequence')
        self.declare_parameter(
            'output_file',
            str(Path.home() / 'project/flying_manipulator/ros2_ws/src/fm_arm_control/config/taught_grasp_sequence.yaml'),
        )
        self.declare_parameter('controller_action', '/arm_controller/follow_joint_trajectory')
        self.declare_parameter('gazebo_gripper_enabled', True)
        self.declare_parameter('gripper_command_topic', '/fm_gripper/command')
        self.declare_parameter('step_deg', 5.0)
        self.declare_parameter('move_duration_sec', 0.6)

        self.positions = [0.0 for _ in JOINT_NAMES]
        self.gripper_state = 'open'
        self.have_joint_state = False
        self.records = {}
        self.auto_index = 0
        self.step = math.radians(float(self.get_parameter('step_deg').value))

        self.client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('controller_action').value,
        )
        self.sub = self.create_subscription(
            JointState,
            '/joint_states',
            self._on_joint_state,
            10,
        )
        self.gripper_pub = self.create_publisher(
            String,
            self.get_parameter('gripper_command_topic').value,
            10,
        )

    def _on_joint_state(self, msg):
        by_name = dict(zip(msg.name, msg.position))
        if all(name in by_name for name in JOINT_NAMES):
            self.positions = [float(by_name[name]) for name in JOINT_NAMES]
            self.have_joint_state = True

    def wait_ready(self):
        self.get_logger().info('Waiting for arm controller action server')
        self.client.wait_for_server()
        self.get_logger().info('Waiting for /joint_states')
        while rclpy.ok() and not self.have_joint_state:
            rclpy.spin_once(self, timeout_sec=0.1)
        self.open_gripper()
        self.print_status()

    def send_current(self):
        duration = float(self.get_parameter('move_duration_sec').value)
        point = JointTrajectoryPoint()
        point.positions = list(self.positions)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]
        self.client.send_goal_async(goal)
        self.print_status()

    def adjust(self, index, direction):
        self.positions[index] += direction * self.step
        self.send_current()

    def record(self, name):
        deg = [math.degrees(value) for value in self.positions]
        self.records[name] = {
            'base_yaw': round(deg[0], 2),
            'shoulder_pitch': round(deg[1], 2),
            'elbow_pitch': round(deg[2], 2),
            'wrist_pitch': round(deg[3], 2),
            'gripper': self.gripper_state,
            'duration_sec': 2.0,
        }
        self.get_logger().info(f'Recorded {name}: {self.records[name]}')

    def record_auto(self):
        name = f'pose_{self.auto_index:02d}'
        self.auto_index += 1
        self.record(name)

    def save(self):
        output_file = Path(self.get_parameter('output_file').value).expanduser()
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open('w', encoding='utf-8') as stream:
            yaml.safe_dump(
                {'preset_poses_deg': self.records},
                stream,
                sort_keys=False,
                allow_unicode=True,
            )
        self.get_logger().info(f'Saved taught poses to {output_file}')

    def _publish_gripper_command(self, command):
        if not self.get_parameter('gazebo_gripper_enabled').value:
            return
        msg = String()
        msg.data = command
        self.gripper_pub.publish(msg)
        self.get_logger().info(
            f'Gripper command published on {self.get_parameter("gripper_command_topic").value}: {command}'
        )

    def open_gripper(self):
        self.gripper_state = 'open'
        self._publish_gripper_command('open')
        self.print_status()

    def close_gripper(self):
        self.gripper_state = 'close'
        self._publish_gripper_command('close')
        self.print_status()

    def print_status(self):
        deg = [math.degrees(value) for value in self.positions]
        self.get_logger().info(
            'Current deg: base_yaw=%6.2f shoulder_pitch=%6.2f elbow=%6.2f wrist_pitch=%6.2f gripper=%s step=%4.1f'
            % (deg[0], deg[1], deg[2], deg[3], self.gripper_state, math.degrees(self.step))
        )


def read_key():
    if select.select([sys.stdin], [], [], 0.05)[0]:
        return sys.stdin.read(1)
    return None


def main(args=None):
    rclpy.init(args=args)
    node = ArmSequenceTeacher()
    old_settings = termios.tcgetattr(sys.stdin)
    try:
        node.wait_ready()
        print(HELP)
        tty.setcbreak(sys.stdin.fileno())
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            key = read_key()
            if key is None:
                continue
            if key == '\x03':
                break
            if key == 'z':
                node.adjust(0, 1)
            elif key == 'Z':
                node.adjust(0, -1)
            elif key == 'q':
                node.adjust(1, 1)
            elif key == 'a':
                node.adjust(1, -1)
            elif key == 'w':
                node.adjust(2, 1)
            elif key == 'x':
                node.adjust(2, -1)
            elif key == 'e':
                node.adjust(3, 1)
            elif key == 'd':
                node.adjust(3, -1)
            elif key == '+':
                node.step += math.radians(1.0)
                node.print_status()
            elif key == '-':
                node.step = max(math.radians(1.0), node.step - math.radians(1.0))
                node.print_status()
            elif key == 'o':
                node.open_gripper()
            elif key == 'c':
                node.close_gripper()
            elif key == ' ':
                node.send_current()
            elif key in '01234':
                node.record(POSE_NAMES[int(key)])
            elif key == 'p':
                node.record_auto()
            elif key == 'S':
                node.save()
            elif key == 'h':
                print(HELP)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

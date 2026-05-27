import math
import select
import sys
import termios
import time
import tty

import rclpy
from control_msgs.action import FollowJointTrajectory
from fm_arm_control.presets import JOINT_NAMES
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand, VehicleStatus
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint


HELP = """
Manual flight + arm teleop

Flight setpoint:
  i/k : forward/backward local X
  j/l : left/right local Y
  r/f : up/down
  ,/. : yaw left/right
  t   : request Offboard + arm
  g   : hold current setpoint
  v   : disarm

Arm:
  z/Z : joint_0 base yaw +/-
  q/a : joint_1 shoulder pitch +/-
  w/x : joint_2 elbow pitch +/-
  e/d : joint_3 wrist pitch +/-
  o/c : gripper open/close
  1   : arm stowed zero pose

Step:
  +/- : flight step +/- 0.05 m
  [/]: arm step +/- 1 deg

Other:
  h   : help
  Ctrl+C: quit
"""


def open_keyboard_stream():
    if sys.stdin.isatty():
        return sys.stdin, False

    try:
        return open('/dev/tty', 'r', encoding='utf-8'), True
    except OSError as exc:
        raise RuntimeError(
            'manual_flight_arm_teleop needs a real terminal for keyboard input. '
            'Run it from an interactive terminal with ros2 run, or ensure /dev/tty is available.'
        ) from exc


def read_key(stream):
    if select.select([stream], [], [], 0.05)[0]:
        return stream.read(1)
    return None


class ManualFlightArmTeleop(Node):
    def __init__(self):
        super().__init__('manual_flight_arm_teleop')
        self.declare_parameter('initial_x_m', 0.0)
        self.declare_parameter('initial_y_m', 0.0)
        self.declare_parameter('initial_z_m', -0.65)
        self.declare_parameter('initial_yaw_rad', 0.0)
        self.declare_parameter('flight_step_m', 0.10)
        self.declare_parameter('yaw_step_deg', 10.0)
        self.declare_parameter('arm_step_deg', 5.0)
        self.declare_parameter('publish_period_sec', 0.05)
        self.declare_parameter('command_retry_period_sec', 1.0)
        self.declare_parameter('force_arm_in_sim', True)
        self.declare_parameter('arm_controller_action', '/arm_controller/follow_joint_trajectory')
        self.declare_parameter('arm_move_duration_sec', 0.5)
        self.declare_parameter('gripper_command_topic', '/fm_gripper/command')

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.offboard_pub = self.create_publisher(
            OffboardControlMode,
            '/fmu/in/offboard_control_mode',
            qos_profile,
        )
        self.setpoint_pub = self.create_publisher(
            TrajectorySetpoint,
            '/fmu/in/trajectory_setpoint',
            qos_profile,
        )
        self.command_pub = self.create_publisher(
            VehicleCommand,
            '/fmu/in/vehicle_command',
            qos_profile,
        )
        self.gripper_pub = self.create_publisher(
            String,
            self.get_parameter('gripper_command_topic').value,
            10,
        )
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('arm_controller_action').value,
        )
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self._on_joint_state,
            10,
        )
        self.status_sub = self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self._on_vehicle_status,
            qos_profile,
        )

        self.setpoint = [
            float(self.get_parameter('initial_x_m').value),
            float(self.get_parameter('initial_y_m').value),
            float(self.get_parameter('initial_z_m').value),
        ]
        self.yaw = float(self.get_parameter('initial_yaw_rad').value)
        self.flight_step = float(self.get_parameter('flight_step_m').value)
        self.yaw_step = math.radians(float(self.get_parameter('yaw_step_deg').value))
        self.arm_step = math.radians(float(self.get_parameter('arm_step_deg').value))
        self.arm_positions = [0.0 for _ in JOINT_NAMES]
        self.have_joint_state = False
        self.vehicle_status = None
        self.engage_requested = False
        self._last_offboard_command_time = 0.0
        self._last_arm_command_time = 0.0
        self._last_log_time = 0.0

        period = float(self.get_parameter('publish_period_sec').value)
        self.timer = self.create_timer(period, self._publish_setpoint)

    def _timestamp_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _on_joint_state(self, msg):
        by_name = dict(zip(msg.name, msg.position))
        if all(name in by_name for name in JOINT_NAMES):
            self.arm_positions = [float(by_name[name]) for name in JOINT_NAMES]
            self.have_joint_state = True

    def _on_vehicle_status(self, msg):
        self.vehicle_status = msg

    def _publish_setpoint(self):
        timestamp = self._timestamp_us()

        mode = OffboardControlMode()
        mode.timestamp = timestamp
        mode.position = True
        mode.velocity = False
        mode.acceleration = False
        mode.attitude = False
        mode.body_rate = False
        mode.thrust_and_torque = False
        mode.direct_actuator = False
        self.offboard_pub.publish(mode)

        setpoint = TrajectorySetpoint()
        setpoint.timestamp = timestamp
        setpoint.position = list(self.setpoint)
        setpoint.velocity = [math.nan, math.nan, math.nan]
        setpoint.acceleration = [math.nan, math.nan, math.nan]
        setpoint.jerk = [math.nan, math.nan, math.nan]
        setpoint.yaw = self.yaw
        setpoint.yawspeed = math.nan
        self.setpoint_pub.publish(setpoint)

        now = time.monotonic()
        self._retry_offboard_and_arm(now)
        if now - self._last_log_time > 2.0:
            self._last_log_time = now
            self.print_status()

    def _retry_offboard_and_arm(self, now):
        if not self.engage_requested:
            return

        retry_period = float(self.get_parameter('command_retry_period_sec').value)
        if now - self._last_offboard_command_time >= retry_period:
            self._last_offboard_command_time = now
            self._set_offboard_mode()

        if now - self._last_arm_command_time >= retry_period:
            self._last_arm_command_time = now
            self._arm_vehicle()

    def _publish_vehicle_command(self, command, **params):
        msg = VehicleCommand()
        msg.timestamp = self._timestamp_us()
        msg.command = command
        msg.param1 = float(params.get('param1', 0.0))
        msg.param2 = float(params.get('param2', 0.0))
        msg.param3 = float(params.get('param3', 0.0))
        msg.param4 = float(params.get('param4', 0.0))
        msg.param5 = float(params.get('param5', 0.0))
        msg.param6 = float(params.get('param6', 0.0))
        msg.param7 = float(params.get('param7', 0.0))
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.command_pub.publish(msg)

    def request_offboard_and_arm(self):
        self.engage_requested = True
        self._last_offboard_command_time = 0.0
        self._last_arm_command_time = 0.0
        self.get_logger().warn('Engage requested: retrying Offboard + arm until disarm/quit')
        self._set_offboard_mode()
        self._arm_vehicle()

    def _set_offboard_mode(self):
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )

    def _arm_vehicle(self):
        force_arm = 21196.0 if bool(self.get_parameter('force_arm_in_sim').value) else 0.0
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
            param2=force_arm,
        )

    def disarm(self):
        self.engage_requested = False
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=0.0,
        )
        self.get_logger().warn('Requested disarm')

    def move_flight(self, dx=0.0, dy=0.0, dz=0.0, dyaw=0.0):
        self.setpoint[0] += dx
        self.setpoint[1] += dy
        self.setpoint[2] += dz
        self.yaw += dyaw
        self.print_status()

    def send_arm_current(self):
        duration = float(self.get_parameter('arm_move_duration_sec').value)
        point = JointTrajectoryPoint()
        point.positions = list(self.arm_positions)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]
        self.arm_client.send_goal_async(goal)
        self.print_status()

    def adjust_arm(self, index, direction):
        self.arm_positions[index] += direction * self.arm_step
        self.send_arm_current()

    def stow_arm(self):
        self.arm_positions = [0.0 for _ in JOINT_NAMES]
        self.send_arm_current()

    def publish_gripper(self, command):
        msg = String()
        msg.data = command
        self.gripper_pub.publish(msg)
        self.get_logger().info(f'Gripper command: {command}')

    def print_status(self):
        arm_deg = [math.degrees(value) for value in self.arm_positions]
        px4_status = 'PX4 status: waiting'
        if self.vehicle_status is not None:
            px4_status = (
                'PX4 arming=%d nav=%d offboard_accept=%s failsafe=%s'
                % (
                    self.vehicle_status.arming_state,
                    self.vehicle_status.nav_state,
                    self.vehicle_status.accepts_offboard_setpoints,
                    self.vehicle_status.failsafe,
                )
            )
        self.get_logger().info(
            'Flight local NED x=%+.2f y=%+.2f z=%+.2f yaw=%+.1f deg | '
            'arm deg yaw=%+.1f shoulder=%+.1f elbow=%+.1f wrist=%+.1f | '
            'steps flight=%.2fm arm=%.1fdeg | %s'
            % (
                self.setpoint[0],
                self.setpoint[1],
                self.setpoint[2],
                math.degrees(self.yaw),
                arm_deg[0],
                arm_deg[1],
                arm_deg[2],
                arm_deg[3],
                self.flight_step,
                math.degrees(self.arm_step),
                px4_status,
            )
        )

    def wait_ready(self):
        self.get_logger().info('Waiting for arm controller action server')
        self.arm_client.wait_for_server()
        self.get_logger().info('Waiting for /joint_states')
        while rclpy.ok() and not self.have_joint_state:
            rclpy.spin_once(self, timeout_sec=0.1)
        self.print_status()


def main(args=None):
    rclpy.init(args=args)
    node = ManualFlightArmTeleop()
    keyboard_stream, close_keyboard_stream = open_keyboard_stream()
    old_settings = termios.tcgetattr(keyboard_stream)
    try:
        node.wait_ready()
        print(HELP)
        tty.setcbreak(keyboard_stream.fileno())
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)
            key = read_key(keyboard_stream)
            if key is None:
                continue
            if key == '\x03':
                break
            node.get_logger().info(f'Key pressed: {repr(key)}')
            if key == 'i':
                node.move_flight(dx=node.flight_step)
            elif key == 'k':
                node.move_flight(dx=-node.flight_step)
            elif key == 'j':
                node.move_flight(dy=node.flight_step)
            elif key == 'l':
                node.move_flight(dy=-node.flight_step)
            elif key == 'r':
                node.move_flight(dz=-node.flight_step)
            elif key == 'f':
                node.move_flight(dz=node.flight_step)
            elif key == ',':
                node.move_flight(dyaw=node.yaw_step)
            elif key == '.':
                node.move_flight(dyaw=-node.yaw_step)
            elif key == '+':
                node.flight_step += 0.05
                node.print_status()
            elif key == '-':
                node.flight_step = max(0.05, node.flight_step - 0.05)
                node.print_status()
            elif key == '[':
                node.arm_step = max(math.radians(1.0), node.arm_step - math.radians(1.0))
                node.print_status()
            elif key == ']':
                node.arm_step += math.radians(1.0)
                node.print_status()
            elif key == 't':
                node.request_offboard_and_arm()
            elif key == 'g':
                node.print_status()
            elif key == 'v':
                node.disarm()
            elif key == 'z':
                node.adjust_arm(0, 1)
            elif key == 'Z':
                node.adjust_arm(0, -1)
            elif key == 'q':
                node.adjust_arm(1, 1)
            elif key == 'a':
                node.adjust_arm(1, -1)
            elif key == 'w':
                node.adjust_arm(2, 1)
            elif key == 'x':
                node.adjust_arm(2, -1)
            elif key == 'e':
                node.adjust_arm(3, 1)
            elif key == 'd':
                node.adjust_arm(3, -1)
            elif key == '1':
                node.stow_arm()
            elif key == 'o':
                node.publish_gripper('open')
            elif key == 'c':
                node.publish_gripper('close')
            elif key == 'h':
                print(HELP)
    finally:
        termios.tcsetattr(keyboard_stream, termios.TCSADRAIN, old_settings)
        if close_keyboard_stream:
            keyboard_stream.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

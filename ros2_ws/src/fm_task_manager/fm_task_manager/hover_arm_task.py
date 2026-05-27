import math
import sys
import time
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from trajectory_msgs.msg import JointTrajectoryPoint

from fm_arm_control.presets import JOINT_NAMES, load_presets, pose_to_radians


class HoverArmTask(Node):
    def __init__(self):
        super().__init__('hover_arm_task')
        default_preset_file = (
            get_package_share_directory('fm_arm_control')
            + '/config/arm_preset_poses.yaml'
        )
        self.declare_parameter('preset_file', default_preset_file)
        self.declare_parameter('target_position_m', [-0.35, 0.0, 0.035])
        self.declare_parameter('target_x', -0.35)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_z', 0.035)
        self.declare_parameter('home_world_x', 1.20)
        self.declare_parameter('home_world_y', -0.80)
        self.declare_parameter('home_world_z', 0.0)
        self.declare_parameter('transit_above_target_m', 1.00)
        self.declare_parameter('transit_settle_sec', 8.0)
        self.declare_parameter('hover_above_target_m', 0.20)
        self.declare_parameter('hover_yaw_rad', 0.0)
        self.declare_parameter('offboard_period_sec', 0.05)
        self.declare_parameter('offboard_prime_count', 25)
        self.declare_parameter('command_retry_period_sec', 1.0)
        self.declare_parameter('force_arm_in_sim', True)
        self.declare_parameter('hover_settle_sec', 10.0)
        self.declare_parameter('hold_after_deploy_sec', 30.0)
        self.declare_parameter('arm_sequence', [
            'deploy_pose',
            'pre_grasp_pose',
        ])
        self.declare_parameter('arm_controller_action', '/arm_controller/follow_joint_trajectory')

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
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            self.get_parameter('arm_controller_action').value,
        )

        self._tick_count = 0
        self._offboard_requested = False
        self._armed_requested = False
        self._last_offboard_command_time = 0.0
        self._last_arm_command_time = 0.0
        self._last_log_time = 0.0
        self._transit_ned = self._make_hover_setpoint('transit_above_target_m')
        self._final_hover_ned = self._make_hover_setpoint('hover_above_target_m')
        self._active_ned = list(self._transit_ned)
        self._active_stage = 'transit'
        self._timer = self.create_timer(
            float(self.get_parameter('offboard_period_sec').value),
            self._publish_hover_setpoint,
        )

    def _timestamp_us(self):
        return int(self.get_clock().now().nanoseconds / 1000)

    def _make_hover_setpoint(self, height_param_name):
        target = self._target_position_enu()
        hover_z_enu = float(target[2]) + float(self.get_parameter(height_param_name).value)
        home = self._home_world_position_enu()
        east_delta = float(target[0]) - float(home[0])
        north_delta = float(target[1]) - float(home[1])
        return [
            north_delta,
            east_delta,
            -(hover_z_enu - float(home[2])),
        ]

    def _target_position_enu(self):
        return [
            float(self.get_parameter('target_x').value),
            float(self.get_parameter('target_y').value),
            float(self.get_parameter('target_z').value),
        ]

    def _home_world_position_enu(self):
        return [
            float(self.get_parameter('home_world_x').value),
            float(self.get_parameter('home_world_y').value),
            float(self.get_parameter('home_world_z').value),
        ]

    def _publish_hover_setpoint(self):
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
        setpoint.position = list(self._active_ned)
        setpoint.velocity = [math.nan, math.nan, math.nan]
        setpoint.acceleration = [math.nan, math.nan, math.nan]
        setpoint.jerk = [math.nan, math.nan, math.nan]
        setpoint.yaw = float(self.get_parameter('hover_yaw_rad').value)
        setpoint.yawspeed = math.nan
        self.setpoint_pub.publish(setpoint)

        self._tick_count += 1
        self._request_offboard_and_arm_when_ready()

        now = time.monotonic()
        if now - self._last_log_time > 2.0:
            self._last_log_time = now
            self.get_logger().info(
                'Hover setpoint local NED [north=%.3f, east=%.3f, down=%.3f], world ENU hover [x=%.3f, y=%.3f, z=%.3f]'
                % (
                    self._active_ned[0],
                    self._active_ned[1],
                    self._active_ned[2],
                    self._target_position_enu()[0],
                    self._target_position_enu()[1],
                    -self._active_ned[2] + self._home_world_position_enu()[2],
                )
            )

    def _set_active_stage(self, stage_name, setpoint):
        self._active_stage = stage_name
        self._active_ned = list(setpoint)
        self.get_logger().warn(
            'Switching hover stage to %s: local NED [north=%.3f, east=%.3f, down=%.3f]'
            % (
                self._active_stage,
                self._active_ned[0],
                self._active_ned[1],
                self._active_ned[2],
            )
        )

    def _request_offboard_and_arm_when_ready(self):
        prime_count = int(self.get_parameter('offboard_prime_count').value)
        if self._tick_count < prime_count:
            return

        now = time.monotonic()
        retry_period = float(self.get_parameter('command_retry_period_sec').value)

        if now - self._last_offboard_command_time >= retry_period:
            self._last_offboard_command_time = now
            self._set_offboard_mode()
            self._offboard_requested = True

        if self._tick_count < prime_count + 2:
            return

        if now - self._last_arm_command_time >= retry_period:
            self._last_arm_command_time = now
            self._arm_vehicle()
            self._armed_requested = True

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

    def _set_offboard_mode(self):
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
            param1=1.0,
            param2=6.0,
        )
        self.get_logger().info('PX4 Offboard mode command sent')

    def _arm_vehicle(self):
        force_arm_code = 21196.0 if bool(self.get_parameter('force_arm_in_sim').value) else 0.0
        self._publish_vehicle_command(
            VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM,
            param1=1.0,
            param2=force_arm_code,
        )
        if force_arm_code:
            self.get_logger().warn('PX4 force-arm command sent for SITL debug only')
        else:
            self.get_logger().info('PX4 arm command sent')

    def _send_arm_pose_and_wait(self, pose_name, presets):
        if pose_name not in presets:
            raise RuntimeError(f'Unknown arm pose "{pose_name}". Available: {", ".join(presets)}')

        pose = presets[pose_name]
        duration = float(pose.get('duration_sec', 2.0))
        point = JointTrajectoryPoint()
        point.positions = pose_to_radians(pose)
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]

        self.get_logger().info(f'Arm pose {pose_name}: sending, duration={duration:.2f}s')
        future = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            raise RuntimeError(f'Arm pose "{pose_name}" rejected')

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info(f'Arm pose {pose_name}: complete')

    def _spin_for(self, seconds):
        deadline = time.monotonic() + seconds
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def run(self):
        target = self._target_position_enu()
        home = self._home_world_position_enu()
        self.get_logger().info(
            'Hover-arm task target box world ENU [%.3f, %.3f, %.4f], home world ENU [%.3f, %.3f, %.3f], transit %.3f m then hover %.3f m above target'
            % (
                target[0],
                target[1],
                target[2],
                home[0],
                home[1],
                home[2],
                float(self.get_parameter('transit_above_target_m').value),
                float(self.get_parameter('hover_above_target_m').value),
            )
        )
        self.get_logger().info('Waiting for arm controller action server')
        self.arm_client.wait_for_server()

        presets = load_presets(str(Path(self.get_parameter('preset_file').value).expanduser()))
        self._send_arm_pose_and_wait('stowed_pose', presets)

        transit_settle = float(self.get_parameter('transit_settle_sec').value)
        self.get_logger().info(
            f'Flying above target at transit height with arm stowed, waiting {transit_settle:.1f}s')
        self._spin_for(transit_settle)

        self._set_active_stage('final_hover', self._final_hover_ned)
        settle = float(self.get_parameter('hover_settle_sec').value)
        self.get_logger().info(f'Descending to final hover with arm stowed, waiting {settle:.1f}s')
        self._spin_for(settle)

        for pose_name in list(self.get_parameter('arm_sequence').value):
            self._send_arm_pose_and_wait(pose_name, presets)

        hold = float(self.get_parameter('hold_after_deploy_sec').value)
        self.get_logger().info(f'Arm deployed; holding hover for {hold:.1f}s')
        self._spin_for(hold)
        self.get_logger().info('Hover-arm task complete; offboard setpoint timer remains active until node exits')


def main(args=None):
    rclpy.init(args=args)
    node = HoverArmTask()
    try:
        node.run()
    except Exception as exc:
        node.get_logger().error(str(exc))
        sys.exit(1)
    except KeyboardInterrupt:
        node.get_logger().info('Hover-arm task interrupted')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

import csv
import json
import math
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Point
from px4_msgs.msg import VehicleLocalPosition, VehicleStatus
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint


try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
except ImportError as exc:  # pragma: no cover - handled at runtime.
    torch = None
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


JOINT_NAMES = [
    'joint_0_base_yaw',
    'joint_1_shoulder_pitch',
    'joint_2_elbow_pitch',
    'joint_3_wrist_pitch',
]

JOINT_LIMITS = np.array([
    [-3.14, 3.14],
    [-3.14, 3.14],
    [-3.14, 3.14],
    [-3.14, 3.14],
], dtype=np.float32)


class ReplayBuffer:
    def __init__(self, capacity):
        self._buffer = deque(maxlen=capacity)

    def __len__(self):
        return len(self._buffer)

    def push(self, state, action, reward, next_state, done):
        self._buffer.append((
            np.asarray(state, dtype=np.float32),
            np.asarray(action, dtype=np.float32),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size):
        batch = random.sample(self._buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.stack(states),
            np.stack(actions),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.stack(next_states),
            np.asarray(dones, dtype=np.float32).reshape(-1, 1),
        )


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=-1))


class DDPGAgent:
    def __init__(
        self,
        state_dim,
        action_dim,
        actor_lr=1e-4,
        critic_lr=1e-3,
        gamma=0.98,
        tau=0.005,
        device='cpu',
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.tau = tau

        self.actor = Actor(state_dim, action_dim).to(self.device)
        self.actor_target = Actor(state_dim, action_dim).to(self.device)
        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = Critic(state_dim, action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)

    def act(self, state, noise_std):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state_t).cpu().numpy()[0]
        action += np.random.normal(0.0, noise_std, size=action.shape)
        return np.clip(action, -1.0, 1.0)

    def update(self, replay, batch_size):
        states, actions, rewards, next_states, dones = replay.sample(batch_size)
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + (1.0 - dones) * self.gamma * target_q

        q_value = self.critic(states, actions)
        critic_loss = F.mse_loss(q_value, target_q)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self._soft_update(self.actor_target, self.actor)
        self._soft_update(self.critic_target, self.critic)
        return float(actor_loss.item()), float(critic_loss.item())

    def _soft_update(self, target, source):
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - self.tau)
            target_param.data.add_(self.tau * source_param.data)

    def save(self, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), output_dir / 'ddpg_grasp_actor.pt')
        torch.save(self.critic.state_dict(), output_dir / 'ddpg_grasp_critic.pt')


class GraspTrainingEnv(Node):
    def __init__(self):
        super().__init__('ddpg_grasp_train')
        self.declare_parameter('episodes', 300)
        self.declare_parameter('max_steps', 22)
        self.declare_parameter('batch_size', 128)
        self.declare_parameter('warmup_steps', 256)
        self.declare_parameter('replay_capacity', 100000)
        self.declare_parameter('noise_start', 0.55)
        self.declare_parameter('noise_end', 0.05)
        self.declare_parameter('action_delta_rad', 0.18)
        self.declare_parameter('move_duration_sec', 0.08)
        self.declare_parameter('success_threshold_m', 0.065)
        self.declare_parameter('near_threshold_m', 0.14)
        self.declare_parameter('close_action_threshold', 0.0)
        self.declare_parameter('near_close_probe_probability', 0.20)
        self.declare_parameter('reward_progress_weight', 4.0)
        self.declare_parameter('reward_distance_weight', 0.45)
        self.declare_parameter('reward_xy_distance_weight', 0.0)
        self.declare_parameter('reward_z_distance_weight', 0.0)
        self.declare_parameter('reward_action_weight', 0.008)
        self.declare_parameter('reward_near_no_close_penalty', 0.20)
        self.declare_parameter('reward_success_bonus', 50.0)
        self.declare_parameter('reward_no_motion_penalty', 0.35)
        self.declare_parameter('no_motion_action_threshold', 0.04)
        self.declare_parameter('no_motion_joint_threshold_rad', 0.003)
        self.declare_parameter('reward_near_close_bonus', 0.5)
        self.declare_parameter('reward_near_close_distance_weight', 2.0)
        self.declare_parameter('reward_far_close_penalty', 1.2)
        self.declare_parameter('reward_joint_progress_weight', 1.6)
        self.declare_parameter('reward_finger_enclosure_bonus', 1.2)
        self.declare_parameter('reward_close_enclosed_bonus', 2.5)
        self.declare_parameter('grasp_enclosure_x_tolerance_m', 0.065)
        self.declare_parameter('grasp_enclosure_y_tolerance_m', 0.040)
        self.declare_parameter('grasp_enclosure_z_tolerance_m', 0.070)
        self.declare_parameter('grasp_stable_steps_required', 3)
        self.declare_parameter('grasp_follow_motion_m', 0.015)
        self.declare_parameter('logical_target_follow_on_enclosure', True)
        self.declare_parameter('gazebo_follow_on_logical_grasp', True)
        self.declare_parameter('gazebo_follow_update_period_steps', 1)
        self.declare_parameter('grasp_visual_lift_m', 0.0)
        self.declare_parameter('success_reference_dir', str(Path.home() / 'project/flying_manipulator/logs/grasp_success_refs'))
        self.declare_parameter('target_x_min', -0.35)
        self.declare_parameter('target_x_max', -0.35)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_z', 0.035)
        self.declare_parameter('reset_target_each_episode', False)
        self.declare_parameter('fixed_base_training', False)
        self.declare_parameter('fixed_base_world_x', -0.35)
        self.declare_parameter('fixed_base_world_y', 0.0)
        self.declare_parameter('fixed_base_world_z', 0.435)
        self.declare_parameter('wait_for_hover_stable', True)
        self.declare_parameter('vehicle_local_position_topic', '/fmu/out/vehicle_local_position_v1')
        self.declare_parameter('home_world_x', 1.20)
        self.declare_parameter('home_world_y', -0.80)
        self.declare_parameter('home_world_z', 0.0)
        self.declare_parameter('hover_above_target_m', 0.20)
        self.declare_parameter('hover_xy_tolerance_m', 0.12)
        self.declare_parameter('hover_z_tolerance_m', 0.10)
        self.declare_parameter('hover_velocity_tolerance_mps', 0.18)
        self.declare_parameter('hover_stable_duration_sec', 3.0)
        self.declare_parameter('hover_wait_timeout_sec', 90.0)
        self.declare_parameter('safety_recovery_enabled', True)
        self.declare_parameter('safety_xy_limit_m', 0.35)
        self.declare_parameter('safety_z_limit_m', 0.30)
        self.declare_parameter('safety_speed_limit_mps', 0.80)
        self.declare_parameter('safety_abort_penalty', 25.0)
        self.declare_parameter('safety_recovery_timeout_sec', 120.0)
        self.declare_parameter('safety_ignore_px4_failsafe', True)
        self.declare_parameter('safety_require_armed', True)
        self.declare_parameter('safety_stow_on_abort', True)
        self.declare_parameter('safety_stow_deg', [0.0, 0.0, 0.0, 0.0])
        self.declare_parameter('pre_training_unfold_enabled', True)
        self.declare_parameter('pre_training_unfold_deg', [0.0, -20.0, 45.0, -20.0])
        self.declare_parameter('pre_training_unfold_duration_sec', 0.60)
        self.declare_parameter('random_start_duration_sec', 0.80)
        self.declare_parameter('random_start_min_deg', [-35.0, -70.0, -10.0, -80.0])
        self.declare_parameter('random_start_max_deg', [35.0, 10.0, 70.0, 60.0])
        self.declare_parameter('world_name', 'default')
        self.declare_parameter('target_model_name', 'target_box')
        self.declare_parameter('checkpoint_dir', str(Path.home() / 'project/flying_manipulator/models/ddpg_grasp'))
        self.declare_parameter('metrics_dir', str(Path.home() / 'project/flying_manipulator/logs/ddpg_grasp'))
        self.declare_parameter('metrics_topic', '/fm_rl/training_metrics')

        self.positions = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        self.have_joint_state = False
        self.target_position = np.array([-0.35, 0.0, 0.035], dtype=np.float32)
        self.previous_distance = float('inf')
        self.close_count = 0
        self.vehicle_world_position = None
        self.vehicle_local_position = None
        self.vehicle_status = None
        self.safety_abort_count = 0
        self.gripper_closed = False
        self.grasp_stable_count = 0
        self.grasp_start_capture = None
        self.logical_target_attached = False
        self.logical_target_offset = np.zeros(3, dtype=np.float32)
        self.episode_trace = []
        self.logical_follow_step_count = 0
        if bool(self.get_parameter('fixed_base_training').value):
            self.vehicle_world_position = self._fixed_base_position()

        self.action_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory',
        )
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.vehicle_position_sub = self.create_subscription(
            VehicleLocalPosition,
            self.get_parameter('vehicle_local_position_topic').value,
            self._on_vehicle_local_position,
            qos_profile,
        )
        self.vehicle_status_sub = self.create_subscription(
            VehicleStatus,
            '/fmu/out/vehicle_status_v4',
            self._on_vehicle_status,
            qos_profile,
        )
        self.gripper_pub = self.create_publisher(String, '/fm_gripper/command', 10)
        self.target_pub = self.create_publisher(Point, '/fm_rl/target_position', 10)
        self.metrics_pub = self.create_publisher(
            String,
            self.get_parameter('metrics_topic').value,
            10,
        )

    @property
    def state_dim(self):
        return len(JOINT_NAMES) + 7

    @property
    def action_dim(self):
        return len(JOINT_NAMES) + 1

    def _on_joint_state(self, msg):
        by_name = dict(zip(msg.name, msg.position))
        if all(name in by_name for name in JOINT_NAMES):
            self.positions = np.asarray([by_name[name] for name in JOINT_NAMES], dtype=np.float32)
            self.have_joint_state = True

    def _on_vehicle_local_position(self, msg):
        if not (msg.xy_valid and msg.z_valid):
            return
        home = np.array([
            float(self.get_parameter('home_world_x').value),
            float(self.get_parameter('home_world_y').value),
            float(self.get_parameter('home_world_z').value),
        ], dtype=np.float32)
        self.vehicle_local_position = msg
        self.vehicle_world_position = np.array([
            home[0] + float(msg.y),
            home[1] + float(msg.x),
            home[2] - float(msg.z),
        ], dtype=np.float32)

    def _on_vehicle_status(self, msg):
        self.vehicle_status = msg

    def wait_ready(self):
        self.get_logger().info('Waiting for /arm_controller/follow_joint_trajectory')
        self.action_client.wait_for_server()
        self.get_logger().info('Waiting for /joint_states')
        while rclpy.ok() and not self.have_joint_state:
            rclpy.spin_once(self, timeout_sec=0.1)
        if (
            bool(self.get_parameter('wait_for_hover_stable').value)
            and not bool(self.get_parameter('fixed_base_training').value)
        ):
            self.wait_for_hover_stable()

    def _target_hover_position(self):
        return np.array([
            float(self.target_position[0]),
            float(self.target_position[1]),
            float(self.target_position[2]) + float(self.get_parameter('hover_above_target_m').value),
        ], dtype=np.float32)

    def _fixed_base_position(self):
        return np.array([
            float(self.get_parameter('fixed_base_world_x').value),
            float(self.get_parameter('fixed_base_world_y').value),
            float(self.get_parameter('fixed_base_world_z').value),
        ], dtype=np.float32)

    def wait_for_hover_stable(self, timeout=None, log_prefix='UAV hover'):
        target_hover = self._target_hover_position()
        xy_tol = float(self.get_parameter('hover_xy_tolerance_m').value)
        z_tol = float(self.get_parameter('hover_z_tolerance_m').value)
        v_tol = float(self.get_parameter('hover_velocity_tolerance_mps').value)
        stable_duration = float(self.get_parameter('hover_stable_duration_sec').value)
        timeout = float(self.get_parameter('hover_wait_timeout_sec').value) if timeout is None else float(timeout)

        self.get_logger().info(
            '%s: waiting above target world [%.3f %.3f %.3f], tol xy=%.2f z=%.2f vel=%.2f'
            % (log_prefix, target_hover[0], target_hover[1], target_hover[2], xy_tol, z_tol, v_tol)
        )
        deadline = time.monotonic() + timeout
        stable_since = None
        last_log = 0.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self.vehicle_world_position is None or self.vehicle_local_position is None:
                continue
            pos_error = self.vehicle_world_position - target_hover
            xy_error = float(np.linalg.norm(pos_error[:2]))
            z_error = abs(float(pos_error[2]))
            velocity = math.sqrt(
                float(self.vehicle_local_position.vx) ** 2
                + float(self.vehicle_local_position.vy) ** 2
                + float(self.vehicle_local_position.vz) ** 2
            )
            stable = xy_error <= xy_tol and z_error <= z_tol and velocity <= v_tol
            now = time.monotonic()
            if stable:
                if stable_since is None:
                    stable_since = now
                if now - stable_since >= stable_duration:
                    self.get_logger().info('%s: stable, training may continue' % log_prefix)
                    return
            else:
                stable_since = None
            if now - last_log > 2.0:
                last_log = now
                self.get_logger().info(
                    '%s: world [%.3f %.3f %.3f], xy_err=%.3f z_err=%.3f vel=%.3f stable=%s'
                    % (
                        log_prefix,
                        self.vehicle_world_position[0],
                        self.vehicle_world_position[1],
                        self.vehicle_world_position[2],
                        xy_error,
                        z_error,
                        velocity,
                        stable,
                    )
                )
        raise RuntimeError(f'Timed out waiting for stable hover: {log_prefix}')

    def reset(self):
        target_x = random.uniform(
            float(self.get_parameter('target_x_min').value),
            float(self.get_parameter('target_x_max').value),
        )
        self.target_position = np.array([
            target_x,
            float(self.get_parameter('target_y').value),
            float(self.get_parameter('target_z').value),
        ], dtype=np.float32)
        self.close_count = 0
        self.gripper_closed = False
        self.grasp_stable_count = 0
        self.grasp_start_capture = None
        self.logical_target_attached = False
        self.logical_target_offset = np.zeros(3, dtype=np.float32)
        self.logical_follow_step_count = 0
        self.episode_trace = []
        if bool(self.get_parameter('fixed_base_training').value):
            self.vehicle_world_position = self._fixed_base_position()
        self._publish_gripper('open')
        self._publish_target_position()
        if (
            bool(self.get_parameter('safety_recovery_enabled').value)
            and not bool(self.get_parameter('fixed_base_training').value)
        ):
            self._recover_hover_if_needed('episode reset')
        if bool(self.get_parameter('reset_target_each_episode').value):
            self._reset_target_box_pose()
        self._publish_gripper('open')
        if bool(self.get_parameter('pre_training_unfold_enabled').value):
            if bool(self.get_parameter('fixed_base_training').value):
                self.get_logger().info('Training gate passed: fixed arm base ready, unfolding arm')
            else:
                self.get_logger().info('Training gate passed: UAV stable over target, unfolding arm')
            self._send_joint_positions(
                self._pre_training_unfold_positions(),
                wait=True,
                duration_sec=float(self.get_parameter('pre_training_unfold_duration_sec').value),
            )

        start = self._sample_random_start()
        self.get_logger().info('Starting RL episode from randomized arm pose')
        self._send_joint_positions(
            start,
            wait=True,
            duration_sec=float(self.get_parameter('random_start_duration_sec').value),
        )
        rclpy.spin_once(self, timeout_sec=0.05)
        self.previous_distance = self._distance_to_target()
        return self._get_state()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        joint_action = action[:len(JOINT_NAMES)]
        gripper_action = float(action[len(JOINT_NAMES)])
        action_delta = float(self.get_parameter('action_delta_rad').value)
        previous_positions = self.positions.copy()
        previous_points = self._estimate_arm_points(previous_positions)
        target = np.clip(self.positions + joint_action * action_delta,
                         JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        self._send_joint_positions(target, wait=True)
        rclpy.spin_once(self, timeout_sec=0.02)
        self._update_logical_attached_target()

        safe, reason, safety_details = self._is_training_safe()
        if bool(self.get_parameter('safety_recovery_enabled').value) and not safe:
            return self._handle_safety_abort(reason, safety_details)

        previous_distance = self.previous_distance
        distance = self._distance_to_target()
        current_points = self._estimate_arm_points()
        error = self.target_position - self._estimate_capture_point()
        xy_distance = float(np.linalg.norm(error[:2]))
        z_distance = abs(float(error[2]))
        self.previous_distance = distance

        success_threshold = float(self.get_parameter('success_threshold_m').value)
        near_threshold = float(self.get_parameter('near_threshold_m').value)
        close_threshold = float(self.get_parameter('close_action_threshold').value)
        close_probe_probability = float(self.get_parameter('near_close_probe_probability').value)

        near_target = distance <= near_threshold
        close_requested = gripper_action > close_threshold
        if near_target and random.random() < close_probe_probability:
            close_requested = True

        progress = 0.0 if not math.isfinite(previous_distance) else previous_distance - distance
        joint_progress_reward = self._joint_axis_progress_reward(previous_points, current_points)
        enclosed, enclosure_details = self._target_inside_gripper()
        reward, success = self._compute_reward(
            progress=progress,
            distance=distance,
            xy_distance=xy_distance,
            z_distance=z_distance,
            joint_action=joint_action,
            joint_motion=float(np.linalg.norm(target - previous_positions)),
            near_target=near_target,
            close_requested=close_requested,
            enclosed=enclosed,
            joint_progress_reward=joint_progress_reward,
            success_threshold=success_threshold,
        )

        if close_requested:
            self.close_count += 1
            self._publish_gripper('close')
            self.gripper_closed = True
            if enclosed and bool(self.get_parameter('logical_target_follow_on_enclosure').value):
                self.logical_target_attached = True
                self.logical_target_offset = self.target_position - self._estimate_capture_point()
            success = self._strict_grasp_success(enclosed)
            if success:
                reward += float(self.get_parameter('reward_success_bonus').value)
                self._record_success_reference(distance, enclosure_details)
            elif not enclosed:
                self._publish_gripper('open')
                self.gripper_closed = False
                self.grasp_stable_count = 0
                self.logical_target_attached = False
        else:
            self.gripper_closed = False
            self.grasp_stable_count = 0
            self.logical_target_attached = False

        self._record_episode_step(action, reward, distance, enclosed, close_requested, success)

        return self._get_state(), reward, success, {
            'success': success,
            'safety_abort': False,
            'safety_reason': '',
            'distance': distance,
            'close_requested': close_requested,
            'close_count': self.close_count,
            'enclosed': enclosed,
            'grasp_stable_count': self.grasp_stable_count,
        }

    def _is_training_safe(self):
        if self.vehicle_world_position is None or self.vehicle_local_position is None:
            if bool(self.get_parameter('fixed_base_training').value):
                self.vehicle_world_position = self._fixed_base_position()
                return True, 'fixed_base', {'xy_error': 0.0, 'z_error': 0.0, 'speed': 0.0}
            return False, 'missing_vehicle_position', {}

        target_hover = self._target_hover_position()
        pos_error = self.vehicle_world_position - target_hover
        xy_error = float(np.linalg.norm(pos_error[:2]))
        z_error = abs(float(pos_error[2]))
        speed = math.sqrt(
            float(self.vehicle_local_position.vx) ** 2
            + float(self.vehicle_local_position.vy) ** 2
            + float(self.vehicle_local_position.vz) ** 2
        )

        px4_failsafe = False
        arming_state = None
        if self.vehicle_status is not None:
            px4_failsafe = bool(getattr(self.vehicle_status, 'failsafe', False))
            arming_state = int(getattr(self.vehicle_status, 'arming_state', 0))

        details = {
            'xy_error': xy_error,
            'z_error': z_error,
            'speed': speed,
            'px4_failsafe': px4_failsafe,
            'arming_state': arming_state if arming_state is not None else -1,
        }
        if xy_error > float(self.get_parameter('safety_xy_limit_m').value):
            return False, 'uav_left_target_xy', details
        if z_error > float(self.get_parameter('safety_z_limit_m').value):
            return False, 'uav_left_target_z', details
        if speed > float(self.get_parameter('safety_speed_limit_mps').value):
            return False, 'uav_speed_too_high', details
        if px4_failsafe and not bool(self.get_parameter('safety_ignore_px4_failsafe').value):
            return False, 'px4_failsafe', details
        if (
            bool(self.get_parameter('safety_require_armed').value)
            and arming_state is not None
            and arming_state != 2
        ):
            return False, 'vehicle_not_armed', details
        return True, 'ok', details

    def _handle_safety_abort(self, reason, details):
        self.safety_abort_count += 1
        penalty = float(self.get_parameter('safety_abort_penalty').value)
        distance = self._distance_to_target()
        self.get_logger().warn(
            'SAFETY_ABORT #%d: %s xy_err=%.3f z_err=%.3f speed=%.3f; '
            'opening gripper, stowing arm, waiting for hover recovery'
            % (
                self.safety_abort_count,
                reason,
                details.get('xy_error', float('nan')),
                details.get('z_error', float('nan')),
                details.get('speed', float('nan')),
            )
        )
        self._publish_gripper('open')
        if bool(self.get_parameter('safety_stow_on_abort').value):
            self._send_joint_positions(self._safety_stow_positions(), wait=True)
        try:
            self.wait_for_hover_stable(
                timeout=float(self.get_parameter('safety_recovery_timeout_sec').value),
                log_prefix='Safety recovery',
            )
        except RuntimeError as exc:
            self.get_logger().error(str(exc))

        return self._get_state(), -penalty, True, {
            'success': False,
            'safety_abort': True,
            'safety_reason': reason,
            'distance': distance,
            'close_requested': False,
            'close_count': self.close_count,
            'enclosed': False,
            'grasp_stable_count': self.grasp_stable_count,
        }

    def _recover_hover_if_needed(self, context):
        safe, reason, details = self._is_training_safe()
        if safe:
            return
        self.get_logger().warn(
            'Safety recovery before %s: %s xy_err=%.3f z_err=%.3f speed=%.3f'
            % (
                context,
                reason,
                details.get('xy_error', float('nan')),
                details.get('z_error', float('nan')),
                details.get('speed', float('nan')),
            )
        )
        self._publish_gripper('open')
        if bool(self.get_parameter('safety_stow_on_abort').value):
            self._send_joint_positions(self._safety_stow_positions(), wait=True)
        self.wait_for_hover_stable(
            timeout=float(self.get_parameter('safety_recovery_timeout_sec').value),
            log_prefix=f'Safety recovery before {context}',
        )

    def _safety_stow_positions(self):
        stow_deg = np.asarray(self.get_parameter('safety_stow_deg').value, dtype=np.float32)
        if stow_deg.shape != (len(JOINT_NAMES),):
            stow_deg = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        return np.clip(np.radians(stow_deg).astype(np.float32), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

    def _pre_training_unfold_positions(self):
        unfold_deg = np.asarray(self.get_parameter('pre_training_unfold_deg').value, dtype=np.float32)
        if unfold_deg.shape != (len(JOINT_NAMES),):
            unfold_deg = np.array([0.0, -20.0, 45.0, -20.0], dtype=np.float32)
        return np.clip(np.radians(unfold_deg).astype(np.float32), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

    def _compute_reward(
        self,
        progress,
        distance,
        xy_distance,
        z_distance,
        joint_action,
        joint_motion,
        near_target,
        close_requested,
        enclosed,
        joint_progress_reward,
        success_threshold,
    ):
        reward = (
            float(self.get_parameter('reward_progress_weight').value) * progress
            + float(self.get_parameter('reward_joint_progress_weight').value) * joint_progress_reward
            - float(self.get_parameter('reward_distance_weight').value) * distance
            - float(self.get_parameter('reward_xy_distance_weight').value) * xy_distance
            - float(self.get_parameter('reward_z_distance_weight').value) * z_distance
            - float(self.get_parameter('reward_action_weight').value) * float(np.linalg.norm(joint_action))
        )
        success = False

        if (
            float(np.linalg.norm(joint_action)) <= float(self.get_parameter('no_motion_action_threshold').value)
            or joint_motion <= float(self.get_parameter('no_motion_joint_threshold_rad').value)
        ):
            reward -= float(self.get_parameter('reward_no_motion_penalty').value)

        if near_target and not close_requested:
            reward -= float(self.get_parameter('reward_near_no_close_penalty').value)

        if enclosed:
            reward += float(self.get_parameter('reward_finger_enclosure_bonus').value)

        if close_requested:
            if enclosed:
                reward += float(self.get_parameter('reward_close_enclosed_bonus').value)
            elif near_target:
                reward += float(self.get_parameter('reward_near_close_bonus').value)
                reward -= float(self.get_parameter('reward_near_close_distance_weight').value) * max(
                    0.0,
                    distance - success_threshold,
                )
            else:
                reward -= float(self.get_parameter('reward_far_close_penalty').value)

        return reward, success

    def _sample_random_start(self):
        min_deg = np.asarray(self.get_parameter('random_start_min_deg').value, dtype=np.float32)
        max_deg = np.asarray(self.get_parameter('random_start_max_deg').value, dtype=np.float32)
        if min_deg.shape != (len(JOINT_NAMES),) or max_deg.shape != (len(JOINT_NAMES),):
            raise RuntimeError(
                f'random_start_min_deg and random_start_max_deg must each contain {len(JOINT_NAMES)} values'
            )
        start_deg = np.random.uniform(min_deg, max_deg)
        start = np.radians(start_deg).astype(np.float32)
        return np.clip(start, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])

    def _get_state(self):
        capture = self._estimate_capture_point()
        error = self.target_position - capture
        normalized_q = (self.positions - JOINT_LIMITS[:, 0]) / (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0])
        return np.concatenate([
            normalized_q * 2.0 - 1.0,
            self.target_position,
            error,
            np.asarray([np.linalg.norm(error)], dtype=np.float32),
        ]).astype(np.float32)

    def _distance_to_target(self):
        return float(np.linalg.norm(self.target_position - self._estimate_capture_point()))

    def _update_logical_attached_target(self):
        if self.logical_target_attached:
            self.target_position = (
                self._estimate_capture_point() + self.logical_target_offset
            ).astype(np.float32)
            self.logical_follow_step_count += 1
            period = max(1, int(self.get_parameter('gazebo_follow_update_period_steps').value))
            if (
                bool(self.get_parameter('gazebo_follow_on_logical_grasp').value)
                and self.logical_follow_step_count % period == 0
            ):
                visual_target = self.target_position.copy()
                visual_target[2] += float(self.get_parameter('grasp_visual_lift_m').value)
                self._set_target_box_pose(visual_target)

    def _estimate_arm_points(self, positions=None):
        q0, q1, q2, q3 = [float(v) for v in (self.positions if positions is None else positions)]
        if bool(self.get_parameter('fixed_base_training').value):
            vehicle_origin = self._fixed_base_position()
        elif self.vehicle_world_position is None:
            vehicle_origin = np.array([-0.35, 0.0, 0.235], dtype=np.float32)
        else:
            vehicle_origin = self.vehicle_world_position
        origin = vehicle_origin + np.array([0.0, 0.0, -0.08 + 0.025], dtype=np.float32)
        points = [origin.copy()]
        point = origin.copy()
        segments = [
            (0.22, -q1),
            (0.20, -q1 - q2),
            (0.09, -q1 - q2 - q3),
            (0.08, -q1 - q2 - q3),
        ]
        for length, angle in segments:
            point += self._rotate_z(
                self._rotate_y(np.array([0.0, 0.0, -length], dtype=np.float32), angle),
                q0,
            )
            points.append(point.copy())
        return points

    def _estimate_capture_point(self):
        return self._estimate_arm_points()[-1]

    def _estimate_gripper_frame(self):
        q0, q1, q2, q3 = [float(v) for v in self.positions]
        points = self._estimate_arm_points()
        ee_center = points[-2]
        wrist_pitch = -q1 - q2 - q3
        x_axis = self._rotate_z(self._rotate_y(np.array([1.0, 0.0, 0.0], dtype=np.float32), wrist_pitch), q0)
        y_axis = self._rotate_z(np.array([0.0, 1.0, 0.0], dtype=np.float32), q0)
        z_axis = self._rotate_z(self._rotate_y(np.array([0.0, 0.0, 1.0], dtype=np.float32), wrist_pitch), q0)
        center = ee_center + x_axis * 0.04
        return center, x_axis, y_axis, z_axis

    def _target_inside_gripper(self):
        center, x_axis, y_axis, z_axis = self._estimate_gripper_frame()
        delta = self.target_position - center
        local_x = float(np.dot(delta, x_axis))
        local_y = float(np.dot(delta, y_axis))
        local_z = float(np.dot(delta, z_axis))
        enclosed = (
            abs(local_x) <= float(self.get_parameter('grasp_enclosure_x_tolerance_m').value)
            and abs(local_y) <= float(self.get_parameter('grasp_enclosure_y_tolerance_m').value)
            and abs(local_z) <= float(self.get_parameter('grasp_enclosure_z_tolerance_m').value)
        )
        return enclosed, {'local_x': local_x, 'local_y': local_y, 'local_z': local_z}

    def _strict_grasp_success(self, enclosed):
        if self.gripper_closed and enclosed:
            if self.grasp_stable_count == 0:
                self.grasp_start_capture = self._estimate_capture_point().copy()
            self.grasp_stable_count += 1
        else:
            self.grasp_stable_count = 0
            self.grasp_start_capture = None
        follow_motion = 0.0
        if self.grasp_start_capture is not None:
            follow_motion = float(np.linalg.norm(self._estimate_capture_point() - self.grasp_start_capture))
        return (
            self.grasp_stable_count >= int(self.get_parameter('grasp_stable_steps_required').value)
            and follow_motion >= float(self.get_parameter('grasp_follow_motion_m').value)
        )

    def _joint_axis_progress_reward(self, previous_points, current_points):
        reward = 0.0
        target = self.target_position
        for index, (prev, cur) in enumerate(zip(previous_points[1:], current_points[1:])):
            prev_error = target - prev
            cur_error = target - cur
            if index == 0:
                prev_axis = float(np.linalg.norm(prev_error[:2]))
                cur_axis = float(np.linalg.norm(cur_error[:2]))
                weight = 1.4
            elif index == 1:
                prev_axis = float(np.linalg.norm(prev_error))
                cur_axis = float(np.linalg.norm(cur_error))
                weight = 1.0
            else:
                prev_axis = abs(float(prev_error[2])) + 0.5 * float(np.linalg.norm(prev_error[:2]))
                cur_axis = abs(float(cur_error[2])) + 0.5 * float(np.linalg.norm(cur_error[:2]))
                weight = 0.8
            reward += weight * (prev_axis - cur_axis)
        return reward

    def _record_episode_step(self, action, reward, distance, enclosed, close_requested, success):
        self.episode_trace.append({
            't': time.time(),
            'q': [float(v) for v in self.positions],
            'action': [float(v) for v in np.asarray(action, dtype=np.float32)],
            'target': [float(v) for v in self.target_position],
            'capture': [float(v) for v in self._estimate_capture_point()],
            'reward': float(reward),
            'distance': float(distance),
            'enclosed': bool(enclosed),
            'close_requested': bool(close_requested),
            'success': bool(success),
        })

    def _record_success_reference(self, distance, enclosure_details):
        output_dir = Path(self.get_parameter('success_reference_dir').value).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            'timestamp': time.time(),
            'distance': float(distance),
            'target': [float(v) for v in self.target_position],
            'final_q': [float(v) for v in self.positions],
            'capture': [float(v) for v in self._estimate_capture_point()],
            'enclosure': enclosure_details,
            'trace': self.episode_trace[-80:],
        }
        with (output_dir / 'success_references.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(payload, ensure_ascii=True) + '\n')

    @staticmethod
    def _rotate_y(vector, angle):
        c = math.cos(angle)
        s = math.sin(angle)
        x, y, z = vector
        return np.array([c * x + s * z, y, -s * x + c * z], dtype=np.float32)

    @staticmethod
    def _rotate_z(vector, angle):
        c = math.cos(angle)
        s = math.sin(angle)
        x, y, z = vector
        return np.array([c * x - s * y, s * x + c * y, z], dtype=np.float32)

    def _send_joint_positions(self, positions, wait, duration_sec=None):
        point = JointTrajectoryPoint()
        point.positions = [float(v) for v in positions]
        duration = (
            float(self.get_parameter('move_duration_sec').value)
            if duration_sec is None
            else float(duration_sec)
        )
        point.time_from_start.sec = int(duration)
        point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINT_NAMES
        goal.trajectory.points = [point]

        future = self.action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()
        if not goal_handle or not goal_handle.accepted:
            raise RuntimeError('Arm trajectory goal rejected')

        if wait:
            result_future = goal_handle.get_result_async()
            rclpy.spin_until_future_complete(self, result_future)

    def _publish_gripper(self, command):
        msg = String()
        msg.data = command
        self.gripper_pub.publish(msg)

    def _publish_target_position(self):
        msg = Point()
        msg.x = float(self.target_position[0])
        msg.y = float(self.target_position[1])
        msg.z = float(self.target_position[2])
        for _ in range(3):
            self.target_pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.01)

    def _reset_target_box_pose(self):
        self._set_target_box_pose(self.target_position)

    def _set_target_box_pose(self, position):
        world = self.get_parameter('world_name').value
        model = self.get_parameter('target_model_name').value
        request = (
            f'name: "{model}" '
            f'position {{ x: {position[0]:.5f} '
            f'y: {position[1]:.5f} '
            f'z: {position[2]:.5f} }} '
            'orientation { w: 1.0 }'
        )
        result = subprocess.run(
            [
                'gz', 'service',
                '-s', f'/world/{world}/set_pose',
                '--reqtype', 'gz.msgs.Pose',
                '--reptype', 'gz.msgs.Boolean',
                '--timeout', '1000',
                '--req', request,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            self.get_logger().warn(f'Failed to reset target_box pose through Gazebo service: {detail}')

    def publish_metrics(self, metrics):
        msg = String()
        msg.data = json.dumps(metrics, ensure_ascii=True)
        self.metrics_pub.publish(msg)


class MetricsRecorder:
    FIELDNAMES = [
        'algorithm',
        'episode',
        'total_steps',
        'episode_reward',
        'success',
        'safety_abort',
        'safety_abort_count',
        'safety_reason',
        'final_distance',
        'best_distance',
        'target_x',
        'close_count',
        'final_enclosed',
        'grasp_stable_count',
        'noise_std',
        'actor_loss',
        'critic_loss',
        'replay_size',
    ]

    def __init__(self, output_dir):
        self.output_dir = Path(output_dir).expanduser()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / 'ddpg_training_metrics.csv'
        self.latest_path = self.output_dir / 'latest_metrics.json'
        self._csv_file = self.csv_path.open('w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()

    def write(self, metrics):
        row = {name: metrics.get(name, '') for name in self.FIELDNAMES}
        self._writer.writerow(row)
        self._csv_file.flush()
        with self.latest_path.open('w', encoding='utf-8') as stream:
            json.dump(metrics, stream, indent=2, sort_keys=True)

    def close(self):
        self._csv_file.close()


def train(node):
    episodes = int(node.get_parameter('episodes').value)
    max_steps = int(node.get_parameter('max_steps').value)
    batch_size = int(node.get_parameter('batch_size').value)
    warmup_steps = int(node.get_parameter('warmup_steps').value)
    replay = ReplayBuffer(int(node.get_parameter('replay_capacity').value))
    agent = DDPGAgent(node.state_dim, node.action_dim)

    total_steps = 0
    best_distance = float('inf')
    checkpoint_dir = Path(node.get_parameter('checkpoint_dir').value).expanduser()
    recorder = MetricsRecorder(node.get_parameter('metrics_dir').value)
    node.get_logger().info(f'DDPG metrics CSV: {recorder.csv_path}')
    node.get_logger().info(f'DDPG latest metrics JSON: {recorder.latest_path}')

    try:
        for episode in range(episodes):
            state = node.reset()
            episode_reward = 0.0
            success = False
            last_distance = float('inf')
            close_count = 0
            safety_abort = False
            safety_reason = ''
            final_enclosed = False
            grasp_stable_count = 0
            actor_losses = []
            critic_losses = []
            noise_start = float(node.get_parameter('noise_start').value)
            noise_end = float(node.get_parameter('noise_end').value)
            noise_std = max(noise_end, noise_start * (1.0 - episode / max(1, episodes)))

            for step in range(max_steps):
                if total_steps < warmup_steps:
                    action = np.random.uniform(-1.0, 1.0, size=node.action_dim).astype(np.float32)
                else:
                    action = agent.act(state, noise_std)

                next_state, reward, done, info = node.step(action)
                replay.push(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward
                last_distance = info['distance']
                close_count = info['close_count']
                final_enclosed = bool(info.get('enclosed', False))
                grasp_stable_count = int(info.get('grasp_stable_count', 0))
                total_steps += 1

                if len(replay) >= batch_size:
                    actor_loss, critic_loss = agent.update(replay, batch_size)
                    actor_losses.append(actor_loss)
                    critic_losses.append(critic_loss)

                if done:
                    success = bool(info.get('success', done))
                    safety_abort = bool(info.get('safety_abort', False))
                    safety_reason = str(info.get('safety_reason', ''))
                    break

            if last_distance < best_distance:
                best_distance = last_distance
                agent.save(checkpoint_dir)

            metrics = {
                'algorithm': 'DDPG',
                'episode': episode,
                'total_steps': total_steps,
                'episode_reward': round(float(episode_reward), 6),
                'success': bool(success),
                'safety_abort': bool(safety_abort),
                'safety_abort_count': int(node.safety_abort_count),
                'safety_reason': safety_reason,
                'final_distance': round(float(last_distance), 6),
                'best_distance': round(float(best_distance), 6),
                'target_x': round(float(node.target_position[0]), 6),
                'close_count': int(close_count),
                'final_enclosed': bool(final_enclosed),
                'grasp_stable_count': int(grasp_stable_count),
                'noise_std': round(float(noise_std), 6),
                'actor_loss': round(float(np.mean(actor_losses)), 6) if actor_losses else '',
                'critic_loss': round(float(np.mean(critic_losses)), 6) if critic_losses else '',
                'replay_size': len(replay),
            }
            recorder.write(metrics)
            node.publish_metrics(metrics)

            node.get_logger().info(
                'episode=%04d reward=%7.3f success=%s distance=%.4f best=%.4f '
                'target_x=%.3f closes=%d noise=%.3f safety_abort=%s'
                % (
                    episode,
                    episode_reward,
                    success,
                    last_distance,
                    best_distance,
                    node.target_position[0],
                    close_count,
                    noise_std,
                    safety_abort,
                )
            )
    finally:
        recorder.close()

    agent.save(checkpoint_dir)
    node.get_logger().info(f'DDPG training complete, checkpoints saved to {checkpoint_dir}')


def main(args=None):
    if TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f'PyTorch is required for DDPG training: {TORCH_IMPORT_ERROR}')
    rclpy.init(args=args)
    node = GraspTrainingEnv()
    try:
        node.wait_ready()
        train(node)
    except KeyboardInterrupt:
        node.get_logger().info('DDPG training interrupted by user')
    except Exception as exc:
        node.get_logger().error(str(exc))
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

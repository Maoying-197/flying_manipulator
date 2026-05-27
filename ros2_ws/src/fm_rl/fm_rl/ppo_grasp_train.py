import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import rclpy
from std_msgs.msg import String

from .ddpg_grasp_train import GraspTrainingEnv, TORCH_IMPORT_ERROR
from .ddpg_grasp_train import JOINT_LIMITS

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.distributions import Normal
except ImportError as exc:  # pragma: no cover - handled at runtime.
    torch = None
    TORCH_IMPORT_ERROR = exc


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, initial_std=0.25, min_std=0.06, max_std=0.35):
        super().__init__()
        self.min_log_std = float(np.log(min_std))
        self.max_log_std = float(np.log(max_std))
        self.shared = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.mu = nn.Linear(128, action_dim)
        self.value = nn.Linear(128, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(np.log(initial_std))))

    def forward(self, state):
        features = self.shared(state)
        mu = torch.tanh(self.mu(features))
        value = self.value(features)
        log_std = torch.clamp(self.log_std, self.min_log_std, self.max_log_std)
        std = torch.exp(log_std).expand_as(mu)
        return mu, std, value

    def mean_std(self):
        log_std = torch.clamp(self.log_std, self.min_log_std, self.max_log_std)
        return float(torch.exp(log_std).mean().item())

    def act(self, state):
        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            mu, std, value = self(state_t)
            dist = Normal(mu, std)
            raw_action = dist.sample()
            clipped_action = torch.clamp(raw_action, -1.0, 1.0)
            log_prob = dist.log_prob(clipped_action).sum(dim=-1)
        return (
            clipped_action.squeeze(0).cpu().numpy().astype(np.float32),
            float(log_prob.item()),
            float(value.item()),
        )

    def evaluate(self, states, actions):
        mu, std, values = self(states)
        dist = Normal(mu, std)
        log_probs = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_probs, values.squeeze(-1), entropy


class PpoMetricsRecorder:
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
        self.csv_path = self.output_dir / 'ppo_training_metrics.csv'
        self.latest_path = self.output_dir / 'latest_ppo_metrics.json'
        self._csv_file = self.csv_path.open('w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()

    def write(self, metrics):
        self._writer.writerow({name: metrics.get(name, '') for name in self.FIELDNAMES})
        self._csv_file.flush()
        with self.latest_path.open('w', encoding='utf-8') as stream:
            json.dump(metrics, stream, indent=2, sort_keys=True)

    def close(self):
        self._csv_file.close()


def compute_gae(rewards, values, dones, gamma, lam):
    advantages = []
    gae = 0.0
    next_value = 0.0
    for step in reversed(range(len(rewards))):
        mask = 1.0 - float(dones[step])
        delta = rewards[step] + gamma * next_value * mask - values[step]
        gae = delta + gamma * lam * mask * gae
        advantages.insert(0, gae)
        next_value = values[step]
    advantages = np.asarray(advantages, dtype=np.float32)
    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def load_success_imitation_samples(path, max_samples):
    path = Path(path).expanduser()
    if not path.exists() or max_samples <= 0:
        return []
    samples = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        for step in payload.get('trace', []):
            q = np.asarray(step.get('q', []), dtype=np.float32)
            action = np.asarray(step.get('action', []), dtype=np.float32)
            target = np.asarray(step.get('target', []), dtype=np.float32)
            capture = np.asarray(step.get('capture', []), dtype=np.float32)
            if q.shape != (4,) or action.shape != (5,) or target.shape != (3,) or capture.shape != (3,):
                continue
            error = target - capture
            normalized_q = (q - JOINT_LIMITS[:, 0]) / (JOINT_LIMITS[:, 1] - JOINT_LIMITS[:, 0])
            state = np.concatenate([
                normalized_q * 2.0 - 1.0,
                target,
                error,
                np.asarray([np.linalg.norm(error)], dtype=np.float32),
            ]).astype(np.float32)
            samples.append((state, np.clip(action, -1.0, 1.0).astype(np.float32)))
    if len(samples) > max_samples:
        samples = random.sample(samples, max_samples)
    return samples


def train(node):
    node.declare_parameter('ppo_epochs', 6)
    node.declare_parameter('ppo_clip_ratio', 0.20)
    node.declare_parameter('ppo_gamma', 0.98)
    node.declare_parameter('ppo_gae_lambda', 0.95)
    node.declare_parameter('ppo_lr', 3e-4)
    node.declare_parameter('ppo_entropy_coef', 0.01)
    node.declare_parameter('ppo_value_coef', 0.5)
    node.declare_parameter('ppo_minibatch_size', 64)
    node.declare_parameter('ppo_rollout_episodes', 6)
    node.declare_parameter('ppo_initial_std', 0.25)
    node.declare_parameter('ppo_min_std', 0.06)
    node.declare_parameter('ppo_max_std', 0.35)
    node.declare_parameter('imitation_enabled', True)
    node.declare_parameter(
        'imitation_reference_file',
        '/home/chris/project/flying_manipulator/logs/ppo_arm_only_grasp_success_refs/success_references.jsonl',
    )
    node.declare_parameter('imitation_max_samples', 4000)
    node.declare_parameter('imitation_batch_size', 64)
    node.declare_parameter('imitation_coef', 0.12)

    episodes = int(node.get_parameter('episodes').value)
    max_steps = int(node.get_parameter('max_steps').value)
    epochs = int(node.get_parameter('ppo_epochs').value)
    clip_ratio = float(node.get_parameter('ppo_clip_ratio').value)
    gamma = float(node.get_parameter('ppo_gamma').value)
    gae_lambda = float(node.get_parameter('ppo_gae_lambda').value)
    entropy_coef = float(node.get_parameter('ppo_entropy_coef').value)
    value_coef = float(node.get_parameter('ppo_value_coef').value)
    minibatch_size = int(node.get_parameter('ppo_minibatch_size').value)
    rollout_episodes = int(node.get_parameter('ppo_rollout_episodes').value)

    policy = ActorCritic(
        node.state_dim,
        node.action_dim,
        initial_std=float(node.get_parameter('ppo_initial_std').value),
        min_std=float(node.get_parameter('ppo_min_std').value),
        max_std=float(node.get_parameter('ppo_max_std').value),
    )
    optimizer = optim.Adam(policy.parameters(), lr=float(node.get_parameter('ppo_lr').value))
    checkpoint_dir = Path(node.get_parameter('checkpoint_dir').value).expanduser()
    metrics_dir = Path(node.get_parameter('metrics_dir').value).expanduser()
    recorder = PpoMetricsRecorder(metrics_dir)
    node.get_logger().info(f'PPO metrics CSV: {recorder.csv_path}')
    node.get_logger().info(f'PPO latest metrics JSON: {recorder.latest_path}')
    imitation_samples = []
    if bool(node.get_parameter('imitation_enabled').value):
        imitation_samples = load_success_imitation_samples(
            node.get_parameter('imitation_reference_file').value,
            int(node.get_parameter('imitation_max_samples').value),
        )
        node.get_logger().info(
            f'PPO imitation samples loaded: {len(imitation_samples)} from '
            f'{node.get_parameter("imitation_reference_file").value}'
        )

    total_steps = 0
    best_distance = float('inf')
    episode = 0

    try:
        while episode < episodes:
            states = []
            actions = []
            log_probs = []
            values = []
            rewards = []
            dones = []
            actor_losses = []
            critic_losses = []
            rollout_metrics = []

            for _ in range(rollout_episodes):
                if episode >= episodes:
                    break
                state = node.reset()
                episode_reward = 0.0
                success = False
                safety_abort = False
                safety_reason = ''
                final_distance = float('inf')
                close_count = 0
                final_enclosed = False
                grasp_stable_count = 0

                for _step in range(max_steps):
                    action, log_prob, value = policy.act(state)
                    next_state, reward, done, info = node.step(action)
                    states.append(state)
                    actions.append(action)
                    log_probs.append(log_prob)
                    values.append(value)
                    rewards.append(float(reward))
                    dones.append(bool(done))
                    state = next_state
                    episode_reward += float(reward)
                    final_distance = info['distance']
                    close_count = info['close_count']
                    final_enclosed = bool(info.get('enclosed', False))
                    grasp_stable_count = int(info.get('grasp_stable_count', 0))
                    total_steps += 1
                    if done:
                        success = bool(info.get('success', done))
                        safety_abort = bool(info.get('safety_abort', False))
                        safety_reason = str(info.get('safety_reason', ''))
                        break

                if final_distance < best_distance:
                    best_distance = final_distance
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(policy.state_dict(), checkpoint_dir / 'ppo_grasp_actor_critic.pt')

                metrics = {
                    'algorithm': 'PPO',
                    'episode': episode,
                    'total_steps': total_steps,
                    'episode_reward': round(float(episode_reward), 6),
                    'success': bool(success),
                    'safety_abort': bool(safety_abort),
                    'safety_abort_count': int(node.safety_abort_count),
                    'safety_reason': safety_reason,
                    'final_distance': round(float(final_distance), 6),
                    'best_distance': round(float(best_distance), 6),
                    'target_x': round(float(node.target_position[0]), 6),
                    'close_count': int(close_count),
                    'final_enclosed': bool(final_enclosed),
                    'grasp_stable_count': int(grasp_stable_count),
                    'noise_std': round(policy.mean_std(), 6),
                    'actor_loss': '',
                    'critic_loss': '',
                    'replay_size': len(states),
                }
                rollout_metrics.append(metrics)
                node.get_logger().info(
                    'PPO episode=%04d reward=%7.3f success=%s distance=%.4f best=%.4f closes=%d safety_abort=%s'
                    % (episode, episode_reward, success, final_distance, best_distance, close_count, safety_abort)
                )
                episode += 1

            if not states:
                continue

            advantages, returns = compute_gae(rewards, values, dones, gamma, gae_lambda)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32)
            actions_t = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
            old_log_probs_t = torch.as_tensor(np.asarray(log_probs), dtype=torch.float32)
            advantages_t = torch.as_tensor(advantages, dtype=torch.float32)
            returns_t = torch.as_tensor(returns, dtype=torch.float32)

            indices = np.arange(len(states))
            imitation_batch_size = int(node.get_parameter('imitation_batch_size').value)
            imitation_coef = float(node.get_parameter('imitation_coef').value)
            for _epoch in range(epochs):
                np.random.shuffle(indices)
                for start in range(0, len(indices), minibatch_size):
                    batch = indices[start:start + minibatch_size]
                    new_log_probs, values_pred, entropy = policy.evaluate(states_t[batch], actions_t[batch])
                    ratio = torch.exp(new_log_probs - old_log_probs_t[batch])
                    unclipped = ratio * advantages_t[batch]
                    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages_t[batch]
                    actor_loss = -torch.min(unclipped, clipped).mean()
                    critic_loss = F.mse_loss(values_pred, returns_t[batch])
                    imitation_loss = torch.zeros((), dtype=torch.float32)
                    if imitation_samples and imitation_coef > 0.0:
                        sample_batch = random.sample(
                            imitation_samples,
                            min(imitation_batch_size, len(imitation_samples)),
                        )
                        imitation_states = torch.as_tensor(
                            np.asarray([item[0] for item in sample_batch]),
                            dtype=torch.float32,
                        )
                        imitation_actions = torch.as_tensor(
                            np.asarray([item[1] for item in sample_batch]),
                            dtype=torch.float32,
                        )
                        imitation_mu, _, _ = policy(imitation_states)
                        imitation_loss = F.mse_loss(imitation_mu, imitation_actions)
                    loss = (
                        actor_loss
                        + value_coef * critic_loss
                        - entropy_coef * entropy.mean()
                        + imitation_coef * imitation_loss
                    )

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                    actor_losses.append(float(actor_loss.item()))
                    critic_losses.append(float(critic_loss.item()))

            mean_actor_loss = round(float(np.mean(actor_losses)), 6) if actor_losses else ''
            mean_critic_loss = round(float(np.mean(critic_losses)), 6) if critic_losses else ''
            for metrics in rollout_metrics:
                metrics['actor_loss'] = mean_actor_loss
                metrics['critic_loss'] = mean_critic_loss
                metrics['noise_std'] = round(policy.mean_std(), 6)
                recorder.write(metrics)
                node.publish_metrics(metrics)

    finally:
        recorder.close()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), checkpoint_dir / 'ppo_grasp_actor_critic.pt')
    node.get_logger().info(f'PPO training complete, checkpoint saved to {checkpoint_dir}')


def main(args=None):
    if TORCH_IMPORT_ERROR is not None:
        raise RuntimeError(f'PyTorch is required for PPO training: {TORCH_IMPORT_ERROR}')
    rclpy.init(args=args)
    node = GraspTrainingEnv()
    try:
        node.wait_ready()
        train(node)
    except KeyboardInterrupt:
        node.get_logger().info('PPO training interrupted by user')
    except Exception as exc:
        node.get_logger().error(str(exc))
        sys.exit(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

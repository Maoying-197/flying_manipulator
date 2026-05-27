import json
from collections import deque

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def sparkline(values, width=48, lower_is_better=False):
    if not values:
        return ''
    data = list(values)[-width:]
    if lower_is_better:
        data = [-value for value in data]
    lo = min(data)
    hi = max(data)
    chars = '._:-=+*#'
    if hi - lo < 1e-9:
        return chars[0] * len(data)
    return ''.join(chars[int((value - lo) / (hi - lo) * (len(chars) - 1))] for value in data)


class DdpgTrainingMonitor(Node):
    def __init__(self):
        super().__init__('ddpg_training_monitor')
        self.declare_parameter('metrics_topic', '/fm_rl/training_metrics')
        self.declare_parameter('history_size', 80)

        size = int(self.get_parameter('history_size').value)
        self.rewards = deque(maxlen=size)
        self.distances = deque(maxlen=size)
        self.successes = deque(maxlen=size)
        self.closes = deque(maxlen=size)
        self.last = None

        self.sub = self.create_subscription(
            String,
            self.get_parameter('metrics_topic').value,
            self._on_metrics,
            10,
        )
        self.get_logger().info(
            f'Watching DDPG metrics on {self.get_parameter("metrics_topic").value}'
        )

    def _on_metrics(self, msg):
        try:
            metrics = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Ignoring invalid metrics JSON: {exc}')
            return

        self.last = metrics
        self.rewards.append(float(metrics.get('episode_reward', 0.0)))
        self.distances.append(float(metrics.get('final_distance', 0.0)))
        self.successes.append(1.0 if metrics.get('success', False) else 0.0)
        self.closes.append(float(metrics.get('close_count', 0.0)))
        self._render()

    def _render(self):
        if self.last is None:
            return
        recent = list(self.successes)[-20:]
        success_rate = 100.0 * sum(recent) / max(1, len(recent))
        print('\033[2J\033[H', end='')
        print('DDPG Grasp Training Monitor')
        print('-' * 72)
        print(
            'episode={episode} steps={total_steps} reward={episode_reward} '
            'success={success} distance={final_distance} best={best_distance}'.format(**self.last)
        )
        print(
            'target_x={target_x} closes={close_count} noise={noise_std} '
            'actor_loss={actor_loss} critic_loss={critic_loss} replay={replay_size}'.format(**self.last)
        )
        print(f'recent_success_rate_20={success_rate:.1f}%')
        print('-' * 72)
        print('reward    ', sparkline(self.rewards))
        print('distance  ', sparkline(self.distances, lower_is_better=True))
        print('success   ', sparkline(self.successes))
        print('closes    ', sparkline(self.closes))
        print('-' * 72)
        print('CSV: ~/project/flying_manipulator/logs/ddpg_grasp/ddpg_training_metrics.csv')


def main(args=None):
    rclpy.init(args=args)
    node = DdpgTrainingMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

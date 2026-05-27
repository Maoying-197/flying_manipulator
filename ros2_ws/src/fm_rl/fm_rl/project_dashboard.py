import csv
import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_msgs.msg import String

try:
    from px4_msgs.msg import VehicleLocalPosition, VehicleStatus
except ImportError:  # Allows the static dashboard to start before PX4 messages are sourced.
    VehicleLocalPosition = None
    VehicleStatus = None


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Flying Manipulator Dashboard</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #eef2f3;
      --panel: #ffffff;
      --ink: #1b2630;
      --muted: #62717d;
      --line: #d5dde2;
      --blue: #2b7bbb;
      --green: #1f9d72;
      --orange: #e58b25;
      --red: #d4514c;
      --violet: #6f58c9;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: var(--bg);
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      padding: 14px 18px;
      background: #18232d;
      color: white;
    }
    h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: 0; }
    .status { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; font-size: 13px; }
    .pill {
      border: 1px solid rgba(255,255,255,.24);
      border-radius: 999px;
      padding: 5px 9px;
      background: rgba(255,255,255,.08);
      white-space: nowrap;
    }
    main { padding: 14px; display: grid; gap: 14px; }
    .grid { display: grid; gap: 14px; }
    .cols-2 { grid-template-columns: minmax(0, 1.1fr) minmax(0, .9fr); }
    .cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px;
      min-width: 0;
    }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .flow {
      display: grid;
      grid-template-columns: repeat(7, minmax(90px, 1fr));
      gap: 8px;
      align-items: stretch;
    }
    .node {
      min-height: 74px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px;
      display: grid;
      align-content: start;
      gap: 4px;
      background: #f8fafb;
      position: relative;
    }
    .node.active { border-color: var(--green); box-shadow: inset 0 0 0 2px rgba(31,157,114,.12); }
    .node.warn { border-color: var(--orange); box-shadow: inset 0 0 0 2px rgba(229,139,37,.12); }
    .node.fail { border-color: var(--red); box-shadow: inset 0 0 0 2px rgba(212,81,76,.12); }
    .node b { font-size: 13px; }
    .node span { font-size: 12px; color: var(--muted); }
    .kv { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 10px;
      background: #fbfcfd;
      min-height: 68px;
    }
    .metric label { display: block; color: var(--muted); font-size: 12px; margin-bottom: 4px; }
    .metric strong { font-size: 20px; white-space: nowrap; }
    .metric small { display: block; color: var(--muted); margin-top: 2px; }
    .chart { width: 100%; height: 210px; border: 1px solid var(--line); border-radius: 8px; background: #fbfcfd; }
    .mini { height: 140px; }
    svg text { fill: var(--muted); font-size: 11px; }
    .bars { display: grid; gap: 8px; }
    .bar { display: grid; grid-template-columns: 150px minmax(0, 1fr) 64px; gap: 8px; align-items: center; font-size: 12px; }
    .track { height: 10px; border-radius: 999px; background: #e5eaee; overflow: hidden; }
    .fill { height: 100%; background: var(--blue); width: 50%; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 6px 4px; border-bottom: 1px solid var(--line); text-align: left; }
    th { color: var(--muted); font-weight: 600; }
    @media (max-width: 1100px) {
      .cols-2, .cols-3 { grid-template-columns: 1fr; }
      .flow { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
  </style>
</head>
<body>
  <header>
    <h1>无人机机械臂实时追踪面板</h1>
    <div class="status">
      <span class="pill" id="heartbeat">waiting</span>
      <span class="pill" id="phase">phase: -</span>
      <span class="pill" id="updated">updated: -</span>
    </div>
  </header>
  <main>
    <section>
      <h2>软件架构同步追踪</h2>
      <div class="flow" id="flow"></div>
    </section>

    <div class="grid cols-3">
      <section>
        <h2>飞行状态</h2>
        <div class="kv" id="flightMetrics"></div>
      </section>
      <section>
        <h2>机械臂状态</h2>
        <div class="bars" id="jointBars"></div>
      </section>
      <section>
        <h2>强化学习当前指标</h2>
        <div class="kv" id="rlMetrics"></div>
      </section>
    </div>

    <section>
      <h2>训练监控参数</h2>
      <div class="kv" id="trainingWatch"></div>
    </section>

    <div class="grid cols-2">
      <section>
        <h2>实时数据流 XY / 高度</h2>
        <svg class="chart" id="poseChart"></svg>
      </section>
      <section>
        <h2>Topic 数据流</h2>
        <table id="topics"></table>
      </section>
    </div>

    <div class="grid cols-2">
      <section>
        <h2>奖励与成功率</h2>
        <svg class="chart" id="rewardChart"></svg>
      </section>
      <section>
        <h2>距离收敛曲线</h2>
        <svg class="chart" id="distanceChart"></svg>
      </section>
    </div>

    <div class="grid cols-2">
      <section>
        <h2>优化 / 探索 / 经验池趋势</h2>
        <svg class="chart" id="auxChart"></svg>
      </section>
      <section>
        <h2>实时快照文件</h2>
        <div class="kv" id="snapshotMetrics"></div>
      </section>
    </div>
  </main>

<script>
const colors = {
  blue: '#2b7bbb', green: '#1f9d72', orange: '#e58b25',
  red: '#d4514c', violet: '#6f58c9', gray: '#9aa6ad'
};

function fmt(v, digits=3) {
  if (v === null || v === undefined || v === '') return '-';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (Number.isFinite(Number(v))) return Number(v).toFixed(digits);
  return String(v);
}

function metric(label, value, sub='') {
  return `<div class="metric"><label>${label}</label><strong>${value}</strong><small>${sub}</small></div>`;
}

function setFlow(stages) {
  const el = document.getElementById('flow');
  el.innerHTML = stages.map(s => `<div class="node ${s.state}">
    <b>${s.name}</b><span>${s.detail}</span>
  </div>`).join('');
}

function setMetrics(id, rows) {
  document.getElementById(id).innerHTML = rows.map(r => metric(r[0], r[1], r[2] || '')).join('');
}

function setJoints(joints) {
  const el = document.getElementById('jointBars');
  if (!joints || !joints.length) {
    el.innerHTML = '<div class="metric"><label>joint_states</label><strong>-</strong><small>waiting</small></div>';
    return;
  }
  el.innerHTML = joints.map(j => {
    const pos = Math.max(-Math.PI, Math.min(Math.PI, Number(j.position || 0)));
    const pct = ((pos + Math.PI) / (2 * Math.PI) * 100).toFixed(1);
    return `<div class="bar"><span>${j.name}</span><div class="track"><div class="fill" style="width:${pct}%"></div></div><span>${fmt(pos,2)}</span></div>`;
  }).join('');
}

function polyline(points, w, h, pad, key, minV=null, maxV=null) {
  const values = points.map(p => Number(p[key])).filter(Number.isFinite);
  if (!values.length) return '';
  const min = minV ?? Math.min(...values);
  const max = maxV ?? Math.max(...values);
  const span = Math.max(1e-9, max - min);
  const n = points.length;
  return points.map((p, i) => {
    const v = Number(p[key]);
    const x = pad + (n <= 1 ? 0 : i / (n - 1) * (w - 2 * pad));
    const y = h - pad - ((v - min) / span) * (h - 2 * pad);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(' ');
}

function drawLineChart(id, series, labels) {
  const svg = document.getElementById(id);
  const w = svg.clientWidth || 600;
  const h = svg.clientHeight || 210;
  const pad = 34;
  const all = [];
  series.forEach(s => s.data.forEach(p => { const v = Number(p[s.key]); if (Number.isFinite(v)) all.push(v); }));
  const min = all.length ? Math.min(...all) : 0;
  const max = all.length ? Math.max(...all) : 1;
  let body = `<rect x="0" y="0" width="${w}" height="${h}" fill="#fbfcfd"/>
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <text x="${pad}" y="18">${fmt(max,2)}</text><text x="${pad}" y="${h-8}">${fmt(min,2)}</text>`;
  series.forEach((s) => {
    if (!s.data.length) return;
    body += `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${polyline(s.data, w, h, pad, s.key, min, max)}"/>`;
  });
  body += labels.map((l, i) => `<text x="${w - 170}" y="${24 + i * 16}" fill="${l.color}">${l.name}</text>`).join('');
  svg.innerHTML = body;
}

function drawNormalizedChart(id, series, labels) {
  const svg = document.getElementById(id);
  const w = svg.clientWidth || 600;
  const h = svg.clientHeight || 210;
  const pad = 34;
  let body = `<rect x="0" y="0" width="${w}" height="${h}" fill="#fbfcfd"/>
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <text x="${pad}" y="18">normalized trends</text><text x="${pad}" y="${h-8}">low</text>`;
  series.forEach((s) => {
    const pts = s.data.filter(p => Number.isFinite(Number(p[s.key])));
    if (!pts.length) return;
    const values = pts.map(p => Number(p[s.key]));
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const span = Math.max(1e-9, hi - lo);
    const line = pts.map((p, i) => {
      const x = pad + (pts.length <= 1 ? 0 : i / (pts.length - 1) * (w - 2 * pad));
      const y = h - pad - ((Number(p[s.key]) - lo) / span) * (h - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    body += `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${line}"/>`;
  });
  body += labels.map((l, i) => `<text x="${w - 190}" y="${24 + i * 16}" fill="${l.color}">${l.name}</text>`).join('');
  svg.innerHTML = body;
}

function drawPose(state) {
  const svg = document.getElementById('poseChart');
  const w = svg.clientWidth || 600;
  const h = svg.clientHeight || 210;
  const pad = 34;
  const target = state.target || {};
  const uav = state.flight.world_position || {};
  const xmin = -0.8, xmax = 1.4, ymin = -1.2, ymax = 0.8;
  const sx = x => pad + (x - xmin) / (xmax - xmin) * (w - 2 * pad);
  const sy = y => h - pad - (y - ymin) / (ymax - ymin) * (h - 2 * pad);
  const tx = sx(Number(target.x || 0)), ty = sy(Number(target.y || 0));
  const ux = sx(Number(uav.x || 0)), uy = sy(Number(uav.y || 0));
  const z = Number(uav.z || 0);
  const desiredZ = Number((state.flight.desired_hover || {}).z || 0);
  const altitudePct = Math.max(0, Math.min(1, z / Math.max(0.01, desiredZ + 0.7)));
  svg.innerHTML = `<rect x="0" y="0" width="${w}" height="${h}" fill="#fbfcfd"/>
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h-pad}" stroke="#d5dde2"/>
    <text x="${pad}" y="18">world XY</text>
    <circle cx="${tx}" cy="${ty}" r="8" fill="${colors.orange}"/><text x="${tx+10}" y="${ty+4}">target</text>
    <circle cx="${ux}" cy="${uy}" r="9" fill="${colors.blue}"/><text x="${ux+12}" y="${uy+4}">uav</text>
    <line x1="${tx}" y1="${ty}" x2="${ux}" y2="${uy}" stroke="${colors.red}" stroke-dasharray="4 4"/>
    <rect x="${w-46}" y="${pad}" width="16" height="${h-2*pad}" rx="8" fill="#e5eaee"/>
    <rect x="${w-46}" y="${h-pad-altitudePct*(h-2*pad)}" width="16" height="${altitudePct*(h-2*pad)}" rx="8" fill="${colors.green}"/>
    <text x="${w-98}" y="${pad+12}">z ${fmt(z,2)} m</text>
    <text x="${w-118}" y="${pad+28}">target ${fmt(desiredZ,2)} m</text>`;
}

function setTopics(rows) {
  document.getElementById('topics').innerHTML = '<tr><th>topic/source</th><th>age</th><th>last value</th></tr>' +
    rows.map(r => `<tr><td>${r.name}</td><td>${r.age}</td><td>${r.value}</td></tr>`).join('');
}

async function tick() {
  try {
    const state = await fetch('/api/state', {cache: 'no-store'}).then(r => r.json());
    document.getElementById('heartbeat').textContent = state.ros_ok ? 'ROS connected' : 'dashboard only';
    document.getElementById('phase').textContent = 'phase: ' + state.phase;
    document.getElementById('updated').textContent = new Date(state.wall_time * 1000).toLocaleTimeString();
    setFlow(state.stages);
    const f = state.flight;
    const wp = f.world_position || {};
    const err = f.hover_error || {};
    setMetrics('flightMetrics', [
      ['armed', fmt(f.armed, 0), 'nav=' + (f.nav_state_name || '-')],
      ['world xyz', `${fmt(wp.x,2)}, ${fmt(wp.y,2)}, ${fmt(wp.z,2)}`, 'm'],
      ['hover error', `${fmt(err.xy,2)} / ${fmt(err.z,2)}`, 'xy / z m'],
      ['velocity', fmt(f.speed,2), 'm/s']
    ]);
    const rl = state.ddpg.latest || {};
    const hist = state.ddpg.history || [];
    const summary = state.ddpg.summary || {};
    setMetrics('rlMetrics', [
      ['algorithm', state.ddpg.algorithm || '-', state.ddpg.source_file || state.ddpg.source || ''],
      ['episode', fmt(rl.episode,0), 'steps=' + fmt(rl.total_steps,0)],
      ['reward', fmt(rl.episode_reward,2), 'success=' + fmt(rl.success,0)],
      ['distance', fmt(rl.final_distance,3), 'best=' + fmt(rl.best_distance,3)],
      ['success rate', fmt(state.ddpg.success_rate_20,1) + '%', 'last 20 episodes'],
      ['loss', `${fmt(rl.actor_loss,2)} / ${fmt(rl.critic_loss,2)}`, 'actor / critic'],
      ['explore', fmt(rl.noise_std,3), 'replay=' + fmt(rl.replay_size,0)]
    ]);
    setMetrics('trainingWatch', [
      ['topic age', summary.topic_age_label || '-', summary.topic_stale ? 'stale: no live metric topic' : 'live'],
      ['rows', `${fmt(summary.rows,0)} / ${fmt(summary.unique_episodes,0)}`, 'rows / unique episodes'],
      ['last20 success', fmt(summary.last20_success_rate,1) + '%', 'goal: rising toward 70%+'],
      ['last20 distance', fmt(summary.last20_distance_avg,3), 'avg final_distance m'],
      ['last50 reward', fmt(summary.last50_reward_avg,2), summary.reward_trend || 'trend'],
      ['last50 distance', fmt(summary.last50_distance_avg,3), summary.distance_trend || 'trend'],
      ['best/min distance', `${fmt(summary.best_distance,3)} / ${fmt(summary.last50_distance_min,3)}`, 'best all / min last50 m'],
      ['close count', fmt(summary.last20_close_avg,2), 'avg close attempts last20'],
      ['noise std', fmt(summary.last20_noise_avg,3), summary.noise_status || 'exploration'],
      ['safety abort', `${fmt(summary.last20_safety_abort_rate,1)}%`, `count=${fmt(summary.safety_abort_count,0)} ${summary.last_safety_reason || ''}`],
      ['convergence', summary.convergence || '-', summary.recommendation || '']
    ]);
    setMetrics('snapshotMetrics', [
      ['snapshot', 'dashboard_state.json', '/home/chris/project/flying_manipulator/logs/dashboard'],
      ['metrics csv', state.ddpg.source_file || '-', '/home/chris/project/flying_manipulator/logs/ddpg_grasp'],
      ['loaded rows', fmt(hist.length,0), `${state.ddpg.algorithm || 'RL'} history`],
      ['phase', state.phase, 'auto inferred']
    ]);
    setJoints(state.arm.joints);
    drawPose(state);
    setTopics(state.topics);
    drawLineChart('rewardChart', [
      {data: hist, key: 'episode_reward', color: colors.blue},
      {data: hist, key: 'success_rate_20', color: colors.green}
    ], [{name:'reward', color:colors.blue}, {name:'success_rate_20', color:colors.green}]);
    drawLineChart('distanceChart', [
      {data: hist, key: 'final_distance', color: colors.red},
      {data: hist, key: 'best_distance', color: colors.green}
    ], [{name:'final_distance', color:colors.red}, {name:'best_distance', color:colors.green}]);
    drawNormalizedChart('auxChart', [
      {data: hist, key: 'actor_loss', color: colors.blue},
      {data: hist, key: 'critic_loss', color: colors.violet},
      {data: hist, key: 'noise_std', color: colors.orange},
      {data: hist, key: 'close_count', color: colors.green},
      {data: hist, key: 'replay_size', color: colors.gray}
    ], [
      {name:'actor_loss', color:colors.blue},
      {name:'critic_loss', color:colors.violet},
      {name:'noise_std', color:colors.orange},
      {name:'close_count', color:colors.green},
      {name:'replay_size', color:colors.gray}
    ]);
  } catch (err) {
    document.getElementById('heartbeat').textContent = 'dashboard disconnected';
  }
}
setInterval(tick, 500);
tick();
</script>
</body>
</html>
"""


def now():
    return time.time()


def safe_float(value, default=None):
    try:
        if value in ('', None):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('true', '1', 'yes')


class SharedDashboardState:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {}

    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def snapshot(self):
        with self.lock:
            return json.loads(json.dumps(self.state))


class ProjectDashboard(Node):
    def __init__(self, shared):
        super().__init__('project_dashboard')
        self.shared = shared
        self.declare_parameter('port', 8765)
        self.declare_parameter('host', '127.0.0.1')
        self.declare_parameter('metrics_dir', str(Path.home() / 'project/flying_manipulator/logs/ddpg_grasp'))
        self.declare_parameter('dashboard_dir', str(Path.home() / 'project/flying_manipulator/logs/dashboard'))
        self.declare_parameter('home_world_x', 1.20)
        self.declare_parameter('home_world_y', -0.80)
        self.declare_parameter('home_world_z', 0.0)
        self.declare_parameter('target_x', -0.35)
        self.declare_parameter('target_y', 0.0)
        self.declare_parameter('target_z', 0.035)
        self.declare_parameter('hover_above_target_m', 0.20)
        self.declare_parameter('history_limit', 500)

        self.home = [
            float(self.get_parameter('home_world_x').value),
            float(self.get_parameter('home_world_y').value),
            float(self.get_parameter('home_world_z').value),
        ]
        self.target = [
            float(self.get_parameter('target_x').value),
            float(self.get_parameter('target_y').value),
            float(self.get_parameter('target_z').value),
        ]
        self.hover_z = self.target[2] + float(self.get_parameter('hover_above_target_m').value)
        self.history_limit = int(self.get_parameter('history_limit').value)
        self.metrics_dir = Path(str(self.get_parameter('metrics_dir').value)).expanduser()
        self.dashboard_dir = Path(str(self.get_parameter('dashboard_dir').value)).expanduser()
        self.dashboard_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_path = self.dashboard_dir / 'dashboard_state.json'

        self.vehicle_status = None
        self.vehicle_status_time = None
        self.vehicle_position = None
        self.vehicle_position_time = None
        self.joints = []
        self.joints_time = None
        self.ddpg_latest = None
        self.ddpg_time = None
        self.ddpg_history = []
        self.metrics_source = 'none'
        self.metrics_source_file = ''
        self.training_algorithm = 'unknown'
        self._csv_mtimes = {}

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        if VehicleStatus is not None and VehicleLocalPosition is not None:
            self.create_subscription(
                VehicleStatus,
                '/fmu/out/vehicle_status_v4',
                self._on_vehicle_status,
                qos,
            )
            self.create_subscription(
                VehicleLocalPosition,
                '/fmu/out/vehicle_local_position_v1',
                self._on_vehicle_local_position,
                qos,
            )
        else:
            self.get_logger().warn('px4_msgs is not importable; PX4 live fields will stay empty.')

        self.create_subscription(JointState, '/joint_states', self._on_joint_states, 10)
        self.create_subscription(String, '/fm_rl/training_metrics', self._on_training_metrics, 10)
        self.create_timer(0.5, self._publish_snapshot)
        self.create_timer(1.0, self._refresh_metrics_file)

    def _on_vehicle_status(self, msg):
        self.vehicle_status = {
            'arming_state': int(msg.arming_state),
            'nav_state': int(msg.nav_state),
            'failsafe': bool(msg.failsafe),
            'pre_flight_checks_pass': bool(msg.pre_flight_checks_pass),
            'accepts_offboard_setpoints': bool(getattr(msg, 'accepts_offboard_setpoints', False)),
            'gcs_connection_lost': bool(getattr(msg, 'gcs_connection_lost', False)),
        }
        self.vehicle_status_time = now()

    def _on_vehicle_local_position(self, msg):
        world_x = self.home[0] + float(msg.y)
        world_y = self.home[1] + float(msg.x)
        world_z = self.home[2] - float(msg.z)
        speed = math.sqrt(float(msg.vx) ** 2 + float(msg.vy) ** 2 + float(msg.vz) ** 2)
        self.vehicle_position = {
            'local_ned': {'x': float(msg.x), 'y': float(msg.y), 'z': float(msg.z)},
            'world_position': {'x': world_x, 'y': world_y, 'z': world_z},
            'velocity': {'vx': float(msg.vx), 'vy': float(msg.vy), 'vz': float(msg.vz)},
            'speed': speed,
            'xy_valid': bool(msg.xy_valid),
            'z_valid': bool(msg.z_valid),
        }
        self.vehicle_position_time = now()

    def _on_joint_states(self, msg):
        self.joints = [
            {
                'name': name,
                'position': float(msg.position[index]) if index < len(msg.position) else 0.0,
                'velocity': float(msg.velocity[index]) if index < len(msg.velocity) else 0.0,
            }
            for index, name in enumerate(msg.name)
        ]
        self.joints_time = now()

    def _on_training_metrics(self, msg):
        try:
            metrics = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Ignoring invalid metrics JSON: {exc}')
            return
        self._append_metric(metrics)
        self.ddpg_time = now()
        self.metrics_source = 'topic'
        self.metrics_source_file = '/fm_rl/training_metrics'
        self.training_algorithm = str(metrics.get('algorithm', self.training_algorithm or 'unknown')).upper()

    def _append_metric(self, metrics):
        normalized = self._normalize_metric(metrics)
        self.ddpg_latest = normalized
        episode = normalized.get('episode')
        if self.ddpg_history and self.ddpg_history[-1].get('episode') == episode:
            self.ddpg_history[-1] = normalized
        else:
            self.ddpg_history.append(normalized)
        self.ddpg_history = self.ddpg_history[-self.history_limit:]
        self._add_rolling_success_rate()

    def _normalize_metric(self, row):
        metric = {}
        for key, value in row.items():
            if key in ('success', 'safety_abort'):
                metric[key] = safe_bool(value)
            elif key in ('episode', 'total_steps', 'close_count', 'replay_size', 'safety_abort_count'):
                numeric = safe_float(value)
                metric[key] = int(numeric) if numeric is not None else None
            else:
                metric[key] = safe_float(value, value)
        return metric

    def _add_rolling_success_rate(self):
        for index, metric in enumerate(self.ddpg_history):
            window = self.ddpg_history[max(0, index - 19): index + 1]
            rate = 100.0 * sum(1 for item in window if item.get('success')) / max(1, len(window))
            metric['success_rate_20'] = round(rate, 3)

    def _refresh_metrics_file(self):
        candidates = [
            self.metrics_dir / 'ppo_training_metrics.csv',
            self.metrics_dir / 'ddpg_training_metrics.csv',
        ]
        existing = [path for path in candidates if path.exists()]
        if not existing:
            return
        csv_path = max(existing, key=lambda path: path.stat().st_mtime)
        mtime = csv_path.stat().st_mtime
        if mtime <= self._csv_mtimes.get(str(csv_path), 0.0):
            return
        self._csv_mtimes[str(csv_path)] = mtime
        try:
            with csv_path.open('r', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
        except OSError as exc:
            self.get_logger().warn(f'Failed to read DDPG metrics CSV: {exc}')
            return
        history = [self._normalize_metric(row) for row in rows[-self.history_limit:]]
        if history:
            self.ddpg_history = history
            self.ddpg_latest = history[-1]
            self.metrics_source = 'csv'
            self.metrics_source_file = csv_path.name
            self.training_algorithm = 'PPO' if csv_path.name.startswith('ppo') else 'DDPG'
            self._add_rolling_success_rate()

    def _publish_snapshot(self):
        state = self._make_state()
        self.shared.update(**state)
        try:
            with self.snapshot_path.open('w', encoding='utf-8') as stream:
                json.dump(state, stream, indent=2, sort_keys=True)
        except OSError as exc:
            self.get_logger().warn(f'Failed to write dashboard snapshot: {exc}')

    def _make_state(self):
        wall_time = now()
        flight = self._flight_summary(wall_time)
        arm = {
            'joints': self.joints,
            'last_update_age': self._age(self.joints_time, wall_time),
        }
        ddpg = {
            'latest': self.ddpg_latest,
            'history': self.ddpg_history,
            'last_update_age': self._age(self.ddpg_time, wall_time),
            'success_rate_20': self._success_rate_20(),
            'summary': self._training_summary(wall_time),
            'source': self.metrics_source,
            'source_file': self.metrics_source_file,
            'algorithm': self.training_algorithm,
        }
        phase = self._phase(flight, arm, ddpg)
        return {
            'wall_time': wall_time,
            'ros_ok': True,
            'phase': phase,
            'target': {'x': self.target[0], 'y': self.target[1], 'z': self.target[2]},
            'flight': flight,
            'arm': arm,
            'ddpg': ddpg,
            'stages': self._stages(flight, arm, ddpg),
            'topics': self._topics(flight, arm, ddpg, wall_time),
        }

    def _flight_summary(self, wall_time):
        status = self.vehicle_status or {}
        position = self.vehicle_position or {}
        wp = position.get('world_position')
        desired = {'x': self.target[0], 'y': self.target[1], 'z': self.hover_z}
        hover_error = {}
        if wp:
            dx = float(wp['x']) - desired['x']
            dy = float(wp['y']) - desired['y']
            dz = float(wp['z']) - desired['z']
            hover_error = {'xy': math.sqrt(dx * dx + dy * dy), 'z': abs(dz), 'signed_z': dz}
        armed = status.get('arming_state') == 2
        return {
            'status': status,
            'position': position,
            'world_position': wp,
            'desired_hover': desired,
            'hover_error': hover_error,
            'speed': position.get('speed'),
            'armed': armed,
            'nav_state_name': self._nav_state_name(status.get('nav_state')),
            'last_status_age': self._age(self.vehicle_status_time, wall_time),
            'last_position_age': self._age(self.vehicle_position_time, wall_time),
            'hover_stable': bool(
                hover_error
                and hover_error['xy'] < 0.12
                and hover_error['z'] < 0.10
                and (position.get('speed') or 999.0) < 0.18
            ),
        }

    def _phase(self, flight, arm, ddpg):
        if not flight['status']:
            return 'waiting for PX4 /fmu'
        if not flight['armed']:
            return 'PX4 ready / waiting arm'
        if not flight.get('hover_stable'):
            return 'flying to target hover'
        if ddpg.get('latest'):
            return f'{ddpg.get("algorithm", "RL")} grasp training'
        if arm.get('joints'):
            return 'hover stable / arm ready'
        return 'hover stable'

    def _stages(self, flight, arm, ddpg):
        status = flight['status']
        return [
            self._stage('Gazebo + PX4 SITL', bool(status), 'vehicle_status_v4'),
            self._stage('uXRCE-DDS Agent', bool(status or flight['position']), '/fmu bridge'),
            self._stage('Hover Task', bool(flight['armed']), flight.get('nav_state_name') or 'waiting'),
            self._stage('Setpoint Control', bool(flight.get('hover_stable')), self._hover_detail(flight), warn=bool(flight['armed'] and not flight.get('hover_stable'))),
            self._stage('ros2_control Arm', bool(arm.get('joints')), '/joint_states'),
            self._stage(f'{ddpg.get("algorithm", "RL")} Trainer', bool(ddpg.get('latest')), self._ddpg_detail(ddpg)),
            self._stage('Logs + Curves', bool(ddpg.get('history')), 'CSV / JSON / dashboard'),
        ]

    def _stage(self, name, active, detail, warn=False):
        return {'name': name, 'state': 'warn' if warn else ('active' if active else ''), 'detail': detail}

    def _hover_detail(self, flight):
        err = flight.get('hover_error') or {}
        if not err:
            return 'waiting pose'
        return f'xy {err.get("xy", 0.0):.2f}m / z {err.get("z", 0.0):.2f}m'

    def _ddpg_detail(self, ddpg):
        latest = ddpg.get('latest') or {}
        if not latest:
            return 'waiting training'
        return f'ep {latest.get("episode")} reward {latest.get("episode_reward")}'

    def _topics(self, flight, arm, ddpg, wall_time):
        wp = flight.get('world_position') or {}
        latest = ddpg.get('latest') or {}
        return [
            {
                'name': '/fmu/out/vehicle_status_v4',
                'age': self._age_label(self.vehicle_status_time, wall_time),
                'value': f'armed={flight.get("armed")} nav={flight.get("nav_state_name")}',
            },
            {
                'name': '/fmu/out/vehicle_local_position_v1',
                'age': self._age_label(self.vehicle_position_time, wall_time),
                'value': f'world=({wp.get("x", "-")}, {wp.get("y", "-")}, {wp.get("z", "-")})',
            },
            {
                'name': '/joint_states',
                'age': self._age_label(self.joints_time, wall_time),
                'value': f'{len(arm.get("joints") or [])} joints',
            },
            {
                'name': '/fm_rl/training_metrics',
                'age': self._age_label(self.ddpg_time, wall_time),
                'value': f'ep={latest.get("episode", "-")} reward={latest.get("episode_reward", "-")}',
            },
            {
                'name': str(self.metrics_dir),
                'age': 'file',
                'value': f'{ddpg.get("source_file", "-")} {len(ddpg.get("history") or [])} rows loaded',
            },
        ]

    def _training_summary(self, wall_time):
        rows = self.ddpg_history
        if not rows:
            return {
                'rows': 0,
                'unique_episodes': 0,
                'topic_age_label': self._age_label(self.ddpg_time, wall_time),
                'topic_stale': True,
            }

        def numeric(row, key):
            value = row.get(key)
            return value if isinstance(value, (int, float)) and math.isfinite(float(value)) else None

        def window_stats(size):
            part = rows[-size:] if len(rows) >= size else rows
            rewards = [numeric(row, 'episode_reward') for row in part]
            distances = [numeric(row, 'final_distance') for row in part]
            noises = [numeric(row, 'noise_std') for row in part]
            closes = [numeric(row, 'close_count') for row in part]
            rewards = [float(v) for v in rewards if v is not None]
            distances = [float(v) for v in distances if v is not None]
            noises = [float(v) for v in noises if v is not None]
            closes = [float(v) for v in closes if v is not None]
            successes = [bool(row.get('success')) for row in part]
            safety_aborts = [bool(row.get('safety_abort')) for row in part]
            return {
                'count': len(part),
                'reward_avg': sum(rewards) / len(rewards) if rewards else None,
                'distance_avg': sum(distances) / len(distances) if distances else None,
                'distance_min': min(distances) if distances else None,
                'noise_avg': sum(noises) / len(noises) if noises else None,
                'close_avg': sum(closes) / len(closes) if closes else None,
                'success_rate': 100.0 * sum(1 for value in successes if value) / max(1, len(successes)),
                'safety_abort_rate': 100.0 * sum(1 for value in safety_aborts if value) / max(1, len(safety_aborts)),
            }

        last20 = window_stats(20)
        last50 = window_stats(50)
        prev50_rows = rows[-100:-50] if len(rows) >= 100 else rows[:max(0, len(rows) - 50)]
        previous = self._window_stats_from_rows(prev50_rows)
        best_values = [numeric(row, 'best_distance') for row in rows]
        best_values = [float(v) for v in best_values if v is not None]
        abort_counts = [numeric(row, 'safety_abort_count') for row in rows]
        abort_counts = [int(v) for v in abort_counts if v is not None]
        last_abort_reason = ''
        for row in reversed(rows):
            if row.get('safety_abort') and row.get('safety_reason'):
                last_abort_reason = str(row.get('safety_reason'))
                break
        episodes = {row.get('episode') for row in rows if row.get('episode') is not None}
        topic_age = self._age(self.ddpg_time, wall_time)

        reward_trend = self._trend_label(last50.get('reward_avg'), previous.get('reward_avg'), higher_is_better=True)
        distance_trend = self._trend_label(last50.get('distance_avg'), previous.get('distance_avg'), higher_is_better=False)
        noise_avg = last20.get('noise_avg')
        noise_status = 'too high' if noise_avg is not None and noise_avg > 0.45 else 'ok' if noise_avg is not None else '-'
        convergence, recommendation = self._convergence_label(
            last20_success=last20.get('success_rate'),
            last50_distance=last50.get('distance_avg'),
            reward_trend=reward_trend,
            distance_trend=distance_trend,
            noise_avg=noise_avg,
        )

        return {
            'rows': len(rows),
            'unique_episodes': len(episodes),
            'topic_age_sec': topic_age,
            'topic_age_label': self._age_label(self.ddpg_time, wall_time),
            'topic_stale': topic_age is None or topic_age > 5.0,
            'last20_success_rate': last20.get('success_rate'),
            'last20_distance_avg': last20.get('distance_avg'),
            'last20_close_avg': last20.get('close_avg'),
            'last20_noise_avg': noise_avg,
            'last20_safety_abort_rate': last20.get('safety_abort_rate'),
            'last50_reward_avg': last50.get('reward_avg'),
            'last50_distance_avg': last50.get('distance_avg'),
            'last50_distance_min': last50.get('distance_min'),
            'best_distance': min(best_values) if best_values else None,
            'safety_abort_count': max(abort_counts) if abort_counts else 0,
            'last_safety_reason': last_abort_reason,
            'reward_trend': reward_trend,
            'distance_trend': distance_trend,
            'noise_status': noise_status,
            'convergence': convergence,
            'recommendation': recommendation,
        }

    def _window_stats_from_rows(self, rows):
        if not rows:
            return {'reward_avg': None, 'distance_avg': None}
        rewards = []
        distances = []
        for row in rows:
            for key, target in [('episode_reward', rewards), ('final_distance', distances)]:
                value = row.get(key)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    target.append(float(value))
        return {
            'reward_avg': sum(rewards) / len(rewards) if rewards else None,
            'distance_avg': sum(distances) / len(distances) if distances else None,
        }

    def _trend_label(self, current, previous, higher_is_better):
        if current is None or previous is None:
            return 'trend: waiting'
        delta = current - previous
        if abs(delta) < 1e-3:
            return 'trend: flat'
        improved = delta > 0 if higher_is_better else delta < 0
        return 'trend: improving' if improved else 'trend: worsening'

    def _convergence_label(self, last20_success, last50_distance, reward_trend, distance_trend, noise_avg):
        if last20_success is None or last50_distance is None:
            return 'waiting data', 'need more episodes'
        if last20_success >= 70.0 and last50_distance <= 0.10:
            return 'converging', 'keep training or reduce exploration'
        if self.ddpg_history:
            recent = self.ddpg_history[-20:]
            abort_rate = 100.0 * sum(1 for item in recent if item.get('safety_abort')) / max(1, len(recent))
            if abort_rate >= 20.0:
                return 'not converged', 'safety recovery is frequent'
        if noise_avg is not None and noise_avg > 0.45:
            return 'not converged', 'noise too high'
        if 'worsening' in reward_trend or 'worsening' in distance_trend:
            return 'not converged', 'policy is degrading'
        if last50_distance > 0.25 and last20_success < 20.0:
            return 'not converged', 'needs curriculum/imitation'
        return 'learning', 'watch success_rate and distance'

    def _success_rate_20(self):
        if not self.ddpg_history:
            return 0.0
        recent = self.ddpg_history[-20:]
        return round(100.0 * sum(1 for item in recent if item.get('success')) / max(1, len(recent)), 3)

    def _age(self, timestamp, wall_time):
        return None if timestamp is None else max(0.0, wall_time - timestamp)

    def _age_label(self, timestamp, wall_time):
        age = self._age(timestamp, wall_time)
        return '-' if age is None else f'{age:.1f}s'

    def _nav_state_name(self, nav_state):
        names = {
            0: 'MANUAL',
            2: 'ALTCTL',
            3: 'POSCTL',
            4: 'AUTO_MISSION',
            5: 'AUTO_LOITER',
            14: 'OFFBOARD',
            17: 'AUTO_TAKEOFF',
            18: 'AUTO_LAND',
            20: 'AUTO_RTL',
        }
        return names.get(nav_state, str(nav_state) if nav_state is not None else None)


class DashboardHandler(BaseHTTPRequestHandler):
    shared = None

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ('/', '/index.html'):
            self._send(200, HTML.encode('utf-8'), 'text/html; charset=utf-8')
        elif path == '/api/state':
            payload = self.shared.snapshot() if self.shared is not None else {}
            self._send(200, json.dumps(payload).encode('utf-8'), 'application/json')
        else:
            self._send(404, b'not found', 'text/plain')

    def log_message(self, fmt, *args):
        return

    def _send(self, code, body, content_type):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def start_http_server(shared, host, port):
    DashboardHandler.shared = shared
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def main(args=None):
    rclpy.init(args=args)
    shared = SharedDashboardState()
    node = ProjectDashboard(shared)
    host = str(node.get_parameter('host').value)
    port = int(node.get_parameter('port').value)
    server = start_http_server(shared, host, port)
    node.get_logger().info(f'Project dashboard: http://{host}:{port}')
    node.get_logger().info(f'Dashboard snapshot: {node.snapshot_path}')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

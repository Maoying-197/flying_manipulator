import math
from pathlib import Path

import yaml


JOINT_NAMES = [
    'joint_0_base_yaw',
    'joint_1_shoulder_pitch',
    'joint_2_elbow_pitch',
    'joint_3_wrist_pitch',
]

POSE_KEYS = [
    'base_yaw',
    'shoulder_pitch',
    'elbow_pitch',
    'wrist_pitch',
]


def load_presets(path: str):
    with Path(path).open('r', encoding='utf-8') as stream:
        data = yaml.safe_load(stream) or {}
    return data.get('preset_poses_deg', {})


def pose_to_radians(pose: dict):
    yaw_value = pose.get('base_yaw', 0.0)
    shoulder_value = pose.get('shoulder_pitch', 0.0)
    elbow_value = pose.get('elbow_pitch', 0.0)
    wrist_value = pose.get('wrist_pitch', 0.0)
    return [
        math.radians(float(yaw_value)),
        math.radians(float(shoulder_value)),
        math.radians(float(elbow_value)),
        math.radians(float(wrist_value)),
    ]

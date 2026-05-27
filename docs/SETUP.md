# Setup Guide

This document records how to recreate the local workspace without committing large third-party repositories or generated files.

## 1. System Assumptions

- Ubuntu 22.04
- ROS 2 Humble
- Gazebo Sim / `gz`
- PX4 SITL toolchain
- Python 3.10
- Optional conda environment: `arm_env` for reinforcement-learning libraries

Install common ROS dependencies:

```bash
sudo apt update
sudo apt install -y \
  python3-colcon-common-extensions \
  python3-rosdep \
  ros-humble-xacro \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-joint-state-publisher-gui \
  ros-humble-robot-state-publisher
```

For RL training, install PyTorch and scientific Python packages in your chosen Python environment.

## 2. Clone External Dependencies

From the project root:

```bash
mkdir -p px4_ws ros2_ws/src tools

git clone https://github.com/PX4/PX4-Autopilot.git px4_ws/PX4-Autopilot
git clone https://github.com/PX4/px4_msgs.git ros2_ws/src/px4_msgs
git clone https://github.com/PX4/px4_ros_com.git ros2_ws/src/px4_ros_com
git clone https://github.com/eProsima/Micro-XRCE-DDS-Agent.git tools/Micro-XRCE-DDS-Agent
```

The tested local revisions were:

```text
PX4-Autopilot: external upstream clone with local patches
PX4-gazebo-models: 3eb05f7
px4_msgs: 1ea0c6a
px4_ros_com: 86e9aeb
Micro-XRCE-DDS-Agent: 7362281
```

PX4 may initialize `Tools/simulation/gz` as a nested repository / submodule. Make sure it is available before applying patches.

## 3. Apply Local PX4 / Gazebo Patches

The project-specific PX4 and Gazebo changes are stored in `patches/`.

```bash
cd ~/project/flying_manipulator/px4_ws/PX4-Autopilot
git apply ../../patches/px4_autopilot.patch

cd ~/project/flying_manipulator/px4_ws/PX4-Autopilot/Tools/simulation/gz
git apply ../../../../../patches/px4_gazebo_models.patch
```

These patches add / update:

- `gz_x500_arm` PX4 airframe
- custom Gazebo world target block
- UAV-mounted arm Gazebo model
- fixed arm-only training Gazebo model

## 4. Build ROS 2 Workspace

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

Check packages:

```bash
ros2 pkg list | grep fm_
ros2 pkg executables fm_arm_control
ros2 pkg executables fm_task_manager
ros2 pkg executables fm_rl
```

## 5. Arm-only Gazebo PPO Training

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash

ROS_LOG_DIR=~/project/flying_manipulator/logs/ros \
ros2 launch fm_rl arm_only_gazebo_ppo_training.launch.py
```

Dashboard:

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash

ROS_LOG_DIR=~/project/flying_manipulator/logs/ros \
ros2 launch fm_rl arm_only_dashboard.launch.py
```

Open:

```text
http://127.0.0.1:8766
```

## 6. PX4 SITL Integration

Terminal 1:

```bash
cd ~/project/flying_manipulator/px4_ws/PX4-Autopilot
make px4_sitl gz_x500_arm
```

Terminal 2:

```bash
MicroXRCEAgent udp4 -p 8888
```

Terminal 3:

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash
ros2 topic list | grep fmu
```

Terminal 4:

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash
ros2 launch fm_gz_bridge arm_gz_control.launch.py
```

## 7. Files Intentionally Not Committed

The following are generated locally and ignored:

- `ros2_ws/build/`
- `ros2_ws/install/`
- `ros2_ws/log/`
- `logs/`
- `models/`
- `px4_ws/PX4-Autopilot/`
- `tools/Micro-XRCE-DDS-Agent/`
- `ros2_ws/src/px4_msgs/`
- `ros2_ws/src/px4_ros_com/`

If trained weights or logs need to be shared later, package them separately as release assets rather than committing them to git.

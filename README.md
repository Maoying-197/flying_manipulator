# Flying Manipulator

ROS 2 / PX4 / Gazebo project for a UAV-mounted manipulator and an arm-only reinforcement-learning grasping workflow.

The repository keeps only project source, launch files, robot descriptions, configuration, documentation, and local patch files. Large external dependencies such as PX4, PX4 Gazebo models, PX4 ROS interfaces, build outputs, logs, and trained weights are intentionally excluded.

## Repository Layout

```text
docs/                         Development and debugging notes
patches/                      Patches applied to external PX4 / Gazebo repositories
ros2_ws/src/fm_arm_control     Arm presets, teaching tools, trajectory senders
ros2_ws/src/fm_description     URDF / xacro descriptions and RViz config
ros2_ws/src/fm_gz_bridge       ROS 2 to Gazebo joint and gripper bridge
ros2_ws/src/fm_rl              PPO / DDPG grasp training and dashboard
ros2_ws/src/fm_task_manager    MVP tasks, hover tasks, manual teleop
scripts/                      Helper scripts
```

## Main Workflows

### Arm-only PPO grasp training in Gazebo

This is the fastest current training path. It fixes the manipulator base above the orange target block and trains only the arm and gripper.

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
colcon build --symlink-install
source install/setup.bash

ROS_LOG_DIR=~/project/flying_manipulator/logs/ros \
ros2 launch fm_rl arm_only_gazebo_ppo_training.launch.py
```

Open the dashboard in another terminal:

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash

ROS_LOG_DIR=~/project/flying_manipulator/logs/ros \
ros2 launch fm_rl arm_only_dashboard.launch.py
```

Then open:

```text
http://127.0.0.1:8766
```

### PX4 SITL with UAV-mounted arm

After external dependencies are installed and patches are applied:

```bash
cd ~/project/flying_manipulator/px4_ws/PX4-Autopilot
make px4_sitl gz_x500_arm
```

Run the uXRCE-DDS agent in another terminal:

```bash
MicroXRCEAgent udp4 -p 8888
```

Start ROS 2 arm control and Gazebo bridge:

```bash
source /opt/ros/humble/setup.bash
cd ~/project/flying_manipulator/ros2_ws
source install/setup.bash
ros2 launch fm_gz_bridge arm_gz_control.launch.py
```

## Notes

- `logs/` and `models/` are local runtime outputs and are not committed.
- `px4_ws/`, `tools/`, `ros2_ws/src/px4_msgs`, and `ros2_ws/src/px4_ros_com` are external dependencies. Recreate them with the setup guide instead of committing their full source trees.
- Current arm-only grasp visualization uses a logical grasp plus Gazebo `set_pose` follow behavior for fast training. It is intended for algorithm iteration before moving to full physical contact grasping.

See [docs/SETUP.md](docs/SETUP.md) for full environment setup.

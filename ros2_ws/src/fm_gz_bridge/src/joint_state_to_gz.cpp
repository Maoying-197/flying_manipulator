#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <gz/msgs/double.pb.h>
#include <gz/msgs/empty.pb.h>
#include <gz/transport/Node.hh>
#include <geometry_msgs/msg/point.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/string.hpp>

using namespace std::chrono_literals;

namespace
{
const std::vector<std::string> kArmJoints{
  "joint_0_base_yaw",
  "joint_1_shoulder_pitch",
  "joint_2_elbow_pitch",
  "joint_3_wrist_pitch",
};

const std::unordered_map<std::string, double> kInitialArmJointPositions{
  {"joint_0_base_yaw", 0.0},
  {"joint_1_shoulder_pitch", 0.0},
  {"joint_2_elbow_pitch", 0.0},
  {"joint_3_wrist_pitch", 0.0},
};

struct Vec3
{
  double x;
  double y;
  double z;
};

struct GripperFrame
{
  Vec3 center;
  Vec3 x_axis;
  Vec3 y_axis;
  Vec3 z_axis;
};

Vec3 operator+(const Vec3 & lhs, const Vec3 & rhs)
{
  return {lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z};
}

Vec3 operator-(const Vec3 & lhs, const Vec3 & rhs)
{
  return {lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z};
}

Vec3 operator*(const Vec3 & lhs, double scalar)
{
  return {lhs.x * scalar, lhs.y * scalar, lhs.z * scalar};
}

double dot(const Vec3 & lhs, const Vec3 & rhs)
{
  return lhs.x * rhs.x + lhs.y * rhs.y + lhs.z * rhs.z;
}

Vec3 rotateY(const Vec3 & value, double angle)
{
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  return {
    c * value.x + s * value.z,
    value.y,
    -s * value.x + c * value.z,
  };
}

Vec3 rotateZ(const Vec3 & value, double angle)
{
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  return {
    c * value.x - s * value.y,
    s * value.x + c * value.y,
    value.z,
  };
}

double distance(const Vec3 & lhs, const Vec3 & rhs)
{
  const double dx = lhs.x - rhs.x;
  const double dy = lhs.y - rhs.y;
  const double dz = lhs.z - rhs.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}
}

class JointStateToGz : public rclcpp::Node
{
public:
  JointStateToGz()
  : Node("joint_state_to_gz")
  {
    model_name_ = declare_parameter<std::string>("model_name", "x500_arm_0");
    publish_rate_hz_ = declare_parameter<double>("publish_rate_hz", 30.0);
    min_delta_rad_ = declare_parameter<double>("min_delta_rad", 0.001);
    initial_detach_enabled_ = declare_parameter<bool>("initial_detach_enabled", true);
    detach_topic_ = declare_parameter<std::string>("detach_topic", "/target_box/detach");
    attach_topic_ = declare_parameter<std::string>("attach_topic", "/target_box/attach");
    gripper_command_topic_ = declare_parameter<std::string>("gripper_command_topic", "/fm_gripper/command");
    left_gripper_joint_ = declare_parameter<std::string>("left_gripper_joint", "left_gripper_slide_joint");
    right_gripper_joint_ = declare_parameter<std::string>("right_gripper_joint", "right_gripper_slide_joint");
    gripper_open_position_ = declare_parameter<double>("gripper_open_position", 0.030);
    gripper_closed_position_ = declare_parameter<double>("gripper_closed_position", 0.0);
    grasp_gate_enabled_ = declare_parameter<bool>("grasp_gate_enabled", true);
    grasp_attach_threshold_m_ = declare_parameter<double>("grasp_attach_threshold_m", 0.080);
    grasp_enclosure_x_tolerance_m_ = declare_parameter<double>("grasp_enclosure_x_tolerance_m", 0.065);
    grasp_enclosure_y_tolerance_m_ = declare_parameter<double>("grasp_enclosure_y_tolerance_m", 0.040);
    grasp_enclosure_z_tolerance_m_ = declare_parameter<double>("grasp_enclosure_z_tolerance_m", 0.070);
    model_spawn_z_ = declare_parameter<double>("model_spawn_z", 0.24);
    arm_mount_z_ = declare_parameter<double>("arm_mount_z", -0.08);
    target_position_topic_ = declare_parameter<std::string>("target_position_topic", "/fm_rl/target_position");
    const auto target_position = declare_parameter<std::vector<double>>(
      "target_position_m", std::vector<double>{-0.35, 0.0, 0.035});
    if (target_position.size() >= 3) {
      target_position_m_ = {target_position[0], target_position[1], target_position[2]};
    }

    for (const auto & joint : kArmJoints) {
      const auto topic = "/model/" + model_name_ + "/joint/" + joint + "/0/cmd_pos";
      pubs_[joint] = gz_node_.Advertise<gz::msgs::Double>(topic);
      topics_[joint] = topic;
      latest_[joint] = kInitialArmJointPositions.at(joint);
      published_[joint] = std::numeric_limits<double>::quiet_NaN();
    }

    sub_ = create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::QoS(10),
      [this](const sensor_msgs::msg::JointState::SharedPtr msg) {
        for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
          if (latest_.find(msg->name[i]) != latest_.end()) {
            latest_[msg->name[i]] = msg->position[i];
          }
        }
        received_joint_state_ = true;
      });

    const auto left_gripper_topic = "/model/" + model_name_ + "/joint/" + left_gripper_joint_ + "/0/cmd_pos";
    const auto right_gripper_topic = "/model/" + model_name_ + "/joint/" + right_gripper_joint_ + "/0/cmd_pos";
    left_gripper_pub_ = gz_node_.Advertise<gz::msgs::Double>(left_gripper_topic);
    right_gripper_pub_ = gz_node_.Advertise<gz::msgs::Double>(right_gripper_topic);
    attach_pub_ = gz_node_.Advertise<gz::msgs::Empty>(attach_topic_);
    detach_pub_ = gz_node_.Advertise<gz::msgs::Empty>(detach_topic_);
    gripper_sub_ = create_subscription<std_msgs::msg::String>(
      gripper_command_topic_, rclcpp::QoS(10),
      [this](const std_msgs::msg::String::SharedPtr msg) {
        handleGripperCommand(msg->data);
      });
    target_position_sub_ = create_subscription<geometry_msgs::msg::Point>(
      target_position_topic_, rclcpp::QoS(10),
      [this](const geometry_msgs::msg::Point::SharedPtr msg) {
        target_position_m_ = {msg->x, msg->y, msg->z};
        RCLCPP_INFO(
          get_logger(),
          "Updated grasp target to [%.3f %.3f %.4f] m",
          target_position_m_.x, target_position_m_.y, target_position_m_.z);
      });

    const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, publish_rate_hz_));
    timer_ = create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(period),
      std::bind(&JointStateToGz::publishCommands, this));

    if (initial_detach_enabled_) {
      detach_timer_ = create_wall_timer(
        200ms,
        [this]() {
          publishEmpty(detach_pub_);
          publishArmJointCommands(true);
          publishGripperPosition(gripper_open_position_);
          ++detach_publish_count_;
          if (detach_publish_count_ >= 10) {
            detach_timer_->cancel();
            RCLCPP_INFO(
              get_logger(),
              "Initial Gazebo gripper open/detach sent on %s",
              detach_topic_.c_str());
          }
        });
    }

    RCLCPP_INFO(get_logger(), "Publishing arm joint commands to Gazebo model '%s'", model_name_.c_str());
    for (const auto & joint : kArmJoints) {
      RCLCPP_INFO(get_logger(), "  %s -> %s", joint.c_str(), topics_[joint].c_str());
    }
    RCLCPP_INFO(
      get_logger(),
      "Listening for gripper commands on %s; open=%.3f m close=%.3f m",
      gripper_command_topic_.c_str(), gripper_open_position_, gripper_closed_position_);
    RCLCPP_INFO(
      get_logger(),
      "Contact-gated grasp: %s, target=[%.3f %.3f %.3f] m, threshold=%.3f m",
      grasp_gate_enabled_ ? "enabled" : "disabled",
      target_position_m_.x, target_position_m_.y, target_position_m_.z,
      grasp_attach_threshold_m_);
    RCLCPP_INFO(get_logger(), "Listening for target position updates on %s", target_position_topic_.c_str());
    RCLCPP_INFO(get_logger(), "  %s -> %s", left_gripper_joint_.c_str(), left_gripper_topic.c_str());
    RCLCPP_INFO(get_logger(), "  %s -> %s", right_gripper_joint_.c_str(), right_gripper_topic.c_str());
  }

private:
  static void publishEmpty(gz::transport::Node::Publisher & pub)
  {
    gz::msgs::Empty msg;
    pub.Publish(msg);
  }

  void publishGripperPosition(double position)
  {
    gz::msgs::Double msg;
    msg.set_data(position);
    left_gripper_pub_.Publish(msg);
    right_gripper_pub_.Publish(msg);
  }

  void publishArmJointCommands(bool force)
  {
    for (const auto & joint : kArmJoints) {
      const double command = latest_[joint];
      if (!force && std::isfinite(published_[joint]) &&
        std::abs(command - published_[joint]) < min_delta_rad_) {
        continue;
      }

      gz::msgs::Double msg;
      msg.set_data(command);
      pubs_[joint].Publish(msg);
      published_[joint] = command;
    }
  }

  void handleGripperCommand(std::string command)
  {
    std::transform(
      command.begin(), command.end(), command.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (command == "open") {
      publishEmpty(detach_pub_);
      publishGripperPosition(gripper_open_position_);
      RCLCPP_INFO(get_logger(), "Gazebo gripper command: open");
    } else if (command == "close") {
      publishGripperPosition(gripper_closed_position_);
      const auto [allowed, grasp_distance] = canAttachTarget();
      if (allowed) {
        publishEmpty(attach_pub_);
        RCLCPP_INFO(
          get_logger(),
          "Gazebo gripper command: close, GRASP_ACCEPTED distance=%.3f m",
          grasp_distance);
      } else {
        RCLCPP_WARN(
          get_logger(),
          "Gazebo gripper command: close, GRASP_DENIED distance=%.3f m enclosure=[%.3f %.3f %.3f]",
          grasp_distance, last_local_target_.x, last_local_target_.y, last_local_target_.z);
      }
    } else {
      RCLCPP_WARN(get_logger(), "Ignoring unsupported gripper command '%s'", command.c_str());
    }
  }

  std::pair<bool, double> canAttachTarget() const
  {
    if (!grasp_gate_enabled_) {
      return {true, 0.0};
    }
    if (!received_joint_state_) {
      return {false, std::numeric_limits<double>::infinity()};
    }

    const GripperFrame frame = estimateGripperFrame();
    const Vec3 capture_point = estimateGripperCapturePoint();
    const double grasp_distance = distance(capture_point, target_position_m_);
    last_local_target_ = {
      dot(target_position_m_ - frame.center, frame.x_axis),
      dot(target_position_m_ - frame.center, frame.y_axis),
      dot(target_position_m_ - frame.center, frame.z_axis),
    };
    const bool enclosed =
      std::abs(last_local_target_.x) <= grasp_enclosure_x_tolerance_m_ &&
      std::abs(last_local_target_.y) <= grasp_enclosure_y_tolerance_m_ &&
      std::abs(last_local_target_.z) <= grasp_enclosure_z_tolerance_m_;
    return {enclosed, grasp_distance};
  }

  GripperFrame estimateGripperFrame() const
  {
    const double base_yaw = latest_.at("joint_0_base_yaw");
    const double shoulder_pitch = latest_.at("joint_1_shoulder_pitch");
    const double elbow_pitch = latest_.at("joint_2_elbow_pitch");
    const double wrist_pitch = latest_.at("joint_3_wrist_pitch");

    Vec3 origin{0.0, 0.0, model_spawn_z_};
    origin = origin + Vec3{0.0, 0.0, arm_mount_z_};
    origin = origin + Vec3{0.0, 0.0, shoulder_offset_z_};

    auto apply_pose = [base_yaw](const Vec3 & value, double pitch) {
      return rotateZ(rotateY(value, pitch), base_yaw);
    };

    const double shoulder_axis_pitch = -shoulder_pitch;
    const double elbow_axis_pitch = -shoulder_pitch - elbow_pitch;
    const double wrist_axis_pitch = -shoulder_pitch - elbow_pitch - wrist_pitch;

    Vec3 point = origin;
    point = point + apply_pose(Vec3{0.0, 0.0, -upper_arm_length_}, shoulder_axis_pitch);
    point = point + apply_pose(Vec3{0.0, 0.0, -forearm_length_}, elbow_axis_pitch);
    point = point + apply_pose(Vec3{0.0, 0.0, -wrist_to_ee_length_}, wrist_axis_pitch);
    const Vec3 x_axis = apply_pose(Vec3{1.0, 0.0, 0.0}, wrist_axis_pitch);
    const Vec3 y_axis = rotateZ(Vec3{0.0, 1.0, 0.0}, base_yaw);
    const Vec3 z_axis = apply_pose(Vec3{0.0, 0.0, 1.0}, wrist_axis_pitch);
    return {point + x_axis * gripper_center_x_offset_, x_axis, y_axis, z_axis};
  }

  Vec3 estimateGripperCapturePoint() const
  {
    const GripperFrame frame = estimateGripperFrame();
    return frame.center + frame.z_axis * -gripper_capture_offset_;
  }

  void publishCommands()
  {
    if (!received_joint_state_) {
      return;
    }

    publishArmJointCommands(false);
  }

  std::string model_name_;
  std::string detach_topic_;
  std::string attach_topic_;
  std::string gripper_command_topic_;
  std::string target_position_topic_;
  std::string left_gripper_joint_;
  std::string right_gripper_joint_;
  double publish_rate_hz_{30.0};
  double min_delta_rad_{0.001};
  double gripper_open_position_{0.030};
  double gripper_closed_position_{0.0};
  double grasp_attach_threshold_m_{0.080};
  double grasp_enclosure_x_tolerance_m_{0.065};
  double grasp_enclosure_y_tolerance_m_{0.040};
  double grasp_enclosure_z_tolerance_m_{0.070};
  double model_spawn_z_{0.24};
  double arm_mount_z_{-0.08};
  double shoulder_offset_z_{0.025};
  double upper_arm_length_{0.22};
  double forearm_length_{0.20};
  double wrist_to_ee_length_{0.09};
  double gripper_capture_offset_{0.08};
  double gripper_center_x_offset_{0.04};
  Vec3 target_position_m_{-0.35, 0.0, 0.035};
  mutable Vec3 last_local_target_{0.0, 0.0, 0.0};
  bool initial_detach_enabled_{true};
  bool received_joint_state_{false};
  bool grasp_gate_enabled_{true};
  int detach_publish_count_{0};

  gz::transport::Node gz_node_;
  gz::transport::Node::Publisher detach_pub_;
  gz::transport::Node::Publisher attach_pub_;
  gz::transport::Node::Publisher left_gripper_pub_;
  gz::transport::Node::Publisher right_gripper_pub_;
  std::unordered_map<std::string, gz::transport::Node::Publisher> pubs_;
  std::unordered_map<std::string, std::string> topics_;
  std::unordered_map<std::string, double> latest_;
  std::unordered_map<std::string, double> published_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr gripper_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr target_position_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
  rclcpp::TimerBase::SharedPtr detach_timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<JointStateToGz>());
  rclcpp::shutdown();
  return 0;
}

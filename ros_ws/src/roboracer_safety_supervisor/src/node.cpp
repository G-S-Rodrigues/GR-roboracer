#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/create_timer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <roboracer_interfaces/msg/safety_status.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <std_srvs/srv/trigger.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "roboracer_common/track.hpp"
#include "roboracer_safety_supervisor/supervisor.hpp"

namespace roboracer_safety_supervisor {
namespace {

constexpr auto default_control_period = std::chrono::milliseconds{10};

double yaw_from_odometry(const nav_msgs::msg::Odometry &message) {
    const auto &orientation = message.pose.pose.orientation;
    const auto sin_yaw =
        2.0 * (orientation.w * orientation.z + orientation.x * orientation.y);
    const auto cos_yaw = 1.0 - 2.0 * (orientation.y * orientation.y +
                                      orientation.z * orientation.z);
    return std::atan2(sin_yaw, cos_yaw);
}

// Supervisor::evaluate takes a Clock::time_point (std::chrono::steady_clock)
// purely as an opaque, subtractable duration type; it never calls
// Clock::now() itself. Feeding it nanoseconds from the node's own ROS clock
// - rather than a literal Clock::now() - is what makes the staleness check
// follow /clock under use_sim_time (ADR 0006) instead of the wall, without
// widening Supervisor's ROS-free contract.
Clock::time_point to_clock_time_point(const rclcpp::Time &time) {
    return Clock::time_point{std::chrono::nanoseconds{time.nanoseconds()}};
}

}  // namespace

class SafetySupervisorNode : public rclcpp::Node {
   public:
    SafetySupervisorNode() : Node("roboracer_safety_supervisor") {
        SupervisorParams params;
        params.maximum_speed = declare_parameter("maximum_speed", 3.0);
        params.maximum_steering_angle =
            declare_parameter("maximum_steering_angle", 0.4);
        params.maximum_acceleration =
            declare_parameter("maximum_acceleration", 2.0);
        params.maximum_steering_rate =
            declare_parameter("maximum_steering_rate", 1.5);
        params.vehicle_half_width =
            declare_parameter("vehicle_half_width", 0.15);
        params.stale_input_timeout = std::chrono::milliseconds{
            declare_parameter<std::int64_t>("stale_input_timeout_ms", 100)};
        const auto track_path = declare_parameter(
            "track_path", std::string{"config/tracks/analytic_circle.yaml"});
        const auto period =
            std::chrono::milliseconds{declare_parameter<std::int64_t>(
                "control_period_ms", default_control_period.count())};
        if (period <= std::chrono::milliseconds::zero()) {
            throw std::invalid_argument("control_period_ms must be positive");
        }

        track_ = std::make_shared<roboracer_common::Track>(
            roboracer_common::Track::from_yaml(
                std::filesystem::path{track_path}));
        supervisor_ = std::make_unique<Supervisor>(params);
        state_.pose = track_->to_cartesian({0.0, 0.0, 0.0});

        command_publisher_ =
            create_publisher<ackermann_msgs::msg::AckermannDriveStamped>(
                "/drive", rclcpp::QoS(10).reliable());
        status_publisher_ =
            create_publisher<roboracer_interfaces::msg::SafetyStatus>(
                "/safety/status", rclcpp::QoS(10).reliable());
        command_subscription_ =
            create_subscription<ackermann_msgs::msg::AckermannDriveStamped>(
                "/controller/drive", rclcpp::QoS(10).reliable(),
                [this](const ackermann_msgs::msg::AckermannDriveStamped::
                           ConstSharedPtr &message) {
                    command_.speed = message->drive.speed;
                    command_.steering_angle = message->drive.steering_angle;
                    command_.acceleration = message->drive.acceleration;
                    command_.steering_angle_velocity =
                        message->drive.steering_angle_velocity;
                    command_.received_at =
                        to_clock_time_point(get_clock()->now());
                    command_.has_command = true;
                });
        // In simulation the supervisor reads truth, whatever pose source the
        // controller is on. If both read the estimate, a localization failure
        // is a consistent delusion: the car leaves the track and the
        // supervisor agrees everything is fine. On truth, it surfaces as an
        // honest TRACK_LIMIT stop. A real car has no such luxury.
        odometry_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
            "/ground_truth/odom", rclcpp::QoS(10).reliable(),
            [this](const nav_msgs::msg::Odometry::ConstSharedPtr &message) {
                state_.pose = {message->pose.pose.position.x,
                               message->pose.pose.position.y,
                               yaw_from_odometry(*message)};
            });
        // F1: rclcpp's TimeSource reader is invisible to node code, and a held
        // sim's /clock = 0 leaves now() at 0, so nothing else can say whether
        // this node has heard /clock. The working explanation (owner-ruled,
        // not measured; repo-gotchas #19, F1 finding) is that a harness
        // releasing t=0 before that point gives a first evaluation past the
        // stale window and a latched STOP. Inert without use_sim_time (a
        // real car). A stand-in for the TimeSource reader: that one is created
        // in the Node base constructor, before this, so it is matched no later
        // than this one.
        if (get_parameter("use_sim_time").as_bool()) {
            clock_received_publisher_ =
                create_publisher<rosgraph_msgs::msg::Clock>(
                    "~/clock_received",
                    rclcpp::QoS(1).reliable().transient_local());
            clock_subscription_ =
                create_subscription<rosgraph_msgs::msg::Clock>(
                    "/clock", rclcpp::ClockQoS(),
                    [this](const rosgraph_msgs::msg::Clock::ConstSharedPtr
                               &message) {
                        clock_received_publisher_->publish(*message);
                        // Once; the executor holds its own reference.
                        clock_subscription_.reset();
                    });
        }
        emergency_stop_service_ = create_service<std_srvs::srv::Trigger>(
            "~/emergency_stop",
            [this](
                const std_srvs::srv::Trigger::Request::SharedPtr &,
                const std_srvs::srv::Trigger::Response::SharedPtr &response) {
                supervisor_->request_emergency_stop();
                response->success = true;
                response->message = "emergency stop latched";
            });
        clear_emergency_stop_service_ = create_service<std_srvs::srv::Trigger>(
            "~/clear_emergency_stop",
            [this](
                const std_srvs::srv::Trigger::Request::SharedPtr &,
                const std_srvs::srv::Trigger::Response::SharedPtr &response) {
                supervisor_->clear_emergency_stop();
                command_.received_at = to_clock_time_point(get_clock()->now());
                response->success = true;
                response->message = "emergency stop cleared";
            });
        timer_ = rclcpp::create_timer(this, get_clock(), period,
                                      [this, period] { evaluate(period); });
    }

   private:
    void evaluate(std::chrono::milliseconds period) {
        const auto stamp = get_clock()->now();
        const auto decision = supervisor_->evaluate(command_, state_, *track_,
                                                    to_clock_time_point(stamp));

        ackermann_msgs::msg::AckermannDriveStamped command_message;
        command_message.header.stamp = stamp;
        command_message.header.frame_id = "base_link";
        command_message.drive.speed =
            static_cast<float>(decision.command.speed);
        command_message.drive.steering_angle =
            static_cast<float>(decision.command.steering_angle);
        command_message.drive.acceleration =
            static_cast<float>(decision.command.acceleration);
        command_message.drive.steering_angle_velocity =
            static_cast<float>(decision.command.steering_angle_velocity);
        command_publisher_->publish(command_message);

        roboracer_interfaces::msg::SafetyStatus status;
        status.header.stamp = stamp;
        status.header.frame_id = "base_link";
        status.source = get_name();
        status.valid_until =
            stamp + rclcpp::Duration::from_seconds(
                        static_cast<double>(period.count()) / 1000.0);
        status.active_clamps = decision.active_clamps;
        status.reason = static_cast<std::uint8_t>(decision.reason);
        status.heartbeat = heartbeat_++;
        status_publisher_->publish(status);
    }

    DriveCommand command_;
    VehicleState state_;
    std::shared_ptr<roboracer_common::Track> track_;
    std::unique_ptr<Supervisor> supervisor_;
    std::uint64_t heartbeat_{0};
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr
        command_publisher_;
    rclcpp::Publisher<roboracer_interfaces::msg::SafetyStatus>::SharedPtr
        status_publisher_;
    rclcpp::Subscription<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr
        command_subscription_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        odometry_subscription_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr emergency_stop_service_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr
        clear_emergency_stop_service_;
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr
        clock_received_publisher_;
    rclcpp::Subscription<rosgraph_msgs::msg::Clock>::SharedPtr
        clock_subscription_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace roboracer_safety_supervisor

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(
        std::make_shared<roboracer_safety_supervisor::SafetySupervisorNode>());
    rclcpp::shutdown();
    return 0;
}

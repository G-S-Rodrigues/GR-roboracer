#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <cmath>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <roboracer_interfaces/msg/trajectory.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "roboracer_controller_map/map_controller.hpp"

namespace roboracer_controller_map {

class MapNode : public rclcpp::Node {
   public:
    MapNode() : Node("roboracer_controller_map") {
        params_.lookahead_distance =
            declare_parameter("lookahead_distance", 1.0);
        params_.lookahead_gain = declare_parameter("lookahead_gain", 0.0);
        params_.minimum_speed = declare_parameter("minimum_speed", 0.5);
        params_.maximum_speed = declare_parameter("maximum_speed", 0.0);
        params_.maximum_steering_angle =
            declare_parameter("maximum_steering_angle", 0.0);
        params_.closed_trajectory =
            declare_parameter("closed_trajectory", true);
        const auto tyre_file = declare_parameter("tyre_file", std::string());
        validate_parameters(params_);
        model_ = roboracer_tyre_model::load_tyre_model(tyre_file);

        command_publisher_ =
            create_publisher<ackermann_msgs::msg::AckermannDriveStamped>(
                "/controller/drive", rclcpp::QoS(10).reliable());
        odometry_subscription_ = create_subscription<nav_msgs::msg::Odometry>(
            "/odom", rclcpp::QoS(10).reliable(),
            [this](const nav_msgs::msg::Odometry::ConstSharedPtr &message) {
                drive(*message);
            });
        trajectory_subscription_ =
            create_subscription<roboracer_interfaces::msg::Trajectory>(
                "/trajectory", rclcpp::QoS(1).reliable().transient_local(),
                [this](
                    const roboracer_interfaces::msg::Trajectory::ConstSharedPtr
                        &message) {
                    path_.clear();
                    path_.reserve(message->points.size());
                    for (const auto &point : message->points) {
                        path_.push_back({point.x, point.y, point.v, point.a});
                    }
                    if (path_.empty()) {
                        RCLCPP_ERROR(get_logger(), "empty trajectory");
                    }
                });
    }

   private:
    // One command per /odom. A refused input publishes nothing, so the
    // supervisor's stale-input stop takes the car; no command is repeated.
    void drive(const nav_msgs::msg::Odometry &odometry) {
        if (path_.empty()) {
            return;
        }
        const auto &orientation = odometry.pose.pose.orientation;
        const auto sin_yaw = 2.0 * (orientation.w * orientation.z +
                                    orientation.x * orientation.y);
        const auto cos_yaw = 1.0 - 2.0 * (orientation.y * orientation.y +
                                          orientation.z * orientation.z);
        const VehicleState state{
            odometry.pose.pose.position.x, odometry.pose.pose.position.y,
            std::atan2(sin_yaw, cos_yaw), odometry.twist.twist.linear.x};
        try {
            const auto output = map_command(state, path_, model_, params_);
            ackermann_msgs::msg::AckermannDriveStamped message;
            message.header.stamp = odometry.header.stamp;
            message.header.frame_id = "base_link";
            message.drive.steering_angle =
                static_cast<float>(output.steering_angle);
            message.drive.speed = static_cast<float>(output.speed);
            command_publisher_->publish(message);
        } catch (const std::invalid_argument &error) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "%s",
                                  error.what());
        }
    }

    MapParams params_;
    TyreModel model_{};
    std::vector<PathPoint> path_;
    rclcpp::Publisher<ackermann_msgs::msg::AckermannDriveStamped>::SharedPtr
        command_publisher_;
    rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr
        odometry_subscription_;
    rclcpp::Subscription<roboracer_interfaces::msg::Trajectory>::SharedPtr
        trajectory_subscription_;
};

}  // namespace roboracer_controller_map

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    int exit_code = 0;
    try {
        rclcpp::spin(std::make_shared<roboracer_controller_map::MapNode>());
    } catch (const std::exception &error) {
        // a bad parameter or tyre file: end with its message
        RCLCPP_FATAL(rclcpp::get_logger("roboracer_controller_map"), "%s",
                     error.what());
        exit_code = 1;
    }
    rclcpp::shutdown();
    return exit_code;
}

#include "roboracer_controller_map/map_controller.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace roboracer_controller_map {

namespace {

void require_finite(double value, const char *name) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument(std::string(name) + " must be finite");
    }
}

void require_positive(double value, const char *name) {
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string(name) +
                                    " must be finite and positive");
    }
}

void validate_inputs(const VehicleState &state,
                     const std::vector<PathPoint> &path) {
    require_finite(state.x, "state.x");
    require_finite(state.y, "state.y");
    require_finite(state.yaw, "state.yaw");
    require_finite(state.speed, "state.speed");
    if (path.empty()) {
        throw std::invalid_argument("path must not be empty");
    }
    for (const auto &point : path) {
        require_finite(point.x, "point.x");
        require_finite(point.y, "point.y");
        require_finite(point.v, "point.v");
        require_finite(point.a, "point.a");
    }
}

}  // namespace

void validate_parameters(const MapParams &params) {
    require_positive(params.lookahead_distance, "lookahead_distance");
    require_positive(params.minimum_speed, "minimum_speed");
    require_positive(params.maximum_speed, "maximum_speed");
    require_positive(params.maximum_steering_angle, "maximum_steering_angle");
    if (!std::isfinite(params.lookahead_gain) || params.lookahead_gain < 0.0) {
        throw std::invalid_argument(
            "lookahead_gain must be finite and non-negative");
    }
    if (params.maximum_speed < params.minimum_speed) {
        throw std::invalid_argument("maximum_speed is under minimum_speed");
    }
}

namespace {

// The line's own acceleration at the car: that of the vertex nearest to it.
double line_acceleration(const VehicleState &state,
                         const std::vector<PathPoint> &path) {
    double nearest = std::numeric_limits<double>::infinity();
    double acceleration = 0.0;
    for (const auto &point : path) {
        const double distance =
            std::hypot(point.x - state.x, point.y - state.y);
        if (distance < nearest) {
            nearest = distance;
            acceleration = point.a;
        }
    }
    return acceleration;
}

}  // namespace

MapCommand map_command(const VehicleState &state,
                       const std::vector<PathPoint> &path,
                       const TyreModel &model, const MapParams &params) {
    validate_parameters(params);
    validate_inputs(state, path);
    roboracer_controller_baseline::Trajectory trajectory;
    trajectory.reserve(path.size());
    for (const auto &point : path) {
        trajectory.push_back({point.x, point.y, point.v});
    }
    roboracer_controller_baseline::ControllerParams pursuit;
    pursuit.lookahead_distance = params.lookahead_distance;
    pursuit.lookahead_gain = params.lookahead_gain;
    pursuit.minimum_speed = params.minimum_speed;
    pursuit.maximum_speed = params.maximum_speed;
    pursuit.closed_trajectory = params.closed_trajectory;
    pursuit.speed_source =
        roboracer_controller_baseline::SpeedSource::TRAJECTORY;

    // Pursuit is exact at the rear axle, so the curvature is taken there.
    VehicleState rear = state;
    rear.x -= model.cg_to_rear * std::cos(state.yaw);
    rear.y -= model.cg_to_rear * std::sin(state.yaw);
    const auto aim = roboracer_controller_baseline::PurePursuit::compute(
        rear, trajectory, pursuit);

    MapCommand command;
    command.target_x = aim.target_x;
    command.target_y = aim.target_y;
    // Below minimum_speed, v^2 k would vanish: steer by geometry instead.
    const double speed = std::max(state.speed, params.minimum_speed);
    command.wanted_accel = speed * speed * aim.curvature;
    // steering_for cuts at a_x = 0 itself, so report the smaller of the two.
    command.accel_limit =
        std::min(roboracer_tyre_model::lateral_accel_limit(
                     speed, line_acceleration(state, path), model),
                 roboracer_tyre_model::lateral_accel_limit(speed, 0.0, model));
    command.steering_angle = std::clamp(
        roboracer_tyre_model::steering_for(
            speed,
            std::clamp(command.wanted_accel, -command.accel_limit,
                       command.accel_limit),
            model),
        -params.maximum_steering_angle, params.maximum_steering_angle);
    // The speed is the line's, by exactly Pure Pursuit's rule at the CoG.
    command.speed = roboracer_controller_baseline::PurePursuit::compute(
                        state, trajectory, pursuit)
                        .speed;
    // The supervisor's clamp passes NaN on, so none leaves here.
    if (!std::isfinite(command.steering_angle) ||
        !std::isfinite(command.speed)) {
        throw std::invalid_argument("command is not finite");
    }
    return command;
}

}  // namespace roboracer_controller_map

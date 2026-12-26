#pragma once

#include <vector>

#include "roboracer_controller_baseline/pure_pursuit.hpp"
#include "roboracer_tyre_model/tyre_model.hpp"

// MAP, "Model- and Acceleration-based Pursuit" (Becker et al., arXiv
// 2209.04346, eq. 1-4): the lookahead point gives a wanted lateral
// acceleration, a tyre model gives the steering angle for it.
namespace roboracer_controller_map {

// The pose is the centre of gravity's, as /odom gives it.
using VehicleState = roboracer_controller_baseline::VehicleState;
using TyreModel = roboracer_tyre_model::TyreModel;

struct PathPoint {
    double x{};
    double y{};
    double v{};
    double a{};  // the line's own acceleration, m/s^2
};

struct MapParams {
    double lookahead_distance{1.0};
    double lookahead_gain{0.0};
    double minimum_speed{0.5};
    double maximum_speed{0.0};           // no default: 0 is refused
    double maximum_steering_angle{0.0};  // no default: 0 is refused
    bool closed_trajectory{true};
};

struct MapCommand {
    double steering_angle{};
    double speed{};
    double wanted_accel{};  // before the cut
    double accel_limit{};   // the cut
    double target_x{};
    double target_y{};
};

// Every parameter finite and positive (lookahead_gain: not negative), and
// maximum_speed at least minimum_speed; throws std::invalid_argument.
void validate_parameters(const MapParams &params);

// Throws std::invalid_argument naming the input on a non-finite pose or path
// value, an empty path, a bad parameter or a command that is not finite.
MapCommand map_command(const VehicleState &state,
                       const std::vector<PathPoint> &path,
                       const TyreModel &model, const MapParams &params);

}  // namespace roboracer_controller_map

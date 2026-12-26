#include "roboracer_tyre_model/tyre_model.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace roboracer_tyre_model {
namespace {

constexpr double gravity = 9.81;

struct Curve {
    double shape;      // Pacejka C
    double stiffness;  // Pacejka B, 1/rad
};

Curve curve_of(const AxleTyre &tyre) {
    const double shape = 2.0 - (2.0 / M_PI) * std::asin(tyre.friction_sliding /
                                                        tyre.friction_peak);
    return {shape, std::tan(M_PI / (2.0 * shape)) / tyre.slip_at_peak};
}

// NOLINTBEGIN(bugprone-easily-swappable-parameters): plain physical scalars
// The slip angle on the rising side of the curve that gives a friction
// coefficient; a friction past the peak gives the peak's slip.
double slip_for(double friction, const AxleTyre &tyre) {
    const Curve curve = curve_of(tyre);
    const double share = std::min(friction / tyre.friction_peak, 1.0);
    return std::tan(std::asin(share) / curve.shape) / curve.stiffness;
}

}  // namespace

namespace {

TyreModel read_tyre_model(const std::string &path) {
    const YAML::Node doc = YAML::LoadFile(path);
    const auto number = [&path](const YAML::Node &entry,
                                const std::string &key) {
        double value = 0.0;
        if (!entry || !entry.IsMap() || !entry["value"] ||
            !YAML::convert<double>::decode(entry["value"], value) ||
            !std::isfinite(value) || value <= 0.0) {
            throw std::runtime_error(path + ": " + key +
                                     " is not a finite positive number");
        }
        return value;
    };
    const auto in = [&doc, &number](const std::string &group,
                                    const std::string &key) {
        const YAML::Node node = doc.IsMap() ? doc[group] : YAML::Node();
        const YAML::Node entry =
            node && node.IsMap() ? node[key] : YAML::Node();
        return number(entry, group + "." + key);
    };
    const auto axle = [&path, &in](const std::string &name) {
        const AxleTyre tyre{in(name, "friction_peak"), in(name, "slip_at_peak"),
                            in(name, "friction_sliding")};
        if (tyre.friction_sliding >= tyre.friction_peak) {
            throw std::runtime_error(path + ": " + name +
                                     ".friction_sliding is not under the peak");
        }
        return tyre;
    };
    TyreModel model{};
    model.effective_wheelbase = in("geometry", "effective_wheelbase");
    model.cg_to_rear = in("geometry", "cg_to_rear");
    model.linear_drag =
        number(doc.IsMap() ? doc["linear_drag"] : YAML::Node(), "linear_drag");
    model.front = axle("front");
    model.rear = axle("rear");
    model.grip_sustained = in("grip", "sustained");
    model.grip_peak = in("grip", "peak");
    model.safety_factor = in("grip", "safety_factor");
    return model;
}

}  // namespace

TyreModel load_tyre_model(const std::string &path) {
    try {
        return read_tyre_model(path);
    } catch (const YAML::Exception &error) {
        // yaml-cpp's message has the line and column, not the file
        throw std::runtime_error(path + ": " + error.what());
    }
}

double axle_friction(double slip, const AxleTyre &tyre) {
    const Curve curve = curve_of(tyre);
    return tyre.friction_peak *
           std::sin(curve.shape * std::atan(curve.stiffness * slip));
}

double steering_for(double speed, double lateral_accel,
                    const TyreModel &model) {
    if (speed <= 0.0) {
        return 0.0;
    }
    const double limit = lateral_accel_limit(speed, 0.0, model);
    const double demand = std::min(std::fabs(lateral_accel), limit);
    // In a steady corner both axles carry a_y / g.
    const double angle =
        std::atan(model.effective_wheelbase * demand / (speed * speed)) +
        slip_for(demand / gravity, model.front) -
        slip_for(demand / gravity, model.rear);
    // Mirrored, not copysign: the angle is negative (counter-steer) when the
    // rear slips more than the front slip and the geometry together.
    return lateral_accel < 0.0 ? -angle : angle;
}

double lateral_accel_limit(double speed, double longitudinal_accel,
                           const TyreModel &model) {
    const double budget = model.grip_peak * model.safety_factor;
    const double tyre = longitudinal_accel + model.linear_drag * speed;
    return std::sqrt(std::max(0.0, budget * budget - tyre * tyre));
}

// NOLINTEND(bugprone-easily-swappable-parameters)

}  // namespace roboracer_tyre_model

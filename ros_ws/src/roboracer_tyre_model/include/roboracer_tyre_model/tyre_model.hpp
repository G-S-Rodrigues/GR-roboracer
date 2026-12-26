#pragma once

#include <string>

namespace roboracer_tyre_model {

// One axle's lateral friction curve (Pacejka, E = 0), over slip angle in rad.
struct AxleTyre {
    double friction_peak;
    double slip_at_peak;
    double friction_sliding;  // below friction_peak
};

struct TyreModel {
    double effective_wheelbase;  // m, as the car turns, not as it is built
    double linear_drag;          // 1/s: deceleration per m/s, no tyre force
    AxleTyre front;
    AxleTyre rear;
    double grip_sustained;  // m/s^2: what a raceline plans at
    double grip_peak;       // m/s^2: the highest value held, a lower bound
    double safety_factor;   // of grip_peak: the live limit
    double cg_to_rear;      // m, centre of gravity to rear axle
};

// Reads a tyres.yaml. Throws std::runtime_error naming the key on a missing,
// non-finite or non-positive value, and on a sliding friction not under peak.
TyreModel load_tyre_model(const std::string &path);

// The friction coefficient at a slip angle, odd in slip.
double axle_friction(double slip, const AxleTyre &tyre);

// The steering angle (rad) for a steady lateral acceleration at a speed.
// |lateral_accel| is first cut to the live limit at zero longitudinal
// acceleration. This does not know a_x: a caller that brakes first cuts its
// demand with lateral_accel_limit(speed, a_x). A speed of 0 or less gives 0.
// The result is NOT limited to the car's steering stop (0.5236 rad on the
// AutoDRIVE car): at low speed it goes past it, and the caller clamps. A NaN
// speed or lateral_accel returns NaN, which the caller must not command. It is
// negative against the turn (counter-steer) when the rear slips more.
double steering_for(double speed, double lateral_accel, const TyreModel &model);

// The live lateral limit (m/s^2) left beside a longitudinal acceleration of
// the body; drag is added back, the tyre does not carry it. Never negative,
// and 0 for a NaN speed or acceleration.
double lateral_accel_limit(double speed, double longitudinal_accel,
                           const TyreModel &model);

}  // namespace roboracer_tyre_model

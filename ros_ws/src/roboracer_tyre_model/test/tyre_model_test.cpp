#include "roboracer_tyre_model/tyre_model.hpp"

#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace roboracer_tyre_model {
namespace {

constexpr double gravity = 9.81;

// Two different axles, so the slip terms do not cancel, and a limit far above
// the demands the lookup is asked for.
TyreModel uneven_car() {
    return {0.34, 0.273, {0.95, 0.030, 0.6}, {1.05, 0.012, 0.8}, 8.0,
            12.0, 1.0};
}

// The slip on the rising side of the curve, by bisection.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): a friction, then axle
double slip_of(double friction, const AxleTyre &tyre) {
    double low = 0.0;
    double high = tyre.slip_at_peak;
    for (int i = 0; i < 80; ++i) {
        const double mid = 0.5 * (low + high);
        (axle_friction(mid, tyre) < friction ? low : high) = mid;
    }
    return 0.5 * (low + high);
}

TEST(TyreModelTest, Tyre1010FrictionPeaksThenTendsToSliding) {
    const AxleTyre tyre{0.97, 0.016, 0.5};

    EXPECT_NEAR(axle_friction(0.016, tyre), 0.97, 1e-12);
    EXPECT_LT(axle_friction(0.012, tyre), 0.97);
    EXPECT_LT(axle_friction(0.022, tyre), 0.97);
    EXPECT_NEAR(axle_friction(1000.0, tyre), 0.5, 1e-3);
    EXPECT_DOUBLE_EQ(axle_friction(-0.01, tyre), -axle_friction(0.01, tyre));
    EXPECT_GT(axle_friction(0.01, tyre), 0.0);
}

TEST(TyreModelTest, Tyre1020SteeringSolvesTheTwoAxleBalance) {
    const TyreModel car = uneven_car();
    for (const double speed : {2.0, 3.5, 5.0, 8.0}) {
        for (const double demand : {-8.0, -5.0, -1.0, 1.0, 5.0, 8.0}) {
            const double steering = steering_for(speed, demand, car);
            // the lateral acceleration that balances at that angle
            double low = 0.0;
            double high = 9.0;
            for (int i = 0; i < 80; ++i) {
                const double a = 0.5 * (low + high);
                const double angle =
                    std::atan(car.effective_wheelbase * a / (speed * speed)) +
                    slip_of(a / gravity, car.front) -
                    slip_of(a / gravity, car.rear);
                (angle < std::fabs(steering) ? low : high) = a;
            }
            EXPECT_NEAR(std::copysign(0.5 * (low + high), steering), demand,
                        1e-6)
                << speed << " " << demand;
        }
    }
    EXPECT_EQ(steering_for(0.0, 5.0, car), 0.0);
    EXPECT_EQ(steering_for(-1.0, 5.0, car), 0.0);
}

TEST(TyreModelTest, Tyre1030CommittedCarSteersByItsEffectiveWheelbase) {
    const TyreModel car = load_tyre_model(ROBORACER_TYRE_FILE);

    // 0.0776 rad would be the built wheelbase, 0.324 m.
    EXPECT_NEAR(steering_for(5.4, 7.0, car), 0.0811, 1e-4);
    // both axles share one curve here, so the slip terms cancel
    EXPECT_NEAR(steering_for(5.4, 7.0, car),
                std::atan(0.338802 * 7.0 / (5.4 * 5.4)), 1e-12);
    const double limit = lateral_accel_limit(5.4, 0.0, car);
    ASSERT_GT(limit, 7.0);
    EXPECT_GT(steering_for(5.4, limit, car), steering_for(5.4, 7.0, car));
    EXPECT_DOUBLE_EQ(steering_for(5.4, limit + 5.0, car),
                     steering_for(5.4, limit, car));
    EXPECT_DOUBLE_EQ(steering_for(5.4, -limit - 5.0, car),
                     -steering_for(5.4, limit, car));
}

TEST(TyreModelTest, Tyre1040LimitIsAFrictionCircleOfTyreForce) {
    const TyreModel car = load_tyre_model(ROBORACER_TYRE_FILE);
    const YAML::Node grip = YAML::LoadFile(ROBORACER_TYRE_FILE)["grip"];
    const double live = grip["peak"]["value"].as<double>() *
                        grip["safety_factor"]["value"].as<double>();
    const double speed = 6.0;
    const double drag = car.linear_drag * speed;

    // coasting down with the drag alone costs the tyre nothing
    EXPECT_NEAR(lateral_accel_limit(speed, -drag, car), live, 1e-12);
    EXPECT_GT(live, 0.0);
    EXPECT_NEAR(lateral_accel_limit(speed, live - drag, car), 0.0, 1e-6);
    EXPECT_DOUBLE_EQ(lateral_accel_limit(speed, 4.0 - drag, car),
                     lateral_accel_limit(speed, -4.0 - drag, car));
    EXPECT_LT(lateral_accel_limit(speed, 4.0 - drag, car), live);
    EXPECT_EQ(lateral_accel_limit(speed, 100.0, car), 0.0);
    EXPECT_EQ(lateral_accel_limit(speed, -100.0, car), 0.0);
}

std::string write_file(const YAML::Node &doc) {
    const std::string path = testing::TempDir() + "tyres.yaml";
    std::ofstream(path) << doc;
    return path;
}

TEST(TyreModelTest, Tyre1050LoaderReadsTheFileAndNamesABadKey) {
    const TyreModel car = load_tyre_model(ROBORACER_TYRE_FILE);
    const YAML::Node doc = YAML::LoadFile(ROBORACER_TYRE_FILE);
    const auto value = [&doc](const std::string &group, const char *key) {
        return doc[group][key]["value"].as<double>();
    };
    EXPECT_EQ(car.effective_wheelbase,
              value("geometry", "effective_wheelbase"));
    EXPECT_EQ(car.linear_drag, doc["linear_drag"]["value"].as<double>());
    EXPECT_EQ(car.front.friction_peak, value("front", "friction_peak"));
    EXPECT_EQ(car.front.slip_at_peak, value("front", "slip_at_peak"));
    EXPECT_EQ(car.front.friction_sliding, value("front", "friction_sliding"));
    EXPECT_EQ(car.rear.friction_peak, value("rear", "friction_peak"));
    EXPECT_EQ(car.rear.slip_at_peak, value("rear", "slip_at_peak"));
    EXPECT_EQ(car.rear.friction_sliding, value("rear", "friction_sliding"));
    EXPECT_EQ(car.grip_sustained, value("grip", "sustained"));
    EXPECT_EQ(car.grip_peak, value("grip", "peak"));
    EXPECT_EQ(car.safety_factor, value("grip", "safety_factor"));

    const std::vector<std::pair<std::string, std::string>> keys = {
        {"geometry", "effective_wheelbase"},
        {"front", "friction_peak"},
        {"front", "slip_at_peak"},
        {"front", "friction_sliding"},
        {"rear", "friction_peak"},
        {"rear", "slip_at_peak"},
        {"rear", "friction_sliding"},
        {"grip", "sustained"},
        {"grip", "peak"},
        {"grip", "safety_factor"}};
    const auto expect_throw = [](const YAML::Node &bad,
                                 const std::string &name) {
        try {
            load_tyre_model(write_file(bad));
            ADD_FAILURE() << "expected a throw naming " << name;
        } catch (const std::runtime_error &error) {
            EXPECT_NE(std::string(error.what()).find(name), std::string::npos)
                << error.what();
        }
    };
    for (const auto &[group, key] : keys) {
        std::string name = group;
        name.append(".").append(key);
        for (const char *wrong : {".nan", ".inf", "0.0", "-1.0", "fast"}) {
            YAML::Node bad = YAML::Clone(doc);
            bad[group][key]["value"] = wrong;
            expect_throw(bad, name);
        }
        YAML::Node bad = YAML::Clone(doc);
        bad[group].remove(key);
        expect_throw(bad, name);
    }
    YAML::Node no_drag = YAML::Clone(doc);
    no_drag.remove("linear_drag");
    expect_throw(no_drag, "linear_drag");
    YAML::Node no_sliding = YAML::Clone(doc);
    no_sliding["front"]["friction_sliding"]["value"] = 2.0;
    expect_throw(no_sliding, "front.friction_sliding");
}

}  // namespace
}  // namespace roboracer_tyre_model

#include "roboracer_tyre_model/tyre_model.hpp"

#include <gtest/gtest.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdlib>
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
    return {0.34, 0.273, {0.95, 0.030, 0.6}, {1.05, 0.012, 0.8}, 8.0, 12.0,
            1.0,  0.16};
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

TEST(TyreModelTest, Tyre1020CounterSteersWhenTheRearSlipsMore) {
    TyreModel car = uneven_car();
    car.front.slip_at_peak = 0.010;
    car.rear.slip_at_peak = 0.033;
    const double speed = 20.0;
    const double demand = 8.0;
    const double want =
        std::atan(car.effective_wheelbase * demand / (speed * speed)) +
        slip_of(demand / gravity, car.front) -
        slip_of(demand / gravity, car.rear);
    ASSERT_LT(want, 0.0);

    EXPECT_NEAR(steering_for(speed, demand, car), want, 1e-9);
    EXPECT_NEAR(steering_for(speed, -demand, car), -want, 1e-9);
}

TEST(TyreModelTest, Tyre1020DemandPastAFrictionPeakUsesThePeakSlip) {
    // a limit above what either axle's friction gives: 11 / g is over 0.95
    const TyreModel car = uneven_car();
    const double speed = 8.0;
    const double front_alone =
        std::atan(car.effective_wheelbase * 11.0 / (speed * speed)) +
        car.front.slip_at_peak - slip_of(1.05, car.rear);

    EXPECT_NEAR(steering_for(speed, 11.0, car), front_alone, 1e-6);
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
    EXPECT_NEAR(lateral_accel_limit(speed, 4.0 - drag, car),
                std::sqrt(live * live - 16.0), 1e-12);
    EXPECT_EQ(lateral_accel_limit(speed, 100.0, car), 0.0);
    EXPECT_EQ(lateral_accel_limit(speed, -100.0, car), 0.0);
}

// A new file of its own each call: two runs at once must not share one.
std::string write_text(const std::string &text) {
    std::string path = testing::TempDir() + "tyres_XXXXXX";
    const int descriptor = mkstemp(path.data());
    if (descriptor < 0) {
        throw std::runtime_error("cannot create " + path);
    }
    close(descriptor);
    std::ofstream(path) << text;
    return path;
}

std::string write_file(const YAML::Node &doc) {
    return write_text(YAML::Dump(doc));
}

TEST(TyreModelTest, Tyre1050LoaderReadsTheFileAndNamesABadKey) {
    const TyreModel car = load_tyre_model(ROBORACER_TYRE_FILE);
    const YAML::Node doc = YAML::LoadFile(ROBORACER_TYRE_FILE);
    const auto value = [&doc](const std::string &group, const char *key) {
        return doc[group][key]["value"].as<double>();
    };
    EXPECT_EQ(car.effective_wheelbase,
              value("geometry", "effective_wheelbase"));
    EXPECT_EQ(car.cg_to_rear, value("geometry", "cg_to_rear"));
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

    // the committed axles are equal; unequal ones must not be crossed
    YAML::Node uneven = YAML::Clone(doc);
    uneven["front"]["friction_peak"]["value"] = 0.91;
    uneven["rear"]["friction_peak"]["value"] = 0.92;
    uneven["front"]["slip_at_peak"]["value"] = 0.021;
    uneven["rear"]["slip_at_peak"]["value"] = 0.022;
    uneven["front"]["friction_sliding"]["value"] = 0.41;
    uneven["rear"]["friction_sliding"]["value"] = 0.42;
    const TyreModel crossed = load_tyre_model(write_file(uneven));
    EXPECT_EQ(crossed.front.friction_peak, 0.91);
    EXPECT_EQ(crossed.rear.friction_peak, 0.92);
    EXPECT_EQ(crossed.front.slip_at_peak, 0.021);
    EXPECT_EQ(crossed.rear.slip_at_peak, 0.022);
    EXPECT_EQ(crossed.front.friction_sliding, 0.41);
    EXPECT_EQ(crossed.rear.friction_sliding, 0.42);

    const std::vector<std::pair<std::string, std::string>> keys = {
        {"geometry", "effective_wheelbase"},
        {"geometry", "cg_to_rear"},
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

// The message of the runtime_error loading `text` throws; empty if none.
std::string refusal(const std::string &text) {
    const std::string path = write_text(text);
    try {
        load_tyre_model(path);
    } catch (const std::runtime_error &error) {
        const std::string message = error.what();
        EXPECT_NE(message.find(path), std::string::npos) << message;
        return message;
    }
    ADD_FAILURE() << "expected a throw for: " << text;
    return "";
}

TEST(TyreModelTest, Tyre1050MalformedFilesNameTheFileAndThePlace) {
    const YAML::Node doc = YAML::LoadFile(ROBORACER_TYRE_FILE);

    YAML::Node bare = YAML::Clone(doc);
    bare["geometry"]["effective_wheelbase"] = 0.34;
    EXPECT_NE(refusal(YAML::Dump(bare)).find("geometry.effective_wheelbase"),
              std::string::npos);
    YAML::Node bare_drag = YAML::Clone(doc);
    bare_drag["linear_drag"] = 0.273;
    EXPECT_NE(refusal(YAML::Dump(bare_drag)).find("linear_drag"),
              std::string::npos);
    YAML::Node scalar_group = YAML::Clone(doc);
    scalar_group["front"] = 3;
    EXPECT_NE(refusal(YAML::Dump(scalar_group)).find("front."),
              std::string::npos);
    EXPECT_NE(refusal("3\n").find("geometry."), std::string::npos);
    EXPECT_NE(refusal("front: [1, 2\n").find("line"), std::string::npos);
}

}  // namespace
}  // namespace roboracer_tyre_model

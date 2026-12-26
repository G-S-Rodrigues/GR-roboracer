#include "roboracer_controller_map/map_controller.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace roboracer_controller_map {
namespace {

using roboracer_controller_baseline::ControllerParams;
using roboracer_controller_baseline::PurePursuit;
using roboracer_controller_baseline::SpeedSource;
using roboracer_controller_baseline::Trajectory;

TyreModel committed_car() {
    return roboracer_tyre_model::load_tyre_model(ROBORACER_TYRE_FILE);
}

MapParams params() {
    MapParams p;
    p.maximum_speed = 23.0;
    p.maximum_steering_angle = 0.5236;
    return p;
}

// A closed circle of points about 0.05 m apart, driven from the origin along
// x; turn is +1 for left and -1 for right. The line's `a` is `near_a` within
// 0.5 m of arc of the origin and 0 elsewhere, so only the car's vertex has it.
std::vector<PathPoint> circle(double radius, double turn, double near_a = 0.0) {
    const int count = static_cast<int>(std::lround(2 * M_PI * radius / 0.05));
    std::vector<PathPoint> path;
    for (int i = 0; i < count; ++i) {
        const double angle = 2 * M_PI * i / count;
        const double arc = radius * std::min(angle, 2 * M_PI - angle);
        path.push_back({radius * std::sin(angle),
                        turn * radius * (1.0 - std::cos(angle)), 3.0,
                        arc < 0.5 ? near_a : 0.0});
    }
    return path;
}

// The pose whose rear axle is at the origin, heading along x.
VehicleState on_circle(double speed) {
    return {committed_car().cg_to_rear, 0.0, 0.0, speed};
}

TEST(MapControllerTest, Cmap1010SteersForTheCircleFromTheRearAxle) {
    for (const double turn : {1.0, -1.0}) {
        const MapCommand command = map_command(
            on_circle(3.0), circle(2.0, turn), committed_car(), params());
        EXPECT_NEAR(command.wanted_accel, turn * 4.5, 0.02);
        // a centre-of-gravity law gives 0.2216
        EXPECT_NEAR(command.steering_angle, turn * 0.1678, 0.002);
    }
}

TEST(MapControllerTest, Cmap1020CutsForTheLinesBraking) {
    const MapCommand command = map_command(
        on_circle(4.0), circle(1.2, 1.0, -4.0), committed_car(), params());
    EXPECT_NEAR(command.wanted_accel, 13.33, 0.1);
    EXPECT_NEAR(command.accel_limit, 7.396, 0.002);
    EXPECT_NEAR(command.steering_angle, 0.1554, 0.002);
}

TEST(MapControllerTest, Cmap1020CutsAtTheLiveLimitWithoutBraking) {
    const MapCommand command = map_command(on_circle(4.0), circle(1.2, 1.0),
                                           committed_car(), params());
    EXPECT_NEAR(command.accel_limit, 7.872, 0.002);
    EXPECT_NEAR(command.steering_angle, 0.1652, 0.002);  // uncut: 0.2752
}

TEST(MapControllerTest, Cmap1020ReportsTheSmallerLimitWhenCoasting) {
    const MapCommand command = map_command(
        on_circle(4.0), circle(1.2, 1.0, -1.092), committed_car(), params());
    EXPECT_NEAR(command.accel_limit, 7.872, 0.002);  // not 7.9475
}

TEST(MapControllerTest, Cmap1025AngleNeverFallsAndHoldsAboveTheLimit) {
    const double speed = 4.0;  // one speed: the limit moves with it (drag)
    double previous = 0.0;
    double at_limit = 0.0;
    // wanted = v^2 / R: from just under the 7.872 limit to three times it
    for (double share = 0.95; share <= 3.0; share += 0.05) {
        const double radius = speed * speed / (share * 7.872);
        const double angle = map_command(on_circle(speed), circle(radius, 1.0),
                                         committed_car(), params())
                                 .steering_angle;
        EXPECT_GE(angle, previous - 1e-4) << share;
        previous = angle;
        if (share > 1.04) {
            if (at_limit == 0.0) {
                at_limit = angle;
            }
            EXPECT_NEAR(angle, at_limit, 1e-9) << share;
        }
    }
}

TEST(MapControllerTest, Cmap1030SteersByGeometryAtAndBelowStandstill) {
    MapParams p = params();
    p.lookahead_distance = 0.3;
    p.maximum_steering_angle = 0.7;
    const auto at = [&p](double speed) {
        return map_command(on_circle(speed), circle(0.5, 1.0), committed_car(),
                           p)
            .steering_angle;
    };
    const double reference = at(0.5);
    EXPECT_NEAR(reference, 0.5955, 0.002);
    for (const double speed : {-1.0, 0.0, 0.25}) {
        EXPECT_NEAR(at(speed), reference, 1e-9) << speed;
    }
}

TEST(MapControllerTest, Cmap1040ClampsToTheSteeringStop) {
    MapParams p = params();
    p.lookahead_distance = 0.3;
    for (const double turn : {1.0, -1.0}) {
        EXPECT_DOUBLE_EQ(
            map_command(on_circle(0.5), circle(0.5, turn), committed_car(), p)
                .steering_angle,
            turn * 0.5236);
    }
}

TEST(MapControllerTest, Cmap1050SpeedIsPurePursuitsAtTheCentreOfGravity) {
    std::vector<PathPoint> path;
    Trajectory trajectory;
    for (int i = 0; i < 200; ++i) {
        const double x = 0.05 * i;
        const double v = 1.0 + 0.04 * i;
        path.push_back({x, 0.0, v, 0.0});
        trajectory.push_back({x, 0.0, v});
    }
    MapParams p = params();
    p.closed_trajectory = false;
    ControllerParams pursuit;
    pursuit.maximum_speed = p.maximum_speed;
    pursuit.closed_trajectory = false;
    pursuit.speed_source = SpeedSource::TRAJECTORY;
    for (const double x : {0.0, 1.02, 3.33, 7.5, 9.9}) {
        for (const double yaw : {0.0, 0.7, -2.0}) {
            const VehicleState state{x, 0.1, yaw, 3.0};
            EXPECT_DOUBLE_EQ(
                map_command(state, path, committed_car(), p).speed,
                PurePursuit::compute(state, trajectory, pursuit).speed)
                << x << " " << yaw;
        }
    }
}

// The message of the invalid_argument the call throws; "" if it throws none.
std::string refusal(const VehicleState &state,
                    const std::vector<PathPoint> &path, const MapParams &p) {
    try {
        map_command(state, path, committed_car(), p);
    } catch (const std::invalid_argument &error) {
        return error.what();
    }
    return "";
}

void expect_refusal(const std::string &message, const std::string &name) {
    EXPECT_NE(message.find(name), std::string::npos)
        << "expected a throw naming " << name << ", got '" << message << "'";
}

TEST(MapControllerTest, Cmap1060RefusesABadInputByName) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const auto path = circle(2.0, 1.0);
    for (const double bad : {nan, inf}) {
        const struct {
            double VehicleState::*field;
            const char *name;
        } poses[] = {{&VehicleState::x, "state.x"},
                     {&VehicleState::y, "state.y"},
                     {&VehicleState::yaw, "state.yaw"},
                     {&VehicleState::speed, "state.speed"}};
        for (const auto &pose : poses) {
            VehicleState state = on_circle(3.0);
            state.*(pose.field) = bad;
            expect_refusal(refusal(state, path, params()), pose.name);
        }
        const struct {
            double PathPoint::*field;
            const char *name;
        } points[] = {{&PathPoint::x, "point.x"},
                      {&PathPoint::y, "point.y"},
                      {&PathPoint::v, "point.v"},
                      {&PathPoint::a, "point.a"}};
        for (const auto &point : points) {
            auto wrong = path;
            wrong[7].*(point.field) = bad;
            expect_refusal(refusal(on_circle(3.0), wrong, params()),
                           point.name);
        }
    }
    expect_refusal(refusal(on_circle(3.0), {}, params()), "path");
}

TEST(MapControllerTest, Cmap1060RefusesABadParameterByName) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const struct {
        double MapParams::*field;
        const char *name;
    } positive[] = {
        {&MapParams::lookahead_distance, "lookahead_distance"},
        {&MapParams::minimum_speed, "minimum_speed"},
        {&MapParams::maximum_speed, "maximum_speed"},
        {&MapParams::maximum_steering_angle, "maximum_steering_angle"}};
    const auto path = circle(2.0, 1.0);
    for (const auto &parameter : positive) {
        for (const double bad : {nan, -1.0, 0.0}) {
            MapParams p = params();
            p.*(parameter.field) = bad;
            expect_refusal(refusal(on_circle(3.0), path, p), parameter.name);
        }
    }
    for (const double bad : {nan, -1.0}) {
        MapParams p = params();
        p.lookahead_gain = bad;
        expect_refusal(refusal(on_circle(3.0), path, p), "lookahead_gain");
    }
    EXPECT_EQ(refusal(on_circle(3.0), path, params()), "");
}

TEST(MapControllerTest, Cmap1070LooksTheAngleUpInTheTyreModel) {
    // unequal axles, so the slip terms do not cancel
    const TyreModel car{
        0.34, 0.273,   {0.95, 0.030, 0.6}, {1.05, 0.012, 0.8}, 8.0, 12.0,
        1.0,  0.159707};
    const MapCommand command =
        map_command(on_circle(3.0), circle(2.0, 1.0), car, params());
    EXPECT_NEAR(
        command.steering_angle,
        roboracer_tyre_model::steering_for(3.0, command.wanted_accel, car),
        1e-12);
    EXPECT_GT(std::fabs(command.steering_angle -
                        std::atan(0.34 * command.wanted_accel / 9.0)),
              0.002);
}

// The path and the pose turned by `heading` about the origin and moved, with
// the path starting 37 vertices further on: the car is not at vertex 0.
struct Placed {
    VehicleState state;
    std::vector<PathPoint> path;
};

Placed place(const VehicleState &state, std::vector<PathPoint> path,
             double heading) {
    const double c = std::cos(heading);
    const double s = std::sin(heading);
    const auto move = [c, s](double &x, double &y) {
        const double turned_x = c * x - s * y + 3.0;
        y = s * x + c * y - 2.0;
        x = turned_x;
    };
    std::rotate(path.begin(), path.begin() + 37, path.end());
    for (auto &point : path) {
        move(point.x, point.y);
    }
    VehicleState moved = state;
    move(moved.x, moved.y);
    moved.yaw += heading;
    return {moved, path};
}

TEST(MapControllerTest, Cmap1015SteersTheSameAtAnyHeading) {
    for (const double heading : {M_PI / 2, M_PI, -M_PI / 2, 0.7}) {
        for (const double turn : {1.0, -1.0}) {
            const Placed at = place(on_circle(3.0), circle(2.0, turn), heading);
            EXPECT_NEAR(
                map_command(at.state, at.path, committed_car(), params())
                    .steering_angle,
                turn * 0.1678, 0.002)
                << heading << " " << turn;
        }
    }
}

TEST(MapControllerTest, Cmap1022CutsARightTurnForTheLineWhereTheCarIs) {
    const Placed at = place(on_circle(4.0), circle(1.2, -1.0, -4.0), M_PI / 2);
    const MapCommand command =
        map_command(at.state, at.path, committed_car(), params());
    EXPECT_NEAR(command.accel_limit, 7.396, 0.002);
    EXPECT_NEAR(command.steering_angle, -0.1554, 0.002);
}

TEST(MapControllerTest, Cmap1022CutsForTheLinesAccelerationToo) {
    const MapCommand command = map_command(
        on_circle(4.0), circle(1.2, 1.0, 3.0), committed_car(), params());
    EXPECT_NEAR(command.accel_limit, 6.813, 0.002);
    EXPECT_NEAR(command.steering_angle, 0.1433, 0.002);
}

TEST(MapControllerTest, Cmap1022TakesTheLinesAccelerationAtTheCentre) {
    auto path = circle(1.2, 1.0);
    const VehicleState state = on_circle(4.0);
    for (auto &point : path) {
        // within 6 cm of the centre of gravity; the rear axle is 16 cm back
        if (std::hypot(point.x - state.x, point.y - state.y) < 0.06) {
            point.a = -4.0;
        }
    }
    EXPECT_NEAR(map_command(state, path, committed_car(), params()).accel_limit,
                7.396, 0.002);
}

// A straight line along x from 0 to 10 m, and the pose whose rear axle is at
// (rear_x, offset), heading along it.
std::vector<PathPoint> straight(double v = 3.0) {
    std::vector<PathPoint> path;
    for (int i = 0; i <= 200; ++i) {
        path.push_back({0.05 * i, 0.0, v, 0.0});
    }
    return path;
}

VehicleState beside(double rear_x, double offset, double speed) {
    return {rear_x + committed_car().cg_to_rear, offset, 0.0, speed};
}

// The uncut angle to (target_x, 0) from the rear axle of a pose along x.
double pursuit_angle(const VehicleState &pose, double target_x) {
    const double offset = pose.y;
    const double dx = target_x - (pose.x - committed_car().cg_to_rear);
    const double curvature = -2.0 * offset / (dx * dx + offset * offset);
    return std::atan(committed_car().effective_wheelbase * curvature);
}

TEST(MapControllerTest, Cmap1080AimsWithTheLookaheadItIsGiven) {
    MapParams p = params();
    p.closed_trajectory = false;
    const struct {
        double distance, gain, speed, ahead;
    } cases[] = {
        {1.0, 0.0, 2.0, 1.0}, {2.0, 0.0, 2.0, 2.0}, {1.0, 0.75, 4.0, 3.0}};
    for (const auto &c : cases) {
        p.lookahead_distance = c.distance;
        p.lookahead_gain = c.gain;
        const MapCommand command = map_command(beside(2.0, 0.2, c.speed),
                                               straight(), committed_car(), p);
        EXPECT_NEAR(command.target_x, 2.0 + c.ahead, 1e-6) << c.ahead;
        EXPECT_NEAR(command.target_y, 0.0, 1e-9) << c.ahead;
        EXPECT_NEAR(command.steering_angle,
                    pursuit_angle(beside(2.0, 0.2, c.speed), 2.0 + c.ahead),
                    1e-6)
            << c.ahead;
    }
}

TEST(MapControllerTest, Cmap1080StopsAtTheEndOfAnOpenLine) {
    MapParams p = params();
    p.closed_trajectory = false;
    const MapCommand command =
        map_command(beside(9.5, 0.1, 2.0), straight(), committed_car(), p);
    EXPECT_NEAR(command.target_x, 10.0, 1e-6);
    EXPECT_NEAR(command.steering_angle,
                pursuit_angle(beside(9.5, 0.1, 2.0), 10.0), 1e-6);
}

TEST(MapControllerTest, Cmap1080GoesRoundAClosedLine) {
    // half a metre past the end is half a metre back along the closing side
    const MapCommand command = map_command(beside(9.5, 0.1, 2.0), straight(),
                                           committed_car(), params());
    EXPECT_NEAR(command.target_x, 9.5, 1e-6);
}

TEST(MapControllerTest, Cmap1080FloorsTheSpeedAtTheMinimumItIsGiven) {
    MapParams p = params();
    p.minimum_speed = 1.5;
    EXPECT_DOUBLE_EQ(
        map_command(beside(2.0, 0.0, 2.0), straight(0.2), committed_car(), p)
            .speed,
        1.5);
}

// Finite inputs whose command is not: the supervisor's clamp passes NaN on.
TEST(MapControllerTest, Cmap1060RefusesACommandThatIsNotFinite) {
    expect_refusal(refusal(beside(2.0, 0.0, 1e160), straight(), params()),
                   "command");
}

}  // namespace
}  // namespace roboracer_controller_map

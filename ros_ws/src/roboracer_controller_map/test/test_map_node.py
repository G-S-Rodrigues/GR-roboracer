"""CMAP-2010: the MAP node's wiring, through real topics.

The gtest (CMAP-1010..1080) covers the core; this covers the node around it:
the tyre file and the parameters reach the core, the line's `v` and `a` cross
`/trajectory`, the drive carries the odometry's stamp, and a refused input
gives no command, and an empty line is logged.

Every node here is renamed and every topic remapped to a `/test_cmap2010/`
name (repo-gotchas #39).
"""

import math
import time
import unittest
from pathlib import Path

import launch
import launch_ros.actions
import launch_testing
import launch_testing.actions
import pytest
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from roboracer_interfaces.msg import Trajectory, TrajectoryPoint

PREFIX = "/test_cmap2010"
TYRE_FILE = (
    Path(__file__).resolve().parents[4]
    / "config/vehicles/autodrive_roboracer_uncapped/tyres.yaml"
)
CG_TO_REAR = 0.159707
TIMEOUT_SECONDS = 10.0
SILENCE_SECONDS = 1.0

# name: circle radius, odometry speed, the line's a. `a` is on (a)'s wanted
# 4.5 m/s^2, under the limit, and on (b)'s 13.3, above it.
SCENARIOS = {
    "circle": (2.0, 3.0, 0.0),
    "flat": (1.2, 4.0, 0.0),
    "brake": (1.2, 4.0, -4.0),
}
LINE_V = 2.2

RELIABLE_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
LATCHED_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


@pytest.mark.launch_test
def generate_test_description():
    nodes = [
        launch_ros.actions.Node(
            package="roboracer_controller_map",
            executable="roboracer_controller_map_node",
            name=f"map_{name}",
            parameters=[
                {
                    "tyre_file": str(TYRE_FILE),
                    "maximum_speed": 23.0,
                    "maximum_steering_angle": 0.5236,
                }
            ],
            remappings=[
                ("/odom", f"{PREFIX}/{name}_odom"),
                ("/trajectory", f"{PREFIX}/{name}_trajectory"),
                ("/controller/drive", f"{PREFIX}/{name}_drive"),
            ],
            output="screen",
        )
        for name in SCENARIOS
    ]
    return launch.LaunchDescription(
        [*nodes, launch_testing.actions.ReadyToTest()]
    )


def _trajectory(radius: float, a: float) -> Trajectory:
    """A left circle of points about 0.05 m apart, from the origin along x."""
    message = Trajectory()
    message.header.frame_id = "map"
    message.source = "cmap2010"
    count = round(2 * math.pi * radius / 0.05)
    for index in range(count):
        angle = 2 * math.pi * index / count
        point = TrajectoryPoint()
        point.x = radius * math.sin(angle)
        point.y = radius * (1.0 - math.cos(angle))
        point.v = LINE_V
        point.a = a
        point.s = radius * angle
        message.points.append(point)
    return message


def _odometry(x: float, speed: float) -> Odometry:
    message = Odometry()
    message.header.frame_id = "map"
    message.header.stamp.sec = 17
    message.header.stamp.nanosec = 5
    message.pose.pose.position.x = x
    message.pose.pose.orientation.w = 1.0
    message.twist.twist.linear.x = speed
    return message


class TestMapNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("cmap2010_test")
        cls.drives = {}
        cls.odometries = {}
        cls.trajectories = {}
        for name in SCENARIOS:
            cls.node.create_subscription(
                AckermannDriveStamped,
                f"{PREFIX}/{name}_drive",
                lambda message, name=name: cls.drives.setdefault(
                    name, []
                ).append(message),
                RELIABLE_QOS,
            )
            cls.trajectories[name] = cls.node.create_publisher(
                Trajectory, f"{PREFIX}/{name}_trajectory", LATCHED_QOS
            )
            cls.odometries[name] = cls.node.create_publisher(
                Odometry, f"{PREFIX}/{name}_odom", RELIABLE_QOS
            )

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def _spin(self, seconds: float):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def _drive(self, *names) -> dict:
        """The first command of each named node for its good pose."""
        self.drives.clear()
        for name in names:
            radius, _, a = SCENARIOS[name]
            self.trajectories[name].publish(_trajectory(radius, a))
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while (
            any(n not in self.drives for n in names)
            and time.monotonic() < deadline
        ):
            for name in names:
                speed = SCENARIOS[name][1]
                self.odometries[name].publish(_odometry(CG_TO_REAR, speed))
            self._spin(0.05)
        self.assertEqual(sorted(set(self.drives) & set(names)), sorted(names))
        return {name: self.drives[name][0] for name in names}

    def test_cmap_2010a_the_drive_carries_the_cores_command(self):
        drive = self._drive("circle")["circle"]
        self.assertAlmostEqual(drive.drive.steering_angle, 0.1678, delta=0.002)
        self.assertAlmostEqual(drive.drive.speed, LINE_V, delta=1e-6)
        self.assertEqual(
            (drive.header.stamp.sec, drive.header.stamp.nanosec), (17, 5)
        )

    def test_cmap_2010b_the_lines_braking_crosses_the_wire(self):
        drives = self._drive("flat", "brake")
        flat = drives["flat"].drive.steering_angle
        brake = drives["brake"].drive.steering_angle
        self.assertAlmostEqual(flat, 0.1652, delta=0.002)
        self.assertAlmostEqual(brake, 0.1554, delta=0.002)
        self.assertGreater(flat - brake, 0.005)

    def test_cmap_2010c_a_refused_pose_gives_no_command(self):
        self._drive("circle")
        self._spin(SILENCE_SECONDS)  # drain the commands already on the way
        self.drives.clear()
        for _ in range(5):
            self.odometries["circle"].publish(_odometry(math.nan, 3.0))
            self._spin(0.05)
        self._spin(SILENCE_SECONDS)
        self.assertNotIn("circle", self.drives)
        self.odometries["circle"].publish(_odometry(CG_TO_REAR, 3.0))
        self._spin(SILENCE_SECONDS)
        self.assertEqual(len(self.drives.get("circle", [])), 1)

    def test_cmap_2010d_an_empty_trajectory_is_logged(self, proc_output):
        self.trajectories["circle"].publish(Trajectory())
        proc_output.assertWaitFor(
            "empty trajectory", timeout=TIMEOUT_SECONDS, stream="stderr"
        )


@launch_testing.post_shutdown_test()
class TestShutdown(unittest.TestCase):
    def test_exit_codes(self, proc_info):
        launch_testing.asserts.assertExitCodes(
            proc_info, allowable_exit_codes=[0, -2, -15]
        )

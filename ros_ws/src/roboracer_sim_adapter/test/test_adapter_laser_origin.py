"""Tier-2: /scan is ray-marched from the laser, /ground_truth/scan is not.

A separate launch from `test_adapter_contract.py`: it needs the backend
launched with the vehicle file, which carries the laser mount, and held, so
every sample is taken at one known pose.
"""

import math
import statistics
import sys
import time
import unittest
from pathlib import Path

import launch
import launch_testing
import launch_testing.actions
import pytest
import rclpy
import yaml
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import LaserScan

sys.path.insert(0, str(Path(__file__).resolve().parent))

import conformance  # noqa: E402

ADAPTER_NODE = "roboracer_sim"
VEHICLE_CONFIG = (
    Path(__file__).resolve().parents[4]
    / "config"
    / "vehicles"
    / "f1tenth_default.yaml"
)
SAMPLE_COUNT = 20

SENSOR_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)


def _vehicle_parameters() -> dict:
    """The file's ``roboracer_sim.ros__parameters`` as a dict. A params *path*
    keyed ``roboracer_sim:`` matches ``/roboracer_sim`` only, not the row's
    ``/<prefix>/roboracer_sim``, so the node would fall back to laser_x = 0
    (measured, Step 0); a dict is written to a ``/**`` file and matches
    under any namespace."""
    document = yaml.safe_load(VEHICLE_CONFIG.read_text(encoding="utf-8"))
    return dict(document[ADAPTER_NODE]["ros__parameters"])


def _mount_x() -> float:
    return float(_vehicle_parameters()["laser_x"])


@pytest.mark.launch_test
def generate_test_description():
    return launch.LaunchDescription(
        [
            *conformance.backend().actions(
                [{**_vehicle_parameters(), "start_held": True}]
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


def _forward_range(scan: LaserScan) -> float:
    """The range at angle 0, interpolated between the two beams either side
    of it at the angles the message declares. Not the two middle indices:
    /scan and /ground_truth/scan are cast at different spacings (plan D6),
    so the same index is not the same direction in both."""
    position = -scan.angle_min / scan.angle_increment
    below = int(position)
    weight = position - below
    return (1.0 - weight) * scan.ranges[below] + weight * scan.ranges[below + 1]


class TestAdapterLaserOrigin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("roboracer_sim_adapter_laser_origin_test")

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def _require_adapter(self) -> None:
        # The JAX backend compiles before it publishes and answers parameter
        # requests only afterwards; wait for it before the first ROS call.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if self.node.get_publishers_info_by_topic(
                conformance.topic("/scan")
            ):
                return
            rclpy.spin_once(self.node, timeout_sec=0.1)
        self.fail("no /scan publisher")

    def _applicable(self, test_id: str) -> bool:
        return conformance.applicable(self, self.node, test_id)

    def _collect(self, topic: str) -> list[LaserScan]:
        messages: list[LaserScan] = []
        subscription = self.node.create_subscription(
            LaserScan, topic, messages.append, SENSOR_QOS
        )
        deadline = time.monotonic() + 20.0
        try:
            while len(messages) < SAMPLE_COUNT and time.monotonic() < deadline:
                rclpy.spin_once(self.node, timeout_sec=0.05)
        finally:
            self.node.destroy_subscription(subscription)
        self.assertGreaterEqual(len(messages), SAMPLE_COUNT, f"no {topic}")
        return messages

    def test_adapt_2120_scan_is_cast_from_the_laser_mount(self):
        """ADAPT-2120: straight ahead, /scan reads less than
        /ground_truth/scan by the laser's offset from base_link.

        `laser_x` is measured from the rear axle; base_link is the CoG, lr
        ahead of it, so the laser lies `laser_x - lr` (0.10355 m) ahead of
        base_link. Held, the vehicle sits at one pose and both rays hit the
        same wall point, so the ranges differ by exactly that. A scan cast
        from base_link but stamped `lidar` would read the same range as
        ground truth, and one cast `laser_x` from the CoG would differ by
        0.275: TF would then place every point lr off. /ground_truth/scan
        stays cast from base_link: roboracer_metrics' clearance and collisions
        read it, and the goldens depend on it. The median over held samples
        removes /scan's noise.

        Measured at the held contract_test pose, each scan read at angle 0
        by its own declared angles: 0.2713 m for a 0.275 m offset (the map
        is a raster); cast from base_link, /scan read 0.0052 m. The 0.05 m
        delta is far from both the 0.275 and the 0 alternatives.
        """
        self._require_adapter()
        if not self._applicable("ADAPT-2120"):
            return
        truth = self._collect(conformance.topic("/ground_truth/scan"))
        noisy = self._collect(conformance.topic("/scan"))
        self.assertEqual(noisy[0].header.frame_id, conformance.SCAN_FRAME)
        # Labelled where it was cast from, so the label is honest.
        self.assertEqual(truth[0].header.frame_id, "base_link")

        from f1tenth_gym_jax.envs.utils import Param  # the gym row only

        truth_range = statistics.median(_forward_range(m) for m in truth)
        laser_range = statistics.median(_forward_range(m) for m in noisy)

        self.assertTrue(math.isfinite(truth_range))
        self.assertAlmostEqual(
            truth_range - laser_range, _mount_x() - Param().lr, delta=0.05
        )

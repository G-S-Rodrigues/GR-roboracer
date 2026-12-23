"""The raceline live-view relay: a schema-v1 JSONL to markers and plots.

``mode:=live`` follows a file raceline is still appending to; ``mode:=replay``
releases the same records paced by their ``t_wall`` over ``rate``. All of the
logic is in ``raceline_view`` (ROS-free); this node only moves messages.

Publishes ``~/markers`` (MarkerArray, transient local so a late viewer gets the
last scene) and ``~/iteration`` (RacelineIteration), both relative so a
namespace moves them (gotcha 39). After ``stage_end`` or ``stopped`` the last
scene simply stays up.
"""

from __future__ import annotations

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from roboracer_interfaces.msg import RacelineIteration
from visualization_msgs.msg import MarkerArray

from roboracer_bringup import raceline_view
from roboracer_bringup.support_node import (
    let_rclpy_own_sigint,
    spin_until_shutdown,
)

POLL_HZ = 20.0
MODES = ("live", "replay")


def _qos(durability: DurabilityPolicy) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=durability,
    )


class RacelineViewNode(Node):
    def __init__(self) -> None:
        super().__init__("roboracer_bringup_raceline_view")
        self.declare_parameter("jsonl", "")
        self.declare_parameter("mode", "live")
        self.declare_parameter("rate", 1.0)
        path = self.get_parameter("jsonl").get_parameter_value().string_value
        mode = self.get_parameter("mode").get_parameter_value().string_value
        rate = self.get_parameter("rate").get_parameter_value().double_value
        if not path:
            raise ValueError("parameter 'jsonl' is required")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self._tail = raceline_view.JsonlTail(path)
        self._replay = raceline_view.Replay(rate) if mode == "replay" else None
        self._state = raceline_view.ViewState()
        self._markers = self.create_publisher(
            MarkerArray,
            "~/markers",
            _qos(DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self._iteration = self.create_publisher(
            RacelineIteration,
            "~/iteration",
            _qos(DurabilityPolicy.VOLATILE),
        )
        self.create_timer(1.0 / POLL_HZ, self._tick)

    def _tick(self) -> None:
        try:
            records = self._tail.poll()
        except ValueError as error:
            self.get_logger().error(str(error))
            raise
        if self._replay is not None:
            self._replay.extend(records)
            records = self._replay.release(time.monotonic())
        if not records:
            return
        latest = None
        array = None
        for record in records:
            array = raceline_view.markers(record, self._state)
            if record.get("kind") == "iter":
                latest = record
        self._markers.publish(array)
        if latest is not None:
            message = raceline_view.iteration(latest)
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id = raceline_view.FRAME
            self._iteration.publish(message)


def main(args=None) -> None:
    let_rclpy_own_sigint()
    rclpy.init(args=args)
    node = RacelineViewNode()
    try:
        spin_until_shutdown(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

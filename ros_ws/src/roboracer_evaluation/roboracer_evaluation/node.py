"""Thin ROS shell: score a live pose estimate against ground truth.

Publishes one ``roboracer_interfaces/LocalizationError`` per ground-truth sample
on ``/evaluation/localization_error``. Every decision - alignment, staleness,
the error measures - lives in ``roboracer_evaluation.localization``.
"""

from __future__ import annotations

import math
import signal

import rclpy
import roboracer_common
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from roboracer_interfaces.msg import LocalizationError

from roboracer_evaluation.localization import (
    DEFAULT_WINDOW,
    AlignedPair,
    Aligner,
    Pose,
    RunningError,
    lateral_longitudinal_heading_error,
    position_error,
)

ERROR_TOPIC = "/evaluation/localization_error"
GROUND_TRUTH_TOPIC = "/ground_truth/odom"

# Ground truth comes from the simulator's reliable state stream.
TRUTH_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
# Best effort matches a reliable *or* a best-effort publisher (repo-gotchas
# #6): the estimate is whatever a pose source publishes, and a QoS mismatch
# would score a working estimator as permanently unavailable.
ESTIMATE_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)
# A pose source publishes one of these: the simulator and any composed
# estimate are nav_msgs/Odometry; slam_toolbox (/pose) and nav2_amcl
# (/amcl_pose) are geometry_msgs/PoseWithCovarianceStamped (EVAL-2020).
ESTIMATE_TYPES = {
    "odometry": Odometry,
    "pose_with_covariance": PoseWithCovarianceStamped,
}
ERROR_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)


def pose_from_odometry(
    message: Odometry | PoseWithCovarianceStamped,
) -> Pose:
    # Both types carry header + pose.pose; only the name differs.
    stamp = message.header.stamp
    position = message.pose.pose.position
    q = message.pose.pose.orientation
    yaw = math.atan2(
        2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )
    return Pose(
        stamp=stamp.sec + stamp.nanosec * 1e-9,
        x=position.x,
        y=position.y,
        yaw=yaw,
    )


class EvaluationNode(Node):
    def __init__(self) -> None:
        super().__init__("roboracer_evaluation")
        self._estimate_topic = self.declare_parameter(
            "estimate_topic", GROUND_TRUTH_TOPIC
        ).value
        truth_topic = self.declare_parameter(
            "ground_truth_topic", GROUND_TRUTH_TOPIC
        ).value
        track_path = self.declare_parameter("track_path", "").value
        window = self.declare_parameter("window", DEFAULT_WINDOW).value
        estimate_type = self.declare_parameter(
            "estimate_type", "odometry"
        ).value
        if estimate_type not in ESTIMATE_TYPES:
            raise ValueError(
                f"estimate_type must be one of {sorted(ESTIMATE_TYPES)}"
            )
        if not track_path:
            raise ValueError("track_path is required")
        self._track = roboracer_common.Track.from_yaml(track_path)
        self._aligner = Aligner(window)
        self._truth_frame = ""
        self._running = RunningError()

        self._publisher = self.create_publisher(
            LocalizationError, ERROR_TOPIC, ERROR_QOS
        )
        self._truth_subscription = self.create_subscription(
            Odometry, truth_topic, self._on_truth, TRUTH_QOS
        )
        self._estimate_subscription = self.create_subscription(
            ESTIMATE_TYPES[estimate_type],
            self._estimate_topic,
            self._on_estimate,
            ESTIMATE_QOS,
        )

    def _on_truth(self, message: Odometry) -> None:
        self._truth_frame = message.header.frame_id
        self._publish(self._aligner.add_truth(pose_from_odometry(message)))

    def _on_estimate(
        self, message: Odometry | PoseWithCovarianceStamped
    ) -> None:
        self._publish(self._aligner.add_estimate(pose_from_odometry(message)))

    def _publish(self, pairs: list[AlignedPair]) -> None:
        for pair in pairs:
            self._publisher.publish(self._score(pair))

    def _score(self, pair: AlignedPair) -> LocalizationError:
        message = LocalizationError()
        seconds = math.floor(pair.truth.stamp)
        message.header.stamp.sec = int(seconds)
        message.header.stamp.nanosec = min(
            round((pair.truth.stamp - seconds) * 1e9), 999_999_999
        )
        message.header.frame_id = self._truth_frame
        message.source = self.get_name()
        message.estimate_topic = self._estimate_topic
        message.available = pair.estimate is not None
        if pair.estimate is None:
            message.position_error = math.nan
            message.lateral_error = math.nan
            message.longitudinal_error = math.nan
            message.heading_error = math.nan
            self._running.add(None)
        else:
            error = position_error(pair.estimate, pair.truth)
            component = lateral_longitudinal_heading_error(
                pair.estimate, pair.truth, self._track
            )
            message.position_error = error
            message.lateral_error = component.lateral
            message.longitudinal_error = component.longitudinal
            message.heading_error = component.heading
            self._running.add(error)
        summary = self._running.summary()
        message.sample_count = summary.sample_count
        message.available_count = summary.scored_count
        message.position_rmse = summary.rmse
        message.position_maximum = summary.maximum
        return message


def let_rclpy_own_sigint() -> None:
    """Stop Python raising ``KeyboardInterrupt`` into rclpy's C calls.

    Python's default SIGINT handler raises ``KeyboardInterrupt`` at the
    next bytecode boundary, which for a spinning node is usually *inside*
    a pybind11 call: ``take_message`` then fails to convert its argument
    with an already-pending Python error and surfaces as ``RuntimeError:
    Unable to convert call argument '0' to Python object``. This node
    exited 1 that way on 3 of SIM-5030's 10 laps, after publishing every
    score the run asked for (EVAL-1050; BRINGUP-1070 is the same guard).

    rclpy installs its own SIGINT handler in ``init`` and chains to
    whatever was there before, so replacing the default with a no-op
    first leaves rclpy's own shutdown - which wakes the executor between
    calls instead of inside one - as the only thing SIGINT does.
    """
    signal.signal(signal.SIGINT, lambda signum, frame: None)


def spin_until_shutdown(node) -> None:
    """Spin until the context goes down, and treat that as a clean stop.

    Anything raised while the context is still up is a genuine fault and
    is re-raised: swallowing those would turn a runtime error in a
    scoring callback into a silent zero-exit run.
    """
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if node.context.ok():
            raise


def main() -> None:
    let_rclpy_own_sigint()
    rclpy.init()
    node = EvaluationNode()
    try:
        spin_until_shutdown(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

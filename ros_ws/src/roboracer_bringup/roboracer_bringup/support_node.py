"""Support node: publishes the trajectory, track-boundary and TF outputs no
other node in the vertical slice owns.

``roboracer_sim_gym_jax`` broadcasts ``odom -> base_link`` from its dead
reckoning, but ``map -> odom`` belongs to whichever pose source is active;
with ground truth as that source (the only one so far) nobody else owns
it. Nothing publishes the raceline the controller needs on ``/trajectory``,
and nothing publishes the track geometry RViz needs to draw. This node is
the thin, ROS-only home for those three gaps.
"""

from __future__ import annotations

import csv
import math
import signal
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import (
    Point,
    Point32,
    PoseWithCovarianceStamped,
    TransformStamped,
)
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.time import Time
from roboracer_interfaces.msg import (
    TrackBoundaries,
    Trajectory,
    TrajectoryPoint,
)
from tf2_ros import (
    Buffer,
    TransformBroadcaster,
    TransformException,
    TransformListener,
)
from visualization_msgs.msg import Marker, MarkerArray

LATCHED_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

# The covariance published with the initial pose: 0.5 m in x and y, 15 deg
# in yaw (nav2's own defaults for a pose set by hand). It sizes nav2_amcl's
# opening particle cloud, and it is deliberately not zero - this stands in
# for RViz's "2D Pose Estimate", a human putting the car roughly where it
# is, not ground truth handed to the estimator exactly. A zero covariance
# would start AMCL at the truth and make its first seconds unmeasurable.
# How near the start pose a hold-until-applied estimate must be to count as
# having applied it: ten of the 0.5 m standard deviations above. MOLA's
# untold estimate is tens of metres off, its applied one about 1 m (the
# map's own drift at the start). Measured in the sim (commit 8d61a49,
# part 1): untold about 34 m off, applied about 1 m. It is a plausibility
# gate, not proof MOLA applied anything: on a car, wheel odometry starts
# at 0, so an untold estimate sits at the mapping-lap start and passes if
# the car is set down within this radius of it. There is no yaw check.
START_POSE_RADIUS = 5.0
INITIAL_POSE_VARIANCES = (0.25, 0.25, 0.06853891945200942)


def _load_centerline(
    track_path: Path,
) -> list[tuple[float, float, float, float]]:
    document = yaml.safe_load(track_path.read_text(encoding="utf-8"))
    return [(row[0], row[1], row[3], row[4]) for row in document["centerline"]]


def _boundaries_from_centerline(
    centerline: list[tuple[float, float, float, float]],
) -> tuple[list[Point32], list[Point32]]:
    """Offset each centerline vertex by its recorded left/right width."""
    left: list[Point32] = []
    right: list[Point32] = []
    count = len(centerline)
    for index, (x, y, left_width, right_width) in enumerate(centerline):
        prev_x, prev_y, _, _ = centerline[index - 1]
        next_x, next_y, _, _ = centerline[(index + 1) % count]
        tangent_x = next_x - prev_x
        tangent_y = next_y - prev_y
        length = math.hypot(tangent_x, tangent_y)
        normal_x = -tangent_y / length if length else 0.0
        normal_y = tangent_x / length if length else 0.0
        left.append(
            Point32(
                x=x + normal_x * left_width,
                y=y + normal_y * left_width,
                z=0.0,
            )
        )
        right.append(
            Point32(
                x=x - normal_x * right_width,
                y=y - normal_y * right_width,
                z=0.0,
            )
        )
    return left, right


def _planar_pose(message: Odometry) -> tuple[float, float, float]:
    pose = message.pose.pose
    q = pose.orientation
    yaw = math.atan2(
        2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2)
    )
    return pose.position.x, pose.position.y, yaw


def _planar_correction(
    truth: tuple[float, float, float],
    dead_reckoning: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return map -> odom such that (map -> odom) * dead_reckoning == truth."""
    yaw = truth[2] - dead_reckoning[2]
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    x = truth[0] - (cos_yaw * dead_reckoning[0] - sin_yaw * dead_reckoning[1])
    y = truth[1] - (sin_yaw * dead_reckoning[0] + cos_yaw * dead_reckoning[1])
    return x, y, yaw


def _planar_compose(
    first: tuple[float, float, float],
    second: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return the planar pose ``first * second`` (BRINGUP-1040)."""
    cos_yaw, sin_yaw = math.cos(first[2]), math.sin(first[2])
    return (
        first[0] + cos_yaw * second[0] - sin_yaw * second[1],
        first[1] + sin_yaw * second[0] + cos_yaw * second[1],
        first[2] + second[2],
    )


def _load_raceline(raceline_path: Path) -> list[TrajectoryPoint]:
    points: list[TrajectoryPoint] = []
    with raceline_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter=";"):
            s, x, y, psi, kappa, v, a = (float(value) for value in row)
            point = TrajectoryPoint()
            point.s = s
            point.x = x
            point.y = y
            point.psi = psi
            point.kappa = kappa
            point.v = v
            point.a = a
            points.append(point)
    return points


def _centerline_trajectory(
    centerline: list[tuple[float, float, float, float]],
) -> list[TrajectoryPoint]:
    """The track's own centerline as a trajectory, for a track with no
    raceline file: s the arc length from the first point, psi along the
    tangent, kappa the heading change per metre, v 0 (a centerline carries no
    speed; the controller's schedule sets it)."""
    count = len(centerline)
    points: list[TrajectoryPoint] = []
    s = 0.0
    for index, (x, y, _, _) in enumerate(centerline):
        if index:
            s += math.hypot(
                x - centerline[index - 1][0], y - centerline[index - 1][1]
            )
        next_x, next_y, _, _ = centerline[(index + 1) % count]
        point = TrajectoryPoint()
        point.s = s
        point.x = x
        point.y = y
        point.psi = math.atan2(next_y - y, next_x - x)
        points.append(point)
    for index, point in enumerate(points):
        ahead = points[(index + 1) % count]
        behind = points[index - 1]
        span = math.hypot(ahead.x - behind.x, ahead.y - behind.y)
        turn = math.remainder(ahead.psi - behind.psi, math.tau)
        point.kappa = turn / span if span else 0.0
        point.v = 0.0
        point.a = 0.0
    return points


def _boundary_marker(
    marker_id: int, name: str, points: list[Point32], frame_id: str
) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.ns = f"track_boundary_{name}"
    marker.id = marker_id
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.scale.x = 0.02
    marker.color.a = 1.0
    marker.color.r = 1.0 if name == "right" else 0.0
    marker.color.g = 1.0 if name == "left" else 0.0
    closed = [*points, points[0]] if points else points
    marker.points = [Point(x=p.x, y=p.y, z=p.z) for p in closed]
    return marker


def _trajectory_marker(points: list[TrajectoryPoint], frame_id: str) -> Marker:
    marker = Marker()
    marker.header.frame_id = frame_id
    marker.ns = "trajectory"
    marker.id = 0
    marker.type = Marker.LINE_STRIP
    marker.action = Marker.ADD
    marker.scale.x = 0.03
    marker.color.a = 1.0
    marker.color.b = 1.0
    closed = [*points, points[0]] if points else points
    marker.points = [Point(x=p.x, y=p.y, z=0.0) for p in closed]
    return marker


class SupportNode(Node):
    """Publishes /trajectory and /track/boundaries once, latched, and
    broadcasts the ground-truth pose source's map -> odom TF."""

    def __init__(self, **kwargs) -> None:
        super().__init__("roboracer_bringup_support", **kwargs)
        self.declare_parameter(
            "track_path", "config/tracks/analytic_circle.yaml"
        )
        self.declare_parameter(
            "raceline_path",
            "config/scenarios/maps/analytic_circle/analytic_circle_raceline.csv",
        )
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("odom_frame", "odom")
        # Ground truth is the only pose source that does not own map -> odom
        # itself. An estimator (slam_toolbox, nav2_amcl) does, so this node
        # must stop broadcasting it: two owners of one TF edge (BRINGUP-2010).
        self.declare_parameter("publish_map_to_odom", True)
        # Non-empty under an estimator: publish, per /odom, the latest
        # map -> odom composed with that dead reckoning - an Odometry in
        # map at control rate, which is what the controller consumes.
        self.declare_parameter("composed_odometry_topic", "")
        # Non-empty for an estimator that has to be told where it starts
        # (nav2_amcl). The start pose is drawn from the run's seed
        # (f110_env.reset places the car at a random arc length), so it
        # cannot be a configured constant; the first ground-truth pose is
        # published here once, latched, and never again - re-seeding a
        # particle filter mid-lap would hide the divergence the run
        # measures. slam_toolbox needs none: it defines `map` as where it
        # starts.
        self.declare_parameter("initial_pose_topic", "")
        # MOLA-LO applies /initialpose only after the ICP of its first scan;
        # until then its map -> odom is the pose it would have untold. True
        # composes nothing until the composed pose is within
        # START_POSE_RADIUS of the start pose published here, then never
        # holds again. Judged from the estimator's own output against the
        # pose it was told (read back from initial_pose_topic), so it holds on a
        # car with no ground truth
        # (BRINGUP-2500).
        self.declare_parameter("hold_estimate_until_initial_pose", False)

        track_path = Path(
            self.get_parameter("track_path").get_parameter_value().string_value
        )
        raceline_path = Path(
            self.get_parameter("raceline_path")
            .get_parameter_value()
            .string_value
        )
        self._map_frame = (
            self.get_parameter("map_frame").get_parameter_value().string_value
        )
        self._odom_frame = (
            self.get_parameter("odom_frame").get_parameter_value().string_value
        )

        self._trajectory_publisher = self.create_publisher(
            Trajectory, "/trajectory", LATCHED_QOS
        )
        self._boundaries_publisher = self.create_publisher(
            TrackBoundaries, "/track/boundaries", LATCHED_QOS
        )
        self._track_marker_publisher = self.create_publisher(
            MarkerArray, "/visualization/track", LATCHED_QOS
        )
        self._trajectory_marker_publisher = self.create_publisher(
            MarkerArray, "/visualization/trajectory", LATCHED_QOS
        )
        self._publish_map_to_odom = (
            self.get_parameter("publish_map_to_odom")
            .get_parameter_value()
            .bool_value
        )
        composed_topic = (
            self.get_parameter("composed_odometry_topic")
            .get_parameter_value()
            .string_value
        )
        self._tf_broadcaster = TransformBroadcaster(self)
        self._composed_publisher = None
        if composed_topic:
            self._tf_buffer = Buffer()
            self._tf_listener = TransformListener(self._tf_buffer, self)
            self._composed_publisher = self.create_publisher(
                Odometry, composed_topic, LATCHED_QOS.depth
            )
        initial_pose_topic = (
            self.get_parameter("initial_pose_topic")
            .get_parameter_value()
            .string_value
        )
        self._initial_pose_publisher = (
            self.create_publisher(
                PoseWithCovarianceStamped, initial_pose_topic, LATCHED_QOS
            )
            if initial_pose_topic
            else None
        )
        self._initial_pose_sent = False
        self._initial_pose_xy: tuple[float, float] | None = None
        self._start_pose_applied = False
        self._hold_logged = False
        self._hold_until_initial_pose = (
            self.get_parameter("hold_estimate_until_initial_pose")
            .get_parameter_value()
            .bool_value
        )
        self._latest_truth: Odometry | None = None
        self._latest_dead_reckoning: Odometry | None = None
        self.create_subscription(
            Odometry,
            "/ground_truth/odom",
            self._on_ground_truth,
            LATCHED_QOS.depth,
        )
        self.create_subscription(
            Odometry, "/odom", self._on_dead_reckoning, LATCHED_QOS.depth
        )
        if initial_pose_topic:
            # The start pose is whatever is published here: the sim's own
            # latched publish loops back, and on a car it is the operator's
            # RViz pose, with no ground truth anywhere (BRINGUP-2500).
            self.create_subscription(
                PoseWithCovarianceStamped,
                initial_pose_topic,
                self._on_initial_pose,
                LATCHED_QOS,
            )

        self._publish_static_artifacts(track_path, raceline_path)

    def _publish_static_artifacts(
        self, track_path: Path, raceline_path: Path
    ) -> None:
        stamp = self.get_clock().now().to_msg()

        centerline = _load_centerline(track_path)
        left, right = _boundaries_from_centerline(centerline)
        boundaries = TrackBoundaries()
        boundaries.header.stamp = stamp
        boundaries.header.frame_id = self._map_frame
        boundaries.source = track_path.stem
        boundaries.left = left
        boundaries.right = right
        self._boundaries_publisher.publish(boundaries)

        track_markers = MarkerArray()
        track_markers.markers.append(
            _boundary_marker(0, "left", left, self._map_frame)
        )
        track_markers.markers.append(
            _boundary_marker(1, "right", right, self._map_frame)
        )
        self._track_marker_publisher.publish(track_markers)

        # No raceline file: drive the centerline (BRINGUP-2030).
        no_raceline = raceline_path == Path("")
        raceline = (
            _centerline_trajectory(centerline)
            if no_raceline
            else _load_raceline(raceline_path)
        )
        trajectory = Trajectory()
        trajectory.header.stamp = stamp
        trajectory.header.frame_id = self._map_frame
        trajectory.source = (
            f"{track_path.stem}_centerline"
            if no_raceline
            else raceline_path.stem
        )
        trajectory.valid_until = stamp
        trajectory.points = raceline
        self._trajectory_publisher.publish(trajectory)

        trajectory_markers = MarkerArray()
        trajectory_markers.markers.append(
            _trajectory_marker(raceline, self._map_frame)
        )
        self._trajectory_marker_publisher.publish(trajectory_markers)

    def _on_ground_truth(self, message: Odometry) -> None:
        self._latest_truth = message
        self._publish_initial_pose(message)
        self._publish_correction()

    def _publish_initial_pose(self, truth: Odometry) -> None:
        """Publish the start pose once, latched, for an estimator that needs
        one. Latched, so it reaches nav2_amcl however late it activates."""
        if self._initial_pose_publisher is None or self._initial_pose_sent:
            return
        initial = PoseWithCovarianceStamped()
        initial.header.stamp = truth.header.stamp
        initial.header.frame_id = self._map_frame
        initial.pose.pose = truth.pose.pose
        x_var, y_var, yaw_var = INITIAL_POSE_VARIANCES
        initial.pose.covariance[0] = x_var
        initial.pose.covariance[7] = y_var
        initial.pose.covariance[35] = yaw_var
        # The publisher itself stays alive - a transient-local message is
        # only delivered to a late subscriber while its publisher exists.
        self._initial_pose_publisher.publish(initial)
        self._initial_pose_sent = True
        self._initial_pose_xy = (
            truth.pose.pose.position.x,
            truth.pose.pose.position.y,
        )

    def _on_initial_pose(self, message: PoseWithCovarianceStamped) -> None:
        position = message.pose.pose.position
        self._initial_pose_xy = (position.x, position.y)

    def _on_dead_reckoning(self, message: Odometry) -> None:
        self._latest_dead_reckoning = message
        self._publish_correction()
        self._publish_composed(message)

    def _publish_composed(self, dead_reckoning: Odometry) -> None:
        """Publish (latest map -> odom) * dead reckoning, in map.

        The same chain as map -> odom -> base_link in TF, so the pose the
        controller drives on cannot disagree with what RViz shows. Nothing
        is published until the estimator has published map -> odom: no pose
        is better than one in the wrong frame.
        """
        if self._composed_publisher is None:
            return
        try:
            transform = self._tf_buffer.lookup_transform(
                self._map_frame, self._odom_frame, Time()
            )
        except TransformException:
            return
        rotation = transform.transform.rotation
        yaw = math.atan2(
            2.0 * (rotation.w * rotation.z + rotation.x * rotation.y),
            1.0 - 2.0 * (rotation.y**2 + rotation.z**2),
        )
        translation = transform.transform.translation
        x, y, heading = _planar_compose(
            (translation.x, translation.y, yaw),
            _planar_pose(dead_reckoning),
        )
        if self._hold_until_initial_pose and not self._start_pose_applied:
            start = self._initial_pose_xy
            if start is None or (
                math.hypot(x - start[0], y - start[1]) > START_POSE_RADIUS
            ):
                if not self._hold_logged:
                    self._hold_logged = True
                    self.get_logger().info(
                        "holding the estimate until it is within "
                        f"{START_POSE_RADIUS} m of the start pose "
                        + (
                            "(no /initialpose received yet)"
                            if start is None
                            else f"{start}"
                        )
                    )
                return
            self._start_pose_applied = True
        composed = Odometry()
        composed.header.stamp = dead_reckoning.header.stamp
        composed.header.frame_id = self._map_frame
        composed.child_frame_id = dead_reckoning.child_frame_id
        composed.pose.pose.position.x = x
        composed.pose.pose.position.y = y
        # map -> odom is a rotation about z, so heights add. Keeping z makes
        # this pose equal TF map -> base_link, which the docstring promises.
        composed.pose.pose.position.z = (
            translation.z + dead_reckoning.pose.pose.position.z
        )
        composed.pose.pose.orientation.z = math.sin(heading / 2.0)
        composed.pose.pose.orientation.w = math.cos(heading / 2.0)
        # The twist is in the body frame, which map -> odom does not move.
        composed.twist = dead_reckoning.twist
        self._composed_publisher.publish(composed)

    def _publish_correction(self) -> None:
        """Broadcast map -> odom = truth * dead_reckoning^-1, per stamp.

        The correction, not the ground-truth pose: the sim node already
        broadcasts odom -> base_link from its drifting dead reckoning, so
        publishing the pose here would double-count it and the vehicle would
        sit at roughly twice its displacement in RViz; identity would leave
        it on the drifting estimate. Both are invisible to every numeric
        test (repo-gotchas #16). The two poses are paired by stamp, so the
        composed map -> base_link is exactly the ground-truth pose.

        Truth and dead reckoning both carry z = h (the sim publishes
        base_link at the centre of gravity's height), so the correction's z
        is 0 by construction and is not set.
        """
        if not self._publish_map_to_odom:
            return
        truth = self._latest_truth
        dead_reckoning = self._latest_dead_reckoning
        if truth is None or dead_reckoning is None:
            return
        if truth.header.stamp != dead_reckoning.header.stamp:
            return
        x, y, yaw = _planar_correction(
            _planar_pose(truth), _planar_pose(dead_reckoning)
        )
        transform = TransformStamped()
        transform.header.stamp = truth.header.stamp
        transform.header.frame_id = self._map_frame
        transform.child_frame_id = self._odom_frame
        transform.transform.translation.x = x
        transform.transform.translation.y = y
        transform.transform.rotation.z = math.sin(yaw / 2.0)
        transform.transform.rotation.w = math.cos(yaw / 2.0)
        self._tf_broadcaster.sendTransform(transform)


def let_rclpy_own_sigint() -> None:
    """Stop Python raising ``KeyboardInterrupt`` into rclpy's C calls.

    Python's default SIGINT handler raises ``KeyboardInterrupt`` at the
    next bytecode boundary, which for a spinning node is usually *inside*
    a pybind11 call: ``take_message`` then fails to convert its argument
    with an already-pending Python error and surfaces as
    ``RuntimeError: Unable to convert call argument '0' to Python
    object``. The node exits 1 and launch reports ``process has died``
    after a run whose every result was complete - on any pose source
    (BRINGUP-1070).

    rclpy installs its own SIGINT handler in ``init`` and chains to
    whatever was there before, so replacing the default with a no-op
    first leaves rclpy's own shutdown - which wakes the executor between
    calls instead of inside one - as the only thing SIGINT does.
    """
    signal.signal(signal.SIGINT, lambda signum, frame: None)


def spin_until_shutdown(node) -> None:
    """Spin until the context goes down, and treat that as a clean stop.

    The shutdown itself is not an error: the launcher's SIGINT is how
    every tier-3 and tier-4 run ends, after the metrics it was waiting
    for. Anything raised while the context is still up is a genuine
    fault and is re-raised - swallowing those would turn a runtime error
    in a callback into a silent zero-exit run.
    """
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if node.context.ok():
            raise


def main(args=None) -> None:
    let_rclpy_own_sigint()
    rclpy.init(args=args)
    node = SupportNode()
    try:
        spin_until_shutdown(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

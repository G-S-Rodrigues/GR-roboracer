"""ROS shell for the gym_jax simulator backend."""

from __future__ import annotations

import math
import signal
import time
from pathlib import Path

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from roboracer_interfaces.msg import TrackRelativeState
from roboracer_interfaces.srv import Reset, SetStepMode
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, LaserScan
from tf2_ros import TransformBroadcaster

from .backend import DriveCommand, GymBackend, Snapshot
from .capabilities import CAPABILITIES
from .clock import simulated_clock_message, step_due, wall_timer_period
from .imu import body_acceleration
from .laser import (
    SCAN_FRAME,
    LaserMount,
    declared_angle_increment,
    gym_angle_increment,
)
from .noise import (
    NoiseStreams,
    OdometryState,
    apply_scan_noise,
    body_frame_delta,
    integrate_noisy_odometry,
)
from .scenario import load_scenario

SENSOR_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=5,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)
STATE_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)
# Matches rclpy's own TimeSource subscription QoS (rclpy/time_source.py), the
# ClockQoS equivalent: a durability mismatch here would leave every
# use_sim_time consumer stalled at t=0 with no error anywhere (gotcha #6).
CLOCK_QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)


class RacingSimNode(Node):
    """Translate between ROS messages and a ROS-free warmed backend."""

    def __init__(self) -> None:
        super().__init__("roboracer_sim")
        default_scenario = (
            Path(get_package_share_directory("roboracer_sim_gym_jax"))
            / "config"
            / "scenarios"
            / "contract_test.yaml"
        )
        # What this backend can do (roboracer_sim_adapter's contract).
        # Read-only, and a launch override is ignored: a capability is not
        # configuration.
        for name, value in CAPABILITIES.items():
            self.declare_parameter(
                name,
                value,
                ParameterDescriptor(
                    read_only=True,
                    description="simulator capability (ADAPT-2140)",
                ),
                ignore_override=True,
            )
        self.declare_parameter("scenario_path", str(default_scenario))
        self.declare_parameter("seed", 0)
        self.declare_parameter("time_scale", 1.0)
        # Held, the node publishes its t=0 snapshot without advancing physics
        # or /clock until the first `~/reset`, so a caller can wait for every
        # consumer to be discovered and then define t=0 without rewinding a
        # clock they already followed.
        self.declare_parameter("start_held", False)
        # rear_axle -> lidar, planar: /scan is ray-marched from there (the
        # sim converts to the CoG by the gym's lr). The vehicle file states
        # it from the URDF (BRINGUP-1050); the default casts from the rear
        # axle.
        for name in ("laser_x", "laser_y", "laser_yaw"):
            self.declare_parameter(name, 0.0)
        scenario_path = Path(
            self.get_parameter("scenario_path")
            .get_parameter_value()
            .string_value
        )
        self._scenario = load_scenario(scenario_path)
        seed = self.get_parameter("seed").get_parameter_value().integer_value
        laser_mount = LaserMount(
            *(
                self.get_parameter(name).get_parameter_value().double_value
                for name in ("laser_x", "laser_y", "laser_yaw")
            )
        )
        self._backend = GymBackend(self._scenario, seed, laser_mount)
        self._reset_noise(seed, self._backend.snapshot())
        self._step_mode = False
        self._held = (
            self.get_parameter("start_held").get_parameter_value().bool_value
        )
        self._simulation_time_ns = 0
        # Above 1x the next step waits for the command answering the last
        # published tick (SIMJAX-1070), so a faster run is the same run.
        self._published_ns = 0
        self._published_at = time.monotonic()
        self._answered = False
        self._step_deferred = False

        # /scan and /odom take their standard ROS meanings - noisy, what a
        # real car's sensors give - because every off-the-shelf estimator
        # defaults to them. The exact values move to /ground_truth/*.
        self._scan_publisher = self.create_publisher(
            LaserScan, "/scan", SENSOR_QOS
        )
        self._ground_truth_scan_publisher = self.create_publisher(
            LaserScan, "/ground_truth/scan", SENSOR_QOS
        )
        self._odometry_publisher = self.create_publisher(
            Odometry, "/odom", STATE_QOS
        )
        self._ground_truth_odometry_publisher = self.create_publisher(
            Odometry, "/ground_truth/odom", STATE_QOS
        )
        self._tf_broadcaster = TransformBroadcaster(self)
        self._imu_publisher = self.create_publisher(Imu, "/imu", SENSOR_QOS)
        self._track_state_publisher = self.create_publisher(
            TrackRelativeState,
            "/ground_truth/track_relative_state",
            STATE_QOS,
        )
        self._clock_publisher = self.create_publisher(
            Clock, "/clock", CLOCK_QOS
        )
        self.create_subscription(
            AckermannDriveStamped, "/drive", self._on_drive, STATE_QOS
        )
        self.create_service(Reset, "~/reset", self._on_reset)
        self.create_service(SetStepMode, "~/step_mode", self._on_step_mode)
        self._time_scale = (
            self.get_parameter("time_scale").get_parameter_value().double_value
        )
        self._timer = self.create_timer(
            wall_timer_period(self._scenario.control_period, self._time_scale),
            self._on_timer,
        )
        self.get_logger().info(
            "gym_jax warmed in "
            f"{self._backend.compile_latency_seconds:.3f}s; "
            f"env={self._scenario.env_id}"
        )

    def _reset_noise(self, seed: int, snapshot: Snapshot) -> None:
        """Re-seed the noise from the run seed and restart dead reckoning.

        Dead reckoning starts at the true pose, so `odom` coincides with
        `map` at t=0 and a perfect pose source's `map -> odom` is identity.
        Three independent streams (scan, odometry, IMU), so the beam count
        cannot shift the odometry draws nor the IMU the other two. The
        previous speed is cleared too: the first step after a reset has no
        acceleration to difference.
        """
        streams = NoiseStreams.from_seed(
            seed, self._scenario.odometry_noise, self._scenario.imu_noise
        )
        self._noise_streams = streams
        self._scan_rng = streams.scan_rng
        self._odometry_rng = streams.odometry_rng
        self._odometry_calibration = streams.odometry_calibration
        self._previous_speed: float | None = None
        self._true_pose = OdometryState(snapshot.x, snapshot.y, snapshot.yaw)
        self._odometry_pose = self._true_pose

    def _advance_dead_reckoning(self, snapshot: Snapshot) -> OdometryState:
        true_pose = OdometryState(snapshot.x, snapshot.y, snapshot.yaw)
        self._odometry_pose = integrate_noisy_odometry(
            self._odometry_pose,
            body_frame_delta(self._true_pose, true_pose),
            self._odometry_rng,
            self._odometry_calibration,
        )
        self._true_pose = true_pose
        return self._odometry_pose

    @property
    def _frozen(self) -> bool:
        return self._step_mode or self._held

    def _on_drive(self, message: AckermannDriveStamped) -> None:
        drive = message.drive
        stamp = message.header.stamp
        if stamp.sec * 1_000_000_000 + stamp.nanosec >= self._published_ns:
            self._answered = True
        self._backend.set_command(
            DriveCommand(
                steering_angle=float(drive.steering_angle),
                steering_angle_velocity=float(drive.steering_angle_velocity),
                speed=float(drive.speed),
                acceleration=float(drive.acceleration),
            )
        )
        # The timer already found this step due by time and was only waiting
        # for this command: step now, not on the next timer tick.
        if self._step_deferred and self._step_due():
            self._step()

    def _on_reset(self, request: Reset.Request, response: Reset.Response):
        if request.scenario_id not in ("", self._scenario.scenario_id):
            response.success = False
            response.message = f"unknown scenario: {request.scenario_id}"
            return response
        snapshot = self._backend.reset(int(request.seed))
        self._reset_noise(int(request.seed), snapshot)
        # Only a held sim defines t=0 here (ADAPT-2080): its /clock has
        # never advanced past 0, so nothing has followed it yet. A sim that
        # was never held, or was already released, has already published
        # /clock to consumers who follow it - zeroing the counter again
        # would publish a stamp behind one they already saw, and
        # roboracer_metrics aborts on the non-monotonic stamp (ADAPT-2085).
        # The backend's own state still resets; only the counter does not
        # go backwards.
        if self._held:
            self._simulation_time_ns = 0
        self._held = False
        self._step_deferred = False
        self._publish(snapshot)
        response.success = True
        response.message = "reset"
        return response

    def _on_step_mode(
        self,
        request: SetStepMode.Request,
        response: SetStepMode.Response,
    ):
        if request.mode not in (
            SetStepMode.Request.CONTINUOUS,
            SetStepMode.Request.STEPPED,
        ):
            response.success = False
            response.message = "unsupported step mode"
            return response
        self._step_mode = request.mode == SetStepMode.Request.STEPPED
        response.success = True
        response.message = "stepped" if self._step_mode else "continuous"
        return response

    def _on_timer(self) -> None:
        if self._frozen:
            self._publish(self._backend.snapshot())
        elif self._step_due():
            self._step()
        else:
            self._step_deferred = True

    def _step_due(self) -> bool:
        return step_due(
            self._time_scale,
            # A commander is anything publishing /drive, known before t=0:
            # the first answer arrives only after the first step, and
            # waiting on it from then would leave that step unanswered.
            self.count_publishers("/drive") > 0,
            self._answered,
            time.monotonic() - self._published_at,
            self._scenario.control_period,
        )

    def _step(self) -> None:
        self._step_deferred = False
        self._publish(self._backend.step())

    def _publish(self, snapshot: Snapshot) -> None:
        # Message time follows deterministic simulator time, not how quickly a
        # CPU host happens to execute the JAX step. This keeps recorded rates
        # and seeded runs comparable across CPU/GPU hardware.
        stamp = simulated_clock_message(self._simulation_time_ns)
        self._published_ns = self._simulation_time_ns
        self._published_at = time.monotonic()
        self._answered = False
        if not self._frozen:
            self._simulation_time_ns += round(
                self._scenario.control_period * 1_000_000_000
            )
        clock_message = Clock()
        clock_message.clock = stamp
        self._clock_publisher.publish(clock_message)

        # Each scan is labelled with the frame it was cast from: the exact
        # one from base_link (roboracer_metrics' clearance is measured from
        # there), the noisy one from the laser mount, as a real lidar.
        ground_truth_scan = self._scan_message(
            stamp, "base_link", snapshot.scan, gym_angle_increment
        )
        self._ground_truth_scan_publisher.publish(ground_truth_scan)
        self._scan_publisher.publish(
            self._scan_message(
                stamp,
                SCAN_FRAME,
                apply_scan_noise(
                    snapshot.laser_scan,
                    self._scan_rng,
                    self._scenario.scan_noise_sigma_m,
                    self._scenario.scan_dropout_probability,
                ),
                declared_angle_increment,
            )
        )

        ground_truth = self._odometry_message(
            stamp,
            "map",
            OdometryState(snapshot.x, snapshot.y, snapshot.yaw),
            snapshot.speed,
            snapshot.yaw_rate,
            self._backend.cog_height,
        )
        self._ground_truth_odometry_publisher.publish(ground_truth)

        calibration = self._odometry_calibration
        odometry = self._odometry_message(
            stamp,
            "odom",
            self._advance_dead_reckoning(snapshot),
            snapshot.speed * (1.0 + calibration.distance_scale_error),
            snapshot.yaw_rate * (1.0 + calibration.yaw_scale_error),
            self._backend.cog_height,
        )
        self._odometry_publisher.publish(odometry)

        # odom -> base_link is the dead reckoning, exactly as a real car's
        # odometry node broadcasts it. map -> odom belongs to the active pose
        # source.
        transform = TransformStamped()
        transform.header = odometry.header
        transform.child_frame_id = odometry.child_frame_id
        transform.transform.translation.x = odometry.pose.pose.position.x
        transform.transform.translation.y = odometry.pose.pose.position.y
        transform.transform.translation.z = odometry.pose.pose.position.z
        transform.transform.rotation = odometry.pose.pose.orientation
        self._tf_broadcaster.sendTransform(transform)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "base_link"
        imu.orientation = ground_truth.pose.pose.orientation
        acceleration = body_acceleration(
            self._previous_speed,
            snapshot.speed,
            snapshot.yaw_rate,
            self._scenario.control_period,
        )
        self._previous_speed = snapshot.speed
        gyro_z, acceleration = self._noise_streams.apply_imu(
            snapshot.yaw_rate, acceleration
        )
        imu.angular_velocity.z = gyro_z
        imu.linear_acceleration.x = acceleration[0]
        imu.linear_acceleration.y = acceleration[1]
        imu.linear_acceleration.z = acceleration[2]
        self._imu_publisher.publish(imu)

        relative = TrackRelativeState()
        relative.header.stamp = stamp
        relative.header.frame_id = "map"
        relative.source = "gym_jax_ground_truth"
        relative.valid_until = stamp
        relative.s = snapshot.s
        relative.d = snapshot.d
        relative.heading_error = snapshot.heading_error
        relative.v_s = snapshot.v_s
        relative.v_d = snapshot.v_d
        relative.covariance = [0.0] * 25
        self._track_state_publisher.publish(relative)

    def _scan_message(
        self, stamp, frame_id: str, ranges: np.ndarray, angle_increment
    ) -> LaserScan:
        """`angle_increment(fov, beam_count)`: the spacing the ranges were
        cast at. /scan's cast and the gym's differ (plan D6)."""
        scan = LaserScan()
        scan.header.stamp = stamp
        scan.header.frame_id = frame_id
        beam_count = len(ranges)
        field_of_view = float(self._scenario.parameters.get("fov", 4.7))
        scan.angle_min = -field_of_view / 2.0
        scan.angle_increment = angle_increment(field_of_view, beam_count)
        scan.angle_max = scan.angle_min + scan.angle_increment * (
            beam_count - 1
        )
        scan.time_increment = 0.0
        scan.scan_time = self._scenario.control_period
        scan.range_min = 0.0
        scan.range_max = float(self._scenario.parameters.get("max_range", 10.0))
        scan.ranges = np.asarray(ranges, dtype=float).tolist()
        return scan

    @staticmethod
    def _odometry_message(
        stamp,
        frame_id: str,
        pose: OdometryState,
        speed: float,
        yaw_rate: float,
        z: float,
    ) -> Odometry:
        # The car is planar, so z is the constant height of the centre of
        # gravity (base_link); dead reckoning has no z to drift.
        odometry = Odometry()
        odometry.header.stamp = stamp
        odometry.header.frame_id = frame_id
        odometry.child_frame_id = "base_link"
        odometry.pose.pose.position.x = pose.x
        odometry.pose.pose.position.y = pose.y
        odometry.pose.pose.position.z = z
        odometry.pose.pose.orientation.z = math.sin(pose.yaw / 2.0)
        odometry.pose.pose.orientation.w = math.cos(pose.yaw / 2.0)
        odometry.twist.twist.linear.x = speed
        odometry.twist.twist.angular.z = yaw_rate
        return odometry


def let_rclpy_own_sigint() -> None:
    """Stop Python raising ``KeyboardInterrupt`` into rclpy's C calls.

    Python's default SIGINT handler raises ``KeyboardInterrupt`` at the
    next bytecode boundary, which for a spinning node is usually *inside*
    a pybind11 call: ``take_message`` then fails to convert its argument
    with an already-pending Python error and surfaces as ``RuntimeError:
    Unable to convert call argument '0' to Python object``. Measured on
    the support node and on ``roboracer_evaluation``; this node runs the
    same spin, and its non-zero exit would read as a physics failure
    rather than a shutdown race (SIMJAX-1110, BRINGUP-1070, EVAL-1050).

    rclpy installs its own SIGINT handler in ``init`` and chains to
    whatever was there before, so replacing the default with a no-op
    first leaves rclpy's own shutdown - which wakes the executor between
    calls instead of inside one - as the only thing SIGINT does.
    """
    signal.signal(signal.SIGINT, lambda signum, frame: None)


def spin_until_shutdown(node) -> None:
    """Spin until the context goes down, and treat that as a clean stop.

    Anything raised while the context is still up is a genuine fault and
    is re-raised: a sim node that swallowed every exception would keep
    publishing a frozen state and report success.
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
    node = RacingSimNode()
    try:
        spin_until_shutdown(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

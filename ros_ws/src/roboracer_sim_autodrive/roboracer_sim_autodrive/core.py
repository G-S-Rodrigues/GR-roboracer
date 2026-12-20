"""ROS-free core of the AutoDRIVE backend: frames, pose, speed.

No network code, no clock: both front ends (our Socket.IO server and the
official devkit bridge) turn what they receive into a `SimFrame` here, so
neither duplicates a conversion. Vehicle values (rear-axle offset, wheel
radius, gains) are arguments; this module has no defaults for them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from roboracer_common import CartesianPose as Pose2D

from roboracer_sim_autodrive.lidar import decode_lidar

__all__ = [
    "RESET_BAND",
    "RESET_MIN_DROP",
    "FrameError",
    "Pose2D",
    "Counters",
    "DevkitSample",
    "SimFrame",
    "counters",
    "decode_frame",
    "encoder_speed",
    "encoders_reset",
    "frame_from_devkit",
    "frame_pose",
    "rear_axle_to_cog",
    "sim_dt",
    "yaw_from_quaternion",
]

LIDAR_KEY = "V1 LIDAR Range Array"


class FrameError(ValueError):
    """A frame is missing a key the core needs, or one is malformed."""


@dataclass(frozen=True)
class SimFrame:
    """One sim state sample. Compare fields: `ranges` is an array."""

    throttle_echo: float  # V1 Throttle, as the sim reports it
    steering_echo: float  # V1 Steering, rad
    encoder_angles: tuple[float, float]  # left, right, rad, accumulated
    encoder_ticks: tuple[int, int] | None  # None from the devkit path
    rear_axle: tuple[float, float, float]  # V1 Position, not the CoG
    orientation: tuple[float, float, float, float]  # x y z w
    yaw: float  # from the quaternion, wrapped to (-pi, pi]
    linear_velocity: tuple[float, float, float]  # body frame, as reported
    angular_velocity: tuple[float, float, float]
    linear_acceleration: tuple[float, float, float]
    lidar_scan_rate: float
    ranges: np.ndarray | None  # None on the headless first frame
    lap_count: int
    lap_time: float  # the sim's own clock
    last_lap_time: float  # inf before a lap
    best_lap_time: float
    collisions: int


@dataclass(frozen=True)
class Counters:
    """The sim's own lap and collision block (debug and cross-check only)."""

    lap_count: int
    lap_time: float
    last_lap_time: float  # inf before a lap
    best_lap_time: float
    collisions: int


def counters(frame: SimFrame) -> Counters:
    """The lap and collision counters of one frame, as the sim reports them.

    Published on a debug topic for cross-checks; the league restricts these
    at race time, so nothing in the stack may consume them."""
    return Counters(
        lap_count=frame.lap_count,
        lap_time=frame.lap_time,
        last_lap_time=frame.last_lap_time,
        best_lap_time=frame.best_lap_time,
        collisions=frame.collisions,
    )


def _wrap(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    wrapped = math.remainder(angle, math.tau)
    return math.pi if wrapped == -math.pi else wrapped


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Yaw (rotation about z) of a unit quaternion, in (-pi, pi]."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _text(raw: Mapping[str, str], key: str) -> str:
    try:
        return raw[key]
    except KeyError:
        raise FrameError(f"missing {key!r}") from None


def _vec(raw: Mapping[str, str], key: str, count: int) -> tuple[float, ...]:
    text = _text(raw, key)
    try:
        values = tuple(float(t) for t in text.split())
    except ValueError as error:
        if any("," in t for t in text.split()):
            raise FrameError(
                f"{key!r} carries a comma-decimal number ({text[:40]!r}): "
                "the Windows sim is running under a comma-decimal locale "
                "(e.g. pt-PT); set the Windows culture to en-US"
            ) from None
        raise FrameError(f"{key!r} is not numeric: {error}") from None
    if len(values) != count:
        raise FrameError(f"{key!r} has {len(values)} values, want {count}")
    return values


def _scalar(raw: Mapping[str, str], key: str) -> float:
    return _vec(raw, key, 1)[0]


def decode_frame(raw: Mapping[str, str]) -> SimFrame:
    """Socket.IO `Bridge` payload (all strings) -> SimFrame.

    Only the lidar key may be absent (the first frame of a headless sim has
    none, gotcha 29). Any other missing key raises FrameError; extra keys
    (camera, Euler angles) are ignored.
    """
    quaternion = _vec(raw, "V1 Orientation Quaternion", 4)
    ticks = _vec(raw, "V1 Encoder Ticks", 2)
    angles = _vec(raw, "V1 Encoder Angles", 2)
    ranges = None
    if LIDAR_KEY in raw:
        try:
            ranges = decode_lidar(raw[LIDAR_KEY])
        except (ValueError, OSError, EOFError) as error:
            # BadGzipFile is an OSError, a cut payload an EOFError
            raise FrameError(f"{LIDAR_KEY!r}: {error}") from None
    return SimFrame(
        throttle_echo=_scalar(raw, "V1 Throttle"),
        steering_echo=_scalar(raw, "V1 Steering"),
        encoder_angles=(angles[0], angles[1]),
        encoder_ticks=(int(ticks[0]), int(ticks[1])),
        rear_axle=_vec(raw, "V1 Position", 3),
        orientation=quaternion,
        yaw=_wrap(yaw_from_quaternion(*quaternion)),
        linear_velocity=_vec(raw, "V1 Linear Velocity", 3),
        angular_velocity=_vec(raw, "V1 Angular Velocity", 3),
        linear_acceleration=_vec(raw, "V1 Linear Acceleration", 3),
        lidar_scan_rate=_scalar(raw, "V1 LIDAR Scan Rate"),
        ranges=ranges,
        lap_count=int(_scalar(raw, "V1 Lap Count")),
        lap_time=_scalar(raw, "V1 Lap Time"),
        last_lap_time=_scalar(raw, "V1 Last Lap Time"),
        best_lap_time=_scalar(raw, "V1 Best Lap Time"),
        collisions=int(_scalar(raw, "V1 Collisions")),
    )


def rear_axle_to_cog(pose: Pose2D, lr: float) -> Pose2D:
    """Move a rear-axle pose lr ahead along its heading (gotcha 26).

    Returns a new pose; the argument is not touched (CartesianPose is
    mutable).
    """
    return Pose2D(
        pose.x + lr * math.cos(pose.psi),
        pose.y + lr * math.sin(pose.psi),
        pose.psi,
    )


def frame_pose(frame: SimFrame) -> Pose2D:
    """The frame's rear-axle pose (x, y, yaw). z is the front end's job."""
    return Pose2D(frame.rear_axle[0], frame.rear_axle[1], frame.yaw)


def sim_dt(prev: SimFrame, cur: SimFrame) -> float | None:
    """Sim time between two frames, from `V1 Lap Time`; None if not > 0.

    The lap clock falls while a reset is held, so a None marks a reset (or
    a repeated frame), never a negative step.
    """
    dt = cur.lap_time - prev.lap_time
    if math.isfinite(dt) and dt > 0.0:
        return dt
    return None


# A reset of the 2026-iros-practice build moves both encoder angles from far
# out into a band around 0 in one frame. Measured over 54 recorded resets
# (fixture, identification, lateral, corner-sweep, the reverse probe): the
# smallest drop is 12.59 rad, the largest landing 0.612 rad (throttle held
# through the reset); the largest backward step of driving is 0.419 rad
# (0.5 m/s reverse), 1.23 rad for the teleop's 0.5 m/s cap over a 145 ms
# frame (gotcha 31). Plan 2026-11-21-autodrive-reverse-odom-tdd.md, Finding 1.
RESET_BAND = 1.5  # rad: |angle| after a reset
RESET_MIN_DROP = 4.0  # rad: fall of each wheel on the reset frame


def encoders_reset(prev: SimFrame, cur: SimFrame) -> bool:
    """The sim reset the encoders: both angles fell by at least
    RESET_MIN_DROP in one frame and landed within RESET_BAND of 0. A wheel
    turning backward lowers its angle by far less per frame (WheelEncoder.cs
    integrates the signed Wheel.rpm, AutoDRIVE@75b7df5); turning forward
    raises it. Reads only `encoder_angles`."""
    return all(
        abs(c) <= RESET_BAND and p - c >= RESET_MIN_DROP
        for p, c in zip(prev.encoder_angles, cur.encoder_angles, strict=True)
    )


def encoder_speed(
    prev: SimFrame, cur: SimFrame, wheel_radius: float, dt: float | None
) -> float | None:
    """Mean wheel speed from the encoder angle deltas, m/s, signed: negative
    while the wheels turn backward.

    Raises ValueError on a wheel radius <= 0. None when dt is missing or not
    positive, or on a reset (`encoders_reset`).
    """
    if not wheel_radius > 0.0:
        raise ValueError(f"wheel_radius must be > 0, got {wheel_radius}")
    if dt is None or not dt > 0.0:
        return None
    if encoders_reset(prev, cur):
        return None
    deltas = [
        c - p
        for p, c in zip(prev.encoder_angles, cur.encoder_angles, strict=True)
    ]
    return sum(deltas) / len(deltas) * wheel_radius / dt


@dataclass(frozen=True)
class DevkitSample:
    """Plain values part 9's node pulls out of the devkit's ROS messages.

    Names what the core needs, not the wire: no ROS import here. The devkit
    publishes encoder angles only, so there are no ticks.
    """

    throttle: float
    steering: float
    left_encoder: float  # JointState.position[0]
    right_encoder: float
    ips: tuple[float, float, float]  # Point: the rear axle
    imu_orientation: tuple[float, float, float, float]  # x y z w
    imu_angular_velocity: tuple[float, float, float]
    imu_linear_acceleration: tuple[float, float, float]
    linear_velocity: tuple[float, float, float]  # odom twist.linear
    ranges: Sequence[float]
    scan_time: float  # LaserScan.scan_time; scan rate is its inverse
    lap_count: int
    lap_time: float
    last_lap_time: float
    best_lap_time: float
    collisions: int


def frame_from_devkit(sample: DevkitSample) -> SimFrame:
    """DevkitSample -> SimFrame; ticks are None on this path."""
    ranges = np.asarray(sample.ranges, dtype=np.float64)
    if np.isnan(ranges).any() or (ranges < 0).any():
        raise FrameError("lidar ranges contain NaN or a negative value")
    if not sample.scan_time > 0.0:
        raise FrameError(f"scan_time must be > 0, got {sample.scan_time}")
    return SimFrame(
        throttle_echo=sample.throttle,
        steering_echo=sample.steering,
        encoder_angles=(sample.left_encoder, sample.right_encoder),
        encoder_ticks=None,
        rear_axle=tuple(sample.ips),
        orientation=tuple(sample.imu_orientation),
        yaw=_wrap(yaw_from_quaternion(*sample.imu_orientation)),
        linear_velocity=tuple(sample.linear_velocity),
        angular_velocity=tuple(sample.imu_angular_velocity),
        linear_acceleration=tuple(sample.imu_linear_acceleration),
        lidar_scan_rate=1.0 / sample.scan_time,
        ranges=ranges,
        lap_count=sample.lap_count,
        lap_time=sample.lap_time,
        last_lap_time=sample.last_lap_time,
        best_lap_time=sample.best_lap_time,
        collisions=sample.collisions,
    )

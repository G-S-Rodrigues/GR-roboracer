"""ROS-free core: score a drive against the line it was driving.

``tracking_error`` in ``/scenario/metrics`` is the distance from the track
centerline, so on an optimized line it mixes the line's own offset with the
car's error. The measures here are against the driven line. They are reported,
never bounded (ADR 0008), and what was not measured is ``None``, never 0.

Frenet geometry is ``roboracer_common.Track``'s. Shares and percentiles are
over samples, so over time, not distance.
"""

from __future__ import annotations

import dataclasses
import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import roboracer_common
import yaml

from roboracer_evaluation.localization import Pose, wrap_angle

# Speed and acceleration fit, either side of the sample. Grip over 9.81, p95,
# on PR #99's two AutoDRIVE runs (2026-12-25): 2.54 and 2.09 at 0.05 s (stamp
# noise), 0.84 and 0.86 at 0.12 s, 0.79 and 0.77 at 0.22 s.
FIT_HALF_WINDOW_S = 0.12
FIT_MIN_POSES = 5
# A pose this far from where the car's own motion puts it is a respawn. Clean
# driving peaked at 0.093 m and the smallest respawn was 0.30 m, up to about
# 4.5 m/s only.
JUMP_M = 0.25
JUMP_VELOCITY_S = 0.05
MOVING_MPS = 0.5  # the vehicle files' minimum_speed
# So a car exactly on the line's speed scores 0, not noise.
FASTER_MARGIN_MPS = 0.05

# roboracer_interfaces/msg/SafetyStatus.msg; EVAL-1760 pins the two together.
CLAMP_BITS = {
    "TRACK_LIMIT": 1,
    "SPEED": 2,
    "STEERING": 4,
    "ACCELERATION": 8,
    "STEERING_RATE": 16,
    "STALE_INPUT": 32,
    "ESTOP": 64,
}


@dataclass(frozen=True)
class DriveSamples:
    """A drive: ground-truth poses, and (stamp, active_clamps) statuses."""

    poses: Sequence[Pose]
    clamps: Sequence[tuple[float, int]] = ()

    def between(self, start=-math.inf, end=math.inf) -> DriveSamples:
        """The samples stamped within [start, end], ends included."""
        return DriveSamples(
            [p for p in self.poses if start <= p.stamp <= end],
            [c for c in self.clamps if start <= c[0] <= end],
        )


class DrivenLine:
    """A closed line: its ``Track``, and at each vertex the arc length ``s``,
    the tangent ``psi`` and the speed ``v`` (``None``: no speed profile)."""

    def __init__(self, track, xy: np.ndarray, psi, v=None) -> None:
        self.track = track
        # The arc length Track measures, closed by the last segment.
        self.s = np.concatenate(
            (
                [0.0],
                np.cumsum(np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)),
            )
        )
        self.psi = np.unwrap(np.append(psi, psi[0]))
        self.v = None if v is None else np.append(v, v[0])

    @classmethod
    def from_raceline_csv(cls, path) -> DrivenLine:
        """A TUM raceline: ``s;x;y;psi;kappa;v;ax``, ``#`` lines skipped."""
        table = np.loadtxt(path, delimiter=";", ndmin=2)
        if table.size == 0 or table.shape[1] != 7:
            raise ValueError(f"{path}: expected 7 ';'-separated columns")
        xy = table[:, 1:3]
        # Track loads only from YAML. The widths are not used here.
        rows = "".join(
            f"  - [{float(x)!r}, {float(y)!r}, 0.0, 1.0, 1.0]\n" for x, y in xy
        )
        with tempfile.TemporaryDirectory() as folder:
            track_file = Path(folder) / "line.yaml"
            track_file.write_text(
                "format_version: 1\n"
                "metadata: {name: line, closed: true, units: meters}\n"
                f"centerline:\n{rows}",
                encoding="utf-8",
            )
            track = roboracer_common.Track.from_yaml(str(track_file))
        return cls(track, xy, table[:, 3], table[:, 5])

    @classmethod
    def from_track_yaml(cls, path) -> DrivenLine:
        """A track file's centerline: no speed profile."""
        track = roboracer_common.Track.from_yaml(str(path))
        document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not document["metadata"]["closed"]:
            raise ValueError(f"{path}: an open track is not supported")
        xy = np.asarray(document["centerline"], dtype=float)[:, :2]
        tangent = np.roll(xy, -1, axis=0) - np.roll(xy, 1, axis=0)
        return cls(track, xy, np.arctan2(tangent[:, 1], tangent[:, 0]))


@dataclass(frozen=True)
class GripLimit:
    """The radius of the friction circle, m/s^2, over speed."""

    speed: Sequence[float]
    accel: Sequence[float]

    @classmethod
    def from_ggv(cls, path) -> GripLimit:
        """A vehicle's ``ggv.csv``: its a_y column. a_x is not grip (on the
        default car it is the supervisor's cap)."""
        table = np.loadtxt(path, delimiter=",", ndmin=2)
        if table.size == 0 or table.shape[1] != 3:
            raise ValueError(f"{path}: expected 3 ','-separated columns")
        return cls(tuple(table[:, 0]), tuple(table[:, 2]))


@dataclass(frozen=True)
class LineScore:
    """A drive against its line: metres, radians, m/s; grip and share are
    fractions. ``clamps`` is how many times each one switched on."""

    sample_count: int
    cross_track_rms: float
    cross_track_p95: float
    cross_track_max: float
    heading_rms: float
    heading_p95: float
    moving_count: int | None  # None: no speed fitted
    speed_error_mean: float | None  # car minus line
    speed_error_rms: float | None
    faster_share: float | None
    grip_p50: float | None
    grip_p95: float | None
    grip_max: float | None
    jump_count: int | None  # None: under two poses
    clamps: dict[str, int] | None

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2)))


def _in_order(poses: Sequence[Pose]) -> list[Pose]:
    """A repeated or backward instant is dropped, as the metrics node drops a
    repeated one (``metrics_accumulator.cpp``)."""
    kept: list[Pose] = []
    for pose in poses:
        if not kept or pose.stamp > kept[-1].stamp:
            kept.append(pose)
    return kept


def _segment_starts(t: np.ndarray, xy: np.ndarray) -> list[int]:
    """The first index of each stretch without a jump."""
    starts = [0]
    for i in range(1, len(t)):
        last = i - 1
        first = max(
            starts[-1],
            int(np.searchsorted(t, t[last] - JUMP_VELOCITY_S - 1e-9)),
        )
        if first == last:  # a gap: take the step that crossed it
            first = max(starts[-1], last - 1)
        predicted = xy[last]
        if first < last:
            velocity = (xy[last] - xy[first]) / (t[last] - t[first])
            predicted = predicted + velocity * (t[i] - t[last])
        if np.hypot(*(xy[i] - predicted)) > JUMP_M:
            starts.append(i)
    return starts


def _jumps(xy: np.ndarray, starts: list[int]) -> int:
    """The stretch starts where the car itself jumped. After a stall of the
    simulator the prediction runs ahead of a car that did not move: the fit
    is split there all the same, and no jump is counted."""
    return sum(
        bool(np.hypot(*(xy[i] - xy[i - 1])) > JUMP_M) for i in starts[1:]
    )


def _motion(t: np.ndarray, xy: np.ndarray, starts: list[int]):
    """(speed, acceleration magnitude) at each sample, from one quadratic fit
    of x and y. NaN without ``FIT_MIN_POSES`` poses and a half window of the
    same stretch on each side."""
    speed = np.full(len(t), np.nan)
    accel = np.full(len(t), np.nan)
    for begin, end in zip(starts, [*starts[1:], len(t)], strict=True):
        stretch = t[begin:end]
        for i in range(begin, end):
            if (
                stretch[0] > t[i] - FIT_HALF_WINDOW_S + 1e-9
                or stretch[-1] < t[i] + FIT_HALF_WINDOW_S - 1e-9
            ):
                continue
            first = begin + np.searchsorted(
                stretch, t[i] - FIT_HALF_WINDOW_S - 1e-9
            )
            stop = begin + np.searchsorted(
                stretch, t[i] + FIT_HALF_WINDOW_S + 1e-9
            )
            if stop - first < FIT_MIN_POSES:
                continue
            u = t[first:stop] - t[i]
            basis = np.stack([np.ones_like(u), u, u * u], axis=1)
            fit = np.linalg.lstsq(basis, xy[first:stop], rcond=None)[0]
            speed[i] = np.hypot(*fit[1])
            accel[i] = 2.0 * np.hypot(*fit[2])
    return speed, accel


def _clamp_counts(
    statuses: Sequence[tuple[float, int]],
) -> dict[str, int] | None:
    """Rising edges of each bit, for stamps after 0: the sim is held at 0
    until the reset, and that status is not the drive's."""
    after = [clamps for stamp, clamps in statuses if stamp > 0.0]
    if not after:
        return None
    counts: dict[str, int] = {}
    previous = 0
    for clamps in after:
        for name, bit in CLAMP_BITS.items():
            if clamps & bit and not previous & bit:
                counts[name] = counts.get(name, 0) + 1
        previous = clamps
    return counts


def _of(values: np.ndarray, measure) -> float | None:
    """``measure`` of the values, or ``None`` when there are none."""
    return float(measure(values)) if values.size else None


def score_against_line(
    samples: DriveSamples, line: DrivenLine, limits: GripLimit | None
) -> LineScore:
    """Cross-track and heading over every sample; speed and grip over the
    ones moving at ``MOVING_MPS`` or more."""
    poses = _in_order(samples.poses)
    if not poses:
        raise ValueError("no poses to score")
    frenet = [
        line.track.to_frenet(roboracer_common.CartesianPose(p.x, p.y, p.yaw))
        for p in poses
    ]
    s = np.array([f.s for f in frenet])
    cross_track = np.abs([f.d for f in frenet])
    # Not Track's heading_error: it steps at every vertex.
    tangent = np.interp(s, line.s, line.psi)
    heading = np.abs(
        [wrap_angle(p.yaw - t) for p, t in zip(poses, tangent, strict=True)]
    )
    t = np.array([p.stamp for p in poses])
    xy = np.array([(p.x, p.y) for p in poses])
    starts = _segment_starts(t, xy)
    speed, accel = _motion(t, xy, starts)
    moving = speed >= MOVING_MPS  # False where there is no fit
    error = np.empty(0)
    if line.v is not None:
        error = speed[moving] - np.interp(s[moving], line.s, line.v)
    grip = np.empty(0)
    if limits is not None:
        grip = accel[moving] / np.interp(
            speed[moving], limits.speed, limits.accel
        )
    return LineScore(
        sample_count=len(poses),
        cross_track_rms=_rms(cross_track),
        cross_track_p95=float(np.percentile(cross_track, 95)),
        cross_track_max=float(cross_track.max()),
        heading_rms=_rms(heading),
        heading_p95=float(np.percentile(heading, 95)),
        moving_count=(int(moving.sum()) if np.isfinite(speed).any() else None),
        speed_error_mean=_of(error, np.mean),
        speed_error_rms=_of(error, _rms),
        faster_share=_of(error, lambda e: np.mean(e > FASTER_MARGIN_MPS)),
        grip_p50=_of(grip, np.median),
        grip_p95=_of(grip, lambda g: np.percentile(g, 95)),
        grip_max=_of(grip, np.max),
        jump_count=_jumps(xy, starts) if len(poses) > 1 else None,
        clamps=_clamp_counts(samples.clamps),
    )

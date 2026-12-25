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
class LineScore:
    """A drive against its line: metres and radians."""

    sample_count: int
    cross_track_rms: float
    cross_track_p95: float
    cross_track_max: float
    heading_rms: float
    heading_p95: float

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


def score_against_line(
    samples: DriveSamples, line: DrivenLine, limits
) -> LineScore:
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
    return LineScore(
        sample_count=len(poses),
        cross_track_rms=_rms(cross_track),
        cross_track_p95=float(np.percentile(cross_track, 95)),
        cross_track_max=float(cross_track.max()),
        heading_rms=_rms(heading),
        heading_p95=float(np.percentile(heading, 95)),
    )

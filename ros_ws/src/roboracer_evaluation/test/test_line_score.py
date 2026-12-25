"""EVAL-1700..1770: score a drive against the line it drives (tier 1).

Every drive is synthetic: a car on a circle, at stamps 10 ms apart.
"""

import math

import numpy as np
import pytest
from roboracer_evaluation.line_score import (
    DrivenLine,
    DriveSamples,
    score_against_line,
)
from roboracer_evaluation.localization import Pose

RADIUS = 10.0
DT = 0.01


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def circle_line(tmp_path, radius=RADIUS, speed=3.0) -> DrivenLine:
    """A counter-clockwise circle of 1000 points as a TUM raceline CSV."""
    rows = ["# s_m;x_m;y_m;psi_rad;kappa_radpm;vx_mps;ax_mps2"]
    for k in range(1000):
        angle = 2.0 * math.pi * k / 1000
        rows.append(
            ";".join(
                map(
                    repr,
                    (
                        radius * angle,
                        radius * math.cos(angle),
                        radius * math.sin(angle),
                        wrap(angle + math.pi / 2),
                        1.0 / radius,
                        speed,
                        0.0,
                    ),
                )
            )
        )
    path = tmp_path / "raceline.csv"
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return DrivenLine.from_raceline_csv(path)


def pose(stamp, angle, radius=RADIUS, yaw_error=0.0) -> Pose:
    return Pose(
        stamp,
        radius * math.cos(angle),
        radius * math.sin(angle),
        wrap(angle + math.pi / 2 + yaw_error),
    )


def drive(distance, radius=RADIUS, seconds=4.0, start=0.0, **kwargs):
    """Poses at DT: ``distance(t)`` metres along the circle at time t."""
    return [
        pose(start + i * DT, distance(i * DT) / radius, radius, **kwargs)
        for i in range(round(seconds / DT) + 1)
    ]


def cruise(speed, **kwargs):
    return drive(lambda t: speed * t, **kwargs)


def score(poses, line, limits=None, clamps=()):
    return score_against_line(DriveSamples(poses, clamps), line, limits)


@pytest.mark.parametrize("offset", [0.2, 0.0])
def test_eval_1700_cross_track_is_the_distance_from_the_line(tmp_path, offset):
    line = circle_line(tmp_path)
    result = score(
        [pose(i * DT, i * 0.003, RADIUS + offset) for i in range(500)], line
    )

    assert result.sample_count == 500
    for value in (
        result.cross_track_rms,
        result.cross_track_p95,
        result.cross_track_max,
    ):
        assert value == pytest.approx(offset, abs=1e-3)


def test_eval_1705_p95_is_interpolated(tmp_path):
    line = circle_line(tmp_path)
    offsets = [0.01 * k for k in range(1, 11)]
    # On the line's own vertices, so the offset is exact.
    poses = [
        pose(k * DT, 2.0 * math.pi * k / 1000, RADIUS + offset)
        for k, offset in enumerate(offsets)
    ]

    result = score(poses, line)

    assert result.cross_track_p95 == pytest.approx(0.0955, abs=1e-4)


def test_eval_1710_repeated_and_backward_stamps_are_dropped(tmp_path):
    line = circle_line(tmp_path)
    poses = [
        pose(1.0 + k * DT, k * 0.003, RADIUS + 0.001 * k) for k in range(100)
    ]
    repeated = poses + [poses[0]] * 100 + [pose(0.5, 0.0, RADIUS + 1.0)]

    assert score(repeated, line).cross_track_p95 == pytest.approx(
        score(poses, line).cross_track_p95
    )
    assert score(repeated, line).sample_count == 100
    cut = DriveSamples(poses).between(end=poses[40].stamp)
    assert score_against_line(cut, line, None).sample_count == 41


def test_eval_1715_heading_is_against_the_line_tangent(tmp_path):
    line = circle_line(tmp_path)
    # From -1 rad to +1 rad: across the start line.
    angles = np.linspace(-1.0, 1.0, 700)
    on = [pose(i * DT, a) for i, a in enumerate(angles)]
    off = [pose(i * DT, a, yaw_error=0.1) for i, a in enumerate(angles)]

    assert score(on, line).heading_rms < 0.01
    assert score(off, line).heading_rms == pytest.approx(0.1, abs=0.01)
    assert score(off, line).heading_p95 == pytest.approx(0.1, abs=0.01)


def test_eval_1720_unreadable_input_names_the_problem(tmp_path):
    short = tmp_path / "short.csv"
    short.write_text("0;1;2;3;4;5\n1;2;3;4;5;6\n", encoding="utf-8")

    with pytest.raises(ValueError, match="7"):
        DrivenLine.from_raceline_csv(short)
    with pytest.raises(ValueError, match="pose"):
        score([], circle_line(tmp_path))

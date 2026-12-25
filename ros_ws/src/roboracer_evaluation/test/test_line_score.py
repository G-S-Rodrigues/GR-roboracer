"""EVAL-1700..1770: score a drive against the line it drives (tier 1).

Every drive is synthetic: a car on a circle, at stamps 10 ms apart.
"""

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from roboracer_evaluation.line_score import (
    CLAMP_BITS,
    DrivenLine,
    DriveSamples,
    GripLimit,
    score_against_line,
)
from roboracer_evaluation.localization import Pose

REPO = Path(__file__).resolve().parents[4]
CIRCLE_TRACK = REPO / "config/tracks/analytic_circle.yaml"
SAFETY_STATUS = REPO / "ros_ws/src/roboracer_interfaces/msg/SafetyStatus.msg"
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


def test_eval_1730_speed_against_the_line(tmp_path):
    line = circle_line(tmp_path, speed=3.0)

    fast = score(cruise(3.5), line)
    on = score(cruise(3.0), line)
    half = score(drive(lambda t: 3.0 * t + 0.5 * max(t - 2.0, 0.0)), line)

    assert fast.speed_error_mean == pytest.approx(0.5, abs=0.02)
    assert fast.speed_error_rms == pytest.approx(0.5, abs=0.02)
    assert fast.faster_share == 1.0
    assert on.faster_share == 0.0
    assert half.faster_share == pytest.approx(0.5, abs=0.03)


def test_eval_1735_what_has_no_reference_is_not_measured(tmp_path):
    centerline = DrivenLine.from_track_yaml(CIRCLE_TRACK)

    result = score(cruise(3.0), centerline)

    assert result.moving_count > 0
    assert result.speed_error_mean is None
    assert result.speed_error_rms is None
    assert result.faster_share is None
    assert result.grip_p50 is None
    assert result.grip_p95 is None
    assert result.grip_max is None
    # Too short to fit a speed: not the same as standing still.
    short = score(cruise(3.0, seconds=0.19), centerline)
    assert short.sample_count == 20
    assert short.moving_count is None
    assert short.jump_count == 0
    # One pose has no step to judge.
    assert score([pose(0.0, 0.0)], centerline).jump_count is None


def test_eval_1740_grip_in_the_tightest_corner(tmp_path):
    line = circle_line(tmp_path, radius=0.9)

    result = score(
        cruise(2.97, radius=0.9), line, GripLimit((0.0, 10.0), (9.81, 9.81))
    )

    assert result.grip_p50 == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("accel", [(9.81, 9.81), (10.0, 5.0)])
def test_eval_1745_grip_under_acceleration(tmp_path, accel):
    line = circle_line(tmp_path)
    limits = GripLimit((0.0, 10.0), accel)

    result = score(drive(lambda t: t + 1.5 * t * t, seconds=2.0), line, limits)

    # Every sample with half a window on each side.
    t = np.arange(12, 189) * DT
    v = 1.0 + 3.0 * t
    expected = np.hypot(3.0, v**2 / RADIUS) / np.interp(v, (0, 10), accel)
    assert result.grip_p50 == pytest.approx(np.median(expected), abs=0.02)
    assert result.grip_max == pytest.approx(expected.max(), abs=0.02)


def test_eval_1750_a_respawn_is_a_jump_and_a_gap_is_not(tmp_path):
    line = circle_line(tmp_path)
    limits = GripLimit((0.0, 10.0), (9.81, 9.81))
    clean = cruise(2.0)
    jumped = drive(lambda t: 2.0 * t + (0.5 if t > 2.0 else 0.0))
    gapped = [p for p in clean if not 2.0 < p.stamp < 2.2]

    result = score(jumped, line, limits)

    assert result.jump_count == 1
    assert result.grip_max == pytest.approx(
        score(clean, line, limits).grip_max, abs=0.02
    )
    assert score(gapped, line, limits).jump_count == 0
    # A stalled simulator: the stamps gap and the car has not moved on.
    stalled = [p for p in clean if p.stamp <= 2.0] + [
        Pose(p.stamp + 0.2, p.x, p.y, p.yaw) for p in clean if p.stamp > 2.0
    ]
    assert score(stalled, line, limits).jump_count == 0
    assert score(clean, line, limits).jump_count == 0


def test_eval_1755_standing_before_the_start_is_not_driving(tmp_path):
    line = circle_line(tmp_path, speed=2.0)
    limits = GripLimit((0.0, 10.0), (9.81, 9.81))

    def distance(t):
        ramp = min(t, 1.0)
        return 1.15 * ramp * ramp + 2.3 * max(t - 1.0, 0.0)

    moving = drive(distance, seconds=3.0)
    standing = [pose(i * DT, 0.0) for i in range(500)]
    waited = standing + drive(distance, seconds=3.0, start=5.0)

    with_wait, without = (
        score(waited, line, limits),
        score(moving, line, limits),
    )

    assert without.moving_count > 200
    assert without.speed_error_rms > 0.0 and without.grip_p95 > 0.0
    assert with_wait.sample_count == without.sample_count + 500
    assert with_wait.moving_count == without.moving_count
    for field in (
        "speed_error_mean",
        "speed_error_rms",
        "grip_p50",
        "grip_p95",
        "grip_max",
    ):
        assert getattr(with_wait, field) == pytest.approx(
            getattr(without, field), abs=1e-6
        ), field


def test_eval_1760_clamp_names_and_bits_are_the_messages():
    constants = re.findall(
        r"^uint32 CLAMP_(\w+)=(\d+)$",
        SAFETY_STATUS.read_text(encoding="utf-8"),
        re.MULTILINE,
    )

    assert {
        name: int(bit) for name, bit in constants if name != "NONE"
    } == CLAMP_BITS


def test_eval_1765_a_clamp_counts_each_time_it_switches_on(tmp_path):
    line = circle_line(tmp_path)
    speed, steering = CLAMP_BITS["SPEED"], CLAMP_BITS["STEERING"]
    # The status at stamp 0 is the held sim's, not the drive's.
    clamps = [
        (0.0, CLAMP_BITS["ESTOP"]),
        (1.0, speed),
        (2.0, speed),
        (3.0, 0),
        (4.0, speed | steering),
    ]

    result = score(cruise(2.0), line, clamps=clamps)

    assert result.clamps == {"SPEED": 2, "STEERING": 1}
    assert score(cruise(2.0), line).clamps is None


def test_eval_1770_the_score_is_json_safe(tmp_path):
    line = circle_line(tmp_path)
    full = score(
        cruise(3.0),
        line,
        GripLimit((0.0, 10.0), (9.81, 9.81)),
        clamps=[(1.0, CLAMP_BITS["SPEED"])],
    )
    still = score([pose(i * DT, 0.0) for i in range(100)], line)

    assert still.moving_count == 0
    for result in (full, still):
        json.dumps(result.as_dict(), allow_nan=False)

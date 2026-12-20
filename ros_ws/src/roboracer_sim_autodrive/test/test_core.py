"""Tier 1: the ROS-free AutoDRIVE core (SIMAD-*), against the part-1 fixture."""

import base64
import dataclasses
import gzip
import importlib.util
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from roboracer_sim_autodrive import control, core, lidar, replay  # noqa: F401

REPO = Path(__file__).resolve().parents[4]
FIXTURE = Path(__file__).parent / "fixtures" / "porto_stream.jsonl.gz"
REVERSE = Path(__file__).parent / "fixtures" / "reverse_stream.jsonl.gz"
LIDAR_KEY = "V1 LIDAR Range Array"
# 1e-3 rad: the telemetry prints 4 decimals, so quaternion and Euler yaw
# agree to a few 1e-4 rad at most.
YAW_TOL = 1e-3


def _read_records(path):
    """Load tools/autodrive_record.py by path and read a recording."""
    spec = importlib.util.spec_from_file_location(
        "autodrive_record", REPO / "tools" / "autodrive_record.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_records(path)


def _fixture():
    header, events = _read_records(FIXTURE)
    sim = [e["data"] for e in events if e["dir"] == "sim"]
    bridge = [e["data"] for e in events if e["dir"] == "bridge"]
    return header, sim, bridge


def _sim_events():
    """(t, raw) of every sim frame."""
    _, events = _read_records(FIXTURE)
    return [(e["t"], e["data"]) for e in events if e["dir"] == "sim"]


def _encode_lidar(values):
    text = "\n".join(str(v) for v in values)
    return base64.b64encode(gzip.compress(text.encode())).decode()


def test_simad_1010_core_imports_without_rclpy():
    """SIMAD-1010: the modules import with no rclpy; CartesianPose is there."""
    code = (
        "import sys, roboracer_sim_autodrive.core, "
        "roboracer_sim_autodrive.lidar, "
        "roboracer_sim_autodrive.control; "
        "assert not any(m.startswith('rclpy') for m in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    pose = core.Pose2D(1.0, 2.0, 0.5)
    assert (pose.x, pose.y, pose.psi) == (1.0, 2.0, 0.5)


def test_simad_1050_decode_lidar_reads_count_keeps_inf_rejects_bad():
    """SIMAD-1050: beam count comes from the payload; inf survives."""
    values = [0.5, 1.25, float("inf"), 3.0, 0.0, 2.5, 10.0]
    out = lidar.decode_lidar(_encode_lidar(values))
    assert out.shape == (7,)
    assert np.array_equal(out, np.array(values))
    assert math.isinf(out[2])
    for bad in ("nan", "-0.5"):
        with pytest.raises(ValueError):
            lidar.decode_lidar(_encode_lidar([1.0, bad, 2.0]))
    # a corrupt or truncated payload is a FrameError from decode_frame, not
    # a BadGzipFile / EOFError escaping into the caller's receive loop
    _, sim, _ = _fixture()
    good = sim[1][LIDAR_KEY]
    raw = base64.b64decode(good)
    corrupt = base64.b64encode(b"\x00" * 40).decode()
    truncated = base64.b64encode(raw[: len(raw) // 2]).decode()
    for broken in (corrupt, truncated):
        with pytest.raises(core.FrameError):
            core.decode_frame({**sim[1], LIDAR_KEY: broken})
    real = lidar.decode_lidar(good)
    assert real.shape == (1081,)
    assert np.isinf(real).any()


def test_simad_1020_decode_frame_every_fixture_frame():
    """SIMAD-1020: all 617 sim frames decode; only frame 0 lacks lidar."""
    _, sim, _ = _fixture()
    assert len(sim) == 617
    frames = [core.decode_frame(raw) for raw in sim]
    assert frames[0].ranges is None
    for frame in frames[1:]:
        assert frame.ranges is not None
        assert frame.ranges.shape == (1081,)
    for frame in frames:
        assert isinstance(frame.lap_count, int)
        assert isinstance(frame.collisions, int)


def test_simad_1030_frame_zero_known_values():
    """SIMAD-1030: the spawn frame, read straight off the recording."""
    _, sim, _ = _fixture()
    frame = core.decode_frame(sim[0])
    assert frame.rear_axle == pytest.approx((0.8, 3.1599, 0.0599))
    assert frame.yaw == pytest.approx(-math.pi / 2, abs=YAW_TOL)
    assert math.isinf(frame.last_lap_time)
    assert math.isinf(frame.best_lap_time)
    assert frame.lap_count == 0
    assert frame.collisions == 0
    assert frame.lidar_scan_rate == 40.0
    assert frame.encoder_ticks == (0, 0)


def test_simad_1040_missing_key_raises_camera_and_euler_optional():
    """SIMAD-1040: a missing non-lidar key is a FrameError naming it."""
    _, sim, _ = _fixture()
    raw = dict(sim[1])
    del raw["V1 Position"]
    with pytest.raises(core.FrameError, match="V1 Position"):
        core.decode_frame(raw)
    raw = dict(sim[1])
    del raw["V1 Front Camera Image"]
    del raw["V1 Orientation Euler Angles"]
    assert core.decode_frame(raw).ranges is not None


def test_simad_1270_comma_decimal_number_fails_loudly_naming_the_locale():
    """SIMAD-1270: a Windows sim under a comma-decimal locale (pt-PT) sends
    'V1 Throttle': '0,0000'. That is a FrameError (the node logs it at ERROR
    and sends the stopped fallback) whose text names the cause and the fix
    (en-US culture), not a bare float() message."""
    _, sim, _ = _fixture()
    raw = dict(sim[1])
    raw["V1 Throttle"] = "0,0000"
    with pytest.raises(core.FrameError) as caught:
        core.decode_frame(raw)
    text = str(caught.value)
    assert "V1 Throttle" in text
    assert "comma" in text and "locale" in text and "en-US" in text


def test_simad_1060_quaternion_yaw_matches_euler_yaw():
    """SIMAD-1060: quaternion yaw equals the Euler yaw on every frame."""
    _, sim, _ = _fixture()
    for raw in sim:
        euler_yaw = float(raw["V1 Orientation Euler Angles"].split()[2])
        want = math.remainder(euler_yaw, math.tau)
        got = core.decode_frame(raw).yaw
        assert abs(math.remainder(got - want, math.tau)) < YAW_TOL


def _pose(x, y, psi):
    return core.Pose2D(x, y, psi)


def test_simad_1070_rear_axle_to_cog_moves_lr_along_yaw():
    """SIMAD-1070: CoG = rear axle + lr along heading; input untouched."""
    lr = 0.17145
    for psi, dx, dy in [
        (0.0, lr, 0.0),
        (math.pi / 2, 0.0, lr),
        (-math.pi, -lr, 0.0),
    ]:
        pose = _pose(1.0, 2.0, psi)
        cog = core.rear_axle_to_cog(pose, lr)
        assert cog.x == pytest.approx(1.0 + dx, abs=1e-12)
        assert cog.y == pytest.approx(2.0 + dy, abs=1e-12)
        assert cog.psi == psi
        assert (pose.x, pose.y, pose.psi) == (1.0, 2.0, psi)
    same = core.rear_axle_to_cog(_pose(1.0, 2.0, 0.7), 0.0)
    assert (same.x, same.y, same.psi) == (1.0, 2.0, 0.7)
    _, sim, _ = _fixture()
    spawn = core.frame_pose(core.decode_frame(sim[0]))
    cog = core.rear_axle_to_cog(spawn, lr)
    assert cog.x == pytest.approx(0.8, abs=1e-3)
    assert cog.y == pytest.approx(3.1599 - lr, abs=1e-3)


def test_simad_1080_sim_dt_none_when_lap_time_does_not_increase():
    """SIMAD-1080: dt from the sim's lap clock; None across the reset."""
    events = _sim_events()
    frames = [(t, core.decode_frame(raw)) for t, raw in events]
    none_at = []
    positive = 0
    for (_, prev), (t, cur) in zip(frames, frames[1:], strict=False):
        dt = core.sim_dt(prev, cur)
        if dt is None:
            none_at.append(t)
        else:
            assert dt > 0
            positive += 1
    # Measured on the fixture: 25 drops + 15 repeats, all while the reset
    # level was held (13.03-13.51 s).
    assert len(none_at) == 40
    assert positive == 576
    assert min(none_at) >= 13.03 and max(none_at) <= 13.51


# 0.02 m/s: lap-time dt measured 0.006 median / 0.008 max against
# V1 Linear Velocity x on the 3.5-4.9 s straight (16 pairs, r = 0.059).
# Receive-time dt measured 0.106 median / 0.305 max on the same pairs
# (gotcha 35), which is why dt is the caller's and not read here.
SPEED_TOL = 0.02
WHEEL_RADIUS = 0.059  # test input only: z of V1 Position at rest


def test_simad_1090_encoder_speed_matches_linear_velocity():
    """SIMAD-1090: encoder speed with the sim's dt tracks V1 Linear Velocity."""
    frames = [(t, core.decode_frame(raw)) for t, raw in _sim_events()]
    checked = 0
    for (_, prev), (t, cur) in zip(frames, frames[1:], strict=False):
        if not 3.5 <= t <= 4.9:
            continue
        dt = core.sim_dt(prev, cur)
        speed = core.encoder_speed(prev, cur, WHEEL_RADIUS, dt)
        assert speed == pytest.approx(cur.linear_velocity[0], abs=SPEED_TOL)
        checked += 1
    assert checked >= 10
    a, b = frames[10][1], frames[11][1]
    assert core.encoder_speed(a, b, WHEEL_RADIUS, None) is None
    assert core.encoder_speed(a, b, WHEEL_RADIUS, 0.0) is None
    for radius in (0.0, -0.059):
        with pytest.raises(ValueError):
            core.encoder_speed(a, b, radius, 0.02)
    # encoders falling into the reset band from beyond the minimum drop is a
    # reset, never a negative speed
    beyond = core.RESET_MIN_DROP + core.RESET_BAND
    fast = [f for _, f in frames if min(f.encoder_angles) > beyond][0]
    assert core.encoder_speed(fast, frames[0][1], WHEEL_RADIUS, 0.05) is None


def test_simad_1100_throttle_loop_feedforward_zero_and_clamp():
    """SIMAD-1100: feedforward exact; v_cmd 0 is exactly 0.0; output clamped."""
    ff = control.ThrottleLoop(gain=24.9, kp=0.0, ki=0.0)
    assert ff.update(2.49, 1.0, 0.02) == pytest.approx(0.1)
    assert ff.update(2.49, None, None) == pytest.approx(0.1)
    assert ff.update(100.0, 0.0, 0.02) == 1.0
    assert ff.update(-100.0, 0.0, 0.02) == -1.0
    loop = control.ThrottleLoop(gain=24.9, kp=0.0, ki=1.0)
    for _ in range(20):
        loop.update(5.0, 0.0, 0.02)
    assert loop.integral > 0.0
    assert loop.update(0.0, 3.0, 0.02) == 0.0
    assert loop.integral == 0.0
    # speed given but no usable dt: feedforward + P, integral held
    pi = control.ThrottleLoop(gain=24.9, kp=0.2, ki=1.0)
    for dt in (None, 0.0):
        out = pi.update(2.49, 2.0, dt)
        assert out == pytest.approx(0.1 + 0.2 * 0.49)
        assert pi.integral == 0.0
    with pytest.raises(ValueError):
        control.ThrottleLoop(gain=0.0, kp=0.0, ki=0.0)


def test_simad_1110_anti_windup_and_closed_loop_with_wrong_gain():
    """SIMAD-1110: no windup while saturated; a 20 % wrong gain settles."""
    # v_cmd / gain = 0.4 < limit, so the feedforward alone never saturates;
    # kp * e = 2.0 does.
    loop = control.ThrottleLoop(gain=24.9, kp=0.2, ki=0.5)
    for _ in range(50):
        assert loop.update(10.0, 0.0, 0.02) == 1.0
    assert abs(loop.integral) < 0.1
    out = loop.update(10.0, 11.0, 0.02)  # error reverses: e = -1
    assert out < 1.0
    # first-order plant, true gain 24.9 m/s per unit throttle, tau 0.3 s;
    # the loop is told a gain 20 % too high.
    true_gain, tau, dt = 24.9, 0.3, 0.02
    loop = control.ThrottleLoop(gain=true_gain * 1.2, kp=0.02, ki=0.1)
    speed = 0.0
    for _ in range(int(3.0 / dt)):
        u = loop.update(3.0, speed, dt)
        speed += dt / tau * (true_gain * u - speed)
    assert speed == pytest.approx(3.0, rel=0.01)


# 0.5236 rad: the sim echoes +0.1571 for a commanded +0.3, i.e. 0.3 x 0.5236.
# A fixture-derived test input, not a vehicle value (part 4 measures that).
MAX_STEER = 0.5236


def test_simad_1120_steering_to_normalized():
    """SIMAD-1120: plain ratio, clamped, sign kept; the echo maps back."""
    assert control.steering_to_normalized(0.2618, MAX_STEER) == pytest.approx(
        0.5, abs=1e-4
    )
    assert control.steering_to_normalized(9.0, MAX_STEER) == 1.0
    assert control.steering_to_normalized(-9.0, MAX_STEER) == -1.0
    with pytest.raises(ValueError):
        control.steering_to_normalized(0.1, 0.0)
    frames = [core.decode_frame(raw) for _, raw in _sim_events()]
    # The echo plateaus at the recorded `V1 Steering` commands (>= 97 frames
    # each) and ramps between them through single-frame values.
    _, _, bridge = _fixture()
    commanded = {
        round(abs(float(m["V1 Steering"])), 2)
        for m in bridge
        if "V1 Steering" in m
    }
    expected = {0.0} | {c for c in commanded} | {-c for c in commanded}
    echoes = [f.steering_echo for f in frames]
    plateaus = {
        round(control.steering_to_normalized(e, MAX_STEER), 2)
        for e in set(echoes)
        if echoes.count(e) >= 10
    }
    assert plateaus == expected
    assert len(plateaus) >= 3
    peak = max(
        abs(control.steering_to_normalized(e, MAX_STEER)) for e in echoes
    )
    assert peak == pytest.approx(0.3, abs=1e-3)
    moving = [f for f in frames if f.linear_velocity[0] > 0.5]
    positive = [f for f in moving if f.steering_echo > 0.1]
    assert positive
    assert all(f.angular_velocity[2] >= 0.0 for f in positive)


def test_simad_1130_reset_latch_rising_edge():
    """SIMAD-1130: one True per rising edge of the recorded reset level.

    The fixture held the level for 59 replies, so this does not show that
    one True alone resets the sim; that is verified live in part 7.
    """
    events = _read_records(FIXTURE)[1]
    levels = [
        (e["t"], e["data"]["V1 Reset"] == "True")
        for e in events
        if e["dir"] == "bridge"
    ]
    assert sum(1 for _, level in levels if level) == 59
    latch = control.ResetLatch()
    fired = [t for t, level in levels if latch.next(level)]
    assert len(fired) == 1
    assert latch.next(False) is False
    assert latch.next(True) is True
    assert latch.next(True) is False
    sim = [(t, core.decode_frame(e)) for t, e in _sim_events()]
    after = [f for t, f in sim if t > fired[0]]
    spawn = after[1]  # the sim acts within two frames
    assert spawn.encoder_angles == (0.0, 0.0)
    assert spawn.rear_axle[0] == pytest.approx(0.8, abs=0.05)
    assert spawn.rear_axle[1] == pytest.approx(3.16, abs=0.05)


# 1e-4: the telemetry prints 4 decimals and std_msgs carries float32, so the
# two paths differ by at most the float32 rounding of a value < 1e3.
DEVKIT_TOL = 1e-4


def _f32(values):
    return tuple(float(np.float32(v)) for v in values)


def _devkit_sample(raw):
    """Build a DevkitSample the way autodrive_bridge.py:320-342 parses it."""

    def vec(key):
        return np.fromstring(raw[key], dtype=float, sep=" ")

    angles = vec("V1 Encoder Angles")
    rate = float(raw["V1 LIDAR Scan Rate"])
    ranges = lidar.decode_lidar(raw[LIDAR_KEY])
    return core.DevkitSample(
        throttle=float(np.float32(float(raw["V1 Throttle"]))),
        steering=float(np.float32(float(raw["V1 Steering"]))),
        left_encoder=float(np.float32(angles[0])),
        right_encoder=float(np.float32(angles[1])),
        ips=_f32(vec("V1 Position")),
        imu_orientation=_f32(vec("V1 Orientation Quaternion")),
        imu_angular_velocity=_f32(vec("V1 Angular Velocity")),
        imu_linear_acceleration=_f32(vec("V1 Linear Acceleration")),
        linear_velocity=_f32(vec("V1 Linear Velocity")),
        ranges=[float(np.float32(r)) for r in ranges],
        scan_time=float(np.float32(1.0 / rate)),
        lap_count=int(float(raw["V1 Lap Count"])),
        lap_time=float(raw["V1 Lap Time"]),
        last_lap_time=float(raw["V1 Last Lap Time"]),
        best_lap_time=float(raw["V1 Best Lap Time"]),
        collisions=int(float(raw["V1 Collisions"])),
    )


def test_simad_1140_devkit_path_equals_socketio_path():
    """SIMAD-1140: frame_from_devkit agrees with decode_frame, ticks None."""
    _, sim, _ = _fixture()
    for raw in sim[1:]:
        want = core.decode_frame(raw)
        got = core.frame_from_devkit(_devkit_sample(raw))
        assert got.encoder_ticks is None
        assert got.encoder_angles == pytest.approx(
            want.encoder_angles, abs=DEVKIT_TOL
        )
        assert got.rear_axle == pytest.approx(want.rear_axle, abs=DEVKIT_TOL)
        assert got.orientation == pytest.approx(
            want.orientation, abs=DEVKIT_TOL
        )
        assert got.yaw == pytest.approx(want.yaw, abs=DEVKIT_TOL)
        assert got.linear_velocity == pytest.approx(
            want.linear_velocity, abs=DEVKIT_TOL
        )
        assert got.angular_velocity == pytest.approx(
            want.angular_velocity, abs=DEVKIT_TOL
        )
        assert got.linear_acceleration == pytest.approx(
            want.linear_acceleration, abs=DEVKIT_TOL
        )
        assert got.throttle_echo == pytest.approx(
            want.throttle_echo, abs=DEVKIT_TOL
        )
        assert got.steering_echo == pytest.approx(
            want.steering_echo, abs=DEVKIT_TOL
        )
        assert got.lidar_scan_rate == pytest.approx(
            want.lidar_scan_rate, abs=1e-3
        )
        assert np.allclose(got.ranges, want.ranges, atol=DEVKIT_TOL)
        assert (got.lap_count, got.collisions) == (
            want.lap_count,
            want.collisions,
        )
        assert got.lap_time == pytest.approx(want.lap_time, abs=DEVKIT_TOL)
        assert got.last_lap_time == want.last_lap_time
        assert got.best_lap_time == want.best_lap_time


def test_simad_1360_counters_carry_the_five_sim_fields():
    """SIMAD-1360: `core.counters(frame)` is the lap and collision block of a
    frame and nothing else; `Infinity` (no lap yet) stays `math.inf`.

    The fixture's frame 82 is the first collision (5.68 s into the run) and
    frame 0 is the spawn, so both ends of the recording are read from it."""
    _, sim, _ = _fixture()
    spawn = core.counters(core.decode_frame(sim[0]))
    assert (spawn.lap_count, spawn.collisions) == (0, 0)
    assert spawn.lap_time == pytest.approx(0.02)
    assert math.isinf(spawn.last_lap_time)
    assert math.isinf(spawn.best_lap_time)
    hit = core.counters(core.decode_frame(sim[82]))
    assert hit.collisions == 1
    assert hit.lap_time == pytest.approx(5.6838)
    made = core.decode_frame(sim[82])
    assert core.counters(made) == core.Counters(
        lap_count=made.lap_count,
        lap_time=made.lap_time,
        last_lap_time=made.last_lap_time,
        best_lap_time=made.best_lap_time,
        collisions=made.collisions,
    )


def _angles(left, right):
    """A stand-in frame: encoder_speed and encoders_reset read only this."""
    return SimpleNamespace(encoder_angles=(left, right))


def _decoded(path):
    return [(t, core.decode_frame(raw)) for t, raw in replay.load_frames(path)]


def test_simad_1500_encoder_speed_is_signed():
    """SIMAD-1500: a wheel turning backward gives a negative speed (the
    encoders carry the direction, WheelEncoder.cs integrates the signed
    rpm); the mean of mixed signs is signed; forward is unchanged."""
    base = _decoded(FIXTURE)[400][1]

    def speed(before, after, dt=0.02):
        prev = dataclasses.replace(base, encoder_angles=before)
        cur = dataclasses.replace(base, encoder_angles=after)
        return core.encoder_speed(prev, cur, WHEEL_RADIUS, dt)

    assert speed((10.0, 10.0), (9.9, 9.9)) == pytest.approx(
        -0.1 * WHEEL_RADIUS / 0.02, abs=1e-12
    )
    assert speed((10.0, 10.0), (10.01, 9.99)) == pytest.approx(0.0, abs=1e-12)
    assert speed((10.0, 10.0), (10.1, 10.1)) == pytest.approx(
        0.1 * WHEEL_RADIUS / 0.02, abs=1e-12
    )
    # reversing out of a reset
    assert speed((0.0, 0.0), (-0.05, -0.05)) < 0.0


# (id, prev, cur, expected): the source of each case is in its id.
RESET_CASES = [
    ("fixture-reset", (150.1354, 149.998), (0.0, 0.0), True),
    ("practice-smallest-drop", (12.5893, 12.5893), (0.0, 0.0), True),
    (
        "probe-reset-while-reversing",
        (13.2012, 13.2012),
        (-0.0295, -0.0295),
        True,
    ),
    (
        "corner-sweep-largest-landing",
        (210.5391, 210.382),
        (0.6087, 0.612),
        True,
    ),
    ("bounds-inclusive-positive", (5.5, 5.5), (1.5, 1.5), True),
    ("bounds-inclusive-negative", (2.5, 2.5), (-1.5, -1.5), True),
    ("rest-at-spawn", (0.0, 0.0), (0.0, 0.0), False),
    ("slow-reverse-through-origin", (0.05, 0.05), (-0.01, -0.01), False),
    ("teleop-worst-frame-through-origin", (0.6, 0.6), (-0.63, -0.63), False),
    (
        "probe-largest-reverse-frame",
        (18.4765, 18.4765),
        (18.0576, 18.0576),
        False,
    ),
    ("probe-hold-jitter", (-0.0295, -0.0295), (-0.036, -0.036), False),
    ("miss-i-too-little-travel", (3.9, 3.9), (0.0, 0.0), False),
    ("miss-ii-landing-outside-band", (13.2012, 13.2012), (1.6, 1.6), False),
    ("miss-iii-from-negative-angle", (-13.2, -13.2), (0.0, 0.0), False),
    ("one-wheel-only", (150.1, 149.9), (0.0, 149.9), False),
    ("negative-zero-is-in-band", (13.0, 13.0), (-0.0, -0.0), True),
]


@pytest.mark.parametrize(
    "prev,cur,expected",
    [pytest.param(p, c, e, id=i) for i, p, c, e in RESET_CASES],
)
def test_simad_1510_encoders_reset_hand_cases(prev, cur, expected):
    """SIMAD-1510: a reset is both encoders falling at least RESET_MIN_DROP
    into +-RESET_BAND of 0 in one frame; encoder_speed is None exactly then."""
    a, b = _angles(*prev), _angles(*cur)
    assert core.encoders_reset(a, b) is expected
    assert (core.encoder_speed(a, b, WHEEL_RADIUS, 0.02) is None) is expected


@pytest.mark.parametrize(
    "path,at",
    [(FIXTURE, 13.0358), (REVERSE, 11.0096)],
    ids=["porto", "reverse"],
)
def test_simad_1510_exactly_one_reset_in_each_recording(path, at):
    """SIMAD-1510: over every consecutive pair of a recording the rule is
    True once, on the reset frame, and encoder_speed is None exactly there."""
    frames = _decoded(path)
    hits = []
    for (_, prev), (t, cur) in zip(frames, frames[1:], strict=False):
        reset = core.encoders_reset(prev, cur)
        speed = core.encoder_speed(prev, cur, WHEEL_RADIUS, 0.02)
        assert (speed is None) is reset
        if reset:
            hits.append(t)
    assert hits == [pytest.approx(at, abs=1e-6)]


def test_simad_1520_forward_recording_is_frame_identical_to_the_old_rule():
    """SIMAD-1520: the porto fixture never reverses and its one fall is a
    reset, so the signed encoder_speed equals the old rule (any backward
    delta is None, else the mean) on every pair, under lap-time dt and under
    receipt dt (front end B's, the race path; the only place the reset
    predicate is load-bearing: the reset pair has no lap-time dt)."""
    frames = _decoded(FIXTURE)
    compared = 0
    for (t0, prev), (t1, cur) in zip(frames, frames[1:], strict=False):
        deltas = [
            c - p
            for p, c in zip(
                prev.encoder_angles, cur.encoder_angles, strict=True
            )
        ]
        for dt in (core.sim_dt(prev, cur), t1 - t0):
            old = (
                None
                if dt is None or not dt > 0.0 or any(d < 0.0 for d in deltas)
                else sum(deltas) / 2 * WHEEL_RADIUS / dt
            )
            new = core.encoder_speed(prev, cur, WHEEL_RADIUS, dt)
            assert new == old, (t1, dt)
            compared += 1
    assert compared == 2 * (len(frames) - 1)

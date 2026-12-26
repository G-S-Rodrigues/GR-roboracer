#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "python-socketio==4.2.0",
#   "python-engineio==3.13.0",
#   "gevent==26.9.0",
#   "gevent-websocket==0.10.1",
#   "pyyaml==6.0.3",
# ]
# ///
"""Identify the AutoDRIVE RoboRacer's vehicle model from a scripted drive.

Subcommands:

    record   serve the sim exactly as tools/autodrive_record.py does, but
             answer with the identification drive (`identify_schedule`) and
             write the frames without the camera and the lidar.
    analyse  turn that recording into `identified.yaml`.
    tyres    turn the corner sweep into `tyres.yaml` (grip and tyre curves).

Run `record` first, then start the sim at it (the sim connects once and never
retries, docs/agents/repo-gotchas.md 30):

    env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py \
        record --config config/autodrive/simulator.yaml --out rec.jsonl.gz

The pure parts import only the standard library so tier 1 can load this file
by path. Every analysis function takes time from `V1 Lap Time`, the sim's own
clock, never from arrival time (the message rate follows host load,
gotcha 31).
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

SCHEDULE_ID = "porto-identify-v1"
REPEATS = 3
RESET_PULSE = 0.5
REST = 1.5
TAIL = 1.0
# Throttles held on the straight. Step 1's live probe (2026-10-26, Porto,
# spawn (0.8, 3.16) heading -y) found >= 7.9 m of clear straight: 0.02 to
# 0.12 reach a steady speed (spread < 0.1 % over 0.5 s), 0.2 is still
# accelerating (2 %) and is recorded for the gain's linearity only.
THROTTLES = (0.02, 0.04, 0.08, 0.12, 0.2)
# The steering step runs at 0.04 only: at 0.08 the car hit the wall during
# the second half of the step (probe segment 8, collision at lap time 3.25).
STEER_THROTTLE = 0.04


@dataclass(frozen=True)
class Segment:
    duration: float
    throttle: float
    steering: float
    reset: bool
    name: str


def _pre() -> list[Segment]:
    return [
        Segment(RESET_PULSE, 0.0, 0.0, True, "reset"),
        Segment(REST, 0.0, 0.0, False, "rest"),
    ]


def _steer_at_rest() -> list[Segment]:
    return [
        Segment(1.0, 0.0, 1.0, False, "steer_rest"),
        Segment(1.0, 0.0, -1.0, False, "steer_rest"),
        Segment(1.0, 0.0, 0.0, False, "coast"),
    ]


def _straight(throttle: float) -> list[Segment]:
    return [
        Segment(1.5, throttle, 0.0, False, "throttle"),
        Segment(1.5, 0.0, 0.0, False, "coast"),
    ]


def _burst() -> list[Segment]:
    return [
        Segment(0.3, 1.0, 0.0, False, "burst"),
        Segment(1.5, 0.0, 0.0, False, "coast"),
    ]


def _steer_step() -> list[Segment]:
    return [
        Segment(0.8, STEER_THROTTLE, 0.0, False, "throttle"),
        Segment(0.6, STEER_THROTTLE, 0.3, False, "steer_step"),
        Segment(0.6, STEER_THROTTLE, -0.3, False, "steer_step"),
        Segment(0.5, 0.0, 0.0, False, "coast"),
    ]


# One entry per manoeuvre; each is preceded by a reset pulse and a rest.
MANOEUVRES = (
    [_steer_at_rest]
    + [lambda th=th: _straight(th) for th in THROTTLES]
    + [_burst, _steer_step]
)


def build_schedule(repeats: int, manoeuvres=MANOEUVRES) -> list[Segment]:
    segments: list[Segment] = []
    for _ in range(repeats):
        for manoeuvre in manoeuvres:
            segments += _pre() + manoeuvre()
    return segments


_SEGMENTS = build_schedule(REPEATS)
SCHEDULE_END = sum(seg.duration for seg in _SEGMENTS) + TAIL


def _command(throttle: float, steering: float, reset: bool) -> dict[str, str]:
    """Strings exactly as the devkit forms them: str(float) and str(bool)."""
    return {
        "V1 Throttle": str(float(throttle)),
        "V1 Steering": str(float(steering)),
        "V1 Reset": str(bool(reset)),
    }


def identify_schedule(t: float, segments=_SEGMENTS) -> dict[str, str]:
    """The command for `t` seconds after the first sim message."""
    end = 0.0
    for seg in segments:
        end += seg.duration
        if t < end:
            return _command(seg.throttle, seg.steering, seg.reset)
    return _command(0.0, 0.0, False)


# --- the lateral schedule (part 1L increment 1) -------------------------------
# Step-steer doublets on Porto's spawn straight: bring the wheels to v, settle
# the slip, steer +A then -A, centre, brake with locked wheels. The rungs are
# the corridor table of the plan (A, v, hold); each is heading-balanced (the
# second lobe is held s longer, s the slew time) and its planned path stays
# inside CORRIDOR_OFFSET_M (CHECK-2650). Step 2a's live probe ran all ten
# rungs twice with no collision (max |dx| 0.11-0.22 m).
LATERAL_SCHEDULE_ID = "porto-lateral-v1"
LATERAL_REPEATS = 3
# 0.52 m is free on the narrowest side of the spawn straight; slew and drift
# take the rest (Step 2a's measured offsets were 0.11-0.22 m).
CORRIDOR_OFFSET_M = 0.35
# The part-4 probe's clear straight (Porto spawn, heading -y).
STRAIGHT_CLEAR_M = 7.9
MAX_FINAL_HEADING_DEG = 3.0
STEER_SLEW = 3.2  # rad/s, the identified actuator slew
STEER_LIMIT = 0.5236  # rad, the steering command 1.0
WHEEL_SETPOINT_GAIN = 24.86  # wheel rad/s per throttle (F1)
DRIVE_A0, DRIVE_C = 5.38, 0.273  # full throttle: a = 5.38 - 0.273 v (F2)
BRAKE_A0 = 5.40  # throttle 0 locks the wheels: a = 5.40 + 0.273 v (F2)
# (steering fraction A, speed v, hold T of the first lobe)
LATERAL_RUNGS = (
    (0.3, 3.5, 0.170),
    (0.3, 4.0, 0.140),
    (0.3, 4.5, 0.115),
    (0.3, 4.8, 0.100),
    (0.4, 2.8, 0.165),
    (0.4, 3.2, 0.130),
    (0.4, 3.5, 0.110),
    (0.5, 2.4, 0.150),
    (0.5, 2.8, 0.115),
    (0.6, 2.4, 0.105),
)


def _drive_time(v: float) -> float:
    """Seconds of full throttle from rest to v: v' = 5.38 - 0.273 v."""
    return -math.log(1.0 - v * DRIVE_C / DRIVE_A0) / DRIVE_C


def lateral_rung(
    a: float, v: float, hold: float, balanced: bool = True
) -> list[Segment]:
    """One doublet. `balanced` holds the second lobe `s` longer, so the
    steering's net area, and with it the heading, returns to ~zero."""
    slew = a * STEER_LIMIT / STEER_SLEW
    throttle = v / WHEEL_SETPOINT_GAIN
    return [
        Segment(_drive_time(v), 1.0, 0.0, False, "accel"),
        Segment(0.3, throttle, 0.0, False, "settle"),
        Segment(hold, throttle, a, False, "lobe1"),
        Segment(
            hold + (slew if balanced else 0.0), throttle, -a, False, "lobe2"
        ),
        Segment(slew + 0.02, throttle, 0.0, False, "return"),
        Segment(1.7, 0.0, 0.0, False, "stop"),
    ]


LATERAL_MANOEUVRES = tuple(
    (lambda rung=rung: lateral_rung(*rung)) for rung in LATERAL_RUNGS
)
_LATERAL_SEGMENTS = build_schedule(LATERAL_REPEATS, LATERAL_MANOEUVRES)
LATERAL_END = sum(seg.duration for seg in _LATERAL_SEGMENTS) + TAIL


def lateral_schedule(t: float) -> dict[str, str]:
    """The lateral drive's command `t` seconds after the first sim message."""
    return identify_schedule(t, _LATERAL_SEGMENTS)


def planned_path(
    manoeuvre: list[Segment], v: float, wheelbase: float, dt: float = 0.001
) -> dict[str, float]:
    """A kinematic bicycle driven through `manoeuvre` (the segments of one
    rung, `lateral_rung`): full throttle follows the drive law to v, a
    throttle holds v, throttle 0 is the locked-wheel stop, and the steering
    slews at STEER_SLEW. An upper bound on the path below the limit and in
    understeer, not in oversteer. Returns the largest |y|, the final heading
    (deg), the distance travelled (m)."""
    x = y = psi = delta = speed = 0.0
    max_y = 0.0
    for seg in manoeuvre:
        for _ in range(int(round(seg.duration / dt))):
            if seg.throttle >= 1.0:
                speed = min(v, speed + (DRIVE_A0 - DRIVE_C * speed) * dt)
            elif seg.throttle > 0.0:
                speed = v
            else:
                speed = max(0.0, speed - (BRAKE_A0 + DRIVE_C * speed) * dt)
            target = seg.steering * STEER_LIMIT
            delta += max(-STEER_SLEW * dt, min(STEER_SLEW * dt, target - delta))
            psi += speed * math.tan(delta) / wheelbase * dt
            x += speed * math.cos(psi) * dt
            y += speed * math.sin(psi) * dt
            max_y = max(max_y, abs(y))
    return {
        "max_y": max_y,
        "heading_deg": math.degrees(psi),
        "distance": x,
    }


DROPPED_KEYS = ("V1 Front Camera Image", "V1 LIDAR Range Array")


def strip_frame(data: dict) -> dict:
    """The frame without the camera and the lidar; the input is untouched."""
    return {k: v for k, v in data.items() if k not in DROPPED_KEYS}


# --- analysis ---------------------------------------------------------------
# Time is `V1 Lap Time`, the sim's own clock. Thresholds below cite the step 1
# probe (2026-10-26, host load 4-15) and the part 1 fixture (load 20-30).

# A reset is lap time falling from beyond RESET_FROM to below RESET_TO.
RESET_FROM = 0.5
RESET_TO = 0.1
# Steady = varies by less than STEADY_REL over STEADY_WINDOW seconds of lap
# time. Probe: 0.02-0.12 throttle straights vary < 0.1 % over 0.5 s, the
# 0.3-command turn's yaw rate < 0.2 % over 0.3 s.
STEADY_REL = 0.01
STEADY_WINDOW = 0.5
# A speed below this is "at rest" (probe: rest |v| < 0.01 after the settle).
REST_SPEED = 0.01
# A run shorter than this is an edge, not a window (the throttle takes ~0.2 s
# to reach its speed).
MIN_RUN = 1.0
# A stop is measured from at least this speed (probe: 0.5 m/s at throttle 0.02).
MIN_BRAKE_SPEED = 0.4
# The sim clock is compared with the wall clock over segments this long.
CLOCK_FROM = 1.0
MIN_CLOCK_SPAN = 2.0
# A burst is full throttle from rest; its acceleration is read over this long.
FULL_THROTTLE = 0.99
BURST_WINDOW = 0.25
BRAKE_HIGH = 0.9
BRAKE_LOW = 0.1


@dataclass(frozen=True)
class Sample:
    """One sim frame. Position and velocity as the sim reports them: the pose
    is the rear axle, the velocity the body's, in the car frame."""

    lap_time: float
    throttle: float
    steering: float
    x: float
    y: float
    z: float
    yaw: float
    vx: float
    vy: float
    wz: float
    collisions: int
    cmd_steering: float | None = None
    wall: float = math.nan  # arrival time: only for the clock-ratio check
    # IMU linear acceleration in the car frame, gravity not included (its z
    # median is 0.001 m/s^2 over the committed recording), and the left and
    # right encoder angles, rad, accumulated (zeroed by a reset).
    ax: float = math.nan
    ay: float = math.nan
    wheel_angles: tuple[float, float] | None = None


@dataclass(frozen=True)
class Estimate:
    """A value, how many observations it rests on, and the relative spread
    (max - min over the mean) of the repeats that went into it."""

    value: float
    n: int
    spread: float = 0.0


@dataclass(frozen=True)
class SteeringEstimate:
    limit: Estimate
    slew: Estimate
    sign: int


@dataclass(frozen=True)
class YawEstimate:
    wheelbase: Estimate
    rise_time: Estimate | None


@dataclass(frozen=True)
class PointCheck:
    pose_lateral_speed: float
    velocity_lever: float
    n: int


def _floats(text: str) -> list[float]:
    return [float(part) for part in text.split()]


def parse_frame(
    data: dict[str, str],
    cmd_steering: float | None = None,
    wall: float = math.nan,
) -> Sample:
    x, y, z = _floats(data["V1 Position"])
    vx, vy, _ = _floats(data["V1 Linear Velocity"])
    ax = ay = math.nan
    if "V1 Linear Acceleration" in data:
        ax, ay, _ = _floats(data["V1 Linear Acceleration"])
    angles = None
    if "V1 Encoder Angles" in data:
        left, right = _floats(data["V1 Encoder Angles"])
        angles = (left, right)
    return Sample(
        lap_time=float(data["V1 Lap Time"]),
        throttle=float(data["V1 Throttle"]),
        steering=float(data["V1 Steering"]),
        x=x,
        y=y,
        z=z,
        yaw=_floats(data["V1 Orientation Euler Angles"])[2],
        vx=vx,
        vy=vy,
        wz=_floats(data["V1 Angular Velocity"])[2],
        collisions=int(float(data["V1 Collisions"])),
        cmd_steering=cmd_steering,
        wall=wall,
        ax=ax,
        ay=ay,
        wheel_angles=angles,
    )


def wheel_speed(prev: Sample, cur: Sample, wheel_radius: float) -> float | None:
    """Mean wheel speed from the encoder angle deltas, m/s, over the lap-time
    delta (gotcha 35: the sim's clock, never the arrival time).

    None when either frame has no angles, when the lap-time delta is not
    positive (a lap-line reset) or when either wheel's angle went backwards
    (the encoders zero on a reset). A forward-only copy: it agrees with
    `roboracer_sim_autodrive.core.encoder_speed` on every pair of the porto
    fixture and the identification recordings, none of which reverses
    (CHECK-2605 holds them equal on the porto fixture); aligning it is a later
    identification regeneration. This file is a uv script with no overlay.
    """
    if prev.wheel_angles is None or cur.wheel_angles is None:
        return None
    dt = cur.lap_time - prev.lap_time
    if not dt > 0.0:
        return None
    deltas = [
        c - p for p, c in zip(prev.wheel_angles, cur.wheel_angles, strict=True)
    ]
    if any(d < 0.0 for d in deltas):
        return None
    return sum(deltas) / len(deltas) * wheel_radius / dt


def slip_ratio(wheel: float, body: float) -> float:
    """(w - v) / max(w, v): +1 is full spin, -1 locked wheels, 0 when both
    speeds are below REST_SPEED."""
    top = max(wheel, body)
    if max(abs(wheel), abs(body)) < REST_SPEED:
        return 0.0
    return (wheel - body) / top


@dataclass(frozen=True)
class SensorChecks:
    """Median IMU / kinematics ratios and the frames each rests on."""

    ax_ratio: float
    ax_n: int
    ay_ratio: float
    ay_n: int


# F5 (plan, 2026-11-08, committed recording): the IMU a_x is the body's
# acceleration, median ratio to dv_x/dt 1.0012 (n 2199); the IMU a_y is v_x w_z
# in turns, 1.0027 (n 623). Only frames where the kinematic value is well
# above the IMU's noise are used, and a central difference over a gap longer
# than MAX_DIFF_GAP (the frame rate follows host load, gotcha 31) is not.
AX_MIN = 0.5
AY_MIN = 0.2
MAX_DIFF_GAP = 0.2


def sensor_checks(segs: list[list[Sample]]) -> SensorChecks:
    """Median of IMU a_x over the central-difference dv_x/dt, and of IMU a_y
    over v_x w_z, per frame. Both are 1 when the IMU is the body's
    acceleration without gravity."""
    ax_ratios: list[float] = []
    ay_ratios: list[float] = []
    for seg in segs:
        for a, b, c in zip(seg, seg[1:], seg[2:], strict=False):
            span = c.lap_time - a.lap_time
            if math.isnan(b.ax) or math.isnan(b.ay):
                continue
            if 0.0 < span < MAX_DIFF_GAP:
                dv = (c.vx - a.vx) / span
                if abs(dv) > AX_MIN:
                    ax_ratios.append(b.ax / dv)
            lateral = b.vx * b.wz
            if abs(lateral) > AY_MIN:
                ay_ratios.append(b.ay / lateral)
    return SensorChecks(
        statistics.median(ax_ratios) if ax_ratios else math.nan,
        len(ax_ratios),
        statistics.median(ay_ratios) if ay_ratios else math.nan,
        len(ay_ratios),
    )


def samples_from_events(events: list[dict]) -> list[Sample]:
    """Sim frames of a recording, each with the steering command the sim had
    been sent when it produced the frame (None before the first reply)."""
    samples: list[Sample] = []
    command: float | None = None
    for event in events:
        if event["dir"] == "bridge":
            command = float(event["data"]["V1 Steering"])
        elif event["dir"] == "sim":
            samples.append(parse_frame(event["data"], command, event["t"]))
    return samples


SWEEP_CHANNELS = ("imu", "enc", "truth", "track", "counters", "drive")


@dataclass(frozen=True)
class SweepSamples:
    samples: list[Sample]
    dropped: int  # frames (stamps) with no counters message
    meta: dict  # the channels header's `meta`


def parse_sweep(path: Path) -> SweepSamples:
    """Sim frames of a corner-sweep `channels.jsonl.gz` (tests/autodrive/
    _porto_drive.py), one `Sample` per counters message. A frame is one
    `header.stamp`: the IMU, encoder, truth and track messages with the same
    stamp are joined to the counters message that carries it, and its
    `lap_time` is the sim's clock (there is no /clock under AutoDRIVE). The
    steering is the nearest preceding `/drive` command (the closed loop does
    not record the actual angle); position and yaw are not recorded. A stamp
    with no counters message is dropped and counted. A stream with no
    message at all raises, naming it."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle if line.strip()]
    meta = lines[0].get("meta", {}) if lines and "meta" in lines[0] else {}
    by_stream: dict[str, list[dict]] = {name: [] for name in SWEEP_CHANNELS}
    for line in lines:
        if "stream" in line and line["stream"] in by_stream:
            by_stream[line["stream"]].append(line)
    for name in SWEEP_CHANNELS:
        if not by_stream[name]:
            raise ValueError(f"{path}: channel {name!r} has no messages")
    keyed = {
        name: {row["t"]: row for row in by_stream[name]}
        for name in ("imu", "enc", "truth", "track")
    }
    drive = sorted(by_stream["drive"], key=lambda row: row["t"])
    drive_t = [row["t"] for row in drive]
    counters = {row["t"] for row in by_stream["counters"]}
    # a stamp seen by any channel but not by the counters: one dropped frame
    stray = {t for name in keyed for t in keyed[name] if t not in counters}
    dropped = len(stray)
    samples: list[Sample] = []
    for row in by_stream["counters"]:
        t = row["t"]
        imu = keyed["imu"].get(t)
        enc = keyed["enc"].get(t)
        truth = keyed["truth"].get(t)
        i = bisect.bisect_right(drive_t, t) - 1
        steer = drive[i]["steer"] if i >= 0 else None
        samples.append(
            Sample(
                lap_time=row["lap_time"],
                throttle=math.nan,
                steering=steer if steer is not None else math.nan,
                x=math.nan,
                y=math.nan,
                z=math.nan,
                yaw=math.nan,
                vx=truth["vx"] if truth else math.nan,
                vy=truth["vy"] if truth else math.nan,
                wz=imu["wz"] if imu else math.nan,
                collisions=int(row["collisions"]),
                cmd_steering=steer,
                wall=t,
                ax=imu["ax"] if imu else math.nan,
                ay=imu["ay"] if imu else math.nan,
                wheel_angles=(enc["left"], enc["right"]) if enc else None,
            )
        )
    return SweepSamples(samples=samples, dropped=dropped, meta=meta)


def segments(samples: list[Sample]) -> list[list[Sample]]:
    """Runs of frames with one clock and one collision count.

    A segment ends at a reset (lap time falls from beyond RESET_FROM to below
    RESET_TO) and where the collision count rises (the car is teleported to a
    checkpoint and restarts from rest). Within a segment lap time never goes
    back: the reset pulse jitters it downward 27 times, and those frames are
    dropped.
    """
    out: list[list[Sample]] = []
    current: list[Sample] = []
    for sample in samples:
        if current:
            last = current[-1]
            reset = last.lap_time > RESET_FROM and sample.lap_time < RESET_TO
            hit = sample.collisions != last.collisions
            if reset or hit:
                out.append(current)
                current = []
            elif sample.lap_time < last.lap_time:
                continue
        current.append(sample)
    if current:
        out.append(current)
    return out


def _estimate(values: list[float], groups: list[list[float]]) -> Estimate:
    """The mean of `values`, with the widest relative spread over `groups`
    (values of the same condition in different repeats)."""
    spread = 0.0
    for group in groups:
        mean = statistics.fmean(group)
        if len(group) > 1 and mean:
            spread = max(spread, (max(group) - min(group)) / abs(mean))
    return Estimate(statistics.fmean(values), len(values), spread)


def _runs(seg: list[Sample], same) -> list[list[Sample]]:
    """Maximal runs of consecutive frames for which `same(frame)` is equal."""
    runs: list[list[Sample]] = []
    for sample in seg:
        if runs and same(runs[-1][-1]) == same(sample):
            runs[-1].append(sample)
        else:
            runs.append([sample])
    return runs


def _tail(run: list[Sample], seconds: float) -> list[Sample]:
    return [s for s in run if s.lap_time >= run[-1].lap_time - seconds]


def steady_windows(segs: list[list[Sample]]) -> list[tuple[float, float]]:
    """(throttle, mean speed) of every steady window: the last STEADY_WINDOW
    seconds of a run at one throttle with the reported steering at zero (a
    steady turn is 0.7 % slower), kept when the speed varies by less than
    STEADY_REL."""
    points: list[tuple[float, float]] = []
    for seg in segs:
        for run in _runs(seg, lambda s: (s.throttle, s.steering == 0.0)):
            first = run[0]
            if first.throttle <= 0.0 or first.steering != 0.0:
                continue
            if run[-1].lap_time - first.lap_time < MIN_RUN:
                continue
            window = _tail(run, STEADY_WINDOW)
            speeds = [s.vx for s in window]
            mean = statistics.fmean(speeds)
            if mean <= 0 or (max(speeds) - min(speeds)) / mean >= STEADY_REL:
                continue
            points.append((first.throttle, mean))
    return points


def throttle_gain(segs: list[list[Sample]]) -> Estimate:
    """Speed per unit throttle: the least-squares slope through the origin of
    the steady windows' speed on throttle; `spread` is the widest relative
    spread of one throttle's gain over its repeats."""
    points = steady_windows(segs)
    if not points:
        return Estimate(math.nan, 0)
    value = sum(t * v for t, v in points) / sum(t * t for t, _ in points)
    by_throttle: dict[float, list[float]] = {}
    for throttle, speed in points:
        by_throttle.setdefault(throttle, []).append(speed / throttle)
    spread = _estimate([value], list(by_throttle.values())).spread
    return Estimate(value, len(points), spread)


def _crossing(frames: list[Sample], level: float) -> float | None:
    """Lap time at which speed first falls through `level`."""
    for a, b in zip(frames, frames[1:], strict=False):
        if a.vx >= level > b.vx:
            return a.lap_time + (a.vx - level) / (a.vx - b.vx) * (
                b.lap_time - a.lap_time
            )
    return None


def brake_events(segs: list[list[Sample]]) -> list[tuple[float, float]]:
    """(speed left throttle at, mean deceleration between the 90 % and 10 %
    crossings of it) for every throttle-to-zero that coasts to a stop."""
    events: list[tuple[float, float]] = []
    for seg in segs:
        for i in range(1, len(seg)):
            if not (seg[i - 1].throttle > 0.0 and seg[i].throttle == 0.0):
                continue
            v0 = seg[i - 1].vx
            if v0 < MIN_BRAKE_SPEED:
                continue
            frames = [seg[i - 1]]
            for sample in seg[i:]:
                if sample.throttle > 0.0:
                    break
                frames.append(sample)
            high = _crossing(frames, BRAKE_HIGH * v0)
            low = _crossing(frames, BRAKE_LOW * v0)
            if high is None or low is None or low <= high:
                continue
            events.append((v0, (BRAKE_HIGH - BRAKE_LOW) * v0 / (low - high)))
    return events


def braking(segs: list[list[Sample]]) -> Estimate:
    """Mean of the brake events' decelerations. It is not constant (about 5.6
    then 9 m/s^2 within one stop) and depends on the speed: `spread` is
    therefore 0 here and the repeat spread is taken in `analyse`."""
    rates = [rate for _, rate in brake_events(segs)]
    if not rates:
        return Estimate(math.nan, 0)
    return Estimate(statistics.fmean(rates), len(rates))


def burst_acceleration(segs: list[list[Sample]]) -> Estimate:
    """Mean acceleration over the first BURST_WINDOW seconds of every
    full-throttle run that starts from rest (the machine's, as the sim lets
    the car use it)."""
    rates: list[float] = []
    for seg in segs:
        for i in range(1, len(seg)):
            if not (
                seg[i].throttle >= FULL_THROTTLE
                and seg[i - 1].throttle < FULL_THROTTLE
                and abs(seg[i - 1].vx) < MIN_BRAKE_SPEED
            ):
                continue
            window = []
            for sample in seg[i:]:
                if sample.throttle < FULL_THROTTLE:
                    break
                if sample.lap_time - seg[i].lap_time > BURST_WINDOW:
                    break
                window.append(sample)
            span = window[-1].lap_time - window[0].lap_time
            if span >= 0.8 * BURST_WINDOW:
                rates.append((window[-1].vx - window[0].vx) / span)
    if not rates:
        return Estimate(math.nan, 0)
    return Estimate(statistics.fmean(rates), len(rates))


def _slew_rates(seg: list[Sample]) -> list[float]:
    """Rates inside ramps of the reported steering: pairs with the same
    direction of change on both sides, so neither the first nor the last pair
    of a ramp (partial frames) and not the snap to zero."""
    pairs = []
    for a, b in zip(seg, seg[1:], strict=False):
        dt = b.lap_time - a.lap_time
        pairs.append((b.steering - a.steering) / dt if dt > 0 else 0.0)
    rates = []
    for before, here, after in zip(pairs, pairs[1:], pairs[2:], strict=False):
        if here and before * here > 0 and after * here > 0:
            rates.append(abs(here))
    return rates


def _turn_sign(seg: list[Sample]) -> float:
    """Sum of steering x the turning direction of the pose track."""
    total = 0.0
    for a, b, c in zip(seg, seg[1:], seg[2:], strict=False):
        d1 = (b.x - a.x, b.y - a.y)
        d2 = (c.x - b.x, c.y - b.y)
        if math.hypot(*d1) < 1e-3 or math.hypot(*d2) < 1e-3:
            continue
        total += b.steering * (d1[0] * d2[1] - d1[1] * d2[0])
    return total


def steering(segs: list[list[Sample]]) -> SteeringEstimate:
    """Steering limit, slew rate and sign.

    The limit is reported / command at the end of every held command of at
    least STEADY_WINDOW seconds; the slew the median ramp rate; the sign +1
    when a positive angle turns the pose track counter-clockwise (z up).
    """
    ratios: list[float] = []
    rates: list[float] = []
    sign_sum = 0.0
    for seg in segs:
        rates += _slew_rates(seg)
        sign_sum += _turn_sign(seg)
        for run in _runs(seg, lambda s: s.cmd_steering):
            cmd = run[0].cmd_steering
            if not cmd or run[-1].lap_time - run[0].lap_time < STEADY_WINDOW:
                continue
            window = _tail(run, 0.2)
            reported = statistics.fmean(s.steering for s in window)
            ratios.append(reported / cmd)
    limit = _estimate(ratios, [ratios]) if ratios else Estimate(math.nan, 0)
    slew = (
        Estimate(statistics.median(rates), len(rates))
        if rates
        else Estimate(math.nan, 0)
    )
    return SteeringEstimate(limit, slew, 1 if sign_sum >= 0 else -1)


# A steady turn: the angle held and the yaw rate settled, moving.
TURN_MIN_ANGLE = 0.05
TURN_MIN_SPEED = 0.3
TURN_MIN_RATE = 0.1
# Frames an angle must stay put to be the step's plateau, not a ramp value.
MIN_HELD = 3


def _steady_turns(seg: list[Sample]) -> list[Sample]:
    frames = []
    for a, b in zip(seg, seg[1:], strict=False):
        if (
            abs(b.steering) > TURN_MIN_ANGLE
            and b.steering == a.steering
            and b.vx > TURN_MIN_SPEED
            and abs(b.wz) > TURN_MIN_RATE
            and abs(b.wz - a.wz) < 0.02 * abs(b.wz)
        ):
            frames.append(b)
    return frames


def _rise_time(seg: list[Sample]) -> list[float]:
    """10-90 % rise time of the yaw rate after the angle leaves zero, to the
    plateau of the first angle held (the step, not a later reversal)."""
    times = []
    i = 0
    while i < len(seg) - 1:
        if abs(seg[i].steering) < 1e-6 and abs(seg[i + 1].steering) > 1e-6:
            start = seg[i].lap_time
            run = [s for s in seg[i + 1 :] if s.lap_time - start < 1.0]
            # The plateau is the first angle the drive holds (the step), not
            # the last one in the window (the reversal that follows it).
            first = next(
                (
                    r
                    for r in _runs(run, lambda s: s.steering)
                    if len(r) >= MIN_HELD
                    and abs(r[0].steering) > TURN_MIN_ANGLE
                ),
                None,
            )
            held = first or []
            steady = _steady_turns(held)
            if steady:
                plateau = statistics.fmean(s.wz for s in steady)
                low = _first_through(run, 0.1 * plateau)
                high = _first_through(run, 0.9 * plateau)
                if low is not None and high is not None and high > low:
                    times.append(high - low)
        i += 1
    return times


def _first_through(frames: list[Sample], level: float) -> float | None:
    for a, b in zip(frames, frames[1:], strict=False):
        if (a.wz - level) * (b.wz - level) <= 0 and a.wz != b.wz:
            return a.lap_time + (level - a.wz) / (b.wz - a.wz) * (
                b.lap_time - a.lap_time
            )
    return None


def yaw_response(segs: list[list[Sample]]) -> YawEstimate:
    """Effective wheelbase v tan(delta) / omega over steady-turn frames, and
    the 10-90 % rise time of the yaw rate."""
    ratios = [
        s.vx * math.tan(s.steering) / s.wz
        for seg in segs
        for s in _steady_turns(seg)
    ]
    rises = [t for seg in segs for t in _rise_time(seg)]
    wheelbase = (
        Estimate(statistics.median(ratios), len(ratios))
        if ratios
        else Estimate(math.nan, 0)
    )
    rise = Estimate(statistics.median(rises), len(rises)) if rises else None
    return YawEstimate(wheelbase, rise)


def rest_height(segs: list[list[Sample]], com_z: float) -> Estimate:
    """CoG height: the median z of the car at rest, plus the COM's height
    above the rear axle (`com_z`, from the guide, not measurable here)."""
    heights = [
        s.z
        for seg in segs
        for s in seg
        if s.throttle == 0.0
        and abs(s.vx) < REST_SPEED
        and abs(s.wz) < REST_SPEED
    ]
    if not heights:
        return Estimate(math.nan, 0)
    return Estimate(statistics.median(heights) + com_z, len(heights))


def reference_points(segs: list[list[Sample]]) -> PointCheck:
    """Which point each field belongs to, in steady turns.

    `pose_lateral_speed`: sideways speed of the pose point in the body frame,
    from the pose track (0 for the rear axle). `velocity_lever`: vy / omega of
    the reported velocity, the distance from the rear axle to the point whose
    velocity it is (the CoG).
    """
    lateral: list[float] = []
    lever: list[float] = []
    for seg in segs:
        steady = {id(s) for s in _steady_turns(seg)}
        for a, b, c in zip(seg, seg[1:], seg[2:], strict=False):
            if id(b) not in steady or c.lap_time <= a.lap_time:
                continue
            dt = c.lap_time - a.lap_time
            dx, dy = (c.x - a.x) / dt, (c.y - a.y) / dt
            lateral.append(-math.sin(b.yaw) * dx + math.cos(b.yaw) * dy)
            lever.append(b.vy / b.wz)
    if not lateral:
        return PointCheck(math.nan, math.nan, 0)
    return PointCheck(
        statistics.median(lateral), statistics.median(lever), len(lateral)
    )


# --- lateral windows and radius bins (part 1L increment 1) --------------------
# A window is the frames of one steering lobe within WINDOW_BAND of its plateau.
# Constants cite Step 2a's probe (2026-11-10, 10 rungs x 2, load 1-2).
WINDOW_BAND = 0.9
MIN_WINDOW_FRAMES = 5
# Slip beyond this is longitudinal slip in the window, not a lateral limit.
MAX_WINDOW_SLIP = 0.05
# Linear-range a_y / a_kin was 0.94 (MAD 0.015, six rungs; P3): 0.94 - 3 MAD.
SATURATION_RATIO = 0.895
# The linear-range w_z ratio was 0.91-0.93 (P3): above 1.05 is over the
# kinematic rate, which an understeering car cannot be.
OVERSTEER_WZ_RATIO = 1.05
# Saturated rungs' w_z and a_y ratios differed by at most 0.15 (P1).
INCONSISTENT_GAP = 0.2
# a_y lags the steering (the lobes last 0.1-0.17 s): a window whose median is
# below the linear line but whose last third has reached it was still rising,
# not saturated (P1: A 0.3 at 4.0 m/s, max 7.9 against a_kin 8.0).


@dataclass(frozen=True)
class LateralWindow:
    rung: int
    repeat: int
    speed: float  # median wheel speed, m/s
    steering: float  # median |actual steering|, rad
    a_kin: float  # v^2 tan(d) / L, median over the frames
    r_kin: float  # L / tan(d), median
    ay: float  # IMU |a_y| window median
    ay_ratio: float  # ay / a_kin
    wz_ratio: float  # median |w_z| / (v tan(d) / L)
    radius: float  # median path radius v / |w_z|
    sideslip: float  # max |v_y / v_x|
    slip: float  # median slip ratio
    n: int
    rising: bool  # a_y reached the linear line by the end of the window
    label: str  # linear | saturated | oversteer | inconsistent


def _lobes(seg: list[Sample]) -> list[list[tuple[Sample, Sample]]]:
    """Runs of (previous, current) frame pairs with one steering sign and
    |steering| above TURN_MIN_ANGLE."""
    lobes: list[list[tuple[Sample, Sample]]] = []
    current: list[tuple[Sample, Sample]] = []
    sign = 0.0
    for prev, cur in zip(seg, seg[1:], strict=False):
        s = math.copysign(1.0, cur.steering)
        if abs(cur.steering) > TURN_MIN_ANGLE and (not current or s == sign):
            current.append((prev, cur))
            sign = s
        elif current:
            lobes.append(current)
            current = []
    if current:
        lobes.append(current)
    return lobes


def _window_label(ay_ratio: float, wz_ratio: float, rising: bool) -> str:
    if ay_ratio >= SATURATION_RATIO:
        return "linear"
    if wz_ratio > OVERSTEER_WZ_RATIO:
        return "oversteer"
    if rising:
        return "linear"  # understeer gradient: a_y has not settled
    if abs(ay_ratio - wz_ratio) > INCONSISTENT_GAP:
        return "inconsistent"
    return "saturated"


def lateral_windows(
    segs: list[list[Sample]],
    wheelbase: float,
    wheel_radius: float,
    rungs: int,
) -> list[LateralWindow]:
    """One window per steering lobe, in segment order. Segment i is rung
    i % rungs of repeat i // rungs (the layout `_by_repeat` assumes). Speed
    is the wheel speed, slip the wheel against the body; a window of fewer
    than MIN_WINDOW_FRAMES frames, or with |slip| >= MAX_WINDOW_SLIP, is not
    used. The sensors are read as F5 found them: a_y is the body's, so
    |a_y| / a_kin is 1 in the linear range (0.94 measured)."""
    out: list[LateralWindow] = []
    for index, seg in enumerate(segs):
        for lobe in _lobes(seg):
            peak = max(abs(cur.steering) for _, cur in lobe)
            frames = []
            for prev, cur in lobe:
                w = wheel_speed(prev, cur, wheel_radius)
                if w is None or abs(cur.steering) < WINDOW_BAND * peak:
                    continue
                frames.append((cur, w))
            if len(frames) < MIN_WINDOW_FRAMES:
                continue
            tans = [math.tan(abs(c.steering)) for c, _ in frames]
            a_kin = [
                w * w * t / wheelbase
                for (_, w), t in zip(frames, tans, strict=True)
            ]
            r_kin = [wheelbase / t for t in tans]
            wz_kin = [
                w * t / wheelbase
                for (_, w), t in zip(frames, tans, strict=True)
            ]
            slip = statistics.median(slip_ratio(w, c.vx) for c, w in frames)
            if abs(slip) >= MAX_WINDOW_SLIP:
                continue
            ay_values = [abs(c.ay) for c, _ in frames]
            third = max(1, len(ay_values) // 3)
            last = statistics.median(ay_values[-third:])
            ay = statistics.median(ay_values)
            a_kin_m = statistics.median(a_kin)
            wz_ratio = statistics.median(
                abs(c.wz) / k for (c, _), k in zip(frames, wz_kin, strict=True)
            )
            ay_ratio = ay / a_kin_m
            rising = last / a_kin_m >= SATURATION_RATIO
            speeds = [w for _, w in frames]
            out.append(
                LateralWindow(
                    rung=index % rungs,
                    repeat=index // rungs,
                    speed=statistics.median(speeds),
                    steering=statistics.median(
                        abs(c.steering) for c, _ in frames
                    ),
                    a_kin=a_kin_m,
                    r_kin=statistics.median(r_kin),
                    ay=ay,
                    ay_ratio=ay_ratio,
                    wz_ratio=wz_ratio,
                    radius=statistics.median(
                        w / abs(c.wz) for c, w in frames if abs(c.wz) > 1e-9
                    ),
                    sideslip=max(abs(c.vy / c.vx) for c, _ in frames if c.vx),
                    slip=slip,
                    n=len(frames),
                    rising=rising,
                    label=_window_label(ay_ratio, wz_ratio, rising),
                )
            )
    return out


@dataclass(frozen=True)
class SpeedCell:
    speed: float  # median wheel speed of the cell's windows, m/s
    plateau: float  # median a_y of its saturated windows
    n: int
    spread: float  # (max - min) / mean over repeats


@dataclass(frozen=True)
class RadiusBin:
    radius: float  # the bin's centre, m
    n: int  # windows in the bin
    peak: Estimate | None  # per-repeat peaks: value, repeats, spread
    bound: str  # exact | lower
    post_cliff: Estimate | None  # saturated windows' median a_y
    cells: tuple[SpeedCell, ...]
    speed_dependent: bool


def _bin_index(radius: float, centres: tuple[float, ...]) -> int:
    """Edges at the geometric means of neighbouring centres, open at both
    ends."""
    for i, (a, b) in enumerate(zip(centres, centres[1:], strict=False)):
        if radius < math.sqrt(a * b):
            return i
    return len(centres) - 1


def _peak(windows: list[LateralWindow]) -> tuple[float | None, bool]:
    """(peak a_y, exact): the larger of the highest linear window and the
    onset window (the lowest-demand saturated one). Exact iff saturation was
    seen and the onset window is the peak; otherwise a lower bound."""
    linear = [w.ay for w in windows if w.label == "linear"]
    saturated = [w for w in windows if w.label == "saturated"]
    if not linear and not saturated:
        return None, False
    if not saturated:
        return max(linear), False
    onset = min(saturated, key=lambda w: w.a_kin).ay
    top = max([*linear, onset])
    return top, onset >= top


def lateral_by_radius(
    windows: list[LateralWindow], centres: tuple[float, ...]
) -> list[RadiusBin]:
    """Windows binned by measured path radius, one `RadiusBin` per centre.
    `peak` is the median over repeats of each repeat's `_peak`; the bin is
    `exact` iff every repeat's peak is exact. `speed_dependent` is set when
    two speed cells' plateaus differ by more than the larger spread."""
    grouped: list[list[LateralWindow]] = [[] for _ in centres]
    for w in windows:
        grouped[_bin_index(w.radius, centres)].append(w)
    bins = []
    for centre, members in zip(centres, grouped, strict=True):
        repeats = sorted({w.repeat for w in members})
        peaks, exact = [], []
        for repeat in repeats:
            value, ok = _peak([w for w in members if w.repeat == repeat])
            if value is not None:
                peaks.append(value)
                exact.append(ok)
        peak = None
        if peaks:
            peak = Estimate(
                statistics.median(peaks),
                len(peaks),
                _spread(peaks) or 0.0,
            )
        saturated = [w for w in members if w.label == "saturated"]
        post = None
        if saturated:
            values = [w.ay for w in saturated]
            post = Estimate(
                statistics.median(values), len(values), _spread(values) or 0.0
            )
        by_speed: dict[float, list[LateralWindow]] = {}
        for w in saturated:
            by_speed.setdefault(round(w.speed, 1), []).append(w)
        cells = []
        for speed in sorted(by_speed):
            ws = by_speed[speed]
            plateaus = [
                statistics.median(x.ay for x in ws if x.repeat == r)
                for r in sorted({x.repeat for x in ws})
            ]
            cells.append(
                SpeedCell(
                    speed=statistics.median(w.speed for w in ws),
                    plateau=statistics.median(plateaus),
                    n=len(ws),
                    spread=_spread(plateaus) or 0.0,
                )
            )
        dependent = any(
            abs(a.plateau - b.plateau)
            > max(a.spread, b.spread) * (a.plateau + b.plateau) / 2.0
            for i, a in enumerate(cells)
            for b in cells[i + 1 :]
        )
        bins.append(
            RadiusBin(
                radius=centre,
                n=len(members),
                peak=peak,
                bound="exact" if peaks and all(exact) else "lower",
                post_cliff=post,
                cells=tuple(cells),
                speed_dependent=dependent,
            )
        )
    return bins


# -- the two limits files (plan "The two files") ----------------------------

LIMITS_GRID = (*(float(v) for v in range(23)), 22.88)  # existing grid + top
DRIVE_SLIDING = (5.38, 0.273)  # a_x = c - k v, F2/F4: full throttle spins
BRAKE_SLIDING = (5.40, 0.273)  # a_x = c + k v, F2: throttle 0 locks
DRIVE_PEAK = (8.15, 0.273)  # F3: slip 0.15
SLIDING_RANGE = 18.6  # full throttle still slides (slip >= 0.25), F1
PEAK_RANGE = 21.1  # the peak needs slip 0.15
TOP_SPEED_PREDICTED = 22.4
TPH_MAX = 50.0
ROOT_SCAN = 4000
A_X_ASSUMPTION = (
    "offline 2026-11-08 (plan F2-F4); refitted by committed code in increment 2"
)


@dataclass(frozen=True)
class GgvRow:
    v: float
    ay: float
    extrapolated: bool
    multiple_roots: bool


def _f_of_radius(table, radius: float) -> tuple[float, bool]:
    """Linear interpolation by radius, clamped to the end rows."""
    if radius <= table[0][0]:
        return table[0][1], radius < table[0][0]
    if radius >= table[-1][0]:
        return table[-1][1], radius > table[-1][0]
    for (r0, f0), (r1, f1) in zip(table, table[1:], strict=False):
        if r0 <= radius <= r1:
            return f0 + (f1 - f0) * (radius - r0) / (r1 - r0), False
    raise AssertionError(radius)


def ggv_from_radius(table, v_grid) -> list[GgvRow]:
    """a_y*(v): the smallest root of a = f(v^2 / a), f the radius-keyed
    limit `table` of (radius, a_y) sorted by radius. A sign scan of
    a - f(v^2 / a) over (0, max f], then bisection of the first bracket;
    more than one upward crossing flags `multiple_roots`. `extrapolated`
    where v^2 / a is outside the measured radii (v = 0 reads the smallest
    radius's row and is not flagged)."""
    table = sorted(table)
    top = max(f for _, f in table)
    rows = []
    for v in v_grid:
        if v <= 0.0:
            rows.append(GgvRow(v, table[0][1], False, False))
            continue

        def gap(a: float, v=v) -> float:
            return a - _f_of_radius(table, v * v / a)[0]

        grid = [top * (i + 1) / ROOT_SCAN for i in range(ROOT_SCAN)]
        brackets = [
            (lo, hi)
            for lo, hi in zip([0.0, *grid], grid, strict=False)
            if (gap(lo) < 0.0 if lo > 0.0 else True) and gap(hi) >= 0.0
        ]
        lo, hi = brackets[0]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if gap(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        root = 0.5 * (lo + hi)
        rows.append(
            GgvRow(
                v,
                root,
                _f_of_radius(table, v * v / root)[1],
                len(brackets) > 1,
            )
        )
    return rows


def _top_speed(source: Path) -> dict:
    import yaml

    def find(node):
        if isinstance(node, dict):
            if "top_speed_m_s" in node:
                return node["top_speed_m_s"]
            for value in node.values():
                found = find(value)
                if found is not None:
                    return found
        return None

    entry = find(yaml.safe_load(source.read_text()))
    if entry is None:
        raise ValueError(f"{source}: no top_speed_m_s")
    return entry


def _value(value, label, source, **extra) -> dict:
    return {"value": value, "label": label, "source": source, **extra}


def _law_row(v, law, sign, limit):
    """(value, extrapolated, clamped) of a_x = c +- k v past `limit`."""
    c, k = law
    raw = c + sign * k * v
    return max(raw, 0.0), v > limit, raw < 0.0


def _table_rows(v_grid, drive, drive_limit, brake) -> tuple[list, list]:
    ggv_rows, machine_rows = [], []
    for v in v_grid:
        value, extrap, clamped = _law_row(v, drive, -1.0, drive_limit)
        row = {"v": v, "values": [round(value, 6)], "label": "inferred"}
        if extrap:
            row["extrapolated"] = True
        if clamped:
            row["clamped"] = True
        machine_rows.append(row)
        brake_value = round(brake[0] + brake[1] * v, 6)
        ggv_rows.append((v, brake_value, bool(extrap)))
    return ggv_rows, machine_rows


GGV_BIN_RULE = {
    "peak": "is the larger of the open-loop peak and the closed-loop max "
    "where a closed-loop value exists (else the open-loop peak); the bin's "
    "`chosen` field names which",
    "sliding": "is the open-loop post-cliff value (owner call #22, may be "
    "overturned to the closed-loop reached value); closed-loop `ay_reached` "
    "is reported beside it; the bin's `chosen` field names it",
}


def _ggv_bin_choice(
    sliding: bool,
    post_cliff: float | None,
    peak: float | None,
    closed: float | None,
) -> tuple[str, float] | None:
    """The one place a bin's ggv a_y is chosen: (name, value) or None."""
    if sliding:  # call #22: open-loop post-cliff, closed-loop beside it
        if post_cliff is None:
            return None
        return "open_loop_post_cliff", post_cliff
    if peak is None and closed is None:
        return None
    if closed is not None and (peak is None or closed >= peak):
        return "closed_loop_max", closed
    return "open_loop_peak", peak


def write_limits(
    out_dir: Path,
    bins: list[RadiusBin],
    *,
    source: Path,
    recording_sha256: str,
    closed_loop: dict | None = None,
) -> None:
    """Write limits_sliding.yaml and limits_peak.yaml into `out_dir`.
    `closed_loop` (Step 5d's sweep) fills ay_reached / ay_closed_loop_max;
    without it they are null with a `pending:` note."""
    import yaml

    top = _top_speed(source)
    measured = {"recording_sha256": recording_sha256}
    pending = "closed-loop sweep (Step 5)"
    cl = closed_loop or {}
    cl_measured = (
        {"recording_sha256": cl["recording_sha256"]}
        if cl.get("recording_sha256")
        else measured
    )
    note_min_time = (
        "# Written by tools/autodrive_identify.py analyse; never edit by hand\n"
        "# (CHECK-2670 re-derives it from the committed recordings).\n"
        "# The a_y here are what each manoeuvre reached, not the tyre's grip:\n"
        "# the grip to plan and drive at is in the uncapped cars' tyres.yaml\n"
        "# (docs/agents_knowledge/simulation.md).\n"
        "# TUM min-time reads only ggv row 0 and its per-axle Pacejka tyres\n"
        "# (optimize.py:168,202,204): a radius-dependent grip reaches it only\n"
        "# as that one number. Carrying the dependence needs a tyre set refit\n"
        "# to the by-radius data or a fork change taking mue(curvature).\n"
        "# Nothing loads this file until the owner rules.\n"
    )
    for kind in ("sliding", "peak"):
        sliding = kind == "sliding"
        drive = DRIVE_SLIDING if sliding else DRIVE_PEAK
        limit = SLIDING_RANGE if sliding else PEAK_RANGE
        lateral_rows = []
        picked: dict[float, float] = {}
        for b in bins:
            entry = {"radius": b.radius, "n": b.n, "bound": b.bound}
            if b.post_cliff is not None:
                entry["ay_post_cliff"] = _value(
                    round(b.post_cliff.value, 6),
                    "measured",
                    "open-loop",
                    n=b.post_cliff.n,
                    **measured,
                )
            if b.peak is not None:
                entry["ay_peak"] = _value(
                    round(b.peak.value, 6),
                    "measured",
                    "open-loop",
                    n=b.peak.n,
                    **measured,
                )
            key = "ay_reached" if sliding else "ay_closed_loop_max"
            got = (cl.get("bins") or {}).get(b.radius, {})
            pair = got.get("reached" if sliding else "max")
            if pair is not None:
                entry[key] = _value(
                    round(pair[0], 6),
                    "measured",
                    "closed-loop",
                    n=pair[1],
                    **cl_measured,
                )
            chosen = _ggv_bin_choice(
                sliding,
                b.post_cliff.value if b.post_cliff else None,
                b.peak.value if b.peak else None,
                pair[0] if pair is not None else None,
            )
            if chosen is not None:
                entry["chosen"], picked[b.radius] = chosen
            lateral_rows.append(entry)
        key = "ay_reached" if sliding else "ay_closed_loop_max"
        n_key = "n_reached" if sliding else "n_max"
        n_overall = {"n": cl[n_key]} if n_key in cl else {}
        lateral = {
            "bins": lateral_rows,
            key: (
                _value(
                    round(cl[key], 6),
                    "measured",
                    "closed-loop",
                    **n_overall,
                    **cl_measured,
                )
                if cl.get(key) is not None
                else _value(None, "measured", "closed-loop", pending=pending)
            ),
        }
        pick = picked
        table = [(r, v) for r, v in sorted(pick.items()) if v is not None]
        ay_rows = ggv_from_radius(table, LIMITS_GRID) if table else []
        brake = BRAKE_SLIDING
        brake_rows, machine_rows = _table_rows(LIMITS_GRID, drive, limit, brake)
        ggv_out = []
        for (v, ax, extrap), ay in zip(brake_rows, ay_rows, strict=False):
            row = {
                "v": v,
                "values": [ax, round(min(ay.ay, TPH_MAX), 6)],
                "label": "inferred",
            }
            if extrap or ay.extrapolated:
                row["extrapolated"] = True
            if ay.multiple_roots:
                row["multiple_roots"] = True
            ggv_out.append(row)
        doc = {
            "edition": "2026-iros-practice",
            "kind": kind,
            "top_speed": {
                "value": top["value"],
                "label": "guide",
                "source": top.get("source", "guide"),
                "line": top.get("line"),
            },
            "top_speed_predicted": _value(
                TOP_SPEED_PREDICTED,
                "inferred",
                "plan facts 2026-11-08",
                assumption="increment 2's predicted_top_speed recomputes it",
            ),
            "lateral": lateral,
            "drive_ax": {
                **_value(
                    None,
                    "inferred",
                    "F3" if not sliding else "F2/F4",
                    assumption=A_X_ASSUMPTION,
                ),
                "intercept": drive[0],
                "slope": -drive[1],
                "valid_to_mps": limit,
            },
            "braking_ax": (
                {
                    **_value(None, "inferred", "F2", assumption=A_X_ASSUMPTION),
                    "intercept": BRAKE_SLIDING[0],
                    "slope": BRAKE_SLIDING[1],
                }
                if sliding
                else _value(
                    None,
                    "inferred",
                    "needs partial-slip control; increment 2 probes it",
                )
            ),
            "ggv": {
                "columns": ["v_mps", "ax_max_mps2", "ay_max_mps2"],
                "rule": "ax: sliding braking law; ay: root of a = f(v^2 / a)"
                " over the radius bins (ggv_from_radius); each bin's value "
                + GGV_BIN_RULE[kind],
                "rows": ggv_out,
            },
            "ax_max_machines": {
                "columns": ["v_mps", "ax_max_machines_mps2"],
                "rule": "the drive law, clamped at 0, extrapolated past "
                "its slip range",
                "rows": machine_rows,
            },
        }
        if not sliding:
            doc["ggv"]["braking_note"] = (
                "peak braking not measured; sliding used"
            )
        (out_dir / f"limits_{kind}.yaml").write_text(
            note_min_time + yaml.safe_dump(doc, sort_keys=False)
        )


LATERAL_BIN_CENTRES = (0.56, 0.78, 1.21, 2.05, 3.08)  # R_kin of A 1.0..0.2


def lateral_bins(recording: Path, source: Path) -> list[RadiusBin]:
    """The recording's lateral windows, binned by measured path radius."""
    import yaml

    values = yaml.safe_load(source.read_text())["values"]
    header, events = _recorder().read_records(recording)
    segs = segments(samples_from_events(events))
    windows = lateral_windows(
        segs,
        values["wheelbase_table_m"]["value"],
        values["wheel_radius_m"]["value"],
        rungs=len(LATERAL_RUNGS),
    )
    return lateral_by_radius(windows, LATERAL_BIN_CENTRES)


def sweep_rungs(path: Path) -> list[dict]:
    """The ladder rungs a corner-sweep recording holds, in order: each one's
    `rung`, `status` (kept | collision), wall-time span and run facts."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.loads(handle.readline())["meta"]["rungs"]


def closed_loop_windows(
    path: Path, source: Path
) -> list[tuple[dict, LateralWindow]]:
    """Every steering lobe of the corner sweep as a `LateralWindow` (the
    closed loop has no commanded repeat; `repeat` is 0 and `rung` is the
    window's index in the segment), with the rung it came from."""
    import yaml

    values = yaml.safe_load(source.read_text())["values"]
    wheelbase = values["wheelbase_table_m"]["value"]
    radius = values["wheel_radius_m"]["value"]
    rungs = sweep_rungs(path)
    out: list[tuple[dict, LateralWindow]] = []
    for seg in segments(parse_sweep(path).samples):
        for lobe in _lobes(seg):
            frames = [lobe[0][0]] + [cur for _, cur in lobe]
            found = lateral_windows([frames], wheelbase, radius, 1)
            t = lobe[0][1].wall
            info = next((r for r in rungs if r["t0"] <= t <= r["t1"]), None)
            if found and info is not None:
                out.append((info, found[0]))
    return out


def closed_loop_from_sweep(
    path: Path, source: Path, recording_sha256: str
) -> dict:
    """The closed-loop a_y of the kept rungs: `reached` is the median a_y of
    the windows labelled saturated, `max` the highest a_y of the windows not
    (the pre-saturation maximum), per path-radius bin and overall. The
    collision rung's windows are not used."""
    kept = [
        w
        for info, w in closed_loop_windows(path, source)
        if info["status"] == "kept"
    ]
    saturated = [w.ay for w in kept if w.label == "saturated"]
    linear = [w.ay for w in kept if w.label == "linear"]
    bins: dict[float, dict] = {}
    for i, centre in enumerate(LATERAL_BIN_CENTRES):
        members = [
            w for w in kept if _bin_index(w.radius, LATERAL_BIN_CENTRES) == i
        ]
        sat = [w.ay for w in members if w.label == "saturated"]
        lin = [w.ay for w in members if w.label == "linear"]
        bins[centre] = {
            "reached": (statistics.median(sat), len(sat)) if sat else None,
            "max": (max(lin), len(lin)) if lin else None,
        }
    return {
        "ay_reached": statistics.median(saturated) if saturated else None,
        "ay_closed_loop_max": max(linear) if linear else None,
        "n_reached": len(saturated),
        "n_max": len(linear),
        "bins": bins,
        "recording_sha256": recording_sha256,
    }


# --- held grip and loss of grip from the closed loop --------------------------
MAX_FRAME_GAP = 0.05  # s: a longer gap breaks a window
MIN_GRIP_SPEED = 1.5  # m/s: below it neither grip nor a loss is read
LOSS_YAW_RATIO = 0.67  # yaw rate over the steering's kinematic yaw rate
LOSS_DWELL = 0.1  # s under the ratio before it is a loss (0.6 to 0.8 agree)
LOSS_MIN_STEER = 0.05  # rad: under it the ratio is noise
# The loss test fires after the tyre's peak, so the grip just before is kept:
# the mean over the last LOSS_WINDOW, and the best one in LOSS_LOOKBACK.
LOSS_WINDOW = 0.1
LOSS_LOOKBACK = 0.3
# Shorter than this is the sliver a lap reset leaves beside a rung, not a lap.
MIN_STRETCH = 1.0
# Corner radius bins, m, from the sweep's tightest to its widest corner.
GRIP_RADII = ((1.1, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.2), (3.2, 4.5))


@dataclass(frozen=True)
class _GripFrame:
    t: float  # the sim's clock, s
    vx: float
    wz: float
    steer: float  # the command, slewed at the actuator's rate, rad
    ay: float
    tyre_ax: float  # IMU a_x less the sim's linear drag, which no tyre carries


def _grip_stretches(
    path: Path, drag: float
) -> list[tuple[dict, list[_GripFrame]]]:
    """The sweep's frames as (rung, frames): one stretch per segment and rung.
    A frame without truth or IMU, or with a repeated lap time, is dropped."""
    rungs = sweep_rungs(path)
    out: list[tuple[dict, list[_GripFrame]]] = []
    for seg in segments(parse_sweep(path).samples):
        steer, last_t, stretch = None, None, None
        for s in seg:
            if math.isnan(s.vx) or math.isnan(s.ay):
                continue
            if last_t is not None and s.lap_time <= last_t + 1e-4:
                continue
            command = 0.0 if math.isnan(s.steering) else s.steering
            if steer is None:
                steer = command
            else:
                step = STEER_SLEW * (s.lap_time - last_t)
                steer += max(-step, min(step, command - steer))
            last_t = s.lap_time
            info = next(
                (r for r in rungs if r["t0"] <= s.wall <= r["t1"]), None
            )
            if info is None:
                continue
            if stretch is None or stretch[0] is not info:
                stretch = (info, [])
                out.append(stretch)
            stretch[1].append(
                _GripFrame(
                    s.lap_time, s.vx, s.wz, steer, s.ay, s.ax + drag * s.vx
                )
            )
    return [(r, f) for r, f in out if f[-1].t - f[0].t >= MIN_STRETCH]


def _loss_at(frames: list[_GripFrame], wheelbase: float) -> int | None:
    """The first frame of the first run of LOSS_DWELL or more in which the
    car yaws short of its steering; a run still open when the frames end
    counts, because the collision is what ends it."""
    runs: list[tuple[int, int]] = []
    start = None
    for i, f in enumerate(frames):
        short = (
            f.vx > MIN_GRIP_SPEED
            and abs(f.steer) > LOSS_MIN_STEER
            and f.steer * f.wz > 0.0
            and abs(f.wz) * wheelbase
            < LOSS_YAW_RATIO * f.vx * abs(math.tan(f.steer))
        )
        if short and start is None:
            start = i
        elif not short and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(frames) - 1))
    for first, last in runs:
        if frames[last].t - frames[first].t >= LOSS_DWELL - 1e-9:
            return first
    return None


def _time_mean(frames: list[_GripFrame], name: str) -> float:
    total = sum(
        (getattr(a, name) + getattr(b, name)) * (b.t - a.t) / 2.0
        for a, b in itertools.pairwise(frames)
    )
    return total / (frames[-1].t - frames[0].t)


def _grip_windows(frames: list[_GripFrame], hold: float):
    """(mean |a_y|, combined, mean speed, mean radius, frames) of every
    unbroken window of `hold` seconds."""
    times = [f.t for f in frames]
    for i in range(len(frames)):
        j = bisect.bisect_left(times, times[i] + hold - 1e-9)
        if j >= len(frames):
            return
        window = frames[i : j + 1]
        if any(f.vx < MIN_GRIP_SPEED for f in window) or any(
            b.t - a.t > MAX_FRAME_GAP + 1e-9
            for a, b in itertools.pairwise(window)
        ):
            continue
        ay = abs(_time_mean(window, "ay"))
        yield (
            ay,
            math.hypot(ay, _time_mean(window, "tyre_ax")),
            statistics.fmean(f.vx for f in window),
            statistics.fmean(f.vx / max(abs(f.wz), 1e-3) for f in window),
            window,
        )


def _combined(frames: list[_GripFrame], end: float) -> float:
    """hypot of the mean a_y and tyre a_x of the frames in the LOSS_WINDOW up
    to `end`: a mean of frames, so a dropped frame does not empty it."""
    last = [f for f in frames if end - LOSS_WINDOW - 1e-9 <= f.t <= end]
    return math.hypot(
        statistics.fmean(f.ay for f in last),
        statistics.fmean(f.tyre_ax for f in last),
    )


def _loss(rung: dict, frames: list[_GripFrame], at: int) -> dict:
    t = frames[at].t
    last = [f for f in frames[: at + 1] if f.t >= t - LOSS_WINDOW - 1e-9]
    after = [abs(f.ay) for f in frames[at:] if f.t >= t + 0.05]
    # every window of LOSS_WINDOW lying inside the LOSS_LOOKBACK
    first_end = t - LOSS_LOOKBACK + LOSS_WINDOW - 1e-9
    ends = [f.t for f in frames[: at + 1] if f.t >= first_end]
    return {
        "rung": rung["rung"],
        "lap_time": t,
        "combined": _combined(frames, t),
        "combined_before": max(_combined(frames, end) for end in ends),
        "speed": statistics.fmean(f.vx for f in last),
        "radius": statistics.fmean(f.vx / max(abs(f.wz), 1e-3) for f in last),
        "sliding_ay": statistics.median(after) if after else None,
    }


def closed_loop_grip(
    path: Path, source: Path, identified: Path, hold: float = 0.2
) -> dict:
    """What the corner sweep held for `hold` seconds, and where it lost the
    front tyre, the collision rung included.

    `pieces`: per segment and rung, in order, the highest mean |a_y| over
    `hold` before any loss (None where no window fits), with the combined
    value, speed and radius of that window. `losses`: see `_loss`.
    `by_radius`: the best a_y, and the best combined, of the rungs that did
    not end in a collision, per corner radius bin."""
    import yaml

    drag = yaml.safe_load(source.read_text())["values"]["linear_drag"]["value"]
    measured = yaml.safe_load(identified.read_text())["measurements"]
    wheelbase = measured["yaw_response"]["effective_wheelbase"]["value"]
    pieces, losses = [], []
    by_radius = {r: {"ay": None, "combined": None} for r in GRIP_RADII}
    for rung, frames in _grip_stretches(path, drag):
        at = _loss_at(frames, wheelbase)
        windows = list(
            _grip_windows(frames if at is None else frames[:at], hold)
        )
        best = max(windows, key=lambda w: w[0], default=None)
        pieces.append(
            {
                "rung": rung["rung"],
                "lap_time": frames[0].t,
                "held": best[0] if best else None,
                "combined": best[1] if best else None,
                "speed": best[2] if best else None,
                "radius": best[3] if best else None,
            }
        )
        if at is not None:
            losses.append(_loss(rung, frames, at))
        if rung["status"] != "kept":
            continue
        for ay, combined, _, radius, _ in windows:
            for (low, high), cell in by_radius.items():
                if low <= radius < high:
                    cell["ay"] = max(cell["ay"] or 0.0, ay)
                    cell["combined"] = max(cell["combined"] or 0.0, combined)
    return {"pieces": pieces, "losses": losses, "by_radius": by_radius}


# --- tyres.yaml ---------------------------------------------------------------
# The two chosen numbers, here and nowhere else: change one, rerun `tyres` for
# both uncapped cars. Call 10 is PROVISIONAL (2026-12-26, not answered, the
# owner may still overturn it). The line's is at or below the combined value
# both laps showed for 0.5 s in every radius band from 1.3 m up (the highest
# shown, not a limit). Below 1.3 m nothing near it has been shown; each
# committed line's limits.md says how far below it goes. peak x factor is the
# live limit, 7.95.
GRIP_SUSTAINED = 7.2
GRIP_SAFETY_FACTOR = 0.85
GRAVITY = 9.81
# Holds the evidence is reported at; the tyre's values are read at PEAK_HOLD.
EVIDENCE_HOLDS = (0.1, 0.2, 0.3, 0.5, 1.0)
PEAK_HOLD = 0.2
# The slip at the peak is searched on the rear (m: slip in rad).
SLIP_SEARCH = (0.008, 0.040, 0.0005)
SLIP_RANGE = (0.010, 0.033)
# Quasi-steady frames for that fit: a boxcar of SLIP_SMOOTH seconds, then
# steering and yaw acceleration slow, in a real corner, under light braking.
SLIP_SMOOTH = 0.04
SLIP_MAX_STEER_RATE = 0.3  # rad/s
SLIP_MAX_YAW_ACCEL = 3.0  # rad/s^2
SLIP_MIN_AY = 2.0
SLIP_MAX_AX = 4.0


def _smooth(times: list[float], values: list[float]) -> list[float]:
    """The mean within SLIP_SMOOTH / 2 either side; nan under three frames."""
    out = []
    for t in times:
        a = bisect.bisect_left(times, t - SLIP_SMOOTH / 2)
        b = bisect.bisect_left(times, t + SLIP_SMOOTH / 2)
        out.append(statistics.fmean(values[a:b]) if b - a >= 3 else math.nan)
    return out


def _gradient(values: list[float], t: list[float]) -> list[float]:
    """numpy.gradient on an uneven clock: second order, one-sided at ends."""
    n = len(values)
    out = [math.nan] * n
    for i in range(1, n - 1):
        a, b = t[i] - t[i - 1], t[i + 1] - t[i]
        out[i] = (
            a * a * values[i + 1]
            - b * b * values[i - 1]
            + (b * b - a * a) * values[i]
        ) / (a * b * (a + b))
    if n > 1:
        out[0] = (values[1] - values[0]) / (t[1] - t[0])
        out[-1] = (values[-1] - values[-2]) / (t[-1] - t[-2])
    return out


def _rear_frames(
    path: Path, drag: float, rear_lever: float
) -> list[tuple[float, float]]:
    """(rear slip angle, rad; combined tyre acceleration over g) of every
    quasi-steady frame of the sweep, the collision rung included."""
    out: list[tuple[float, float]] = []
    for seg in segments(parse_sweep(path).samples):
        frames: list[Sample] = []
        for s in seg:
            if math.isnan(s.vx) or math.isnan(s.ay):
                continue
            if frames and s.lap_time <= frames[-1].lap_time + 1e-4:
                continue
            frames.append(s)
        if len(frames) < 10:
            continue
        times = [f.lap_time for f in frames]
        steer = [0.0]
        for i, f in enumerate(frames[1:], 1):
            command = 0.0 if math.isnan(f.steering) else f.steering
            step = STEER_SLEW * (times[i] - times[i - 1])
            steer.append(steer[-1] + max(-step, min(step, command - steer[-1])))
        vx, vy, wz, ax, ay = (
            _smooth(times, [getattr(f, name) for f in frames])
            for name in ("vx", "vy", "wz", "ax", "ay")
        )
        steer = _smooth(times, steer)
        steer_rate = _gradient(steer, times)
        yaw_accel = _gradient(wz, times)
        for i in range(len(frames)):
            if (
                vx[i] > MIN_GRIP_SPEED
                and abs(steer[i]) > LOSS_MIN_STEER
                and abs(steer_rate[i]) < SLIP_MAX_STEER_RATE
                and abs(yaw_accel[i]) < SLIP_MAX_YAW_ACCEL
                and abs(ay[i]) > SLIP_MIN_AY
                and abs(ax[i]) < SLIP_MAX_AX
            ):
                slip = math.atan((rear_lever * wz[i] - vy[i]) / vx[i])
                grip = math.hypot(ay[i], ax[i] + drag * vx[i]) / GRAVITY
                out.append((math.copysign(1.0, wz[i]) * slip, grip))
    return out


def _axle_curve(slip: float, peak: float, sliding: float, at: float) -> float:
    """Pacejka with E = 0 through its peak at `at` and its sliding value."""
    c = 2.0 - (2.0 / math.pi) * math.asin(sliding / peak)
    b = math.tan(math.pi / (2.0 * c)) / at
    return peak * math.sin(c * math.atan(b * max(slip, 0.0)))


def _slip_at_peak(
    frames: list[tuple[float, float]], peak: float, sliding: float
) -> float:
    low, high, step = SLIP_SEARCH
    tried = [low + i * step for i in range(round((high - low) / step) + 1)]
    return min(
        tried,
        key=lambda at: statistics.median(
            abs(_axle_curve(slip, peak, sliding, at) - grip)
            for slip, grip in frames
        ),
    )


def _rounded(value, digits: int = 2):
    return None if value is None else round(value, digits)


def write_tyres(
    out: Path, *, sweep: Path, identified: Path, source: Path
) -> None:
    """Write `tyres.yaml`: one car's tyres, the grip to plan and drive at, and
    what the corner sweep measured behind them."""
    import yaml

    digest = hashlib.sha256(sweep.read_bytes()).hexdigest()
    drag = yaml.safe_load(source.read_text())["values"]["linear_drag"]["value"]
    measured = yaml.safe_load(identified.read_text())["measurements"]
    wheelbase = measured["yaw_response"]["effective_wheelbase"]["value"]
    lever = measured["reference_points"]["velocity_lever"]
    by_hold = {
        hold: closed_loop_grip(sweep, source, identified, hold)
        for hold in EVIDENCE_HOLDS
    }
    at_peak = by_hold[PEAK_HOLD]
    # the highest a_y two separate stretches both held, and its combined value
    second = sorted(
        (p for p in at_peak["pieces"] if p["held"] is not None),
        key=lambda p: p["held"],
    )[-2]
    losses = at_peak["losses"]
    friction = round(second["combined"] / GRAVITY, 2)
    sliding = round(
        statistics.fmean(x["sliding_ay"] for x in losses) / GRAVITY, 2
    )
    slip = round(
        _slip_at_peak(_rear_frames(sweep, drag, lever), friction, sliding), 4
    )
    sha = {"recording_sha256": digest}

    # What a_y alone shows either axle held: a steady corner loads both a_y / g.
    lateral_only = round(second["held"] / GRAVITY, 2)

    def axle(rear: bool) -> dict:
        return {
            "friction_peak": (
                _value(
                    friction,
                    "inferred",
                    "the front's",
                    note=f"a_y alone shows {lateral_only:.2f}; the rest takes "
                    "a_x as split between the axles like the load, which is "
                    "not measured",
                    **sha,
                )
                if rear
                else _value(
                    friction,
                    "measured",
                    "corner sweep",
                    note="a lower bound: combined value two stretches both "
                    "held 0.2 s, over g",
                    **sha,
                )
            ),
            "slip_at_peak": _value(
                slip,
                "inferred",
                "fit of the rear's quasi-steady frames",
                unit="rad",
                range=list(SLIP_RANGE),
                range_source="0.010 is the peak slip of the build's curve "
                "(source.yaml friction_sideways); 0.033 is this fit run on "
                "the open-loop drive (the lateral recording) when the model "
                "was written, not re-derived by this tool",
                note="depends on the curve's shape; the build's own curve "
                "peaks at slip 0.01, in a slip unit not known",
            ),
            "friction_sliding": (
                _value(
                    sliding,
                    "assumed",
                    "the front's",
                    note="the rear never slid",
                )
                if rear
                else _value(
                    sliding,
                    "measured",
                    "corner sweep",
                    note="median a_y after a loss, over g",
                    **sha,
                )
            ),
        }

    doc = {
        "edition": "2026-iros-practice",
        "geometry": {
            "effective_wheelbase": _value(
                wheelbase, "measured", "identified.yaml", unit="m"
            ),
            "cg_to_rear": _value(
                lever, "measured", "identified.yaml", unit="m"
            ),
        },
        "linear_drag": _value(drag, "read", "source.yaml", unit="1/s"),
        "front": axle(False),
        "rear": axle(True),
        "grip": {
            "sustained": _value(
                GRIP_SUSTAINED,
                "chosen",
                "call 10, provisional",
                unit="m/s^2",
                note="at or below the combined value both laps showed for "
                "0.5 s in every radius band from 1.3 m up (the highest shown, "
                "not a limit); below 1.3 m nothing near it has been shown; "
                "each committed line's limits.md gives its smallest radius",
            ),
            "peak": _value(
                round(second["held"], 2),
                "measured",
                "corner sweep",
                unit="m/s^2",
                note="the highest a_y two stretches both held for 0.2 s: "
                "a lower bound, not a tyre peak",
                **sha,
            ),
            "safety_factor": _value(
                GRIP_SAFETY_FACTOR,
                "chosen",
                "call 10, provisional",
                note="of peak; the live limit",
            ),
        },
        "evidence": {
            **sha,
            "held": [
                {
                    "rung": piece["rung"],
                    "lap_time": _rounded(piece["lap_time"], 3),
                    "ay_by_hold_s": {
                        hold: _rounded(by_hold[hold]["pieces"][i]["held"])
                        for hold in EVIDENCE_HOLDS
                    },
                }
                for i, piece in enumerate(at_peak["pieces"])
            ],
            "losses": [
                {name: _rounded(value, 3) for name, value in loss.items()}
                for loss in losses
            ],
            "best_by_radius_note": "a band's best can come from one end of "
            "it: the 1.1-1.5 m band's is from 1.4-1.5 m",
            "best_by_radius": [
                {
                    "radius_m": [low, high],
                    "hold_s": hold,
                    "ay": _rounded(cell["ay"]),
                    "combined": _rounded(cell["combined"]),
                }
                for hold in (PEAK_HOLD, 0.5)
                for (low, high), cell in by_hold[hold]["by_radius"].items()
            ],
        },
    }
    header = (
        "# Written by tools/autodrive_identify.py tyres; never edit by hand\n"
        "# (CHECK-3280 re-derives it from the committed corner sweep).\n"
        "# Why the limits files' a_y (5.82, 7.33) and 8 differ:\n"
        '# docs/agents_knowledge/simulation.md, "Grip on the AutoDRIVE car".\n'
    )
    out.write_text(header + yaml.safe_dump(doc, sort_keys=False))


def cmd_tyres(args: argparse.Namespace) -> int:
    write_tyres(
        args.out,
        sweep=args.sweep,
        identified=args.identified,
        source=args.source,
    )
    return 0


def _recorder():
    """tools/autodrive_record.py, loaded by path (the two share a folder)."""
    path = Path(__file__).resolve().with_name("autodrive_record.py")
    spec = importlib.util.spec_from_file_location("autodrive_record", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def schedule_for(name: str):
    """(id, command function, end, repeats) of a named recording schedule."""
    if name == "identify":
        return SCHEDULE_ID, identify_schedule, SCHEDULE_END, REPEATS
    if name == "lateral":
        return (
            LATERAL_SCHEDULE_ID,
            lateral_schedule,
            LATERAL_END,
            LATERAL_REPEATS,
        )
    raise ValueError(f"unknown schedule {name!r}")


def cmd_record(args: argparse.Namespace) -> int:
    rec = _recorder()
    schedule_id, command, end, repeats = schedule_for(args.schedule)
    header = rec._header(args.config, schedule_id)
    header["host_load"] = list(os.getloadavg())
    header["repeats"] = repeats
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = rec.RecordWriter(args.out, header)
    handler = rec.BridgeHandler(writer, command, end, strip_frame)
    print(f"recording to {args.out}; start the sim now", flush=True)
    try:
        rec.serve(handler, args.port)
    finally:
        writer.close()
    print(f"{handler.sims} sim messages (need {rec.MIN_MESSAGES})", flush=True)
    if not rec.recording_usable(handler.sims):
        print("too few messages; the recording is not usable", file=sys.stderr)
        return 1
    return 0


def _clean(value):
    """Plain, rounded, YAML-safe values: NaN becomes None, floats keep 6
    decimals (the sim reports 4)."""
    if isinstance(value, float):
        return None if math.isnan(value) else round(value, 6)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _est(estimate: Estimate | None) -> dict | None:
    if estimate is None:
        return None
    return {
        "value": estimate.value,
        "n": estimate.n,
        "spread": estimate.spread,
    }


def _by_repeat(segs: list[list[Sample]], repeats: int) -> list[list]:
    """The segments of each repeat of the schedule, or [] when collisions or
    a missed reset broke the one-segment-per-manoeuvre layout."""
    per = len(MANOEUVRES)
    if len(segs) != per * repeats:
        return []
    return [segs[i * per : (i + 1) * per] for i in range(repeats)]


def _spread(values: list[float]) -> float | None:
    values = [v for v in values if not math.isnan(v)]
    if len(values) < 2:
        return None
    mean = statistics.fmean(values)
    return (max(values) - min(values)) / abs(mean) if mean else None


def analyse(recording: Path, source: Path) -> dict:
    """The contents of identified.yaml, from the recording and source.yaml
    alone (nothing about the analysing host)."""
    import hashlib

    import yaml

    rec = _recorder()
    header, events = rec.read_records(recording)
    com_z = yaml.safe_load(source.read_text())["values"][
        "com_z_above_rear_axle_m"
    ]["value"]
    samples = samples_from_events(events)
    segs = segments(samples)
    groups = _by_repeat(segs, header.get("repeats", REPEATS))

    gain = throttle_gain(segs)
    windows = steady_windows(segs)
    top_throttle, top_speed = max(windows) if windows else (math.nan,) * 2
    by_throttle: dict[float, list[float]] = {}
    for throttle, speed in windows:
        by_throttle.setdefault(throttle, []).append(speed)
    brake = braking(segs)
    burst = burst_acceleration(segs)
    steer = steering(segs)
    yaw = yaw_response(segs)
    height = rest_height(segs, com_z)
    points = reference_points(segs)

    def over_repeats(measure) -> dict:
        values = [measure(group) for group in groups]
        return {"values": values, "spread": _spread(values)}

    repeats = (
        {
            "throttle_gain": over_repeats(lambda g: throttle_gain(g).value),
            "braking": over_repeats(lambda g: braking(g).value),
            "burst_acceleration": over_repeats(
                lambda g: burst_acceleration(g).value
            ),
            "steering_slew": over_repeats(lambda g: steering(g).slew.value),
            "effective_wheelbase": over_repeats(
                lambda g: yaw_response(g).wheelbase.value
            ),
            "height": over_repeats(lambda g: rest_height(g, com_z).value),
        }
        if groups
        else None
    )
    if repeats and repeats["burst_acceleration"]["spread"] is not None:
        # The burst is one value per repeat: its spread is the repeats'.
        burst = dataclasses.replace(
            burst, spread=repeats["burst_acceleration"]["spread"]
        )
    # Frames before lap time 1 s include the reset pulse, where the clock
    # sits near 0 while the wall clock runs.
    ratios = []
    for seg in segs:
        run = [s for s in seg if s.lap_time >= CLOCK_FROM]
        if (
            len(run) > 1
            and run[-1].lap_time - run[0].lap_time >= MIN_CLOCK_SPAN
        ):
            ratios.append(
                (run[-1].lap_time - run[0].lap_time)
                / (run[-1].wall - run[0].wall)
            )
    out = {
        "provenance": {
            "edition": header["edition"],
            "images": header["images"],
            "libraries": header["libraries"],
            "schedule": header["schedule"],
            "recorded_at": header["recorded_at"],
            "host_load": header.get("host_load"),
            "recording_sha256": hashlib.sha256(
                recording.read_bytes()
            ).hexdigest(),
            "sim_frames": len(samples),
            "segments": len(segs),
            "collisions": max((s.collisions for s in samples), default=0),
            "lap_time_per_wall": {
                "min": min(ratios) if ratios else None,
                "max": max(ratios) if ratios else None,
            },
        },
        "measurements": {
            "throttle_gain": {
                **_est(gain),
                "unit": "m/s per unit throttle",
                "by_throttle": {
                    str(t): statistics.fmean(v) / t
                    for t, v in sorted(by_throttle.items())
                },
            },
            # Porto has no straight long enough: 22.88 m/s (the guide's,
            # source.yaml) at about 25 m/s per unit needs tens of metres, and
            # throttle 0.2 was still accelerating at 4.9 m/s.
            "top_speed": {
                "measured": False,
                "highest_steady_speed": top_speed,
                "at_throttle": top_throttle,
                "reason": "Porto's longest straight (about 8 m) is too "
                "short to reach a steady speed above the highest recorded",
            },
            "burst_acceleration": {
                **_est(burst),
                "unit": "m/s^2",
                "window_s": BURST_WINDOW,
            },
            "braking_deceleration": {
                **_est(brake),
                "unit": "m/s^2",
                # Not one number: it depends on the speed the car brakes from.
                "depends_on_speed": True,
                "by_initial_speed": [
                    {"speed": v0, "deceleration": rate}
                    for v0, rate in sorted(brake_events(segs))
                ],
            },
            "steering": {
                "limit": {**_est(steer.limit), "unit": "rad"},
                "slew": {**_est(steer.slew), "unit": "rad/s"},
                "sign": steer.sign,
            },
            "yaw_response": {
                "effective_wheelbase": {
                    **_est(yaw.wheelbase),
                    "unit": "m",
                },
                "rise_time": (
                    {**_est(yaw.rise_time), "unit": "s"}
                    if yaw.rise_time
                    else None
                ),
            },
            "rest_height": {
                **_est(height),
                "unit": "m",
                "com_z_above_rear_axle": com_z,
            },
            "reference_points": {
                "pose_lateral_speed": points.pose_lateral_speed,
                "velocity_lever": points.velocity_lever,
                "n": points.n,
            },
            "repeats": repeats,
        },
    }
    return _clean(out)


def cmd_analyse(args: argparse.Namespace) -> int:
    import yaml

    rec = _recorder()
    header, _ = rec.read_records(args.recording)
    schedule = header.get("schedule")
    if schedule == SCHEDULE_ID:
        if args.out is None or args.out_dir is not None:
            print(f"{SCHEDULE_ID} takes --out, not --out-dir", file=sys.stderr)
            return 2
        result = analyse(args.recording, args.source)
        args.out.write_text(
            "# Written by tools/autodrive_identify.py analyse; never edit by\n"
            "# hand (CHECK-1780 re-derives it from the committed recording).\n"
            + yaml.safe_dump(result, sort_keys=False)
        )
        print(f"wrote {args.out}", flush=True)
        return 0
    if schedule == LATERAL_SCHEDULE_ID:
        if args.out_dir is None or args.out is not None:
            print(
                f"{LATERAL_SCHEDULE_ID} takes --out-dir, not --out",
                file=sys.stderr,
            )
            return 2
        write_limits(
            args.out_dir,
            lateral_bins(args.recording, args.source),
            source=args.source,
            recording_sha256=hashlib.sha256(
                args.recording.read_bytes()
            ).hexdigest(),
            closed_loop=(
                closed_loop_from_sweep(
                    args.sweep,
                    args.source,
                    hashlib.sha256(args.sweep.read_bytes()).hexdigest(),
                )
                if args.sweep
                else None
            ),
        )
        print(f"wrote limits_*.yaml in {args.out_dir}", flush=True)
        return 0
    raise ValueError(f"unknown schedule {schedule!r} in {args.recording}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record", help="record a scripted drive")
    record.add_argument("--config", type=Path, required=True)
    record.add_argument("--out", type=Path, required=True)
    record.add_argument("--port", type=int, default=4567)
    record.add_argument(
        "--schedule", choices=("identify", "lateral"), default="identify"
    )
    record.set_defaults(func=cmd_record)
    analyse_parser = sub.add_parser(
        "analyse", help="analyse a recording (identified.yaml or the limits)"
    )
    analyse_parser.add_argument("--recording", type=Path, required=True)
    analyse_parser.add_argument("--source", type=Path, required=True)
    analyse_parser.add_argument("--sweep", type=Path)
    analyse_parser.add_argument("--out", type=Path)
    analyse_parser.add_argument("--out-dir", type=Path)
    analyse_parser.set_defaults(func=cmd_analyse)
    tyres = sub.add_parser("tyres", help="write tyres.yaml from the sweep")
    for flag in ("--sweep", "--identified", "--source", "--out"):
        tyres.add_argument(flag, type=Path, required=True)
    tyres.set_defaults(func=cmd_tyres)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

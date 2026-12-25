"""CHECK-3200..3240: scoring a recording against its line, and the report.

Tier 1. Every recording is synthetic and built in ``tmp_path``: a car on a
10 m circle at 2 m/s, at stamps 10 ms apart.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest

from scripts import benchmark_runs, raceline_report

ROOT = Path(__file__).resolve().parents[2]
LIB_ROOT = ROOT / "tests" / "lib"
if str(LIB_ROOT) not in sys.path:
    sys.path.insert(0, str(LIB_ROOT))

RADIUS = 10.0
SPEED = 2.0
DT = 0.01
LAP = {
    "lap_completed": True,
    "lap_time": 2.0,
    "minimum_wall_clearance": 1.0,
    "maximum_tracking_error": 0.1,
    "p95_tracking_error": 0.1,
    "control_saturation_events": 0,
}


def circle_track(path: Path) -> Path:
    """A track file whose centerline is the circle, 1000 points."""
    rows = []
    for k in range(1000):
        angle = 2.0 * math.pi * k / 1000
        rows.append(
            f"  - [{RADIUS * math.cos(angle)!r}, "
            f"{RADIUS * math.sin(angle)!r}, 0.1, 2.0, 2.0]\n"
        )
    path.write_text(
        "format_version: 1\n"
        "metadata: {name: circle, closed: true, units: meters}\n"
        "centerline:\n" + "".join(rows),
        encoding="utf-8",
    )
    return path


def event(topic: str, stamp: float, payload: dict) -> dict:
    nanosec = round(stamp * 1e9)
    return {
        "record_type": "event",
        "topic": topic,
        "stamp": {"sec": nanosec // 10**9, "nanosec": nanosec % 10**9},
        "payload": payload,
    }


def manifest(version: str) -> dict:
    return {"record_type": "manifest", "vehicle_parameter_version": version}


def odometry(stamp: float, offset: float = 0.0) -> dict:
    angle = SPEED * stamp / RADIUS
    yaw = angle + math.pi / 2
    radius = RADIUS + offset
    return event(
        "/ground_truth/odom",
        stamp,
        {
            "x": radius * math.cos(angle),
            "y": radius * math.sin(angle),
            "qx": 0.0,
            "qy": 0.0,
            "qz": math.sin(yaw / 2),
            "qw": math.cos(yaw / 2),
        },
    )


def drive_events(
    seconds: float = 3.0,
    metrics_at: float | None = None,
    off_after: float = math.inf,
) -> list[dict]:
    """A drive on the circle, 0.5 m outside it after ``off_after``."""
    events = [
        odometry(i * DT, 0.5 if i * DT > off_after + 1e-6 else 0.0)
        for i in range(round(seconds / DT) + 1)
    ]
    events += [
        event("/safety/status", stamp, {"active_clamps": clamps, "reason": 0})
        for stamp, clamps in ((0.5, 2), (1.0, 0), (1.5, 2))
    ]
    if metrics_at is not None:
        events.append(event("/scenario/metrics", metrics_at, {}))
    return events


def write_recording(path: Path, events: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )
    return path


def structure(run: dict, version: str) -> list[str]:
    """The benchmark's structural verdict on one run."""
    expected = {
        "vehicles": {"default": version},
        "seeds": [run["seed"]],
        "rows": {"default": [run["line"]]},
    }
    return raceline_report.structural_failures([run], expected)


def test_check_3200_a_recording_is_cut_at_the_end_or_the_metrics(tmp_path):
    line = benchmark_runs.load_line(circle_track(tmp_path / "circle.yaml"))
    events = drive_events(metrics_at=2.0)

    def score(events, **bounds):
        return benchmark_runs.score_recording_against_line(
            events, line, None, **bounds
        )

    to_metrics = score(events)
    assert to_metrics["sample_count"] == 201
    assert to_metrics["clamps"] == {"SPEED": 2}
    assert to_metrics["cross_track_max"] < 0.01
    assert score(events, end=1.0)["sample_count"] == 101
    assert score(events, end=1.0)["clamps"] == {"SPEED": 1}
    assert score(events, start=1.0)["sample_count"] == 101
    assert score(drive_events())["sample_count"] == 301


def fake_scenario(monkeypatch, events, metrics):
    """Stand in for the launch: write ``events`` where the run records."""

    def run_scenario(*_args, **keywords):
        path = Path(keywords["launch_arguments"]["recording_path"])
        write_recording(path, events)
        return dict(metrics)

    module = types.ModuleType("roboracer_test_keywords.scenario_runner")
    module.run_scenario = run_scenario  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("completed", [True, False])
def test_check_3205_a_planning_run_carries_its_score(
    monkeypatch, tmp_path, completed
):
    monkeypatch.setattr(
        benchmark_runs, "TRACK", circle_track(tmp_path / "circle.yaml")
    )
    # Off the line after the lap's end, before the later metrics stamp.
    events = drive_events(metrics_at=2.02, off_after=2.0 if completed else 9)
    metrics = LAP if completed else {"lap_completed": False, "lap_time": 0.0}
    if not completed:  # a pose that stops moving is a DNF
        events += [
            event(
                "/ground_truth/track_relative_state",
                i * 0.1,
                {"s": 1.0, "d": 0.0},
            )
            for i in range(1, 100)
        ]
    fake_scenario(monkeypatch, events, metrics)

    run = benchmark_runs.planning_run(
        "default", "centerline", 42, 2 * math.pi * RADIUS, tmp_path
    )

    assert run["outcome"] == ("completed" if completed else "dnf")
    score = run["line_score"]
    assert score["sample_count"] == (201 if completed else 203)
    assert score["cross_track_max"] < 0.01
    assert score["grip_p50"] is not None
    assert "line_score_error" not in run


@pytest.mark.parametrize("broken", ["odometry", "ggv"])
def test_check_3210_a_score_that_fails_changes_no_outcome(
    monkeypatch, tmp_path, broken
):
    monkeypatch.setattr(
        benchmark_runs, "TRACK", circle_track(tmp_path / "circle.yaml")
    )
    events = drive_events(metrics_at=2.0)
    if broken == "odometry":
        events = [e for e in events if e["topic"] != "/ground_truth/odom"]
    else:
        monkeypatch.setitem(
            benchmark_runs.VEHICLES, "default", ("no_such_car.yaml", "v")
        )
    version = benchmark_runs.VEHICLES["default"][1]
    metrics = LAP | {"vehicle_parameter_version": version}
    fake_scenario(monkeypatch, [manifest(version), *events], metrics)

    run = benchmark_runs.planning_run(
        "default", "centerline", 42, 2 * math.pi * RADIUS, tmp_path
    )

    assert run["outcome"] == "completed"
    assert "line_score" not in run
    expected = "pose" if broken == "odometry" else "no_such_car"
    assert expected in run["line_score_error"]
    assert structure(run, version) == []

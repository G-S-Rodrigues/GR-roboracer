"""Tests for scripts.raceline_report: the raceline comparison report's logic.

Tier 1 and ROS-free. Every fixture is synthetic and built in ``tmp_path``.
CHECK-1580 loads the SIM-5040 nightly test file, whose import lists the
committed ``raceline.yaml`` records when the submodule is there; no case uses
them, a recording or a committed line.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml

from scripts.raceline_report import (
    compare_lines,
    mintime_code_changed,
    normalise_command,
    provenance_diff,
    raceline_geometry,
    read_manifest,
    read_recording_tolerant,
    read_regeneration,
    regenerated_paths,
    regeneration_argv,
    run_outcome,
    structural_failures,
    summarise,
    upstream_reference,
)

STATE = "/ground_truth/track_relative_state"
STATUS = "/safety/status"
LENGTH = 100.0
WINDOW = 5.0


def circle_csv(
    path: Path,
    points: int = 100,
    radius: float = 5.0,
    speed: float = 2.0,
    header_lines: int = 0,
    shift: tuple[float, float] = (0.0, 0.0),
    start: int = 0,
    speed_of=None,
) -> Path:
    rows = []
    arc = 0.0
    step = 2.0 * math.pi * radius / points
    for index in range(points):
        angle = 2.0 * math.pi * ((index + start) % points) / points
        v = speed if speed_of is None else speed_of(index)
        rows.append(
            ";".join(
                f"{value:.9f}"
                for value in (
                    arc,
                    radius * math.cos(angle) + shift[0],
                    radius * math.sin(angle) + shift[1],
                    angle + math.pi / 2.0,
                    1.0 / radius,
                    v,
                    0.0,
                )
            )
        )
        arc += step
    head = ["# header line"] * header_lines
    path.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    return path


def state(t: float, s: float, d: float = 0.0) -> dict:
    return {
        "record_type": "event",
        "stamp": {"sec": int(t), "nanosec": int(round((t % 1) * 1e9))},
        "topic": STATE,
        "payload": {"s": s % LENGTH, "d": d},
    }


def status(t: float, reason: int, clamps: int = 0) -> dict:
    return {
        "record_type": "event",
        "stamp": {"sec": int(t), "nanosec": int(round((t % 1) * 1e9))},
        "topic": STATUS,
        "payload": {"reason": reason, "active_clamps": clamps},
    }


def driving_then_frozen(freeze_at: float = 20.0, end: float = 40.0) -> list:
    events = []
    t = 0.5
    while t <= end:
        events.append(state(t, 3.0 * min(t, freeze_at)))
        t += 0.1
    return events


# CHECK-1440 -------------------------------------------------------------


def test_check_1440_circle_geometry(tmp_path: Path) -> None:
    geometry = raceline_geometry(circle_csv(tmp_path / "c.csv"))
    expected = 2.0 * math.pi * 5.0
    assert geometry["length_m"] == pytest.approx(expected, rel=5e-4)
    assert geometry["max_abs_kappa"] == pytest.approx(0.2)
    assert geometry["lap_estimate_s"] == pytest.approx(expected / 2.0, rel=5e-4)


# CHECK-1450 -------------------------------------------------------------


def outcome_of(events, text="", window=WINDOW) -> dict:
    return run_outcome(events, text, LENGTH, window)


def test_check_1450_frozen_tail_without_latch_is_dnf() -> None:
    result = outcome_of(driving_then_frozen())
    assert result["outcome"] == "dnf"
    assert result["distance_m"] == pytest.approx(3.0 * (20.0 - 0.5), abs=1e-6)


@pytest.mark.parametrize(("reason", "clamps"), [(2, 4), (0, 4)])
def test_check_1450_command_limit_with_frozen_tail_is_dnf(
    reason, clamps
) -> None:
    events = driving_then_frozen() + [
        status(10.0, reason, clamps),
        status(30.0, reason, clamps),
    ]
    assert outcome_of(events)["outcome"] == "dnf"


def test_check_1450_track_limit_with_frozen_tail_is_dnf() -> None:
    events = driving_then_frozen() + [status(30.0, 1)]
    assert outcome_of(events)["outcome"] == "dnf"


@pytest.mark.parametrize(
    ("reason", "clamps"), [(3, 0), (4, 0), (2, 64), (0, 64)]
)
def test_check_1450_supervisor_latch_is_latched(reason, clamps) -> None:
    events = driving_then_frozen() + [status(12.0, reason, clamps)]
    assert outcome_of(events)["outcome"] == "latched"


def test_check_1450_status_from_the_clock_zero_hold_is_ignored() -> None:
    """N1: a latch reason published during the hold (stamp 0) is not the
    run's; the same reason after the reset is."""
    held = driving_then_frozen() + [status(0.0, 3)]
    assert outcome_of(held)["outcome"] == "dnf"
    after = driving_then_frozen() + [status(0.0, 3), status(12.0, 4)]
    assert outcome_of(after)["outcome"] == "latched"


def test_check_1450_observer_text_is_never_read() -> None:
    text = "first non-NONE status=REASON_COMMAND_LIMIT latched"
    result = outcome_of(driving_then_frozen(), text)
    assert result["outcome"] == "dnf"
    assert result["observer_text"] == text


def test_check_1450_still_moving_is_budget() -> None:
    result = outcome_of(driving_then_frozen(freeze_at=1e9, end=30.0))
    assert result["outcome"] == "budget"


def test_check_1450_distance_wraps_across_s_zero() -> None:
    events = []
    t = 0.5
    s = LENGTH - 2.0
    while t <= 30.0:
        events.append(state(t, s))
        s = min(s + 0.5, LENGTH + 3.0)
        t += 0.1
    result = outcome_of(events)
    assert result["outcome"] == "dnf"
    assert result["distance_m"] == pytest.approx(5.0, abs=1e-6)


def test_check_1450_held_at_zero_samples_are_ignored() -> None:
    """The sim publishes at /clock 0 before and at ``~/reset`` (K2).

    Only the last stamp-0 sample is the reset pose; distance counts from it.
    """
    events = [state(0.0, 10.0), state(0.0, 50.0)]
    events += [state(0.01 * i, 50.0 + 0.3 * i) for i in range(1, 400)]
    events += [state(0.01 * i, 50.0 + 0.3 * 399) for i in range(400, 700)]
    result = outcome_of(events, window=1.0)
    assert result["outcome"] == "dnf"
    assert result["distance_m"] == pytest.approx(0.3 * 399)


def test_check_1450_truncated_final_line_parses(tmp_path: Path) -> None:
    good = json.dumps(state(1.0, 1.0))
    path = tmp_path / "r.jsonl"
    path.write_text(
        json.dumps({"record_type": "manifest", "seed": 1})
        + "\n"
        + good
        + "\n"
        + good[: len(good) // 2],
        encoding="utf-8",
    )
    assert len(read_recording_tolerant(path)) == 1
    assert read_manifest(path)["seed"] == 1


def test_check_1450_truncated_middle_line_raises(tmp_path: Path) -> None:
    good = json.dumps(state(1.0, 1.0))
    path = tmp_path / "r.jsonl"
    path.write_text(good[:10] + "\n" + good + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_recording_tolerant(path)


def completed(vehicle, line, seed, lap) -> dict:
    return {
        "vehicle": vehicle,
        "line": line,
        "seed": seed,
        "outcome": "completed",
        "metrics": {"lap_time": lap, "collision_count": 0},
    }


def dnf(vehicle, line, seed, distance) -> dict:
    return {
        "vehicle": vehicle,
        "line": line,
        "seed": seed,
        "outcome": "dnf",
        "distance_m": distance,
    }


def test_check_1450_aggregation_never_shows_a_dnf_as_a_number() -> None:
    runs = [
        completed("v", "centerline", 1, 100.0),
        completed("v", "centerline", 2, 110.0),
        dnf("v", "centerline", 3, 40.0),
        dnf("v", "centerline", 4, 55.0),
    ]
    (row,) = summarise(runs)
    assert (row["n_completed"], row["n_total"]) == (2, 4)
    assert (row["lap_min"], row["lap_max"]) == (100.0, 110.0)
    assert row["lap_median"] == 105.0
    assert (row["dnf_min_m"], row["dnf_max_m"]) == (40.0, 55.0)
    (all_dnf,) = summarise([dnf("v", "mincurv", s, 10.0) for s in (1, 2)])
    assert all_dnf["n_completed"] == 0
    assert all_dnf["lap_min"] is None
    assert all_dnf["lap_median"] is None
    assert all_dnf["lap_max"] is None
    assert all_dnf["collisions"] is None


# CHECK-1460 -------------------------------------------------------------

VERSIONS = {"gym": "gym-v1", "default": "default-v1"}
EXPECTED = {
    "vehicles": VERSIONS,
    "default_vehicle": "default",
    "seeds": [1, 2],
    "rows": {"gym": ["centerline"], "default": ["centerline"]},
}
GOOD_METRICS = {
    "lap_time": 100.0,
    "minimum_wall_clearance": 0.5,
    "maximum_tracking_error": 0.4,
    "p95_tracking_error": 0.3,
    "control_saturation_events": 0,
    "collision_count": 0,
}


def good_run(vehicle="default", seed=1, **override) -> dict:
    run = {
        "vehicle": vehicle,
        "line": "centerline",
        "seed": seed,
        "outcome": "completed",
        "metrics": {
            **GOOD_METRICS,
            "vehicle_parameter_version": VERSIONS[vehicle],
        },
        "manifest_version": VERSIONS[vehicle],
    }
    run.update(override)
    return run


def all_good() -> list:
    return [good_run(v, s) for v in VERSIONS for s in (1, 2)]


def gym_dnf(seed: int) -> dict:
    return {
        "vehicle": "gym",
        "line": "centerline",
        "seed": seed,
        "outcome": "dnf",
        "distance_m": 12.0,
        "manifest_version": "gym-v1",
    }


def test_check_1460_clean_set_has_no_failures() -> None:
    assert structural_failures(all_good(), EXPECTED) == []


def test_check_1460_gym_limits_dnf_alone_is_not_a_failure() -> None:
    runs = [good_run("default", 1), good_run("default", 2)]
    runs += [gym_dnf(1), gym_dnf(2)]
    assert structural_failures(runs, EXPECTED) == []


def failures_with(replacement: dict, drop=None) -> list:
    runs = [r for r in all_good() if (r["vehicle"], r["seed"]) != drop]
    if drop is None:
        runs = [r for r in runs if (r["vehicle"], r["seed"]) != ("default", 1)]
    return structural_failures(runs + [replacement], EXPECTED)


def test_check_1460_non_finite_metric() -> None:
    metrics = {**good_run()["metrics"], "lap_time": float("nan")}
    found = failures_with(good_run(metrics=metrics))
    assert any("lap_time" in line for line in found)


def test_check_1460_missing_row_and_seed() -> None:
    runs = [r for r in all_good() if (r["vehicle"], r["seed"]) != ("gym", 2)]
    found = structural_failures(runs, EXPECTED)
    assert len(found) == 1
    assert "missing" in found[0]


def test_check_1460_wrong_metrics_version() -> None:
    metrics = {**good_run()["metrics"], "vehicle_parameter_version": "gym-v1"}
    found = failures_with(good_run(metrics=metrics))
    assert any("default-v1" in line for line in found)


def test_check_1460_wrong_manifest_version_on_a_dnf() -> None:
    wrong = {**gym_dnf(2), "manifest_version": "default-v1"}
    runs = [r for r in all_good() if (r["vehicle"], r["seed"]) != ("gym", 2)]
    found = structural_failures(runs + [wrong], EXPECTED)
    assert any("gym-v1" in line for line in found)


def test_check_1460_infrastructure_timeout() -> None:
    bad = good_run(outcome="infrastructure", error="~/reset timed out")
    assert any("infrastructure" in x for x in failures_with(bad))


@pytest.mark.parametrize("outcome", ["latched", "budget"])
def test_check_1460_latched_or_budget_on_a_gym_vehicle(outcome) -> None:
    run = {**gym_dnf(2), "outcome": outcome}
    runs = [r for r in all_good() if (r["vehicle"], r["seed"]) != ("gym", 2)]
    found = structural_failures(runs + [run], EXPECTED)
    assert any(outcome in line for line in found)


def test_check_1460_default_vehicle_dnf_fails() -> None:
    run = {
        **gym_dnf(1),
        "vehicle": "default",
        "manifest_version": "default-v1",
    }
    found = failures_with(run)
    assert any("default" in line and "dnf" in line for line in found)


# CHECK-1470 -------------------------------------------------------------


def test_check_1470_shifted_line(tmp_path: Path) -> None:
    a = circle_csv(tmp_path / "a.csv")
    b = circle_csv(tmp_path / "b.csv", shift=(0.03, 0.0))
    result = compare_lines(a, b)
    assert result["max_xy_m"] == pytest.approx(0.03, abs=1e-6)
    assert result["max_dv_mps"] == pytest.approx(0.0, abs=1e-9)


def test_check_1470_reindexed_line_is_identical(tmp_path: Path) -> None:
    a = circle_csv(tmp_path / "a.csv")
    b = circle_csv(tmp_path / "b.csv", start=7)
    result = compare_lines(a, b)
    assert result["max_xy_m"] == pytest.approx(0.0, abs=1e-6)


def test_check_1470_speed_difference(tmp_path: Path) -> None:
    a = circle_csv(tmp_path / "a.csv")
    b = circle_csv(
        tmp_path / "b.csv", speed_of=lambda i: 2.0 + (0.25 if i == 40 else 0.0)
    )
    assert compare_lines(a, b)["max_dv_mps"] == pytest.approx(0.25)


def test_check_1470_row_count_mismatch_raises(tmp_path: Path) -> None:
    a = circle_csv(tmp_path / "a.csv", points=99)
    b = circle_csv(tmp_path / "b.csv", points=100)
    with pytest.raises(ValueError, match="99"):
        compare_lines(a, b)


# CHECK-1480 -------------------------------------------------------------


def provenance_doc() -> dict:
    return {
        "format_version": 1,
        "track": "spielberg",
        "source": {"path": "m.yaml", "sha256": "aa"},
        "ground_truth": {"path": "t.yaml", "sha256": "bb"},
        "ground_truth_map": {"path": "g.yaml", "sha256": "cc"},
        "vehicle": {"path": "v.yaml", "sha256": "dd"},
        "code": {"raceline/verify.py": "old", "raceline/tum.py": "same"},
        "tum": {"tph": "0.78"},
        "parameters": {"margin": 0.3, "start_pose": [0.0, 0.0, -2.879]},
        "verdict": {"ok": True, "max_abs_kappa": 0.4997, "tips": []},
        "command": "python -m raceline --map m.yaml --timeout 1800",
    }


def test_check_1480_parameter_off_by_1e12_is_a_difference() -> None:
    fresh = provenance_doc()
    fresh["parameters"]["margin"] = 0.3 + 1e-12
    result = provenance_diff(provenance_doc(), fresh)
    assert result["differences"]


def test_check_1480_verdict_is_reported_not_compared() -> None:
    fresh = provenance_doc()
    fresh["verdict"]["max_abs_kappa"] += 1e-4
    result = provenance_diff(provenance_doc(), fresh)
    assert result["differences"] == []
    assert result["verdict_deltas"]["max_abs_kappa"] == pytest.approx(1e-4)


def test_check_1480_code_drift_is_separate() -> None:
    fresh = provenance_doc()
    fresh["code"]["raceline/verify.py"] = "new"
    result = provenance_diff(provenance_doc(), fresh)
    assert result["differences"] == []
    assert list(result["code_drift"]) == ["raceline/verify.py"]


def test_check_1480_out_dir_in_the_command_is_normalised() -> None:
    fresh = provenance_doc()
    fresh["command"] += " --out-dir /tmp/x"
    assert provenance_diff(provenance_doc(), fresh)["differences"] == []


def test_check_1480_a_changed_input_hash_is_a_difference() -> None:
    fresh = provenance_doc()
    fresh["source"]["sha256"] = "zz"
    assert provenance_diff(provenance_doc(), fresh)["differences"]


# CHECK-1490 -------------------------------------------------------------


def test_check_1490_argv_from_command(tmp_path: Path) -> None:
    doc = {"command": "python -m raceline --map a.yaml --vehicle v.yaml"}
    assert regeneration_argv(doc, tmp_path) == [
        "python",
        "-m",
        "raceline",
        "--map",
        "a.yaml",
        "--vehicle",
        "v.yaml",
        "--out-dir",
        str(tmp_path),
    ]


def test_check_1490_foreign_prefix_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="python -m raceline"):
        regeneration_argv({"command": "rm -rf / --map a"}, tmp_path)


def test_check_1490_existing_out_dir_raises(tmp_path: Path) -> None:
    doc = {"command": "python -m raceline --map a --out-dir /x"}
    with pytest.raises(ValueError, match="out-dir"):
        regeneration_argv(doc, tmp_path)


def test_check_1490_normalise_round_trip() -> None:
    command = "python -m raceline --map a.yaml --timeout 1800"
    assert normalise_command(command) == normalise_command(
        command + " --out-dir /tmp/x"
    )
    assert normalise_command(command) == command


# CHECK-1560 / CHECK-1570 -----------------------------------------------


def test_check_1560_reference_is_dropped_like_out_dir() -> None:
    base = "python -m raceline --map a.yaml --optimizer tum_mintime"
    with_reference = base + " --reference config/x/reference/tum_mintime.csv"
    assert normalise_command(with_reference) == normalise_command(base)
    assert normalise_command(base + " --out-dir /t --reference r.csv") == (
        normalise_command(base)
    )
    # The `=` spelling is dropped the same way.
    assert normalise_command(
        base + " --out-dir=/t --reference=r.csv"
    ) == normalise_command(base)
    # A neighbouring option is kept, and so is a value that merely looks alike.
    other = base + " --timeout 1800 --name reference"
    assert normalise_command(other) == other


def _doc() -> dict:
    return {
        "tum": {"global-racetrajectory": "pin-a", "trajectory-planning": "x"},
        "code": {"a.py": "1", "b.py": "2", "other.py": "9"},
    }


def test_check_1570_unchanged_code_reports_nothing() -> None:
    now = {"tum": _doc()["tum"], "code": {"a.py": "1", "b.py": "2"}}
    assert mintime_code_changed(_doc(), now) == []


def test_check_1570_names_each_changed_pin_and_blob() -> None:
    now = {
        "tum": {"global-racetrajectory": "pin-b", "trajectory-planning": "x"},
        "code": {"a.py": "1", "b.py": "changed"},
    }
    assert mintime_code_changed(_doc(), now) == [
        "tum:global-racetrajectory",
        "code:b.py",
    ]


def test_check_1570_a_file_new_to_the_set_and_a_dropped_pin_count() -> None:
    now = {"tum": {"global-racetrajectory": "pin-a"}, "code": {"new.py": "1"}}
    assert mintime_code_changed(_doc(), now) == [
        "tum:trajectory-planning",
        "code:new.py",
    ]


# CHECK-1500 -------------------------------------------------------------


def test_check_1500_absent_directory_is_none(tmp_path: Path) -> None:
    assert upstream_reference(tmp_path / "nope", "Spielberg") is None


def test_check_1500_empty_directory_is_none(tmp_path: Path) -> None:
    assert upstream_reference(tmp_path, "Spielberg") is None


def test_check_1500_directory_without_the_track_is_none(tmp_path: Path) -> None:
    (tmp_path / "Monza").mkdir()
    assert upstream_reference(tmp_path, "Spielberg") is None


def test_check_1500_three_header_lines_parse(tmp_path: Path) -> None:
    folder = tmp_path / "Spielberg"
    folder.mkdir()
    circle_csv(folder / "Spielberg_raceline.csv", header_lines=3)
    reference = upstream_reference(tmp_path, "Spielberg")
    assert reference["length_m"] == pytest.approx(2.0 * math.pi * 5.0, rel=5e-4)
    assert reference["max_abs_kappa"] == pytest.approx(0.2)
    assert "upstream" in reference["label"]


def test_check_1500_headerless_file_parses_the_same(tmp_path: Path) -> None:
    folder = tmp_path / "Spielberg"
    folder.mkdir()
    circle_csv(folder / "Spielberg_raceline.csv", header_lines=0)
    reference = upstream_reference(tmp_path, "Spielberg")
    assert reference["lap_estimate_s"] == pytest.approx(math.pi * 5.0, rel=5e-4)


# CHECK-1550 -------------------------------------------------------------


def test_check_1550_regeneration_record_must_be_fresh(tmp_path: Path) -> None:
    import os

    path = tmp_path / "regeneration.json"
    assert read_regeneration(path, 0.0) == {}
    path.write_text(json.dumps({"line": {"ok": True}}), encoding="utf-8")
    os.utime(path, (1000.0, 1000.0))
    assert read_regeneration(path, 2000.0) == {}
    assert read_regeneration(path, 1000.0) == {"line": {"ok": True}}
    assert read_regeneration(path, 500.0) == {"line": {"ok": True}}


# CHECK-2954 -------------------------------------------------------------


def test_check_2954_regenerated_paths_follow_the_layout(
    tmp_path: Path,
) -> None:
    doc = {
        "source": {
            "path": "third_party/GR-roboracer-data/tracks/Spielberg/maps/"
            "slam_toolbox/res_0050/Spielberg.yaml"
        },
        "optimizer": "tum_mintime",
        "limit_set": "gym-nominal-std-const-v1",
    }
    folder = (
        tmp_path
        / "Spielberg"
        / "racelines"
        / "tum_mintime"
        / "gym-nominal-std-const-v1"
    )
    assert regenerated_paths(doc, tmp_path) == (
        folder / "raceline.csv",
        folder / "raceline.yaml",
    )


def test_check_2954_a_changed_limit_set_is_a_difference() -> None:
    fresh = provenance_doc()
    committed = provenance_doc()
    committed["limit_set"] = "gym-nominal-std-const-v1"
    fresh["limit_set"] = "gym-model-std-const-v1"
    result = provenance_diff(committed, fresh)
    assert any("limit_set" in line for line in result["differences"])


# CHECK-1580 -------------------------------------------------------------
# SIM-5040's own test function on synthetic records, with no solve: a changed
# TUM pin is reported, and everything else still fails it (#118).

SIM_5040 = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "nightly"
    / "test_sim_5040_raceline_regenerates.py"
)
SURVEY_MAP = (
    "third_party/GR-roboracer-data/tracks/Spielberg/maps/slam_toolbox/"
    "res_0050/Spielberg.yaml"
)
PIN_DIFFERENCES = [
    "tum.global_racetrajectory_optimization: 'aaa111' != 'bbb222'",
    "tum.trajectory_planning_helpers: '0.78' != '0.79'",
]
# Written out, not built from INPUT_KEYS, so a key removed there is noticed.
CHANGED_INPUTS = {
    "format_version": 2,
    "track": "monza",
    "vehicle_version": 2,
    "limit_set": "other-limits",
    "optimizer": "tum_mintime",
    "source": {"path": SURVEY_MAP, "sha256": "zz"},
    "ground_truth": {"path": "t.yaml", "sha256": "zz"},
    "ground_truth_map": {"path": "g.yaml", "sha256": "zz"},
    "vehicle": {"path": "v.yaml", "sha256": "zz"},
    "parameters": {"margin": 0.4},
    "command": "python -m raceline --map m.yaml --timeout 1801",
}


def survey_doc() -> dict:
    return {
        "format_version": 1,
        "track": "spielberg",
        "vehicle_version": 1,
        "limit_set": "gym-limits",
        "optimizer": "tum_mincurv",
        "source": {"path": SURVEY_MAP, "sha256": "aa"},
        "ground_truth": {"path": "t.yaml", "sha256": "bb"},
        "ground_truth_map": {"path": "g.yaml", "sha256": "cc"},
        "vehicle": {"path": "v.yaml", "sha256": "dd"},
        "code": {"raceline/verify.py": "same"},
        "tum": {
            "global_racetrajectory_optimization": "aaa111",
            "trajectory_planning_helpers": "0.78",
        },
        "parameters": {"margin": 0.3},
        "verdict": {"ok": True, "max_abs_kappa": 0.4997},
        "command": "python -m raceline --map m.yaml --timeout 1800",
    }


def bumped_doc() -> dict:
    doc = survey_doc()
    doc["tum"] = {
        "global_racetrajectory_optimization": "bbb222",
        "trajectory_planning_helpers": "0.79",
    }
    return doc


def run_sim_5040(
    monkeypatch,
    tmp_path: Path,
    fresh: dict,
    committed: dict | None = None,
    **line,
) -> dict:
    """Run the nightly test on a synthetic committed line against a fresh one
    drawn with ``line``, and return what it wrote to regeneration.json."""
    spec = importlib.util.spec_from_file_location("sim_5040", SIM_5040)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tracks = tmp_path / "tracks"
    folder = tracks / "Spielberg"
    folder.mkdir(parents=True)
    yaml_path = folder / "raceline.yaml"
    yaml_path.write_text(
        yaml.safe_dump(committed or survey_doc()), encoding="utf-8"
    )
    circle_csv(folder / "raceline.csv")
    fresh_csv = circle_csv(tmp_path / "fresh.csv", **line)

    report = tmp_path / "report"
    monkeypatch.setattr(
        module, "regenerate", lambda doc, out_dir: (fresh_csv, fresh, 0.0)
    )
    monkeypatch.setattr(module, "tum_python", lambda: "Python 3.8")
    monkeypatch.setattr(module, "TRACKS", tracks)
    monkeypatch.setattr(module, "REPORT_DIR", report)
    monkeypatch.setattr(module, "RECORDS", {})
    module.test_sim_5040_raceline_regenerates(yaml_path, tmp_path)
    records = json.loads(
        (report / "regeneration.json").read_text(encoding="utf-8")
    )
    return records["Spielberg/raceline.yaml"]


def test_check_1580_a_pin_bump_alone_is_reported(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    record = run_sim_5040(monkeypatch, tmp_path, bumped_doc())
    assert record["tum_differences"] == PIN_DIFFERENCES
    printed = capsys.readouterr().out
    for difference in PIN_DIFFERENCES:
        assert difference in printed


@pytest.mark.parametrize(
    "line, message",
    [
        ({"shift": (0.011, 0.0)}, "regenerated line is"),
        ({"speed": 2.011}, "regenerated speed differs"),
    ],
    ids=["position", "speed"],
)
def test_check_1580_a_moved_line_fails_despite_a_pin_bump(
    monkeypatch, tmp_path: Path, line: dict, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        run_sim_5040(monkeypatch, tmp_path, bumped_doc(), **line)


@pytest.mark.parametrize("key", list(CHANGED_INPUTS))
def test_check_1580_another_input_fails_despite_a_pin_bump(
    monkeypatch, tmp_path: Path, key: str
) -> None:
    fresh = bumped_doc()
    fresh[key] = CHANGED_INPUTS[key]
    with pytest.raises(AssertionError, match=f"""['"]{key}[.:]"""):
        run_sim_5040(monkeypatch, tmp_path, fresh)


def test_check_1580_a_source_off_the_survey_map_fails(
    monkeypatch, tmp_path: Path
) -> None:
    committed, fresh = survey_doc(), bumped_doc()
    committed["source"]["path"] = fresh["source"]["path"] = "m.yaml"
    with pytest.raises(AssertionError, match="is not a survey map"):
        run_sim_5040(monkeypatch, tmp_path, fresh, committed)

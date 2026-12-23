"""raceline_view: the relay's ROS-free core (JSONL tail, markers, pacing)."""

import json
import math
from pathlib import Path

import pytest
from roboracer_bringup import raceline_view as rv
from visualization_msgs.msg import Marker

MANIFEST = {"record_type": "manifest", "schema_version": 1, "writer": "x"}


def _line(record: dict) -> str:
    return json.dumps(record) + "\n"


def _iter(stage="mincurv_pass3", n=4, **fields) -> dict:
    record = {
        "stage": stage,
        "kind": "iter",
        "t_wall": 1.0,
        "iter": 0,
        "xy": [[float(i), 0.5 * i] for i in range(n)],
    }
    record.update(fields)
    return record


def _by_ns(array) -> dict:
    return {m.ns: m for m in array.markers}


def test_bringup_1850_tail_missing_file_is_empty(tmp_path: Path) -> None:
    """BRINGUP-1850: a file that does not exist yet polls to nothing."""
    tail = rv.JsonlTail(tmp_path / "later.jsonl")
    assert tail.poll() == []
    (tmp_path / "later.jsonl").write_text(_line(MANIFEST), encoding="utf-8")
    assert tail.poll() == []


def test_bringup_1850_tail_buffers_partial_line_and_follows_growth(
    tmp_path: Path,
) -> None:
    """BRINGUP-1850: half a record waits for its newline (gotcha 47); later
    polls return only what was appended; the manifest is not a record."""
    path = tmp_path / "live.jsonl"
    first = _iter(iter=0)
    second = _iter(iter=1)
    text = _line(first)
    path.write_text(_line(MANIFEST) + text[:10], encoding="utf-8")
    tail = rv.JsonlTail(path)
    assert tail.poll() == []
    with path.open("a", encoding="utf-8") as f:
        f.write(text[10:] + _line(second)[:7])
    assert tail.poll() == [first]
    assert tail.poll() == []
    with path.open("a", encoding="utf-8") as f:
        f.write(_line(second)[7:])
    assert tail.poll() == [second]


def test_bringup_1850_tail_refuses_unknown_schema(tmp_path: Path) -> None:
    """BRINGUP-1850: a manifest with another schema_version is an error."""
    path = tmp_path / "live.jsonl"
    path.write_text(_line({**MANIFEST, "schema_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        rv.JsonlTail(path).poll()


def test_bringup_1855_iter_line_follows_each_records_point_count() -> None:
    """BRINGUP-1855: a LINE_STRIP in `map`, one colour per point, drawn from
    that record alone, so a changed point count needs no special case."""
    state = rv.ViewState()
    for n in (4, 7, 3):
        line = _by_ns(rv.markers(_iter(n=n, kappa=[0.1] * n), state))["iter"]
        assert line.type == Marker.LINE_STRIP
        assert line.header.frame_id == "map"
        assert len(line.points) == n
        assert len(line.colors) == n


def test_bringup_1855_colour_range_is_fixed_per_stage() -> None:
    """BRINGUP-1855: the scale comes from the stage's first record, so the
    same |kappa| keeps its colour; a new stage takes a new scale. Accepts
    any mincurv_pass<k>; v and null (NaN/inf) values do not raise."""
    state = rv.ViewState()
    first = _iter(n=2, kappa=[0.0, 1.0])
    rv.markers(first, state)
    a = _by_ns(rv.markers(_iter(n=2, kappa=[0.0, 1.0]), state))["iter"]
    b = _by_ns(rv.markers(_iter(n=2, kappa=[-1.0, 5.0]), state))["iter"]
    assert (b.colors[0].r, b.colors[0].b) == (a.colors[1].r, a.colors[1].b)
    assert (b.colors[1].r, b.colors[1].b) == (a.colors[1].r, a.colors[1].b)
    rv.markers(_iter("mintime", n=2, v=[1.0, 9.0]), state)
    c = _by_ns(rv.markers(_iter("mintime", n=2, v=[1.0, None]), state))["iter"]
    assert len(c.colors) == 2


def test_bringup_1855_bounds_and_ghosts() -> None:
    """BRINGUP-1855: bounds and corridor appear on a bounds record and stay;
    the reference and the line before a pass_end are ghosts at alpha 0.3."""
    state = rv.ViewState()
    walls = {
        "left": [[0, 1], [1, 1]],
        "right": [[0, -1], [1, -1]],
        "corridor_left": [[0, 0.5], [1, 0.5]],
        "corridor_right": [[0, -0.5], [1, -0.5]],
    }
    array = rv.markers(
        {"stage": "mintime", "kind": "bounds", "t_wall": 0.0, **walls}, state
    )
    assert {"bounds_left", "bounds_right"} <= set(_by_ns(array))
    assert {"corridor_left", "corridor_right"} <= set(_by_ns(array))
    array = rv.markers(
        {
            "stage": "mintime",
            "kind": "reference",
            "t_wall": 0.0,
            "xy": [[0, 0]],
        },
        state,
    )
    assert _by_ns(array)["reference"].color.a == pytest.approx(0.3)
    rv.markers(_iter("mintime", n=5, v=[1.0] * 5), state)
    array = rv.markers(
        {"stage": "mintime", "kind": "pass_end", "t_wall": 2.0, "pass": 1},
        state,
    )
    ns = _by_ns(array)
    assert len(ns["ghost"].points) == 5
    assert ns["ghost"].color.a == pytest.approx(0.3)
    assert {"bounds_left", "corridor_left", "reference"} <= set(ns)
    assert all(m.header.frame_id == "map" for m in array.markers)


def test_bringup_1855_iteration_message_is_nan_where_absent() -> None:
    """BRINGUP-1855: an iter record becomes a RacelineIteration; a field the
    record lacks, or carries as null, is NaN (Foxglove Plot skips NaN)."""
    message = rv.iteration(
        _iter(
            "mintime",
            iter=12,
            objective=3.5,
            lap_time=None,
            dt_iter=0.01,
        )
    )
    assert (message.stage, message.iter) == ("mintime", 12)
    assert message.objective == 3.5
    assert message.dt_iter == 0.01
    assert math.isnan(message.lap_time)
    assert math.isnan(message.max_violation)
    assert math.isnan(message.curv_error_max)


def test_bringup_1860_pacer_delays_follow_t_wall_over_rate() -> None:
    """BRINGUP-1860: the first record waits 0, then the t_wall gap / rate."""
    pacer = rv.Pacer(2.0)
    assert pacer.delay(10.0) == 0.0
    assert pacer.delay(11.0) == pytest.approx(0.5)
    assert pacer.delay(11.0) == 0.0
    assert pacer.delay(10.0) == 0.0  # clock went back: no negative wait
    with pytest.raises(ValueError, match="rate"):
        rv.Pacer(0.0)


def test_bringup_1860_replay_waits_each_gap_before_its_record() -> None:
    """BRINGUP-1860: a record appears its own t_wall gap after the last one,
    not a gap early."""
    replay = rv.Replay(1.0)
    records = [_iter(iter=i, t_wall=t) for i, t in enumerate((10, 11, 15))]
    replay.extend(records)
    assert replay.release(100.0) == records[:1]
    assert replay.release(100.9) == []
    assert replay.release(101.0) == records[1:2]
    assert replay.release(104.9) == []
    assert replay.release(105.0) == records[2:]


def test_bringup_1860_replay_keeps_up_with_a_fast_solver() -> None:
    """BRINGUP-1860: records closer than the relay's 20 Hz tick are released
    together, so 75 Hz iterations replay in real time, without drift."""
    replay = rv.Replay(1.0)
    replay.extend([_iter(iter=i, t_wall=i / 75.0) for i in range(151)])
    released = []
    for tick in range(42):  # the last record is due at 2.0 s; one tick more
        released += replay.release(100.0 + tick / 20.0)
    assert [r["iter"] for r in released] == list(range(151))

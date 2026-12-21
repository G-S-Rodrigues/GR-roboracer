"""Tier 1: the live-view JSONL writers (schema v1).

The child's writer lives in the py3.8 ``tum_env`` script directory and is
loaded here by path, never put on ``sys.path`` (gotcha 24): it is plain stdlib.
"""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from raceline.vehicle import load_vehicle
from test_optimize import VEHICLES, _oval_track

from raceline import live_view, optimize

LIVE_SINK = Path(__file__).resolve().parents[1] / "tum_env" / "live_sink.py"


def _load_live_sink():
    spec = importlib.util.spec_from_file_location("_live_sink", LIVE_SINK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_raceline_1630_child_writer_manifest_flush_and_null(tmp_path):
    """RACELINE-1630: manifest first, one flushed line per record, NaN null."""
    ast.parse(LIVE_SINK.read_text(), feature_version=(3, 8))
    live_sink = _load_live_sink()
    path = tmp_path / "live.jsonl"

    sink = live_sink.LiveSink(str(path), "mintime")
    assert _lines(path) == [
        {"record_type": "manifest", "schema_version": 1, "writer": "tum_env"}
    ]
    sink(
        {
            "stage": "mintime",
            "iter": 3,
            "xy": np.array([[0.0, 1.0], [2.0, np.nan]]),
            "v": np.array([1.5, np.inf]),
            "objective": np.float64(12.5),
            "max_violation": float("-inf"),
        }
    )
    # Flushed: the record is on disk while the sink is still open.
    text = path.read_text()
    assert text.endswith("\n") and len(text.splitlines()) == 2
    record = _lines(path)[1]
    assert record["stage"] == "mintime" and record["kind"] == "iter"
    assert record["iter"] == 3
    assert record["xy"] == [[0.0, 1.0], [2.0, None]]
    assert record["v"] == [1.5, None]
    assert record["objective"] == 12.5
    assert record["max_violation"] is None
    assert record["dt_iter"] >= 0.0 and record["t_wall"] > 0.0
    assert "kappa" not in record and "lap_time" not in record

    sink.write("pass_end", verdict="ok")
    assert _lines(path)[2]["kind"] == "pass_end"
    sink.close()

    # A second child run appends to the same file: no second manifest.
    with live_sink.LiveSink(str(path), "mincurv_pass2") as again:
        again({"iter": 1, "kappa": np.zeros(2), "curv_error_max": 0.1})
    lines = _lines(path)
    assert [r.get("record_type") for r in lines].count("manifest") == 1
    assert lines[-1]["stage"] == "mincurv_pass2"
    assert lines[-1]["kappa"] == [0.0, 0.0]


def test_raceline_1635_parent_and_child_share_schema_version(tmp_path):
    """RACELINE-1635: one SCHEMA_VERSION; the child's is read by ast."""
    tree = ast.parse(LIVE_SINK.read_text())
    child = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "SCHEMA_VERSION"
            for t in node.targets
        )
    ]
    assert child == [live_view.SCHEMA_VERSION]

    path = tmp_path / "live.jsonl"
    live_view.write_event(path, "mintime", "bounds", left=np.ones((2, 2)))
    live_view.write_event(path, "mintime", "stage_end", verdict="ok")
    lines = _lines(path)
    assert lines[0] == {
        "record_type": "manifest",
        "schema_version": live_view.SCHEMA_VERSION,
        "writer": "raceline",
    }
    assert lines[1]["left"] == [[1.0, 1.0], [1.0, 1.0]]
    assert [r.get("kind") for r in lines[1:]] == ["bounds", "stage_end"]


# -- D10: the view changes nothing (RACELINE-1660, 1665; real TUM) -----------


def _csv_bytes(line, path):
    return optimize.write_raceline_csv(line, path).read_bytes()


@pytest.fixture(scope="module")
def real_runs(tmp_path_factory):
    """The oval through real TUM with and without ``live_view``, one thread.

    The chain seeds from the file it wrote on disk in both runs (gotcha 43).
    One thread so the iteration path is bitwise repeatable (B3's 4060).
    """
    root = tmp_path_factory.mktemp("d10")
    out = {"root": root}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OPENBLAS_NUM_THREADS", "1")
        mp.setattr(optimize, "MINTIME_THREADS", 1)
        vehicle = load_vehicle(VEHICLES / "f1tenth_gym_limits.yaml")
        for tag in ("plain", "view"):
            view = None if tag == "plain" else root / "view.jsonl"
            line = optimize.optimize(
                _oval_track(),
                vehicle,
                "tum_mincurv_iqp",
                margin=0.1,
                passes=2,
                timeout=300,
                live_view=view,
            )
            out[f"mincurv_{tag}"] = _csv_bytes(line, root / f"mc_{tag}.csv")
            ref = root / f"ref_{tag}.csv"
            line, status = optimize.mintime_chain(
                _oval_track(),
                vehicle,
                optimize.DEFAULT_MARGINS["tum_mintime"],
                600,
                reference_out=ref,
                live_view=None if tag == "plain" else root / "chain.jsonl",
            )
            out[f"ref_{tag}"] = ref.read_bytes()
            out[f"mintime_{tag}"] = _csv_bytes(line, root / f"mt_{tag}.csv")
            out[f"iters_{tag}"] = status["iterations"]
    return out


def test_raceline_1660_the_view_leaves_every_csv_and_iteration_count_alone(
    real_runs,
):
    r = real_runs
    assert r["mincurv_view"] == r["mincurv_plain"]
    assert r["ref_view"] == r["ref_plain"]
    assert r["mintime_view"] == r["mintime_plain"]
    print(f"mintime iterations {r['iters_plain']} / {r['iters_view']}")
    assert r["iters_view"] == r["iters_plain"]


def test_raceline_1665_the_real_jsonl_is_whole_and_every_stage_iterates(
    real_runs,
):
    root = real_runs["root"]
    for name, stages in (
        ("view.jsonl", {"mincurv_pass1", "mincurv_pass2"}),
        ("chain.jsonl", {"mintime_seed", "mintime"}),
    ):
        records = _lines(root / name)  # every line parses
        assert records[0]["record_type"] == "manifest"
        assert records[0]["schema_version"] == 1
        body = records[1:]
        assert {r["stage"] for r in body} >= stages
        for stage in {r["stage"] for r in body}:
            iters = [
                r for r in body if r["stage"] == stage and r["kind"] == "iter"
            ]
            print(f"{name} {stage}: {len(iters)} iter records")
            assert len(iters) >= 1, stage

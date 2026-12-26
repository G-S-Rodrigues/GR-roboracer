"""Tier 1: the ``python -m raceline`` runner, with TUM stubbed."""

import argparse
import csv
import dataclasses
import functools
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import raceline.__main__ as runner
import test_active_limits
import test_extract
import test_smoke
import test_verify
import yaml
from raceline.track import Track, write_track
from raceline.vehicle import load_vehicle

from raceline import diagnose, limits, optimize, tum, verify

VEHICLES = Path(__file__).resolve().parents[2] / "config" / "vehicles"
DEFAULT = str(VEHICLES / "f1tenth_default.yaml")
OPTIMIZER_PY = Path(optimize.__file__)
REPO_ROOT = Path(__file__).resolve().parents[2]
LIMIT_SET = "gym-nominal-std-const-v1"
D9_KEYS = {
    "format_version",
    "track",
    "vehicle_version",
    "limit_set",
    "optimizer",
    "source",
    "ground_truth",
    "vehicle",
    "code",
    "tum",
    "parameters",
    "verdict",
    "command",
}


REAL_PLOT_WRITE = diagnose.write
PNGS = diagnose.PNG_NAMES


@pytest.fixture(autouse=True)
def _no_plots(monkeypatch):
    """The runner plots by default; these tests are about the rest, and a
    plot costs seconds. The plot tests put the real writer back."""
    calls = []
    monkeypatch.setattr(
        runner.diagnose, "write", lambda *a, **k: calls.append(a) or []
    )
    return calls


def _feasible_tum(calls=None, shift=0.0):
    """A run_tum stand-in: the line is the file's own centerline."""

    def fake(track_csv, inputs_dir, curv_opt_type, safety_width, timeout=None):
        if calls is not None:
            calls.append(Path(track_csv))
        xy = np.loadtxt(track_csv, delimiter=",")[:, :2] + [shift, 0.0]
        line = test_verify._line_from_xy(xy, v=3.0)
        rows = np.column_stack(
            [line.s, line.x, line.y, line.psi - np.pi / 2, line.kappa]
            + [line.v, line.a]
        )
        closing = rows[:1].copy()
        closing[0, 0] = line.s[-1] + np.hypot(*(xy[0] - xy[-1]))
        return np.vstack([rows, closing])

    return fake


def _oval_yaml(tmp_path) -> Path:
    xy = test_smoke._oval()
    n = len(xy)
    track = Track(
        "oval",
        xy,
        np.zeros(n),
        np.full(n, test_smoke.W_LEFT),
        np.full(n, test_smoke.W_RIGHT),
    )
    return write_track(track, tmp_path / "oval.yaml")


def _write_map(grid, tmp_path, stem="ring") -> Path:
    px = np.full(grid.data.shape, 128, dtype=np.uint8)
    px[grid.data == 0] = 255
    px[grid.data == 100] = 0
    cv2.imwrite(str(tmp_path / f"{stem}.png"), px[::-1])
    path = tmp_path / f"{stem}.yaml"
    path.write_text(
        f"image: {stem}.png\nresolution: {grid.resolution}\n"
        f"origin: [{grid.origin.x}, {grid.origin.y}, 0.0]\nnegate: 0\n"
        "occupied_thresh: 0.65\nfree_thresh: 0.25\n"
    )
    return path


def _argv(tmp_path, *extra):
    return [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mincurv_iqp",
        "--limit-set",
        LIMIT_SET,
        "--margin",
        "0.1",
        "--out-dir",
        str(tmp_path / "out"),
        *extra,
    ]


def _blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_raceline_1385_a_track_run_writes_the_csv_and_provenance(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    code = runner.main(_argv(tmp_path, "--track", str(oval)))
    assert code == 0
    folder = (
        tmp_path / "out" / "oval" / "racelines" / "tum_mincurv_iqp" / LIMIT_SET
    )
    with (folder / "raceline.csv").open() as f:
        rows = list(csv.reader(f, delimiter=";"))
    assert len(rows) == len(test_smoke._oval())
    assert all(len(r) == 7 for r in rows)
    assert float(rows[0][0]) == 0.0
    doc = yaml.safe_load((folder / "raceline.yaml").read_text())
    assert set(doc) >= D9_KEYS
    digest = hashlib.sha256(oval.read_bytes()).hexdigest()
    assert doc["source"]["sha256"] == digest
    assert doc["code"]["raceline/optimize.py"] == _blob(OPTIMIZER_PY)
    assert doc["parameters"]["margin"] == 0.1
    assert doc["verdict"]["ok"] is True


def _ring_args(tmp_path):
    grid = test_extract._ring()
    start = test_extract._ring_start()
    return _write_map(grid, tmp_path), [
        "--start-pose",
        str(start.x),
        str(start.y),
        str(start.yaw),
        "--direction",
        "ccw",
    ]


def test_raceline_1387_walls_reach_the_extractor_and_the_yaml(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    seen = []
    for name in ("extract_track", "track_bounds"):
        real = getattr(runner, name)

        def recorder(*a, _real=real, _name=name, **k):
            seen.append((_name, k.get("walls")))
            return _real(*a, **k)

        monkeypatch.setattr(runner, name, recorder)
    ring, pose = _ring_args(tmp_path)
    args = _argv(tmp_path, "--map", str(ring), *pose)
    assert runner.main([*args, "--walls", "non_free"]) == 0
    assert seen == [("extract_track", "non_free"), ("track_bounds", "non_free")]
    doc = yaml.safe_load(
        (
            tmp_path
            / "out"
            / "ring"
            / "racelines"
            / "tum_mincurv_iqp"
            / LIMIT_SET
            / "raceline.yaml"
        ).read_text()
    )
    assert doc["parameters"]["walls"] == "non_free"
    assert doc["verdict"]["unobserved_share"]["input"] == 0.0
    seen.clear()
    assert runner.main(args) == 0
    assert seen == [("extract_track", "observed"), ("track_bounds", "observed")]


def test_raceline_1392_an_unobserved_map_is_refused_with_exit_3(
    monkeypatch, tmp_path, capsys
):
    calls = []
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(calls))
    grid = test_extract._ring(xmax=5.6)
    ring = _write_map(grid, tmp_path)
    start = test_extract._ring_start()
    args = _argv(
        tmp_path,
        "--map",
        str(ring),
        "--start-pose",
        str(start.x),
        str(start.y),
        str(start.yaw),
        "--direction",
        "ccw",
    )
    assert runner.main(args) == 3
    err = capsys.readouterr().err
    assert "input:" in err and "unobserved" in err
    assert not (tmp_path / "out").exists()
    assert calls == []


def test_raceline_1390_a_line_the_verifier_rejects_is_not_written(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(shift=20.0))
    oval = _oval_yaml(tmp_path)
    assert runner.main(_argv(tmp_path, "--track", str(oval))) == 2
    assert "outside" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["malformed", "figure_eight"])
def test_raceline_1392_a_bad_track_input_exits_3_too(
    monkeypatch, tmp_path, capsys, kind
):
    calls = []
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(calls))
    if kind == "malformed":
        bad = tmp_path / "bad.yaml"
        bad.write_text("format_version: 2\n")
    else:
        bad = write_track(test_verify._figure_eight(), tmp_path / "bad.yaml")
    assert runner.main(_argv(tmp_path, "--track", str(bad))) == 3
    assert "input:" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    assert calls == []


def test_raceline_1388_the_ground_truth_map_gives_cells_to_that_set_only(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    recorded = []
    real = runner.verify.verify

    def recorder(line, vehicle, walls, reference):
        recorded.extend(walls)
        return real(line, vehicle, walls, reference)

    monkeypatch.setattr(runner.verify, "verify", recorder)
    ring, _ = _ring_args(tmp_path)
    grid = test_extract._ring()
    oval = _oval_yaml(tmp_path)
    args = _argv(tmp_path, "--track", str(oval))
    assert runner.main([*args, "--ground-truth-map", str(ring)]) == 0
    by_name = {w.name: w for w, _ in recorded}
    assert by_name["input"].cells is None
    cells = by_name["ground_truth"].cells
    assert cells.resolution == grid.resolution
    assert len(cells.centres) == int((grid.data == 100).sum())
    folder = (
        tmp_path / "out" / "oval" / "racelines" / "tum_mincurv_iqp" / LIMIT_SET
    )
    doc = yaml.safe_load((folder / "raceline.yaml").read_text())
    gt_map = doc["ground_truth_map"]
    assert gt_map["path"] == str(ring)
    assert gt_map["sha256"] == hashlib.sha256(ring.read_bytes()).hexdigest()
    png = ring.with_suffix(".png")
    assert (
        gt_map["image_sha256"] == hashlib.sha256(png.read_bytes()).hexdigest()
    )
    assert doc["verdict"]["tips"]["ground_truth"] == []


def test_raceline_1388_a_ground_truth_map_needs_ground_truth_walls(
    monkeypatch, tmp_path, capsys
):
    calls = []
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(calls))
    ring, pose = _ring_args(tmp_path)
    args = _argv(tmp_path, "--map", str(ring), *pose)
    assert runner.main([*args, "--ground-truth-map", str(ring)]) == 3
    err = capsys.readouterr().err
    assert "input:" in err and "--ground-truth-map" in err
    assert not (tmp_path / "out").exists()
    assert calls == []


# -- plots (RACELINE-1470) ---------------------------------------------------


def _plotted(directory: Path) -> bool:
    return all((directory / name).is_file() for name in (*PNGS, "profile.npz"))


def test_raceline_1470_a_written_line_is_plotted_to_the_plot_dir(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner.diagnose, "write", REAL_PLOT_WRITE)
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    plots = tmp_path / "plots"
    oval = _oval_yaml(tmp_path)
    argv = _argv(tmp_path, "--track", str(oval), "--plots", str(plots))
    assert runner.main(argv) == 0
    assert _plotted(plots)
    folder = (
        tmp_path / "out" / "oval" / "racelines" / "tum_mincurv_iqp" / LIMIT_SET
    )
    assert sorted(p.name for p in folder.iterdir()) == [
        "limits.md",
        "raceline.csv",
        "raceline.yaml",
    ]


def test_raceline_1470_a_rejected_line_is_plotted_and_not_written(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner.diagnose, "write", REAL_PLOT_WRITE)
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(shift=20.0))
    plots = tmp_path / "plots"
    oval = _oval_yaml(tmp_path)
    argv = _argv(tmp_path, "--track", str(oval), "--plots", str(plots))
    assert runner.main(argv) == 2
    assert _plotted(plots)
    assert not (tmp_path / "out").exists()


def test_raceline_1470_the_default_plot_dir_is_the_log_tree(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner.diagnose, "write", REAL_PLOT_WRITE)
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    monkeypatch.setattr(runner, "DEFAULT_PLOTS", tmp_path / "log")
    oval = _oval_yaml(tmp_path)
    assert runner.main(_argv(tmp_path, "--track", str(oval))) == 0
    assert _plotted(tmp_path / "log" / "oval" / "tum_mincurv_iqp" / LIMIT_SET)
    assert runner.DEFAULT_OUT not in runner.DEFAULT_PLOTS.parents


def test_raceline_1470_no_plots_writes_none(monkeypatch, tmp_path, _no_plots):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    argv = _argv(tmp_path, "--track", str(oval), "--no-plots")
    assert runner.main(argv) == 0
    assert _no_plots == []


# -- the min-time optimizer through the CLI (RACELINE-1445) ------------------

SOLVER = {"status": "Solve_Succeeded", "iterations": 7, "wall_time_s": 1.5}


def _feasible_mintime(calls=None):
    """A run_tum_mintime stand-in: the line is the reference track's own."""

    def fake(track_csv, inputs_dir, safety_width, seed_csv, options, timeout):
        if calls is not None:
            calls.append(Path(seed_csv))
        rows = _feasible_tum()(track_csv, inputs_dir, "mintime", safety_width)
        return rows, dict(SOLVER)

    return fake


def _mintime_argv(tmp_path, out, *extra):
    return [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mintime",
        "--limit-set",
        LIMIT_SET,
        "--out-dir",
        str(out),
        *extra,
    ]


def _run_mintime(monkeypatch, tmp_path, out, *extra):
    mincurv_calls, mintime_calls = [], []
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(mincurv_calls))
    monkeypatch.setattr(
        optimize, "run_tum_mintime", _feasible_mintime(mintime_calls)
    )
    oval = _oval_yaml(tmp_path)
    code = runner.main(
        _mintime_argv(tmp_path, out, "--track", str(oval), *extra)
    )
    assert code == 0
    folder = out / "oval" / "racelines" / "tum_mintime" / LIMIT_SET
    doc = yaml.safe_load((folder / "raceline.yaml").read_text())
    return folder, doc, mincurv_calls, mintime_calls


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_raceline_1445_a_mintime_run_writes_line_reference_and_provenance(
    monkeypatch, tmp_path
):
    out = tmp_path / "out"
    folder, doc, mincurv_calls, mintime_calls = _run_mintime(
        monkeypatch, tmp_path, out
    )
    assert (folder / "raceline.csv").is_file()
    reference = folder / "reference.csv"
    assert reference.is_file()
    # default margin of the optimizer, one solve, the min-curv stage first
    assert doc["parameters"]["margin"] == 0.40
    assert doc["parameters"]["passes"] == 1
    assert len(mincurv_calls) == 2 and len(mintime_calls) == 1
    ref = doc["parameters"]["reference"]
    assert ref["sha256"] == _sha(reference)
    assert ref["margin"] == 0.40
    assert ref["passes"] == 2
    assert "[GENERAL_OPTIONS]" in ref["ini"]
    assert "optim_opts_mintime" not in ref["ini"]
    assert "optim_opts_mintime" in doc["parameters"]["ini"]
    assert doc["parameters"]["tyre_set"] == "gym_fit"
    assert doc["parameters"]["solver_options"]["max_iter"] == 3036
    assert doc["solver"] == {
        "status": "Solve_Succeeded",
        "iterations": 7,
        "wall_s": 1.5,
    }
    vehicle = VEHICLES / "f1tenth_default"
    assert doc["vehicle"]["dynamics_sha256"] == _sha(
        vehicle / "tum_mintime.yaml"
    )
    assert doc["vehicle"]["tyres_sha256"] == _sha(
        vehicle / "tum_mintime_tyres_gym_fit.yaml"
    )
    assert doc["verdict"]["ok"] is True
    # inside the repo the path is repo-relative, else as written
    assert doc["parameters"]["reference"]["path"] == str(reference)


def test_raceline_1445_a_reference_run_records_the_same_parameters(
    monkeypatch, tmp_path
):
    first, doc1, _, _ = _run_mintime(monkeypatch, tmp_path, tmp_path / "a")
    reference = first / "reference.csv"
    second, doc2, mincurv_calls, mintime_calls = _run_mintime(
        monkeypatch, tmp_path, tmp_path / "b", "--reference", str(reference)
    )
    assert doc2["parameters"] == doc1["parameters"]
    assert doc2["vehicle"] == doc1["vehicle"]
    assert mincurv_calls == []  # stages 1-2 skipped
    assert mintime_calls == [reference]  # seeded from the file as given
    assert not (second / "reference.csv").exists()
    # the command differs only by --reference (CHECK-1560 drops it)
    assert doc1["command"] != doc2["command"]
    assert "--reference" in doc2["command"]
    assert "--reference" not in doc1["command"]


def test_raceline_1445_the_repo_relative_reference_path(monkeypatch, tmp_path):
    out = REPO_ROOT / "log" / "pytest-1445" / "out"
    try:
        folder, doc, _, _ = _run_mintime(monkeypatch, tmp_path, out)
        assert doc["parameters"]["reference"]["path"] == (
            "log/pytest-1445/out/oval/racelines/tum_mintime/"
            f"{LIMIT_SET}/reference.csv"
        )
    finally:
        shutil.rmtree(REPO_ROOT / "log" / "pytest-1445", ignore_errors=True)


def test_raceline_1445_a_mincurv_yaml_is_unchanged_by_the_new_optimizer(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    argv = [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mincurv_iqp",
        "--limit-set",
        LIMIT_SET,
        "--out-dir",
        str(tmp_path / "out"),
        "--track",
        str(oval),
    ]
    assert runner.main(argv) == 0
    folder = (
        tmp_path / "out" / "oval" / "racelines" / "tum_mincurv_iqp" / LIMIT_SET
    )
    doc = yaml.safe_load((folder / "raceline.yaml").read_text())
    assert set(doc) == D9_KEYS | {"ground_truth_map"}
    assert doc["parameters"]["margin"] == 0.30  # no --margin: today's default
    assert doc["parameters"]["passes"] == 2
    assert set(doc["vehicle"]) == {
        "path",
        "sha256",
        "ggv_sha256",
        "ax_max_machines_sha256",
    }
    assert "reference" not in doc["parameters"]
    assert not (folder / "reference.csv").exists()


def test_raceline_1445_reference_is_refused_with_mincurv(monkeypatch, tmp_path):
    oval = _oval_yaml(tmp_path)
    ref = tmp_path / "ref.csv"
    ref.write_text("")
    with pytest.raises(SystemExit, match="tum_mintime"):
        runner.main(
            _argv(tmp_path, "--track", str(oval), "--reference", str(ref))
        )


def test_raceline_1445_mintime_is_one_solve(monkeypatch, tmp_path):
    oval = _oval_yaml(tmp_path)
    with pytest.raises(SystemExit, match="one solve"):
        runner.main(
            _mintime_argv(
                tmp_path, tmp_path / "o", "--track", str(oval), "--passes", "2"
            )
        )


def test_raceline_1530_the_default_out_dir_is_where_the_launch_looks():
    """RACELINE-1530: `DEFAULT_OUT` is the data repo's tracks root, so a
    record lands in
    `<DEFAULT_OUT>/<Map>/racelines/<optimizer>/<limit set>/`. That is the folder
    the launch searches: for every committed scenario whose
    `map_directory` is `DEFAULT_OUT`, `DEFAULT_OUT / <map> /
    racelines` equals `<map_directory>/<map>/racelines`. At least one
    scenario qualifies, so the check is never vacuous."""
    scenarios = REPO_ROOT / "config" / "scenarios"
    checked = []
    for path in sorted(scenarios.glob("*.yaml")):
        doc = yaml.safe_load(path.read_text())
        maps = (path.parent / doc["map_directory"]).resolve()
        if maps != runner.DEFAULT_OUT.resolve():
            continue
        name = doc["environment"]["map"]
        assert runner.DEFAULT_OUT / name / "racelines" == (
            maps / name / "racelines"
        ), path.name
        checked.append(path.name)
    assert "spielberg.yaml" in checked


def test_raceline_1530_the_folder_is_keyed_by_the_map_files_cased_stem(
    monkeypatch, tmp_path
):
    """RACELINE-1530: a `--map Ring.yaml` record goes to
    `<out-dir>/Ring/racelines/<optimizer>/<set>/` (the case kept, the folder
    the launch derives from the scenario's map name), while its `track` field
    stays the lower-case stem."""
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    _, pose = _ring_args(tmp_path)
    ring = _write_map(test_extract._ring(), tmp_path, stem="Ring")
    assert runner.main(_argv(tmp_path, "--map", str(ring), *pose)) == 0
    sidecar = (
        tmp_path
        / "out"
        / "Ring"
        / "racelines"
        / "tum_mincurv_iqp"
        / LIMIT_SET
        / "raceline.yaml"
    )
    assert yaml.safe_load(sidecar.read_text())["track"] == "ring"


# -- the opt-in speed re-profile through the CLI (RACELINE-1570/1580) --------


def _wrap_reprofile(monkeypatch):
    calls, verified = [], []
    real = runner.reprofile_speed
    real_verify = runner.verify.verify

    def reprofile(line, vehicle, **kw):
        out = real(line, vehicle, **kw)
        calls.append((line, out))
        return out

    def verify(line, vehicle, walls, reference):
        verified.append(line)
        return real_verify(line, vehicle, walls, reference)

    monkeypatch.setattr(runner, "reprofile_speed", reprofile)
    monkeypatch.setattr(runner.verify, "verify", verify)
    return calls, verified


def test_raceline_1570_reprofile_speed_is_applied_verified_and_recorded(
    monkeypatch, tmp_path, capsys
):
    calls, verified = _wrap_reprofile(monkeypatch)
    folder, doc, _, _ = _run_mintime(
        monkeypatch, tmp_path, tmp_path / "a", "--reprofile-speed"
    )
    assert len(calls) == 1
    raw, out = calls[0]
    assert verified[-1] is out
    written = optimize.load_raceline_csv(folder / "raceline.csv")
    assert np.allclose(written.v, out.v, atol=1e-8)
    assert "--reprofile-speed" in doc["command"]
    assert doc["parameters"]["speed_reprofile"] == {"limit_scale": 0.995}
    assert "speed reprofile:" in capsys.readouterr().err
    # a --reference run records the same parameters
    reference = folder / "reference.csv"
    _, doc2, _, _ = _run_mintime(
        monkeypatch,
        tmp_path,
        tmp_path / "b",
        "--reference",
        str(reference),
        "--reprofile-speed",
    )
    assert doc2["parameters"] == doc["parameters"]


def test_raceline_1570_reprofile_speed_also_applies_to_mincurv(
    monkeypatch, tmp_path, capsys
):
    """tph's closed speed profile can jump at the lap closure (Porto, the
    fast car: 3.95 -> 3.52 m/s over 0.1 m, a_x 3.99 x the limit), so the
    re-profile is offered for min-curvature too: applied, verified, written
    and recorded the same way as for min-time."""
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    calls, verified = _wrap_reprofile(monkeypatch)
    oval = _oval_yaml(tmp_path)
    out_dir = tmp_path / "o"
    argv = [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mincurv_iqp",
        "--limit-set",
        LIMIT_SET,
        "--out-dir",
        str(out_dir),
        "--track",
        str(oval),
        "--reprofile-speed",
    ]
    assert runner.main(argv) == 0
    assert len(calls) == 1
    _, out = calls[0]
    assert verified[-1] is out
    folder = runner.record_dir(out_dir, oval.stem, "tum_mincurv_iqp", LIMIT_SET)
    written = optimize.load_raceline_csv(folder / "raceline.csv")
    assert np.allclose(written.v, out.v, atol=1e-8)
    doc = yaml.safe_load((folder / "raceline.yaml").read_text())
    assert "--reprofile-speed" in doc["command"]
    assert doc["parameters"]["speed_reprofile"] == {"limit_scale": 0.995}
    assert "speed reprofile:" in capsys.readouterr().err


def test_raceline_1580_without_the_flag_nothing_is_reprofiled(
    monkeypatch, tmp_path
):
    def boom(*a, **k):
        raise AssertionError("reprofile_speed called without the flag")

    monkeypatch.setattr(runner, "reprofile_speed", boom)
    chained = []
    real_chain = runner.mintime_chain

    def chain(*a, **k):
        line, status = real_chain(*a, **k)
        chained.append(line)
        return line, status

    monkeypatch.setattr(runner, "mintime_chain", chain)
    folder, doc, _, _ = _run_mintime(monkeypatch, tmp_path, tmp_path / "a")
    expected = tmp_path / "expected.csv"
    optimize.write_raceline_csv(chained[0], expected)
    assert (folder / "raceline.csv").read_bytes() == expected.read_bytes()
    assert "--reprofile-speed" not in doc["command"]
    assert "speed_reprofile" not in doc["parameters"]
    assert set(doc) == D9_KEYS | {"ground_truth_map", "solver"}
    assert set(doc["parameters"]) == {
        "margin",
        "safety_width",
        "passes",
        "allowance",
        "walls",
        "ini",
        "tyre_set",
        "solver_options",
        "reference",
    }


# -- the limit-set layout (D2: RACELINE-1610..1612, 1620) --------------------
def test_raceline_1611_limit_set_is_required_and_checked(monkeypatch, tmp_path):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    base = [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mincurv_iqp",
        "--margin",
        "0.1",
        "--out-dir",
        str(tmp_path / "out"),
        "--track",
        str(oval),
    ]
    with pytest.raises(SystemExit) as missing:
        runner.main(base)
    assert missing.value.code == 2
    for bad in ("f1tenth-default-v1", "gym-nominal-std-const", "Gym-x-y-z-v1"):
        with pytest.raises(SystemExit) as refused:
            runner.main([*base, "--limit-set", bad])
        assert refused.value.code != 0
    assert not (tmp_path / "out").exists()  # refused before any solve
    assert runner.main([*base, "--limit-set", LIMIT_SET]) == 0


def test_raceline_1610_the_record_lands_in_the_limit_set_folder(
    monkeypatch, tmp_path
):
    out = tmp_path / "out"
    folder, doc, _, _ = _run_mintime(monkeypatch, tmp_path, out)
    assert folder == out / "oval" / "racelines" / "tum_mintime" / LIMIT_SET
    assert sorted(p.name for p in folder.iterdir()) == [
        "limits.md",
        "raceline.csv",
        "raceline.yaml",
        "reference.csv",
    ]
    assert doc["parameters"]["reference"]["path"] == str(
        folder / "reference.csv"
    )


def test_raceline_1612_the_record_carries_limit_set_and_no_default_out_dir(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    out = tmp_path / "default_out"
    monkeypatch.setattr(runner, "DEFAULT_OUT", out)
    argv = [
        "--vehicle",
        DEFAULT,
        "--optimizer",
        "tum_mincurv_iqp",
        "--limit-set",
        LIMIT_SET,
        "--margin",
        "0.1",
        "--out-dir",
        str(out),
        "--track",
        str(oval),
    ]
    assert runner.main(argv) == 0
    doc = yaml.safe_load(
        (
            out
            / "oval"
            / "racelines"
            / "tum_mincurv_iqp"
            / LIMIT_SET
            / "raceline.yaml"
        ).read_text()
    )
    assert doc["limit_set"] == LIMIT_SET
    assert f"--limit-set {LIMIT_SET}" in doc["command"]
    assert "--out-dir" not in doc["command"]
    # a non-default --out-dir stays in the command (it is an input)
    other = tmp_path / "other"
    argv[argv.index("--out-dir") + 1] = str(other)
    assert runner.main(argv) == 0
    again = yaml.safe_load(
        (
            other
            / "oval"
            / "racelines"
            / "tum_mincurv_iqp"
            / LIMIT_SET
            / "raceline.yaml"
        ).read_text()
    )
    assert "--out-dir" in again["command"]


def test_raceline_1620_limits_md_is_rendered_from_the_record(
    monkeypatch, tmp_path
):
    from raceline.vehicle import load_vehicle

    folder, doc, _, _ = _run_mintime(monkeypatch, tmp_path, tmp_path / "out")
    vehicle = load_vehicle(Path(DEFAULT))
    text = (folder / "limits.md").read_text()
    block = limits.render(doc, vehicle)
    assert block and block in text
    assert str(vehicle.a_x_max).rstrip("0").rstrip(".") in block
    assert doc["vehicle"]["ggv_sha256"] in block
    assert doc["parameters"]["tyre_set"] in block
    # rendering again keeps a hand-written provenance and replaces the table
    (folder / "limits.md").write_text(
        text.replace(limits.STUB, "Hand-written: the gym, by elimination.")
    )
    limits.write(folder / "limits.md", doc, vehicle)
    kept = (folder / "limits.md").read_text()
    assert "Hand-written: the gym, by elimination." in kept
    assert limits.has_provenance(kept)
    assert not limits.has_provenance(text)  # the stub is not provenance


def test_raceline_1612_both_out_dir_forms_are_dropped_when_default(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner, "DEFAULT_OUT", tmp_path)
    for form in (["--out-dir", str(tmp_path)], [f"--out-dir={tmp_path}"]):
        recorded = runner._recorded_command(["--map", "a.yaml", *form])
        assert "out-dir" not in recorded, recorded
    other = runner._recorded_command(["--out-dir=/elsewhere"])
    assert "--out-dir=/elsewhere" in other


# -- the shared grip through the CLI (RACELINE-1860/1865) --------------------

SHARED = ("--reprofile-speed", "--share-grip", "0.273")


def test_raceline_1860_the_shared_grip_is_applied_recorded_and_reported(
    monkeypatch, tmp_path, capsys
):
    calls, verified = _wrap_reprofile(monkeypatch)
    _, doc, _, _ = _run_mintime(monkeypatch, tmp_path, tmp_path / "a", *SHARED)

    assert doc["parameters"]["speed_reprofile"] == {
        "limit_scale": 0.995,
        "shared_grip": {"linear_drag": 0.273},
    }
    assert "--share-grip 0.273" in doc["command"]
    out = calls[0][1]
    assert verified[-1] is out
    most = np.hypot(out.v**2 * out.kappa, out.a + 0.273 * out.v).max()
    assert f"-> {most:.3f} m/s^2" in capsys.readouterr().err
    row = (
        "| speed reprofile shares the grip | "
        "hypot(a_y, a_x + 0.273 v) at most 0.995 x ay |"
    )
    vehicle = load_vehicle(Path(DEFAULT))
    assert row in limits.render(doc, vehicle)
    del doc["parameters"]["speed_reprofile"]["shared_grip"]
    assert "shares the grip" not in limits.render(doc, vehicle)


def test_raceline_1860_a_zero_drag_is_shared_and_recorded(
    monkeypatch, tmp_path, capsys
):
    """0 is a car without drag, not the option off."""
    seen, real = [], runner.reprofile_speed

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "reprofile_speed", spy)
    _, doc, _, _ = _run_mintime(
        monkeypatch,
        tmp_path,
        tmp_path / "a",
        "--reprofile-speed",
        "--share-grip",
        "0",
    )

    assert seen == [{"linear_drag": 0.0}]
    assert doc["parameters"]["speed_reprofile"]["shared_grip"] == {
        "linear_drag": 0.0
    }
    assert "--share-grip 0" in doc["command"]
    assert "grip shared (drag 0 1/s)" in capsys.readouterr().err


def test_raceline_1860_without_the_option_no_demand_is_printed(
    monkeypatch, tmp_path, capsys
):
    _run_mintime(monkeypatch, tmp_path, tmp_path / "a", "--reprofile-speed")

    assert "grip shared" not in capsys.readouterr().err


def test_raceline_1860_the_drag_is_kept_exact_and_the_demand_in_order(
    monkeypatch, tmp_path, capsys
):
    seen, real = [], runner.reprofile_speed

    def slower(line, vehicle, **kw):
        out = real(line, vehicle, **kw)
        # the stub's line asks the same before and after: make them differ
        out = dataclasses.replace(out, v=out.v * 0.9)
        seen.extend([line, out])
        return out

    monkeypatch.setattr(runner, "reprofile_speed", slower)
    _, doc, _, _ = _run_mintime(
        monkeypatch,
        tmp_path,
        tmp_path / "a",
        "--reprofile-speed",
        "--share-grip",
        "0.12345",
    )

    assert doc["parameters"]["speed_reprofile"]["shared_grip"] == {
        "linear_drag": 0.12345
    }
    row = "hypot(a_y, a_x + 0.12345 v) at most 0.995 x ay"
    assert row in limits.render(doc, load_vehicle(Path(DEFAULT)))
    before, after = (runner._tyre_demand(line, 0.12345) for line in seen)
    assert f"{before:.3f}" != f"{after:.3f}"
    printed = f"tyre demand max {before:.3f} -> {after:.3f} m/s^2"
    assert printed in capsys.readouterr().err


def test_raceline_1860_the_printed_demand_takes_the_drag_out_of_a():
    base = test_verify._circle(5.0, v=5.0)
    line = dataclasses.replace(base, kappa=np.zeros(len(base.v)))
    for a, demand in ((-6.365, 5.0), (2.0, 3.365)):
        judged = dataclasses.replace(line, a=np.full(len(line.v), a))
        assert runner._tyre_demand(judged, 0.273) == pytest.approx(demand)


def test_raceline_1860_a_repaired_line_shares_the_grip_too(
    monkeypatch, tmp_path
):
    seen, real = [], runner.reprofile_speed

    def spy(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(runner, "reprofile_speed", spy)
    _repaired_run(monkeypatch, tmp_path, 99.0, *SHARED)

    assert seen == [{"linear_drag": 0.273}] * 2


@pytest.mark.parametrize(
    "extra",
    [
        ("--share-grip", "0.273"),
        ("--reprofile-speed", "--share-grip", "-0.1"),
        ("--reprofile-speed", "--share-grip", "nan"),
        ("--reprofile-speed", "--share-grip", "inf"),
    ],
    ids=["alone", "negative", "nan", "inf"],
)
def test_raceline_1865_a_shared_grip_that_cannot_apply_is_refused(
    monkeypatch, tmp_path, extra
):
    with pytest.raises(SystemExit) as stopped:
        _run_mintime(monkeypatch, tmp_path, tmp_path / "a", *extra)

    assert "--share-grip" in str(stopped.value)
    assert not (tmp_path / "a").exists()


# -- the live view (RACELINE-1650, 1655) -------------------------------------


def _live_tum(base):
    """``base`` that also takes the live view's keywords and, like the child,
    appends one ``iter`` record to the JSONL."""

    def fake(*args, live_view=None, live_stage=None, **kwargs):
        if live_view is not None:
            with open(live_view, "a") as f:
                f.write(f'{{"stage": "{live_stage}", "kind": "iter"}}\n')
        return base(*args, **kwargs)

    return fake


def test_raceline_1650_live_view_is_not_recorded_in_either_form(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _live_tum(_feasible_tum()))
    oval = _oval_yaml(tmp_path)
    live = tmp_path / "view.jsonl"
    for k, form in enumerate(
        (["--live-view", str(live)], [f"--live-view={live}"])
    ):
        out = tmp_path / f"out{k}"
        argv = _argv(tmp_path, "--track", str(oval), *form)
        argv[argv.index("--out-dir") + 1] = str(out)
        assert runner.main(argv) == 0
        doc = yaml.safe_load(
            (
                out
                / "oval"
                / "racelines"
                / "tum_mincurv_iqp"
                / LIMIT_SET
                / "raceline.yaml"
            ).read_text()
        )
        assert "live-view" not in doc["command"], doc["command"]
        assert str(live) not in doc["command"]
        assert f"--limit-set {LIMIT_SET}" in doc["command"]


@pytest.mark.parametrize("shift,code", [(0.0, 0), (20.0, 2)])
def test_raceline_1655_the_jsonl_is_copied_beside_the_plots(
    monkeypatch, tmp_path, shift, code
):
    monkeypatch.setattr(
        optimize, "run_tum", _live_tum(_feasible_tum(shift=shift))
    )
    monkeypatch.setattr(runner, "DEFAULT_PLOTS", tmp_path / "log")
    oval = _oval_yaml(tmp_path)
    live = tmp_path / "live" / "view.jsonl"
    argv = _argv(tmp_path, "--track", str(oval), "--live-view", str(live))
    assert runner.main(argv) == code  # written, or rejected by the verifier

    copy = tmp_path / "log" / "oval" / "tum_mincurv_iqp" / LIMIT_SET
    copy = copy / "live_view.jsonl"
    assert copy.read_bytes() == live.read_bytes()
    kinds = [
        json.loads(line).get("kind") for line in live.read_text().splitlines()
    ]
    assert "iter" in kinds and "stage_end" in kinds


def test_raceline_1655_no_plots_makes_no_copy(monkeypatch, tmp_path):
    monkeypatch.setattr(optimize, "run_tum", _live_tum(_feasible_tum()))
    monkeypatch.setattr(runner, "DEFAULT_PLOTS", tmp_path / "log")
    oval = _oval_yaml(tmp_path)
    live = tmp_path / "live" / "view.jsonl"
    argv = _argv(
        tmp_path, "--track", str(oval), "--live-view", str(live), "--no-plots"
    )
    assert runner.main(argv) == 0
    assert live.is_file()  # left where it is
    assert not list((tmp_path / "log").rglob("live_view.jsonl"))


# -- what reaches the solver for a committed record (RACELINE-1670) ----------


class _Captured(Exception):
    """Stops a run at the solver, carrying what the solver was handed."""


def _inputs(inputs_dir) -> dict:
    inputs_dir = Path(inputs_dir)
    tables = inputs_dir / "veh_dyn_info"
    return {
        "ini": (inputs_dir / "racecar_f110.ini").read_text(),
        "ggv_sha256": _sha(tables / "ggv.csv"),
        "ax_max_machines_sha256": _sha(tables / "ax_max_machines.csv"),
    }


@functools.cache
def _real_input_map(map_path, pose, direction, walls, name):
    """Extraction is nearly all of RACELINE-1670's time, and the records
    share maps."""
    args = argparse.Namespace(
        map=Path(map_path),
        start_pose=list(pose),
        direction=direction,
        walls=walls,
    )
    return EXTRACT_INPUT(args, name)


EXTRACT_INPUT = runner._input_map


@pytest.mark.parametrize("rel", sorted(test_verify.COMMITTED_RACELINES))
def test_raceline_1670_the_solver_gets_what_the_record_says(rel, monkeypatch):
    _check_solver_input(monkeypatch, runner.DEFAULT_OUT / rel / "raceline.yaml")


def _check_solver_input(monkeypatch, record: Path):
    """RACELINE-1670: run a record's own command with TUM replaced by a
    stand-in. The record and the solver build their ini at two call sites, so
    only the real call shows that they still agree."""
    doc = yaml.safe_load(record.read_text())
    params = doc["parameters"]
    mintime = doc["optimizer"] == "tum_mintime"

    def run_tum(track_csv, inputs_dir, curv_opt_type, safety_width, *a, **k):
        raise _Captured({**_inputs(inputs_dir), "safety_width": safety_width})

    def run_tum_mintime(
        track_csv, inputs_dir, safety_width, seed_csv, options, timeout, **k
    ):
        raise _Captured(
            {
                "ini": _inputs(inputs_dir)["ini"],
                "seed_sha256": _sha(seed_csv),
                "options": dict(options),
                "keywords": k,
            }
        )

    def capture(argv):
        with pytest.raises(_Captured) as stopped:
            runner.main(argv)
        return stopped.value.args[0]

    def input_map(args, name):
        return _real_input_map(
            args.map,
            tuple(args.start_pose),
            args.direction,
            args.walls,
            name,
        )

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(optimize, "run_tum", run_tum)
    monkeypatch.setattr(optimize, "run_tum_mintime", run_tum_mintime)
    monkeypatch.setattr(runner, "_input_map", input_map)
    argv = shlex.split(doc["command"])[3:]  # after "python -m raceline"
    assert "--reference" not in argv

    first = capture(argv)
    ini = params["reference"]["ini"] if mintime else params["ini"]
    assert first["ini"] == ini
    assert first["ggv_sha256"] == doc["vehicle"]["ggv_sha256"]
    assert (
        first["ax_max_machines_sha256"]
        == doc["vehicle"]["ax_max_machines_sha256"]
    )
    assert first["safety_width"] == params["safety_width"]
    if not mintime:
        return

    reference = record.parent / "reference.csv"
    solve = capture([*argv, "--reference", str(reference)])
    assert solve["ini"] == params["ini"]
    assert solve["seed_sha256"] == params["reference"]["sha256"]
    options = dict(params["solver_options"])
    del options["exact_arc_length"]  # run_tum_mintime adds it itself
    assert solve["options"] == options
    # a planned vehicle keeps the solver's export for its report
    planned = "planning_sha256" in doc["vehicle"]
    assert list(solve["keywords"]) == (["export_dir"] if planned else [])


# -- what is recorded only when it applies (RACELINE-1690) -------------------


def _planned_vehicle_file(tmp_path) -> Path:
    """The default vehicle copied, with a planning sidecar at its own cap."""
    path = tmp_path / "planned.yaml"
    path.write_bytes(Path(DEFAULT).read_bytes())
    shutil.copytree(VEHICLES / "f1tenth_default", tmp_path / "planned")
    document = yaml.safe_load(path.read_text())
    cap = document["roboracer_safety_supervisor"]["ros__parameters"][
        "maximum_speed"
    ]
    (tmp_path / "planned" / "planning.yaml").write_text(
        f"maximum_speed: {cap}\nmaximum_yaw_rate: 12.0\n"
    )
    return path


def test_raceline_1690_the_planning_hash_is_recorded_only_with_a_sidecar(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    oval = _oval_yaml(tmp_path)
    planned = _planned_vehicle_file(tmp_path)
    docs = {}
    for name, vehicle in (("plain", DEFAULT), ("planned", str(planned))):
        out = tmp_path / name
        argv = [
            "--vehicle",
            vehicle,
            "--optimizer",
            "tum_mincurv_iqp",
            "--limit-set",
            LIMIT_SET,
            "--out-dir",
            str(out),
            "--track",
            str(oval),
        ]
        assert runner.main(argv) == 0
        folder = out / "oval" / "racelines" / "tum_mincurv_iqp" / LIMIT_SET
        docs[name] = yaml.safe_load((folder / "raceline.yaml").read_text())

    assert "planning_sha256" not in docs["plain"]["vehicle"]
    assert docs["planned"]["vehicle"]["planning_sha256"] == _sha(
        tmp_path / "planned" / "planning.yaml"
    )


WINDOW = '"d_preview_curv": {0}, "d_review_curv": {0}'


def _mintime_run(monkeypatch, tmp_path, *extra, vehicle=DEFAULT):
    """A stubbed min-time run; the fake writes the solver export when asked.

    Returns (exit code, record folder, what the solver was handed)."""
    seen = {}

    def solve(
        track_csv, inputs_dir, safety_width, seed_csv, options, timeout, **k
    ):
        seen["ini"] = (Path(inputs_dir) / "racecar_f110.ini").read_text()
        seen["keywords"] = sorted(k)
        if "export_dir" in k:
            export = test_active_limits._Export(4)
            export.drive[1] = 1e6
            export.write(Path(k["export_dir"]))
        rows = _feasible_tum()(track_csv, inputs_dir, "mintime", safety_width)
        return rows, dict(SOLVER)

    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    monkeypatch.setattr(optimize, "run_tum_mintime", solve)
    out = tmp_path / "out"
    argv = _mintime_argv(
        tmp_path, out, "--track", str(_oval_yaml(tmp_path)), *extra
    )
    argv[1] = str(vehicle)
    code = runner.main(argv)
    return code, out / "oval" / "racelines" / "tum_mintime" / LIMIT_SET, seen


def _record(folder) -> dict:
    return yaml.safe_load((folder / "raceline.yaml").read_text())


@pytest.mark.parametrize("window", ["0.5", "2.0"])
def test_raceline_1690_a_given_curvature_window_is_solved_and_recorded(
    monkeypatch, tmp_path, window
):
    code, folder, seen = _mintime_run(
        monkeypatch, tmp_path, "--curvature-window", window
    )

    assert code == 0
    doc = _record(folder)
    assert WINDOW.format(window) in seen["ini"]
    assert WINDOW.format(window) in doc["parameters"]["ini"]
    assert doc["parameters"]["curvature_window"] == float(window)
    assert f"--curvature-window {window}" in doc["command"]


def test_raceline_1690_without_window_or_planning_nothing_is_added(
    monkeypatch, tmp_path
):
    code, folder, seen = _mintime_run(monkeypatch, tmp_path)

    assert code == 0
    doc = _record(folder)
    assert WINDOW.format("2.0") in seen["ini"]
    assert "curvature_window" not in doc["parameters"]
    assert "report" not in doc
    assert seen["keywords"] == []
    rows = (folder / "limits.md").read_text()
    for name in ("curvature window", "active limits", "hardest braking"):
        assert name not in rows


@pytest.mark.parametrize(
    "optimizer,window",
    [
        ("tum_mincurv_iqp", "0.5"),
        ("tum_mintime", "0"),
        ("tum_mintime", "-1"),
        ("tum_mintime", "inf"),
    ],
)
def test_raceline_1690_a_window_that_cannot_apply_is_refused(
    tmp_path, optimizer, window
):
    argv = _mintime_argv(
        tmp_path,
        tmp_path / "out",
        "--track",
        str(_oval_yaml(tmp_path)),
        f"--curvature-window={window}",
    )
    argv[3] = optimizer

    with pytest.raises(SystemExit, match="--curvature-window"):
        runner.main(argv)


def test_raceline_1690_a_planned_line_records_and_prints_its_report(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _mintime_run(
        monkeypatch, tmp_path, vehicle=_planned_vehicle_file(tmp_path)
    )

    assert code == 0
    assert seen["keywords"] == ["export_dir"]
    report = _record(folder)["report"]
    assert set(report) == {
        "lap_estimate_s",
        "active_limits",
        "combined_grip",
        "top_speed_mps",
        "hardest_braking",
    }
    assert report["active_limits"]["drive"] == 0.25
    assert set(report["combined_grip"]) == {"max", "share_over"}
    assert report["top_speed_mps"] == pytest.approx(3.0)
    assert set(report["hardest_braking"]) == {"decel_mps2", "speed_mps"}
    assert report["lap_estimate_s"] > 0
    printed = capsys.readouterr().err
    assert "lap estimate" in printed
    assert "drive 25 %" in printed
    assert "combined grip max" in printed


def test_raceline_1690_a_rejected_planned_line_still_prints_its_report(
    monkeypatch, tmp_path, capsys
):
    real = runner.verify.verify

    def reject(*args):
        verdict = real(*args)
        return dataclasses.replace(verdict, failures=("stub",))

    monkeypatch.setattr(runner.verify, "verify", reject)

    code, _, _ = _mintime_run(
        monkeypatch, tmp_path, vehicle=_planned_vehicle_file(tmp_path)
    )

    assert code == 2
    assert "drive 25 %" in capsys.readouterr().err


def test_raceline_1690_limits_md_states_what_the_line_assumes(
    monkeypatch, tmp_path
):
    vehicle = _planned_vehicle_file(tmp_path)
    code, folder, _ = _mintime_run(
        monkeypatch, tmp_path, "--curvature-window", "0.5", vehicle=vehicle
    )

    assert code == 0
    doc = _record(folder)
    table = dict(
        line.strip("| ").split(" | ", 1)
        for line in (folder / "limits.md").read_text().splitlines()
        if line.startswith("| ")
    )
    assert table["yaw-rate bound (rad/s)"] == "12.0"
    assert doc["vehicle"]["planning_sha256"] in table["planning.yaml sha256"]
    assert table["curvature window (m)"] == "0.5"
    assert table["lap estimate (s)"] == (
        f"{doc['report']['lap_estimate_s']:.3f}"
    )
    assert "drive 25 %" in table["active limits (share of solver nodes)"]
    assert "max " in table["combined grip"]
    # the ini's forces over its mass, not the vehicle file's clamp
    ini = doc["parameters"]["ini"]
    mass = float(limits._ini_number(ini, "mass"))
    for row, key in (
        ("drive the solver was given (m/s^2)", "f_drive_max"),
        ("brake the solver was given (m/s^2)", "f_brake_max"),
    ):
        force = float(limits._ini_number(ini, key))
        assert table[row] == f"{force / mass:.2f}"
    assert table["line top speed (m/s)"] == "3.00"
    assert "m/s^2 at" in table["line's hardest braking"]


def test_raceline_1670_a_planned_record_adds_only_the_export_dir(
    monkeypatch, tmp_path
):
    """No committed record is planned yet, so one is made here."""
    vehicle = _planned_vehicle_file(tmp_path)
    code, folder, _ = _mintime_run(monkeypatch, tmp_path, vehicle=vehicle)
    assert code == 0

    _check_solver_input(monkeypatch, folder / "raceline.yaml")


# -- the attempts: margin, repair, record (RACELINE-1840, 1845) --------------


def _drawn_args(tmp_path):
    ring, pose = _ring_args(tmp_path)
    return ["--map", str(ring), *pose, "--walls", "drawn"]


def _attempts(
    monkeypatch,
    tmp_path,
    *extra,
    verdicts=(True,),
    broken=(),
    raises=None,
    repair_as=None,
    vehicle=None,
    children=None,
):
    """A drawn-map min-time run with the solver, repair and verdicts faked.

    ``verdicts`` says in turn whether each verified line passes (the last one
    repeats); the solves numbered in ``broken`` do not converge, and
    ``raises`` maps a solve's number (or ``"repair"``) to what it raises.
    ``children`` maps the same keys to the Python a real child process runs
    in the solver's place. Returns (exit code, record folder, what was
    called)."""
    seen = {"solve": [], "repair": [], "verify": [], "chain_walls": []}

    def child(code, run):
        """``run``, a real solver call, with ``code`` as its child process."""

        def call(script, args, timeout, env=None):
            done = subprocess.run(
                [sys.executable, "-c", code],
                capture_output=True,
                text=True,
                timeout=60,
            )
            return done.returncode, done.stdout, done.stderr

        with monkeypatch.context() as patch:
            patch.setattr(tum, "_tum_env_call", call)
            run()

    def solve(
        track_csv, inputs_dir, safety_width, seed_csv, options, timeout, **k
    ):
        seen["solve"].append(safety_width)
        number = len(seen["solve"]) - 1
        if children and number in children:
            args = (track_csv, inputs_dir, safety_width, seed_csv, options)
            child(children[number], lambda: tum.run_tum_mintime(*args))
        if "export_dir" in k:  # a planned vehicle's report reads it
            test_active_limits._Export(4).write(Path(k["export_dir"]))
        if raises and len(seen["solve"]) - 1 in raises:
            raise raises[len(seen["solve"]) - 1]
        if len(seen["solve"]) - 1 in broken:
            raise tum.MintimeFailed("Infeasible_Problem_Detected", 3)
        rows = _feasible_tum()(track_csv, inputs_dir, "mintime", safety_width)
        return rows, dict(SOLVER)

    def chain(*a, **k):
        seen["chain_walls"].append(k.get("walls"))
        return optimize.mintime_chain(*a, **k)

    def repair(line, vehicle, margin, walls, timeout):
        seen["repair"].append((margin, walls))
        if children and "repair" in children:
            args = ("track.csv", "inputs", "mincurv_iqp", 0.5)
            child(children["repair"], lambda: tum.run_tum(*args))
        if raises and "repair" in raises:
            raise raises["repair"]
        return (
            repair_as(line, vehicle, margin, walls, timeout)
            if repair_as
            else line
        )

    real_verify = verify.verify

    def judge(line, vehicle, walls, reference):
        ok = verdicts[min(len(seen["verify"]), len(verdicts) - 1)]
        seen["verify"].append(walls[0][1])
        verdict = real_verify(line, vehicle, walls, reference)
        failures = [] if ok else [f"scripted {len(seen['verify'])}"]
        return dataclasses.replace(verdict, failures=failures)

    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    monkeypatch.setattr(optimize, "run_tum_mintime", solve)
    monkeypatch.setattr(runner, "mintime_chain", chain)
    monkeypatch.setattr(runner, "repair_line", repair, raising=False)
    monkeypatch.setattr(runner.verify, "verify", judge)
    out = tmp_path / "out"
    argv = _mintime_argv(tmp_path, out, *_drawn_args(tmp_path), *extra)
    if vehicle is not None:
        argv[1] = str(vehicle)
    code = runner.main(argv)
    return code, out / "ring" / "racelines" / "tum_mintime" / LIMIT_SET, seen


def _safety(margin) -> float:
    return load_vehicle(DEFAULT).safety_width(margin)


def _radius(wall) -> float:
    return float(np.hypot(*(wall - wall.mean(axis=0)).T).mean())


def test_raceline_1840_an_accepted_line_needs_no_repair(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _attempts(
        monkeypatch, tmp_path, "--margin", "auto", "--repair"
    )

    assert code == 0
    assert seen["solve"] == [pytest.approx(_safety(0.40))]
    assert seen["repair"] == []
    assert (folder / "raceline.csv").is_file()
    err = capsys.readouterr().err
    assert "narrowest corridor" in err and "margin 0.40" in err
    # (left, right): ccw, so the left wall is the inner one
    left, right = seen["chain_walls"][0]
    assert _radius(left) < _radius(right)


def test_raceline_1840_a_rejected_line_is_repaired(monkeypatch, tmp_path):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False, True),
    )

    assert code == 0
    assert len(seen["solve"]) == 1 and len(seen["verify"]) == 2
    [(margin, (left, right))] = seen["repair"]
    assert margin == 0.40
    assert _radius(left) < _radius(right)
    assert (folder / "raceline.csv").is_file()


def test_raceline_1840_auto_steps_down_when_both_are_rejected(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False, False, True),
    )

    assert code == 0
    assert seen["solve"] == [pytest.approx(_safety(m)) for m in (0.40, 0.35)]
    assert [m for m, _ in seen["repair"]] == [0.40]
    # each attempt is verified at its own margin
    half = load_vehicle(DEFAULT).half_width
    assert seen["verify"] == [
        pytest.approx(half + m - verify.INPUT_BOUND_TOL)
        for m in (0.40, 0.40, 0.35)
    ]
    assert _record(folder)["parameters"]["margin"] == 0.35
    err = capsys.readouterr().err
    assert "scripted 1" in err and "scripted 2" in err


def test_raceline_1840_a_numeric_margin_never_steps_down(monkeypatch, tmp_path):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "0.4",
        "--repair",
        verdicts=(False,),
    )

    assert code == 2
    assert len(seen["solve"]) == 1 and len(seen["repair"]) == 1
    assert not folder.exists()


def test_raceline_1840_without_the_new_options_one_call(monkeypatch, tmp_path):
    code, folder, seen = _attempts(
        monkeypatch, tmp_path, "--margin", "0.4", verdicts=(False,)
    )

    assert code == 2
    assert len(seen["solve"]) == 1 and seen["repair"] == []
    assert not folder.exists()


def test_raceline_1840_nothing_is_written_when_every_margin_fails(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False,),
    )

    margins = (0.40, 0.35, 0.30, 0.25, 0.20)
    assert code == 2
    assert seen["solve"] == [pytest.approx(_safety(m)) for m in margins]
    assert [m for m, _ in seen["repair"]] == list(margins)
    assert not folder.exists()
    err = capsys.readouterr().err
    assert all(f"scripted {k}" in err for k in range(1, 11))


def test_raceline_1840_a_solver_failure_is_a_rejected_attempt(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _attempts(
        monkeypatch, tmp_path, "--margin", "auto", broken=(0,)
    )

    assert code == 0
    assert len(seen["solve"]) == 2 and seen["repair"] == []
    assert _record(folder)["parameters"]["margin"] == 0.35
    assert "did not converge" in capsys.readouterr().err


def test_raceline_1840_a_failure_of_the_single_call_is_not_swallowed(
    monkeypatch, tmp_path
):
    with pytest.raises(tum.MintimeFailed):
        _attempts(monkeypatch, tmp_path, "--margin", "0.4", broken=(0,))


def test_raceline_1840_a_corridor_with_no_room_is_an_input_error(
    monkeypatch, tmp_path, capsys
):
    def no_room(vehicle, width, start=0.40):
        raise ValueError(f"a corridor of {width:.3f} m has no room")

    monkeypatch.setattr(runner, "margin_for_width", no_room, raising=False)
    code, _, seen = _attempts(monkeypatch, tmp_path, "--margin", "auto")

    assert code == 3
    assert seen["solve"] == []
    assert "no room" in capsys.readouterr().err


@pytest.mark.parametrize("case", ["mincurv", "observed", "track"])
def test_raceline_1840_repair_is_refused_where_it_cannot_apply(
    monkeypatch, tmp_path, case
):
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    ring, pose = _ring_args(tmp_path)
    out = tmp_path / "out"
    drawn = ["--map", str(ring), *pose, "--walls", "drawn"]
    argv = {
        "mincurv": _argv(tmp_path, *drawn),
        "observed": _mintime_argv(tmp_path, out, "--map", str(ring), *pose),
        "track": _mintime_argv(
            tmp_path, out, "--track", str(_oval_yaml(tmp_path))
        ),
    }[case]

    with pytest.raises(SystemExit) as stopped:
        runner.main([*argv, "--repair"])

    assert "--repair goes with" in str(stopped.value)


@pytest.mark.parametrize("form", [["--margin", "auto"], ["--margin=auto"]])
def test_raceline_1845_the_record_holds_the_resolved_margin(
    monkeypatch, tmp_path, form
):
    code, folder, _ = _attempts(
        monkeypatch,
        tmp_path,
        *form,
        "--repair",
        verdicts=(False, False, False, True),
    )

    assert code == 0
    doc = _record(folder)
    assert doc["parameters"]["margin"] == 0.35
    assert doc["parameters"]["walls"] == "drawn"
    assert doc["parameters"]["repair"] == {
        "applied": True,
        "band": optimize.REPAIR_BAND_M,
        "width_extra": optimize.REPAIR_WIDTH_EXTRA,
    }
    argv = shlex.split(doc["command"])[3:]
    assert "auto" not in doc["command"]
    assert runner._parser().parse_args(argv).margin == 0.35
    assert "--repair" in argv


def test_raceline_1845_an_unrepaired_line_says_so(monkeypatch, tmp_path):
    code, folder, _ = _attempts(
        monkeypatch, tmp_path, "--margin", "0.4", "--repair"
    )

    assert code == 0
    assert _record(folder)["parameters"]["repair"]["applied"] is False


def test_raceline_1845_without_repair_the_record_has_no_such_key(
    monkeypatch, tmp_path
):
    code, folder, _ = _attempts(monkeypatch, tmp_path, "--margin", "0.4")

    assert code == 0
    doc = _record(folder)
    assert "repair" not in doc["parameters"]
    assert doc["command"].endswith("--margin 0.4")


OUT_OF_TIME = {
    "timeout": subprocess.TimeoutExpired("run_tum_mintime.py", 5.0),
    "wall_time": tum.MintimeFailed("Maximum_WallTime_Exceeded", 900),
    "cpu_time": tum.MintimeFailed("Maximum_CpuTime_Exceeded", 900),
}


@pytest.mark.parametrize("kind", sorted(OUT_OF_TIME))
@pytest.mark.parametrize("extra", [("auto", "--repair"), ("0.4",)])
def test_raceline_1840_a_time_limit_stops_the_run(
    monkeypatch, tmp_path, capsys, kind, extra
):
    """A busy machine is not a rejected line: no step down, no repair."""
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        *extra,
        raises={0: OUT_OF_TIME[kind]},
    )

    assert code == runner.EXIT_NO_VERDICT
    assert len(seen["solve"]) == 1 and seen["repair"] == []
    assert not folder.exists()
    err = capsys.readouterr().err
    assert "out of time" in err and "nothing written" in err


def test_raceline_1840_a_repair_out_of_time_stops_the_run(
    monkeypatch, tmp_path, capsys
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False,),
        raises={"repair": OUT_OF_TIME["timeout"]},
    )

    assert code == runner.EXIT_NO_VERDICT
    assert len(seen["solve"]) == 1 and len(seen["repair"]) == 1
    assert not folder.exists()
    assert "out of time" in capsys.readouterr().err


def test_raceline_1840_drawn_walls_are_refused_with_mincurv(
    monkeypatch, tmp_path
):
    """Its passes take no walls, so it would measure widths to the offsets."""
    calls = []
    monkeypatch.setattr(optimize, "run_tum", _feasible_tum(calls))

    with pytest.raises(SystemExit) as stopped:
        runner.main(_argv(tmp_path, *_drawn_args(tmp_path)))

    message = str(stopped.value)
    assert "--walls drawn" in message and "tum_mincurv_iqp" in message
    assert calls == []


def test_raceline_1845_limits_md_says_a_line_was_repaired(
    monkeypatch, tmp_path
):
    vehicle = _planned_vehicle_file(tmp_path)
    code, folder, _ = _mintime_run(monkeypatch, tmp_path, vehicle=vehicle)
    assert code == 0
    doc = _record(folder)
    plain = limits.render(doc, load_vehicle(vehicle))
    assert "repair" not in plain

    def rendered(applied):
        doc["parameters"]["repair"] = {"applied": applied, "band": 0.1}
        return limits.render(doc, load_vehicle(vehicle))

    assert rendered(False) == plain
    repaired = rendered(True)
    assert "| repaired |" in repaired
    assert (
        "active limits (share of solver nodes, before the repair)" in repaired
    )
    assert "active limits (share of solver nodes) " not in repaired
    # a record without the solver's report says it too
    del doc["report"]
    assert "| repaired |" in limits.render(doc, load_vehicle(vehicle))


@pytest.mark.parametrize("mode", ["observed", "non_free"])
def test_raceline_1840_only_a_drawn_map_hands_its_walls_to_the_solver(
    monkeypatch, tmp_path, mode
):
    """A surveyed map keeps the offset widths: its committed lines were solved
    with them."""
    seen = []

    def chain(*a, **k):
        seen.append(k.get("walls"))
        return optimize.mintime_chain(*a, **k)

    monkeypatch.setattr(optimize, "run_tum", _feasible_tum())
    monkeypatch.setattr(optimize, "run_tum_mintime", _feasible_mintime())
    monkeypatch.setattr(runner, "mintime_chain", chain)
    ring, pose = _ring_args(tmp_path)
    argv = _mintime_argv(tmp_path, tmp_path / "out", "--map", str(ring), *pose)

    assert runner.main([*argv, "--walls", mode]) == 0
    assert seen == [None]


def test_raceline_1845_repaired_is_said_of_the_accepted_margin_only(
    monkeypatch, tmp_path
):
    """Repaired and rejected at one margin, accepted as solved at the next."""
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False, False, True),
    )

    assert code == 0 and len(seen["repair"]) == 1
    assert _record(folder)["parameters"]["repair"]["applied"] is False


def _repaired_run(monkeypatch, tmp_path, speed, *extra, **kw):
    """Rejected, then a repair that returns the line at ``speed`` m/s."""

    def judged_after(line, vehicle, margin, walls, timeout):
        return dataclasses.replace(line, v=np.full(len(line.v), speed))

    code, folder, _ = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "0.4",
        "--repair",
        *extra,
        verdicts=(False, True),
        repair_as=judged_after,
        **kw,
    )
    assert code == 0
    rows = np.loadtxt(folder / "raceline.csv", delimiter=";")
    return folder, rows[:, 5]


def test_raceline_1840_a_repaired_line_is_reprofiled(monkeypatch, tmp_path):
    _, v = _repaired_run(monkeypatch, tmp_path, 99.0, "--reprofile-speed")

    assert v.max() < 20.0  # not the repair's own speeds


def test_raceline_1845_the_report_is_of_the_repaired_line(
    monkeypatch, tmp_path
):
    """The solved line runs at 3 m/s, the repaired one at 2."""
    folder, v = _repaired_run(
        monkeypatch, tmp_path, 2.0, vehicle=_planned_vehicle_file(tmp_path)
    )

    assert v.max() == pytest.approx(2.0)
    assert _record(folder)["report"]["top_speed_mps"] == pytest.approx(2.0)


_DIES = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"


def _fails(line, code=1):
    """A child that ends with ``line`` last on stderr."""
    return f"import sys; print({line!r}, file=sys.stderr); sys.exit({code})"


def _not_converged(status, code=1):
    report = json.dumps({"status": status, "iterations": 3})
    return f"print('MINTIME_NOT_CONVERGED ' + {report!r}); exit({code})"


NO_VERDICT = {
    "killed": _DIES,
    "killed_under_uv": "raise SystemExit(137)",  # what ``uv run`` makes of 9
    "out_of_memory": _fails("MemoryError"),
    "crash": _fails("KeyError: 'x'"),
    "restoration": _not_converged("Restoration_Failed"),
    "iterations": _not_converged("Maximum_Iterations_Exceeded"),
    "infeasible_then_killed": _not_converged(
        "Infeasible_Problem_Detected", 137
    ),
    "words_then_killed": _fails("RuntimeError: Problem not solvable, x", 137),
    "words_not_last": _fails(
        "ValueError: constraints are inconsistent, no solution\nMemoryError"
    ),
}
REJECTIONS = {
    "infeasible": _not_converged("Infeasible_Problem_Detected"),
    "not_solvable": _fails(
        "RuntimeError: Problem not solvable, track might be too small to run "
        "with current safety distance!"
    ),
    "inconsistent": _fails(
        "ValueError: constraints are inconsistent, no solution"
    ),
}


@pytest.mark.parametrize("kind", sorted(NO_VERDICT))
@pytest.mark.parametrize("extra", [("auto", "--repair"), ("0.4",)])
def test_raceline_1840_a_solver_without_a_verdict_stops_the_run(
    monkeypatch, tmp_path, capsys, kind, extra
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        *extra,
        children={0: NO_VERDICT[kind]},
    )

    assert code == runner.EXIT_NO_VERDICT
    assert len(seen["solve"]) == 1 and seen["repair"] == []
    assert not folder.exists()
    err = capsys.readouterr().err
    assert "solver stopped at margin 0.40" in err and "nothing written" in err


@pytest.mark.parametrize("kind", sorted(NO_VERDICT))
def test_raceline_1840_a_repair_without_a_verdict_stops_the_run(
    monkeypatch, tmp_path, kind
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        "--repair",
        verdicts=(False,),
        children={"repair": NO_VERDICT[kind]},
    )

    assert code == runner.EXIT_NO_VERDICT
    assert len(seen["solve"]) == 1 and len(seen["repair"]) == 1
    assert not folder.exists()


@pytest.mark.parametrize("kind", sorted(REJECTIONS))
def test_raceline_1840_infeasible_steps_the_margin_down(
    monkeypatch, tmp_path, kind
):
    code, folder, seen = _attempts(
        monkeypatch,
        tmp_path,
        "--margin",
        "auto",
        children={0: REJECTIONS[kind]},
    )

    assert code == 0
    assert len(seen["solve"]) == 2
    assert _record(folder)["parameters"]["margin"] == 0.35

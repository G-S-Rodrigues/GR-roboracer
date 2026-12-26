"""Tier 1: the seam to the fork's minimum-time solver, with a fake env."""

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from raceline import tum

OPTIONS = {
    "mu_init": 1e-3,
    "max_iter": 3036,
    "max_wall_time_s": 1200,
    "threads": 3,
}
STATUS = {"status": "Solve_Succeeded", "iterations": 176, "wall_time_s": 3.0}
NOT_CONVERGED = {
    "status": "Maximum_Iterations_Exceeded",
    "iterations": 3036,
    "state_dir": None,
}


class FakeEnv:
    """Stands in for ``tum._tum_env_call`` and plays run_tum_mintime.py."""

    def __init__(self, tmp_path, fail=None, returncode=0):
        self.marker = tmp_path / "fake-ran"
        self.calls = []
        self.fail = fail
        self.returncode = returncode
        self.trajectory = np.arange(14, dtype=float).reshape(2, 7)

    def __call__(self, script, args, timeout, env=None):
        self.marker.write_text("ran")
        self.calls.append((script, [str(a) for a in args], timeout, env))
        out_csv = Path(args[6])
        export = Path(args[4])
        if self.fail:
            line = "MINTIME_NOT_CONVERGED " + json.dumps(self.fail) + "\n"
            return 1, line, "log"
        if self.returncode:
            return self.returncode, "", "Traceback: boom"
        (export / "mintime").mkdir(parents=True)
        (export / "mintime" / "solver_status.json").write_text(
            json.dumps(STATUS)
        )
        np.savetxt(out_csv, self.trajectory, delimiter=";")
        return 0, "", ""


def _run(monkeypatch, tmp_path, **kwargs):
    fake = FakeEnv(tmp_path, **kwargs)
    monkeypatch.setattr(tum, "_tum_env_call", fake)
    inputs = tmp_path / "inputs"
    seed = tmp_path / "seed.csv"
    result = None
    error = None
    try:
        result = tum.run_tum_mintime(
            tmp_path / "t.csv", inputs, 1.1, seed, dict(OPTIONS), timeout=77
        )
    except Exception as exc:  # noqa: BLE001 - the tests inspect it
        error = exc
    return fake, result, error


def test_raceline_1430_the_fake_env_really_runs(monkeypatch, tmp_path):
    fake, _, _ = _run(monkeypatch, tmp_path)

    assert fake.marker.read_text() == "ran"
    assert len(fake.calls) == 1


def test_raceline_1430_returns_the_trajectory_and_the_solver_status(
    monkeypatch, tmp_path
):
    fake, result, error = _run(monkeypatch, tmp_path)

    assert error is None
    traj, status = result
    assert np.array_equal(traj, fake.trajectory)
    assert status == STATUS


def test_raceline_1430_builds_argv_options_and_environment(
    monkeypatch, tmp_path
):
    fake, _, _ = _run(monkeypatch, tmp_path)

    script, args, timeout, env = fake.calls[0]
    assert script == "run_tum_mintime.py"
    assert timeout == 77
    track, inputs, width, seed, export, options_json, out_csv = args
    assert (track, inputs, width, seed) == (
        str(tmp_path / "t.csv"),
        str(tmp_path / "inputs"),
        "1.1",
        str(tmp_path / "seed.csv"),
    )
    options = json.loads(options_json)
    assert options == {
        "mu_init": 1e-3,
        "max_iter": 3036,
        "max_wall_time_s": 1200,
        "exact_arc_length": True,
    }
    assert env["OPENBLAS_NUM_THREADS"] == "3"
    assert env["OMP_NUM_THREADS"] == "3"
    assert env["MKL_NUM_THREADS"] == "3"


def test_raceline_1430_exports_into_a_temp_dir_never_the_package(
    monkeypatch, tmp_path
):
    fake, _, _ = _run(monkeypatch, tmp_path)

    export = Path(fake.calls[0][1][4])
    assert tum._TUM_ENV not in export.parents
    assert not export.exists()  # cleaned up: a temp dir, not a kept one


class _StatusThenFail(FakeEnv):
    """A solve that leaves its status in the export before it gives up."""

    def __call__(self, script, args, timeout, env=None):
        result = super().__call__(script, args, timeout, env)
        folder = Path(args[4]) / "mintime"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "solver_status.json").write_text(json.dumps(STATUS))
        return result


@pytest.mark.parametrize("fail", [None, NOT_CONVERGED])
def test_raceline_1430_a_given_export_dir_is_passed_on_and_kept(
    monkeypatch, tmp_path, fail
):
    fake = _StatusThenFail(tmp_path, fail=fail)
    monkeypatch.setattr(tum, "_tum_env_call", fake)
    kept = tmp_path / "kept"
    solve = functools.partial(
        tum.run_tum_mintime,
        tmp_path / "t.csv",
        tmp_path / "inputs",
        1.1,
        tmp_path / "seed.csv",
        dict(OPTIONS),
        export_dir=kept,
    )

    if fail:
        with pytest.raises(tum.MintimeFailed):
            solve()
    else:
        assert solve()[1] == STATUS

    assert fake.calls[0][1][4] == str(kept)
    assert (kept / "mintime" / "solver_status.json").is_file()


def test_raceline_1430_not_converged_raises_naming_status_and_iterations(
    monkeypatch, tmp_path
):
    _, result, error = _run(monkeypatch, tmp_path, fail=NOT_CONVERGED)

    assert result is None
    assert isinstance(error, tum.MintimeFailed)
    assert error.status == "Maximum_Iterations_Exceeded"
    assert error.iterations == 3036
    assert "Maximum_Iterations_Exceeded" in str(error)
    assert "3036" in str(error)


def test_raceline_1430_any_other_failure_carries_stderr(monkeypatch, tmp_path):
    _, _, error = _run(monkeypatch, tmp_path, returncode=2)

    assert isinstance(error, RuntimeError)
    assert not isinstance(error, tum.MintimeFailed)
    assert "Traceback: boom" in str(error)


def _fake_mincurv_env(calls):
    """Stands in for ``tum._tum_env_call`` and plays run_tum.py."""

    def fake(script, args, timeout, env=None):
        calls.append((script, [str(a) for a in args], timeout, env))
        np.savetxt(Path(args[4]), np.zeros((2, 7)), delimiter=";")
        return 0, "", ""

    return fake


def test_raceline_1640_live_view_reaches_every_child_through_its_env(
    monkeypatch, tmp_path
):
    live = tmp_path / "live" / "view.jsonl"
    calls = []
    monkeypatch.setattr(tum, "_tum_env_call", _fake_mincurv_env(calls))
    tum.run_tum(tmp_path / "t.csv", tmp_path / "in", "mincurv_iqp", 1.1)
    tum.run_tum(
        tmp_path / "t.csv",
        tmp_path / "in",
        "mincurv_iqp",
        1.1,
        live_view=live,
        live_stage="mincurv_pass2",
    )

    (_, plain_args, _, plain_env), (_, live_args, _, live_env) = calls
    assert plain_args[:4] == live_args[:4]  # argv layout unchanged
    assert len(plain_args) == len(live_args) == 5
    assert "RACELINE_LIVE_VIEW" not in (plain_env or {})
    assert live_env["RACELINE_LIVE_VIEW"] == str(live)
    assert live_env["RACELINE_LIVE_STAGE"] == "mincurv_pass2"

    fake, _, error = _run(monkeypatch, tmp_path)
    assert error is None
    assert "RACELINE_LIVE_VIEW" not in fake.calls[0][3]
    fake = FakeEnv(tmp_path)
    monkeypatch.setattr(tum, "_tum_env_call", fake)
    tum.run_tum_mintime(
        tmp_path / "t.csv",
        tmp_path / "inputs",
        1.1,
        tmp_path / "seed.csv",
        dict(OPTIONS),
        timeout=77,
        live_view=live,
    )
    script, args, _, env = fake.calls[0]
    assert script == "run_tum_mintime.py"
    assert len(args) == 7  # the layout RACELINE-1430 pins
    assert env["RACELINE_LIVE_VIEW"] == str(live)
    assert env["RACELINE_LIVE_STAGE"] == "mintime"
    assert env["OPENBLAS_NUM_THREADS"] == "3"  # the threads stay

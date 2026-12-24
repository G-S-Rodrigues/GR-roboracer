"""Tests for the parallel tier-4 run: how many workers, which command, and
that no two workers ever share a ROS domain."""

from __future__ import annotations

import contextlib
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tests" / "lib"))

from roboracer_test_keywords import keywords, worker_domain  # noqa: E402

from scripts import run_acceptance  # noqa: E402

# Domains something else in this repository owns: dev, gpu, AutoDRIVE's
# 60-69 stack/devkit pairs, map_track.sh and mola_map_track.sh.
TAKEN = {42, 43, *range(60, 70), 77}


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    # setenv first, so whatever the code under test writes is undone too.
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    for name in (
        "ACCEPTANCE_DOMAIN_BASE",
        "ACCEPTANCE_PROCESSES",
        "ACCEPTANCE_OUTPUT_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_check_3000_every_worker_has_its_own_free_domain() -> None:
    """CHECK-3000: each worker index maps to a distinct domain nothing else
    here uses, for every worker the runner may start."""
    count = worker_domain.domain_capacity()
    assert count >= run_acceptance.MAX_PROCESSES
    domains = [worker_domain.use_worker_domain(str(i)) for i in range(count)]
    assert len(set(domains)) == count
    assert not set(domains) & TAKEN
    assert max(domains) <= 101
    assert os.environ["ROS_DOMAIN_ID"] == str(domains[-1])


def test_check_3010_a_worker_past_the_range_raises(monkeypatch) -> None:
    """CHECK-3010: an index with no domain raises, never wraps onto another
    worker's, and leaves the domain alone; so does a base out of range."""
    with pytest.raises(ValueError, match="no ROS domain"):
        worker_domain.use_worker_domain(worker_domain.domain_capacity())
    assert os.environ["ROS_DOMAIN_ID"] == "42"
    monkeypatch.setenv("ACCEPTANCE_DOMAIN_BASE", "102")
    with pytest.raises(ValueError, match="ACCEPTANCE_DOMAIN_BASE"):
        worker_domain.use_worker_domain(0)


@pytest.mark.parametrize("worker, domain", [("2", "82"), (None, "42")])
def test_check_3020_library_takes_the_domain_when_built(
    monkeypatch, worker, domain
) -> None:
    """CHECK-3020: building the keyword library, which Robot does before any
    keyword can initialise rclpy, sets the worker's domain; plain `robot`
    keeps the caller's."""

    class BuiltIn:
        def get_variable_value(self, name: str):
            assert name == "${PABOTEXECUTIONPOOLID}"
            return worker

    monkeypatch.setattr(keywords, "BuiltIn", BuiltIn)
    keywords.RacingTestKeywords()
    assert os.environ["ROS_DOMAIN_ID"] == domain


def test_check_3030_worker_count_follows_the_scarcer_resource() -> None:
    """CHECK-3030: cores, memory, the cap and the domains each bound the
    count, and a machine too small for two still runs one."""
    choose = run_acceptance.choose_processes
    cores = run_acceptance.CORES_PER_CASE
    memory = run_acceptance.MEMORY_PER_CASE_GB
    reserve = run_acceptance.MEMORY_RESERVE_GB
    assert choose(2 * cores, 1000, 20) == 2
    assert choose(1000, reserve + 2 * memory, 20) == 2
    assert choose(1000, 1000, 20) == run_acceptance.MAX_PROCESSES
    assert choose(1000, 1000, 1) == 1
    assert choose(0.5, 0.1, 20) == 1


def test_check_3030_container_limits_bound_the_resources(tmp_path) -> None:
    """CHECK-3030: a cgroup quota or limit below the host's is what counts."""
    (tmp_path / "cpu.max").write_text("50000 100000\n")
    (tmp_path / "memory.max").write_text(f"{3 * 2**30}\n")
    (tmp_path / "memory.current").write_text(f"{2**30}\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 99 kB\nMemAvailable: 8388608 kB\n")
    assert run_acceptance.available_cores(tmp_path) == 0.5
    assert run_acceptance.available_memory_gb(tmp_path, meminfo) == 2.0
    (tmp_path / "memory.max").write_text("max\n")
    assert run_acceptance.available_memory_gb(tmp_path, meminfo) == 8.0


def test_check_3030_other_sessions_load_is_not_free(tmp_path) -> None:
    """CHECK-3030: cores another session is burning are not offered, and an
    idle machine measures as idle."""
    assert run_acceptance.free_cores(16, 12.8, 16) == pytest.approx(3.2)
    assert run_acceptance.free_cores(4, 2, 16) == 4
    assert run_acceptance.free_cores(4, 20, 16) == 0
    stat = tmp_path / "stat"
    stat.write_text("cpu  9 0 9 99 9 0 0 0 0 0\ncpu0 1 1 1 1\n")
    assert run_acceptance.busy_cores(stat, seconds=0.01) == 0


def test_check_3040_command_splits_per_case_and_keeps_robot_args() -> None:
    """CHECK-3040: several workers run pabot split per case, one runs plain
    robot, and both get the caller's selection last."""
    selection = ["--include", "impl:pose_source=amcl", "tests/acceptance"]
    many = run_acceptance.command(3, selection)
    assert many[0] == "pabot"
    assert "--testlevelsplit" in many
    assert many[many.index("--processes") + 1] == "3"
    one = run_acceptance.command(1, selection)
    assert one[0] == "robot"
    assert "--testlevelsplit" not in one
    assert many[-3:] == one[-3:] == selection


def test_check_3040_processes_override(monkeypatch) -> None:
    """CHECK-3040: the flag wins over the variable; nonsense is refused."""
    split = run_acceptance.split_processes
    assert split(["tests"]) == (None, ["tests"])
    monkeypatch.setenv("ACCEPTANCE_PROCESSES", "2")
    assert split(["tests"]) == (2, ["tests"])
    assert split(["--processes", "3", "tests"]) == (3, ["tests"])
    with pytest.raises(SystemExit):
        split(["--processes", "0", "tests"])


def test_check_3050_the_recording_stays_in_the_shared_output(
    monkeypatch, tmp_path
) -> None:
    """CHECK-3050: a parallel case's recordings land where the serial run's
    do (the nightly uploads them by path), not in pabot_results/<n>/."""
    monkeypatch.setenv("ACCEPTANCE_OUTPUT_ROOT", str(tmp_path))
    assert keywords._output_root() == tmp_path


def test_check_3060_the_gate_runs_tier_4_only_through_the_runner() -> None:
    """CHECK-3060: check.sh never calls robot itself, so no mode falls back
    to one shared domain."""
    text = (REPO_ROOT / "scripts" / "check.sh").read_text()
    lines = [line.strip() for line in text.splitlines()]
    assert not [x for x in lines if x.startswith(("robot ", "pabot "))]
    assert sum("scripts/run_acceptance.py" in x for x in lines) == 4


def test_check_3070_parallel_cases_run_on_distinct_domains(tmp_path) -> None:
    """CHECK-3070: a real pabot run of two overlapping cases: each reports
    its own domain, and one failing case fails the run."""
    pytest.importorskip("pabot", reason="the dev image predates pabot")
    suite = tmp_path / "probe.robot"
    suite.write_text(
        "*** Settings ***\n"
        "Library    roboracer_test_keywords.keywords.RacingTestKeywords\n"
        "Library    OperatingSystem\n"
        "*** Test Cases ***\n"
        "One\n    Record\n"
        "Two\n    Record\n    Fail    on purpose\n"
        "*** Keywords ***\n"
        "Record\n"
        "    ${domain}=    Get Environment Variable    ROS_DOMAIN_ID\n"
        f"    Create File    {tmp_path}/domains/${{TEST NAME}}    ${{domain}}\n"
        # Each waits for the other, so passing proves the two overlap.
        f"    Wait Until Created    {tmp_path}/domains/One    30s\n"
        f"    Wait Until Created    {tmp_path}/domains/Two    30s\n"
    )
    # Create File races when two cases both find the directory missing.
    (tmp_path / "domains").mkdir()
    line = run_acceptance.command(2, [str(suite)])
    line[line.index("--outputdir") + 1] = str(tmp_path / "out")
    done = subprocess.run(
        line, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    found = {p.name: p.read_text() for p in (tmp_path / "domains").iterdir()}
    assert sorted(found.values()) == ["80", "81"], done.stdout + done.stderr
    assert done.returncode == 1, done.stdout + done.stderr


def test_check_3080_each_case_records_to_its_own_file(
    monkeypatch, tmp_path
) -> None:
    """CHECK-3080: the baseline lap and the track-limit case overlap in a
    parallel run, so neither may use the launch's one default recording."""
    monkeypatch.setenv("ACCEPTANCE_OUTPUT_ROOT", str(tmp_path))
    paths = []
    monkeypatch.setattr(
        keywords,
        "run_scenario",
        lambda **k: paths.append(k["launch_arguments"]["recording_path"]),
    )
    monkeypatch.setattr(
        keywords,
        "run_scenario_with_track_limit_violation",
        lambda **k: paths.append(k["recording_path"]),
    )
    library = keywords.RacingTestKeywords()
    library.run_racing_scenario(seed=1)
    library.violate_track_limits_during_scenario(seed=1)
    assert len(set(paths)) == 2
    assert all(Path(p).is_relative_to(tmp_path) for p in paths)


@pytest.fixture
def _runner(monkeypatch, tmp_path):
    """main() with its machine, paths and processes replaced; returns what it
    would have started."""
    started: list[tuple[str, list[str], str | None]] = []

    def record(kind: str, line: list[str]) -> int:
        root = os.environ.get("ACCEPTANCE_OUTPUT_ROOT")
        started.append((kind, line, root))
        return 0

    monkeypatch.setenv("ACCEPTANCE_OUTPUT_ROOT", "unset")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_acceptance, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_acceptance, "OUTPUT_ROOT", tmp_path / "out")
    monkeypatch.setattr(run_acceptance, "LANE", tmp_path)
    monkeypatch.setattr(run_acceptance, "busy_cores", lambda: 0.0)
    monkeypatch.setattr(
        run_acceptance.importlib.util, "find_spec", lambda name: object()
    )
    monkeypatch.setattr(
        run_acceptance, "run_parallel", lambda line: record("child", line)
    )
    monkeypatch.setattr(
        run_acceptance.os, "execvp", lambda _, line: record("exec", line)
    )
    return started


def test_check_3090_main_prepares_the_run(_runner, tmp_path) -> None:
    """CHECK-3090: a parallel run gets the shared output root and no cached
    split or stale result, and more workers than domains is refused."""
    (tmp_path / "out").mkdir()
    stale = [tmp_path / ".pabotsuitenames", tmp_path / "out" / "output.xml"]
    for path in stale:
        path.write_text("stale")
    assert run_acceptance.main(["--processes", "2", "suite"]) == 0
    ((kind, line, root),) = _runner
    assert (kind, line[0], root) == ("child", "pabot", str(tmp_path / "out"))
    assert not [path for path in stale if path.exists()]
    with pytest.raises(SystemExit, match="ROS domains"):
        run_acceptance.main(["--processes", "23", "suite"])


def test_check_3090_main_without_pabot_runs_serially(
    _runner, monkeypatch, capsys
) -> None:
    """CHECK-3090: an image older than the pin still runs every case."""
    monkeypatch.setattr(
        run_acceptance.importlib.util, "find_spec", lambda name: None
    )
    run_acceptance.main(["--processes", "2", "suite"])
    assert _runner[0][:2] == ("exec", run_acceptance.command(1, ["suite"]))
    assert "Rebuild it" in capsys.readouterr().out


def _domains_are_held(lane: Path) -> bool:
    fd = os.open(lane, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def test_check_3100_main_holds_the_domains_and_explains_a_failure(
    _runner, monkeypatch, tmp_path, capsys
) -> None:
    """CHECK-3100: a second parallel run is kept out for the whole run and
    no longer, and a failed run prints why."""

    def failing(_line: list[str]) -> int:
        assert _domains_are_held(tmp_path)
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "output.xml").write_text(
            '<robot generator="Robot" schemaversion="5"><suite name="S">'
            '<test id="s1-t1" name="T"><status status="FAIL">the reason'
            '</status></test><status status="FAIL"/></suite></robot>'
        )
        return 3

    monkeypatch.setattr(run_acceptance, "run_parallel", failing)
    assert run_acceptance.main(["--processes", "2", "suite"]) == 3
    assert "the reason" in capsys.readouterr().out
    assert not _domains_are_held(tmp_path)


def _probe_line(
    tmp_path: Path, body: str, first: str = "No Operation"
) -> list[str]:
    pytest.importorskip("pabot", reason="the dev image predates pabot")
    suite = tmp_path / "probe.robot"
    suite.write_text(
        "*** Settings ***\nLibrary    Process\nLibrary    OperatingSystem\n"
        f"*** Test Cases ***\nOne\n    {first}\nTwo\n{body}"
    )
    line = run_acceptance.command(2, [str(suite)])
    line[line.index("--outputdir") + 1] = str(tmp_path / "out")
    return line


def test_check_3110_failures_are_explained(
    monkeypatch, tmp_path, capfd
) -> None:
    """CHECK-3110: the assertion text reaches the console, which pabot
    alone does not print."""
    monkeypatch.chdir(tmp_path)
    line = _probe_line(tmp_path, "    Fail    distinctive message\n")
    assert run_acceptance.run_parallel(line) == 1
    assert "distinctive message" not in capfd.readouterr().out
    run_acceptance.print_failures(tmp_path / "out" / "output.xml")
    assert "distinctive message" in capfd.readouterr().out


def test_check_3110_a_worker_crash_after_its_test_fails(
    monkeypatch, tmp_path
) -> None:
    """CHECK-3110: a crash at interpreter exit, every test passed, is red."""
    monkeypatch.chdir(tmp_path)
    line = _probe_line(
        tmp_path,
        "    Evaluate    atexit.register(os._exit, 139)    atexit, os\n",
    )
    assert run_acceptance.run_parallel(line) == 1


def _start_runner(
    tmp_path: Path, first: str = "No Operation", stdout: int | None = None
) -> tuple[subprocess.Popen, Path]:
    """The runner in its own process group, once its second case has a child
    process; and that child's /proc stat file."""
    line = _probe_line(
        tmp_path,
        f"    Start Process    sh -c 'echo $$ > {tmp_path}/pid; "
        "exec sleep 60'    shell=True\n    Sleep    60s\n",
        first,
    )
    runner = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys; from scripts import run_acceptance as r; "
            "sys.exit(r.run_parallel(sys.argv[1:]))",
            *line,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        start_new_session=True,
        stdout=stdout,
    )
    pid = tmp_path / "pid"
    deadline = time.monotonic() + 30
    while not (pid.is_file() and pid.read_text().strip()):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    return runner, Path(f"/proc/{pid.read_text().strip()}/stat")


def _assert_gone(state: Path) -> None:
    # Gone, or a zombie nobody has reaped in a container without an init.
    with contextlib.suppress(FileNotFoundError):
        assert state.read_text().rsplit(")", 1)[1].split()[0] == "Z"


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_check_3110_stopping_the_runner_stops_its_workers(
    tmp_path, signum
) -> None:
    """CHECK-3110: a stop sent to the whole process group, as `timeout` and
    Ctrl-C do, twice, leaves no worker nor anything it launched."""
    runner, state = _start_runner(tmp_path)
    os.killpg(runner.pid, signum)
    time.sleep(0.2)
    os.killpg(runner.pid, signum)
    assert runner.wait(timeout=30) == 128 + signum
    _assert_gone(state)


def test_check_3110_a_reader_that_leaves_stops_the_workers(tmp_path) -> None:
    """CHECK-3110: `| head` stops the simulations too, not only the runner."""
    runner, state = _start_runner(tmp_path, "Sleep    4s", subprocess.PIPE)
    assert runner.stdout is not None
    runner.stdout.close()
    assert runner.wait(timeout=30) == 128 + signal.SIGPIPE
    _assert_gone(state)


def test_check_3110_a_full_disk_stops_the_child() -> None:
    """CHECK-3110: output that cannot be written is a stop, not a crash that
    leaves pabot running."""
    child = "echo started; exec sleep 60"
    with open("/dev/full", "w") as full:
        runner = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from scripts import run_acceptance as r; "
                "sys.exit(r.run_parallel(['sh', '-c', sys.argv[1]]))",
                child,
            ],
            cwd=REPO_ROOT,
            stdout=full,
            timeout=30,
        )
    assert runner.returncode == 128 + signal.SIGPIPE

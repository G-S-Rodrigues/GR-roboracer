#!/usr/bin/env python3
"""Run the tier-4 Robot Framework cases in parallel with pabot.

    scripts/run_acceptance.py [--processes N] [robot options] tests/acceptance

Every case launches its own simulator and ROS graph, so each worker gets its
own ROS_DOMAIN_ID (roboracer_test_keywords.worker_domain). The worker count
comes from what the machine has free, because a starved simulation fails as a
stack fault (repo-gotchas #48): CORES_PER_CASE and MEMORY_PER_CASE_GB are
measured, not guessed. ``--processes`` or ``$ACCEPTANCE_PROCESSES`` overrides
the count. One worker, or an image without pabot, runs plain ``robot``: the
same cases and the same verdict, slower.

The exit code is robot's or pabot's, with one addition: a worker that fails
after its last test passed (a crash at teardown) fails the run, as it would
under robot. Stopping this script stops every simulation it started. Two
parallel runs on one machine (sharing /lane) take turns, because both would
use the same domains whatever the caller's ROS_DOMAIN_ID is.
"""

from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tests" / "lib"))

from roboracer_test_keywords.worker_domain import domain_capacity  # noqa: E402

OUTPUT_ROOT = REPO_ROOT / "log" / "robot"
CGROUP = Path("/sys/fs/cgroup")
# The one directory every container shares (scripts/heavy_lane.sh).
LANE = Path("/lane")
# pabot's line for a worker that exited nonzero.
WORKER_FAILED = re.compile(r"\[ID:\d+\] FAILED ")
GIB = 2**30

# Serial run, 2026-12-23: a localization case averages 3.8-4.9 cores and
# peaks at 1.1 GB.
CORES_PER_CASE = 5.0
MEMORY_PER_CASE_GB = 1.5
# Left for the host, the editor and the runner itself.
MEMORY_RESERVE_GB = 2.0
# The most that has been measured to pass (16 cores).
MAX_PROCESSES = 3


def available_cores(cgroup: Path = CGROUP) -> float:
    """Cores this process may use: its affinity, less any cgroup quota."""
    cores = float(len(os.sched_getaffinity(0)))
    try:
        quota, period = (cgroup / "cpu.max").read_text().split()
        if quota != "max":
            cores = min(cores, int(quota) / int(period))
    except (OSError, ValueError):
        pass
    return cores


def busy_cores(stat: Path = Path("/proc/stat"), seconds: float = 2.0) -> float:
    """Cores the whole machine is using now, other sessions included: the
    heavy lane keeps out only the work that takes it."""

    def ticks() -> int:
        # user nice system idle iowait irq softirq steal
        fields = [
            int(x) for x in stat.read_text().split("\n", 1)[0].split()[1:9]
        ]
        return sum(fields) - fields[3] - fields[4]

    start, before = time.monotonic(), ticks()
    time.sleep(seconds)
    spent = (ticks() - before) / os.sysconf("SC_CLK_TCK")
    return max(0.0, spent / (time.monotonic() - start))


def free_cores(allowed: float, busy: float, host: int) -> float:
    """Cores left for this run: idle on the host, and within its own limit."""
    return max(0.0, min(allowed, host - busy))


def available_memory_gb(
    cgroup: Path = CGROUP, meminfo: Path = Path("/proc/meminfo")
) -> float:
    """Memory free for new work: the host's, less any cgroup limit."""
    free = 0.0
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            free = int(line.split()[1]) * 1024 / GIB
    try:
        limit = (cgroup / "memory.max").read_text().strip()
        if limit != "max":
            used = int((cgroup / "memory.current").read_text())
            free = min(free, (int(limit) - used) / GIB)
    except (OSError, ValueError):
        pass
    return free


def choose_processes(cores: float, memory_gb: float, capacity: int) -> int:
    """The most cases these resources run at once, at least one."""
    return max(
        1,
        min(
            int(cores // CORES_PER_CASE),
            int((memory_gb - MEMORY_RESERVE_GB) // MEMORY_PER_CASE_GB),
            MAX_PROCESSES,
            capacity,
        ),
    )


def split_processes(argv: list[str]) -> tuple[int | None, list[str]]:
    """Take ``--processes N`` off the front; the rest is robot's."""
    requested = os.environ.get("ACCEPTANCE_PROCESSES") or None
    if argv[:1] == ["--processes"]:
        if len(argv) < 2:
            raise SystemExit("--processes needs a number")
        requested, argv = argv[1], argv[2:]
    if requested is None:
        return None, argv
    if not requested.isdigit() or int(requested) < 1:
        raise SystemExit(f"processes must be a whole number >= 1: {requested}")
    return int(requested), argv


def command(processes: int, robot_args: list[str]) -> list[str]:
    """The robot or pabot command line for this many workers."""
    common = [
        "--pythonpath",
        str(REPO_ROOT / "tests" / "lib"),
        "--outputdir",
        str(OUTPUT_ROOT),
        *robot_args,
    ]
    if processes == 1:
        return ["robot", *common]
    return [
        "pabot",
        # One suite file holds every case, so the split is per case.
        "--testlevelsplit",
        "--processes",
        str(processes),
        # Nothing shares a lock or a value; its fixed port would collide with
        # a second run on this machine.
        "--no-pabotlib",
        *common,
    ]


@contextlib.contextmanager
def exclusive_domains() -> Iterator[None]:
    """Hold the worker domains: a second parallel run waits here. The lock is
    on the directory itself, so it needs no file another user may own, and it
    goes when this process does. Without the lane only runs of this checkout
    exclude each other."""
    if not LANE.is_dir():
        print(
            f"acceptance: no {LANE}: runs in other checkouts are not excluded",
            flush=True,
        )
    fd = os.open(LANE if LANE.is_dir() else REPO_ROOT, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                "acceptance: waiting for another parallel run to finish",
                flush=True,
            )
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def print_failures(output: Path) -> None:
    """Why each case failed: pabot's console names the case and no more."""
    from robot.api import ExecutionResult, ResultVisitor

    class Failures(ResultVisitor):
        def visit_test(self, test) -> None:
            if test.failed:
                print(f"FAIL {test.name}\n{test.message}\n", flush=True)

    if output.is_file():
        ExecutionResult(str(output)).visit(Failures())


def run_parallel(line: list[str]) -> int:
    """Run pabot as a child. It puts each worker in its own session and stops
    them on SIGINT only, and a second SIGINT can hang it. So pabot gets its
    own session, out of reach of `timeout` and Ctrl-C, which signal the whole
    process group, and the first stop is forwarded once. A reader that goes
    away (`| head`) is a stop too, noticed at pabot's next line."""
    received: list[int] = []
    child: subprocess.Popen[str] | None = None

    def stop(signum: int, _frame: object) -> None:
        first = not received
        received.append(signum)
        if child is not None and first:
            child.send_signal(signal.SIGINT)

    stopping = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    previous = {s: signal.signal(s, stop) for s in stopping}
    worker_failed = False
    try:
        child = subprocess.Popen(
            line,
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        if received:
            child.send_signal(signal.SIGINT)
        assert child.stdout is not None
        for text in child.stdout:
            try:
                print(text, end="", flush=True)
            except OSError:
                # The reader left, or the log's disk is full. Keep reading:
                # pabot must not hit a broken pipe as well.
                with open(os.devnull, "w") as devnull:
                    os.dup2(devnull.fileno(), sys.stdout.fileno())
                stop(signal.SIGPIPE, None)
            worker_failed = worker_failed or bool(WORKER_FAILED.search(text))
        code = child.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if received:
        return 128 + received[0]
    if code == 0 and worker_failed:
        print("acceptance: a worker failed after its tests passed", flush=True)
        return 1
    return code


def main(argv: list[str]) -> int:
    requested, robot_args = split_processes(argv)
    if not robot_args:
        print(__doc__, file=sys.stderr)
        return 2
    cores = free_cores(available_cores(), busy_cores(), os.cpu_count() or 1)
    memory = available_memory_gb()
    capacity = domain_capacity()
    processes = requested or choose_processes(cores, memory, capacity)
    if processes > capacity:
        raise SystemExit(f"only {capacity} ROS domains for {processes} workers")
    if processes > 1 and importlib.util.find_spec("pabot") is None:
        print(
            "acceptance: pabot is not in this image; running serially. "
            "Rebuild it: docker compose -f docker/docker-compose.yaml "
            "build dev",
            flush=True,
        )
        processes = 1
    print(
        f"acceptance: {processes} at a time "
        f"({cores:.1f} cores, {memory:.1f} GB free)",
        flush=True,
    )
    os.chdir(REPO_ROOT)
    os.environ["ACCEPTANCE_OUTPUT_ROOT"] = str(OUTPUT_ROOT)
    # pabot's cached split and order from an earlier run: always start fresh.
    Path(".pabotsuitenames").unlink(missing_ok=True)
    # So a run that writes no result never reports the last one's failures.
    (OUTPUT_ROOT / "output.xml").unlink(missing_ok=True)
    line = command(processes, robot_args)
    if processes == 1:
        os.execvp(line[0], line)
    with exclusive_domains():
        code = run_parallel(line)
    if code:
        print_failures(OUTPUT_ROOT / "output.xml")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

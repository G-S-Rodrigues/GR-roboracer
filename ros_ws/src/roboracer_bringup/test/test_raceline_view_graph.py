"""Tier 2: BRINGUP-2100, the relay node publishes the last record's line.

The node runs as its installed executable in a namespace under PREFIX
(gotcha #39). Three records go to a tmp JSONL, then a MarkerArray whose line
has the last record's point count and a RacelineIteration with its `iter`
must arrive. Plain pytest (a fresh process); needs ROS_DOMAIN_ID set by the
caller.
"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from roboracer_interfaces.msg import RacelineIteration
from visualization_msgs.msg import MarkerArray

PREFIX = "/test_raceline_view"
NODE = f"{PREFIX}/roboracer_bringup_raceline_view"


def _qos(durability: DurabilityPolicy) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=durability,
    )


def _record(i: int, n: int) -> dict:
    return {
        "stage": "mincurv_pass1",
        "kind": "iter",
        "t_wall": 100.0 + i,
        "iter": i,
        "xy": [[float(k), float(i)] for k in range(n)],
        "kappa": [0.1 * k for k in range(n)],
        "objective": 1.0 / (i + 1),
    }


def test_bringup_2100_last_record_reaches_markers_and_iteration(
    tmp_path: Path,
) -> None:
    """BRINGUP-2100: point counts differ per record; the last one wins."""
    path = tmp_path / "live.jsonl"
    manifest = {"record_type": "manifest", "schema_version": 1, "writer": "t"}
    sizes = (5, 8, 6)
    records = [manifest, *(_record(i, n) for i, n in enumerate(sizes))]
    executable = (
        Path(get_package_prefix("roboracer_bringup"))
        / "lib"
        / "roboracer_bringup"
        / "roboracer_bringup_raceline_view"
    )
    assert executable.is_file(), f"no executable {executable}"
    rclpy.init()
    probe = rclpy.create_node("bringup_2100_probe")
    arrays: list[MarkerArray] = []
    iterations: list[RacelineIteration] = []
    probe.create_subscription(
        MarkerArray,
        f"{NODE}/markers",
        arrays.append,
        _qos(DurabilityPolicy.TRANSIENT_LOCAL),
    )
    probe.create_subscription(
        RacelineIteration,
        f"{NODE}/iteration",
        iterations.append,
        _qos(DurabilityPolicy.VOLATILE),
    )
    process = subprocess.Popen(
        [
            str(executable),
            "--ros-args",
            "-r",
            f"__ns:={PREFIX}",
            "-p",
            f"jsonl:={path}",
            "-p",
            "mode:=live",
        ],
        start_new_session=True,
        env={**os.environ},
    )
    try:
        # `iteration` is volatile: write the records only once the node's
        # publisher is matched to the probe, or the message is missed.
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not (
            probe.count_publishers(f"{NODE}/iteration")
        ):
            rclpy.spin_once(probe, timeout_sec=0.05)
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            rclpy.spin_once(probe, timeout_sec=0.05)
        path.write_text(
            "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
        )
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not (arrays and iterations):
            rclpy.spin_once(probe, timeout_sec=0.05)
        assert arrays, "no MarkerArray"
        line = {m.ns: m for m in arrays[-1].markers}["iter"]
        assert len(line.points) == sizes[-1]
        assert iterations[-1].iter == len(sizes) - 1
        assert iterations[-1].stage == "mincurv_pass1"
    finally:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
        probe.destroy_node()
        rclpy.shutdown()
    assert process.returncode == 0

#!/usr/bin/env python3
"""Run one seeded scenario through the real ROS graph and write its metrics.

The tier-3 tests pin their seeds so they can assert against a golden. This is
the same run for any seed: what the nightly multi-seed sweep drives, and what a
human runs to ask "does it lap on seed 7?" without editing a test.

It fails on the invariants a lap must hold for any seed -- the lap completes,
nothing is hit -- and reports the rest. Per-field agreement with
`tests/golden/baseline.json` is seed-42-specific and belongs to SIM-3040, not
here; use `scripts/compare_metrics.py` for that comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tests" / "lib"))

from roboracer_test_keywords.scenario_runner import (  # noqa: E402
    DEFAULT_TIMEOUT_SECONDS,
    StartMissed,
    run_scenario,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenario", default=None)
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS
    )
    parser.add_argument("--time-scale", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=None)
    # Which node owns map -> odom, and so which pose the controller drives
    # on (roboracer-qualifying.launch.py's POSE_SOURCE_CONFIGS).
    parser.add_argument("--pose-source", default="ground_truth")
    # The vehicle file every vehicle-taking node reads (the launch's `vehicle`
    # argument); absent, the launch's default stands.
    parser.add_argument("--vehicle", default=None)
    # Which line /trajectory carries and how the controller picks its speed
    # (the launch's `planner`, `raceline_optimizer` and `speed_source`);
    # absent, the launch's defaults stand.
    parser.add_argument("--planner", default=None)
    parser.add_argument("--raceline-optimizer", default=None)
    parser.add_argument("--speed-source", default=None)
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="run the pose source but keep the controller on ground truth",
    )
    arguments = parser.parse_args()

    launch_arguments = {
        name: value
        for name, value in (
            ("planner", arguments.planner),
            ("raceline_optimizer", arguments.raceline_optimizer),
            ("speed_source", arguments.speed_source),
            ("vehicle", arguments.vehicle),
        )
        if value
    }

    failures = []
    try:
        metrics = run_scenario(
            seed=arguments.seed,
            scenario=arguments.scenario,
            timeout=arguments.timeout,
            time_scale=arguments.time_scale,
            pose_source=arguments.pose_source,
            drive_on_estimate=not arguments.score_only,
            launch_arguments=launch_arguments or None,
        )
    except StartMissed as missed:
        # The lap ran and its metrics exist: keep them beside the verdict
        # (a late start is a finding about the run, not a lost run).
        outcome = missed.outcome
        metrics = dict(outcome or {})
        metrics["start"] = getattr(outcome, "start", None)
        metrics["start_missed"] = str(missed)
        failures.append(f"start missed: {missed}")
    record = json.dumps(metrics, indent=2, sort_keys=True, default=str)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(record + "\n", encoding="utf-8")
    print(record)

    if "lap_completed" in metrics and not metrics["lap_completed"]:
        failures.append("lap did not complete")
    if metrics.get("collision_count", 0) != 0:
        failures.append(f"{metrics['collision_count']} collisions")
    if failures:
        print(f"seed {arguments.seed}: " + "; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

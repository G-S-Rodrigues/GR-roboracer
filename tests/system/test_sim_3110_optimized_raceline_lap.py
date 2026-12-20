"""SIM-3110: one seeded Spielberg lap on the minimum-curvature raceline
completes through the real launch, collision-free, inside the run's
timeout. Its lap time is reported (`log/reports/SIM-3110.json`), not asserted
(ADR 0008).

The default vehicle follows `tracks/Spielberg/racelines/tum_mincurv_iqp/
gym-nominal-std-const-v1/raceline.csv` (data repo) with
`speed_source: trajectory`, so the line's own speed (a flat 3.0 m/s) is the
command, not the curvature schedule. Ground-truth pose only. The 20 m/s
gym-limits vehicle is the
planning benchmark's, not this gate's.

The reported lap time is *this* line's own measurement, read against the
baseline below; it is not a comparison with the centerline (ADR 0005 leaves
ranking peers to tier 5). A launch that silently loads the centerline laps in
~120.4 s, 7.3 s away: the report shows it, no assert does.
"""

from pathlib import Path

from roboracer_test_keywords.report import write_report
from roboracer_test_keywords.scenario_runner import run_scenario

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SCENARIO = str(REPOSITORY_ROOT / "config" / "scenarios" / "spielberg.yaml")

# 5x, as SIM-3090. Measured (part 6 step 1, seed 42, 5x): 61 s / 63 s / 65 s
# of wall time over three runs, lap 113.08 s each (0.00 s spread); seeds 7,
# 1030 and 2026 lapped in 113.13 / 113.09 / 113.16 s with no collision, no
# saturation event and no latch. The centerline lap on the curvature
# schedule is 120.41 s (spielberg_baseline.json).
TIME_SCALE = 5.0
LAP_WALL_SECONDS = 65.0
# 3x the measured wall time, as SIM-3090.
TIMEOUT_SECONDS = 3.0 * LAP_WALL_SECONDS
# Kept as the baseline the report is read against; no assert reads them.
# Seed 42's lap, 113.08 s in 3 of 3 runs (0.00 s spread). 0.05 is this test's
# own window, set at FLOAT_TOLERANCES' lap_time value when SIM-3110 landed.
# FLOAT_TOLERANCES moved to 0.1 on 2026-10-28 for the analytic-circle spread
# and this did not follow.
LAP_TIME_BASELINE = 113.08
LAP_TIME_TOLERANCE_BASELINE = 0.05


def test_sim_3110_optimized_raceline_lap() -> None:
    metrics = run_scenario(
        seed=42,
        scenario=SCENARIO,
        timeout=TIMEOUT_SECONDS,
        time_scale=TIME_SCALE,
        launch_arguments={
            "planner": "optimized_raceline",
            "raceline_optimizer": "tum_mincurv_iqp",
            "speed_source": "trajectory",
        },
    )

    write_report(
        "SIM-3110",
        metrics,
        seed=42,
        scenario="config/scenarios/spielberg.yaml",
        implementation="optimized_raceline/tum_mincurv_iqp",
        baseline={
            "lap_time": LAP_TIME_BASELINE,
            "lap_time_tolerance": LAP_TIME_TOLERANCE_BASELINE,
        },
    )
    assert metrics["lap_completed"] is True
    assert metrics["collision_count"] == 0
    assert metrics["control_saturation_events"] == 0
    assert metrics["vehicle_parameter_version"] == "f1tenth-default-v1"

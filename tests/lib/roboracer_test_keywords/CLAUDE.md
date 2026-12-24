# roboracer_test_keywords

Purpose: run the real `roboracer_bringup` graph headlessly and read back its outcome, for tiers 3 and 4.

Not an ament package — a plain `PYTHONPATH` library (`scripts/check.sh` adds `tests/lib` for both
`pytest tests/system` via `tests/system/conftest.py` and `robot --pythonpath tests/lib
tests/acceptance`). It needs `rclpy` and `roboracer_interfaces`, already on the path once the ROS overlay
is sourced; it needs no `colcon build` step of its own.

`scenario_runner.run_scenario` drives the actual launch file
(`roboracer_bringup/launch/roboracer-qualifying.launch.py`), not a parallel test-only graph — a passing tier-3
or tier-4 test proves the same thing `ros2 launch` gives a human. `keywords.py` is a thin Robot
Framework adapter over it; put new capability in `scenario_runner`/`ros_helpers` first, since tier 3
exercises it directly and more cheaply than a `.robot` suite can.

Test: `pytest tests/system` (tier 3), `python3 scripts/run_acceptance.py tests/acceptance` (tier 4: pabot,
one ROS domain per worker, set by `worker_domain.py` when the keyword library is built).

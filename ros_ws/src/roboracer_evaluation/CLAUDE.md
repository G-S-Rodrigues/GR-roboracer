# roboracer_evaluation

Purpose: score the stack against ground truth — the permanent comparison surface ADR 0005 needs.
Localization is the first tenant; navigation and lap timing are named future ones.

Public contract: `estimate_topic` (nav_msgs/Odometry, or geometry_msgs/PoseWithCovarianceStamped with
`estimate_type: pose_with_covariance`; best-effort subscription) against
`/ground_truth/odom`, to one `roboracer_interfaces/LocalizationError` per truth sample on
`/evaluation/localization_error`. `scripts/compare_localization.py` scores a recording offline.
`roboracer_evaluation.map_accuracy` (ROS-free) scores a produced grid's wall cells against the gym map image's
wall faces: raw cell-centre distance, so a perfect 5 cm map scores 2.5 cm, not 0.

`roboracer_evaluation.line_score` (ROS-free) scores a drive against the line it drove, for
`scripts/benchmark.py`; reported, never bounded.

Language: Python, a thin node over the ROS-free `roboracer_evaluation.localization`; Frenet via
`roboracer_common`'s binding, never a reimplementation. ament_cmake so tests carry tier labels.

Test: `colcon test --packages-select roboracer_evaluation` (EVAL-1010..1060, 1500..1540, 1700..1770 tier 1, EVAL-2010..2030 tier 2).

Trap: a stalled estimator has no error samples, and an error over none is zero. Every measure is
taken over truth samples and carries availability; never report an error without it (EVAL-1030).

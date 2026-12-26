# roboracer_controller_map

Purpose: MAP steering (Becker et al., arXiv 2209.04346), the experimental alternative to Pure Pursuit (`controller:=map`).

Public contract: `/odom` + `/trajectory` to `/controller/drive`, one command per `/odom`, stamped with it.

`map_command()` is ROS-free: `PurePursuit::compute` at the rear axle (curvature) and at the CoG (speed), and the tyre model's `steering_for` (`roboracer_tyre_model`). Do not edit the baseline package for it.

A refused input, or a command that is not finite, publishes nothing: the supervisor's stale stop takes the car, but only after a first command. Nothing else protects it from a NaN.

Write from the paper. The authors' MAP repository is GPL-3.0 and this repo is MIT: copy no code from it.

Params: `config/controllers/map.yaml` (not the vehicle file); the launch adds `tyre_file`, `maximum_speed`, `maximum_steering_angle`.

Test: `colcon test --packages-select roboracer_controller_map` (gtest, tier 1; CMAP-2010, tier 2). Aiming point (rear axle) is provisional. What was measured: `docs/agents_knowledge/control.md`.

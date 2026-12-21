# roboracer_bringup

Launch files, the support node the slice needs but no other package owns, and the hand-driving
node (Python: ROS-only scaffolding, kept out of `roboracer_common`).

## Contract

`support_node.py` owns `/trajectory`, `/track/boundaries`, `/visualization/track` and the
ground-truth `map -> odom` TF (the controller's `/odom` is remapped to `/ground_truth/odom`). Under
an estimator it stops broadcasting `map -> odom` (`publish_map_to_odom: false`) and publishes
`composed_odometry_topic` = latest `map -> odom` o `/odom` in `map`, which the controller drives on
(BRINGUP-1040, BRINGUP-2010). `amcl` starts `nav2_map_server` on the scenario's grid (BRINGUP-1060)
and takes its start pose from `initial_pose_topic` (BRINGUP-2020).

`teleop_node.py` (`drive:=teleop`): `/key_vel` to a rate-limited `/drive`, limits in `config/teleop/`;
it owns SIGINT, zeroing `/drive` on exit, not on a whole-launch Ctrl+C (BRINGUP-1998..2001).
`keyboard_node.py`: a Tk window publishing `/key_vel` from held arrows, several at once (BRINGUP-2040).

## Running it

From the repository root: `ros2 launch roboracer_bringup roboracer-qualifying.launch.py` (paths are
relative to the working directory). Arguments: `docs/configuration.md`. Tests: `./scripts/check.sh --fast`.

Trap: the planner resolver fails closed (BRINGUP-1160); it never falls back to the centerline,
except `track_centerline` on a map with no `<map>_raceline.csv` (Porto), whose speed is 0, so
`speed_source:=trajectory` there is refused (BRINGUP-1680). `simulator`, `autodrive_*` pick the
simulator; `raceline_optimizer` (`tum_mincurv_iqp` default | `tum_mintime`) the solver (docs/configuration.md).

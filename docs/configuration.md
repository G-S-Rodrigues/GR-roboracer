# Configuration

> **Target contract, not yet executable.** No launcher reads this YAML yet. Run today's command shown beside it.

Today you select a stack with `ros2 launch` arguments and two dedicated launches. This page
describes the single YAML file a future launcher will accept, and gives today's equivalent of every
field. Each field lists the values that exist now (`Available`) and the ones on the roadmap
(`Planned`). Capability status lives in the [README matrix](../README.md#capabilities-and-roadmap).

## Choose a workflow first

Pick one of two workflows. The choice decides which fields apply and which values are legal.

- `mapping`: build an occupancy-grid map of a track with the survey vehicle.
- `racing`: run a lap with a selected stack.

For example, in `mapping` the only legal `pose_source` is `ground_truth`: the mapper owns the
map, never the pose, so the car drives on exact pose. In `racing`, `slam_toolbox`, `amcl` and `mola` are
pose sources.

## Fixed services

These are always launched and have no field. Nothing selects them.

- `safety_supervisor` reads ground truth in simulation whatever the pose source, so a drifting
  estimate stops the car instead of fooling it.
- `roboracer_metrics` and `roboracer_evaluation`. The evaluation (`localization_error`) scores the
  estimate against ground truth.
- `roboracer_recording`, the support node and `robot_state_publisher`.

## Replaceable roles

| Role | Available (racing) | Available (mapping) | Planned | Reference default |
|---|---|---|---|---|
| `simulator` | `f1tenth_gym_jax`, `autodrive` (in development: see [AutoDRIVE](#the-autodrive-simulator)) | `f1tenth_gym_jax` | none | `f1tenth_gym_jax` |
| `pose_source` | `ground_truth`, `slam_toolbox`, `amcl`, `mola` | `ground_truth` | none | `ground_truth` |
| `mapper` | none (racing has no mapper) | `slam_toolbox` | none | n/a |
| `planner` | `track_centerline`, `optimized_raceline` | `track_centerline` | none | `track_centerline` |
| `controller` | `pure_pursuit`, `map` (experimental: see [MAP](workflows/racing.md#map-experimental)) | `pure_pursuit` | none | `pure_pursuit` |

`track_centerline` publishes the scenario's `<map>_raceline.csv`, which holds the track centerline
at constant speed. It was called `track_raceline` before part 6 of issue #12 renamed it for what it
is. `optimized_raceline` publishes the committed minimum-curvature line
`third_party/GR-roboracer-data/tracks/<Map>/racelines/<raceline_optimizer>/<limit set>/raceline.csv` (the set whose record names the vehicle's version) instead. A missing or
mismatched line is an error: the launch never falls back to the centerline. The one exception runs
the other way: under `track_centerline` a map with no `<map>_raceline.csv` (Porto has none yet) is
driven on its own centerline, published at speed 0 so the controller's schedule sets the speed;
`speed_source:=trajectory` there is refused, naming the map, because the car would never move. Exploratory methods
(MPC/MPCC, learned control, FAR-LIO) have no identifier and are not listed here.

The reference default is the composition every new implementation is verified in. Its names come
from `config/reference_stack.yaml`, which is a test map, not this schema.

## The AutoDRIVE vehicle

`config/vehicles/autodrive_roboracer.yaml` is the league car's file for the AutoDRIVE simulator
backend (`simulator:=autodrive`, see [The AutoDRIVE simulator](#the-autodrive-simulator)); the gym
cannot run it (it simulates a different car). Its geometry is
read from the sim's own prefab and guide (`config/vehicles/autodrive_roboracer/source.yaml`, every
value anchored to a pinned line) and its measurements are written only by
`tools/autodrive_identify.py` (`identified.yaml`). Its speed, acceleration and steering-rate caps are
the default's, and its laser mount is the true 0.2733 m, which matches its own description,
`autodrive_roboracer.urdf` (the AutoDRIVE RoboRacer model, imported from AutoDRIVE's BSD-2 FBX at full
resolution, about 47 MB). To look at it: `ros2 launch roboracer_vehicle_description display.launch.py vehicle:=config/vehicles/autodrive_roboracer.yaml`. The measured values (top speed not measured, braking
depending on speed) are under [AutoDRIVE car identification](results.md#autodrive-car-identification).

Its minimum-time dynamics file, `config/vehicles/autodrive_roboracer/tum_mintime.yaml`, is derived
from the same sources and AutoDRIVE's simulator code, with each value's provenance in
`config/vehicles/tum_mintime/reference.yaml`. Its tyre set is a stand-in copy of the F1TENTH gym fit
(provenance in `reference.yaml`), so the offline optimizer can build a minimum-time line for it, but
no committed raceline of either kind (minimum-curvature or minimum-time) exists for it, so
`planner:=optimized_raceline` has none to load on it yet.

`config/vehicles/autodrive_roboracer_fast.yaml` is the same car with higher caps (speed 4.5 m/s, acceleration 4.0 m/s^2,
steering rate 1.5 rad/s) and its own tables in `config/vehicles/autodrive_roboracer_fast/`. The caps are the owner's choice,
not measurements, and its GGV is a modelling bound (friction 1.0, from the prefab). It runs on `simulator:=autodrive` only; the
gym refuses it. A committed minimum-time Porto line exists for it, `third_party/GR-roboracer-data/tracks/Porto/racelines/tum_mintime/autodrive-nominal-fast-const-gymfit-v1/raceline.csv`.

`config/vehicles/autodrive_roboracer_uncapped.yaml` and `autodrive_roboracer_uncapped_window050.yaml` are the same car with
no hand-set speed cap: speed 23.0 m/s (a planning bound the lines do not reach, not a measured top speed), acceleration
11.7 m/s^2, steering rate 3.2 rad/s (the identified slew). Their tables are the identified laws of
`config/vehicles/autodrive_roboracer/limits_sliding.yaml`, drive 5.38 - 0.273 v and braking 5.4 + 0.273 v; braking was
measured only up to 4.92 m/s, so above that both are extrapolated. a_y is 7.2 m/s^2, the planning grip `tyres.yaml`
gives (below), a provisional choice. Each folder also holds `planning.yaml`, the optional file that says what a line is planned for (`maximum_speed`, which both
speed clamps must cover, and `maximum_yaw_rate`, here 12.0 rad/s). Drive either only with `speed_source:=trajectory`: the
default `curvature_schedule` may ask for up to 23 m/s on a straight. Both run on `simulator:=autodrive` only.

Each folder also holds `tyres.yaml`: the car's tyre curves and the grip to plan and drive at, every value labelled
measured, inferred, assumed, read or chosen. The line grip is 7.2 m/s^2 and the live limit 7.95 m/s^2 (0.85 of 9.35,
the highest value the car held for 0.2 s, a lower bound). Both are a provisional choice. 7.2 is at or below the combined
acceleration shown for 0.5 s in both laps in every corner radius band from 1.3 m up; it is the highest shown, not a
limit. Below 1.3 m nothing near it has been shown, and the committed lines go down to 0.57 m. No line reads the file
yet; MAP's node (`controller:=map`) does. The tables' a_y is a copy of its planning grip, held equal by a test. It is
written from the committed corner sweep, for each of the two folders:

```bash
env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py tyres \
    --sweep config/vehicles/autodrive_roboracer/identification/2026-iros-practice-corner-sweep.jsonl.gz \
    --identified config/vehicles/autodrive_roboracer/identified.yaml \
    --source config/vehicles/autodrive_roboracer/source.yaml \
    --out config/vehicles/autodrive_roboracer_uncapped/tyres.yaml
```

There are two files because a line is found by the vehicle's version, and Porto has two minimum-time lines for this
car, made with different solver curvature windows; the four sim-league tracks (`SRL_*`) have one, with the 0.5 m window.
The files differ only in the version string:

| Vehicle file | Its Porto line (limit set) | Curvature window | Lap estimate | Driven, mean of the laps without a slide |
|---|---|---|---|---|
| `autodrive_roboracer_uncapped_window050.yaml` | `autodrive-identified-full-const-window050cm-v2` | 0.5 m | 7.036 s | 7.068 s |
| `autodrive_roboracer_uncapped.yaml` | `autodrive-identified-full-const-window200cm-v2` | 2 m | 6.925 s | 6.962 s |

Both are planned at 7.2 m/s^2 with braking and cornering sharing the grip. The lap estimates come from the vehicle model; the
driven laps are from the AutoDRIVE simulator with Pure Pursuit and ground-truth pose, 9 valid drives each. Over two sets of valid drives the 2 m line slid in 8 of 52 passes of the corner at s 8-11 (2 of 36, then 6 of 16) and the 0.5 m line in none of 48. All 8 slides followed late or slow simulator frames: 5 of 5 passes with a mean frame gap over 30 ms, 3 of 10 with only a single gap over 45 ms, none of 37 with neither. The 0.5 m line met a gap over 45 ms in 14 passes but a mean over 30 ms in only one, so the drives do not show that it slides less under the same frames. The lap times in the table are the first set's. The solver braked at 5.29 m/s^2. Against the original `Porto.pgm`, not the cleaned map the
verifier's walls come from, the lines come within 0.404 m (0.5 m window) and 0.408 m (2 m) of an occupied cell. Each line's
`limits.md` has the rest. To drive one:

```sh
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive \
  vehicle:=config/vehicles/autodrive_roboracer_uncapped_window050.yaml scenario:=config/scenarios/porto.yaml \
  planner:=optimized_raceline raceline_optimizer:=tum_mintime speed_source:=trajectory laps:=2
# the 2 m line: vehicle:=config/vehicles/autodrive_roboracer_uncapped.yaml
```

All four AutoDRIVE files set the supervisor's `stale_input_timeout_ms` to 200 ms, against the gym's 100 ms, because the
AutoDRIVE sim runs on wall time and its frames have arrived 127-169 ms apart on a busy host (the headless container peaked at 169 ms at load 3.45);
a gap longer than 200 ms still stops the car (owner ruling 2026-11-11). On the Windows GUI route the supervisor latched twice
on apparent 204 and 246 ms gaps that coincide with periodic dev clock steps (under investigation, open topic
2026-11-11-b6-respawn-kidnap-and-clock-steps).

To redo the identification for a new edition, start `record` first and the sim after it (the sim
connects once and never retries):

```
env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py record \
    --config config/autodrive/simulator.yaml --out rec.jsonl.gz
env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py analyse \
    --recording rec.jsonl.gz \
    --source config/vehicles/autodrive_roboracer/source.yaml \
    --out config/vehicles/autodrive_roboracer/identified.yaml
```

The lateral limits (`limits_sliding.yaml`, `limits_peak.yaml`) come from a second recording and a corner sweep.
Record the lateral schedule the same way, with `record --schedule lateral`, run the closed-loop sweep with
`scripts/autodrive_qualify.sh --domain 64 --case corner_sweep --sweep-dir <dir>`, and write the two files.
The sweep directory (scenario copy, vehicle copy, `sweep.json`) and the combined `sweep.jsonl.gz` with its
`meta.rungs` came from a ladder driver that is not committed, so the committed recording cannot be
re-produced from the repo alone, and a fresh ladder for a new edition is its own plan.
`analyse --sweep` works on the committed `2026-iros-practice-corner-sweep.jsonl.gz` as it is:

```
env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py record \
    --config config/autodrive/simulator.yaml --schedule lateral --out rec.jsonl.gz
env -u PYTHONPATH uv run --locked --script tools/autodrive_identify.py analyse \
    --recording rec.jsonl.gz --sweep sweep.jsonl.gz \
    --source config/vehicles/autodrive_roboracer/source.yaml \
    --out-dir config/vehicles/autodrive_roboracer
```

## The AutoDRIVE simulator

`simulator:=autodrive` (racing launch only) starts `roboracer_sim_autodrive_server` in place of the
gym. It listens on a Socket.IO port that the AutoDRIVE simulator connects to once, so start the
launch first. Its arguments:

- `autodrive_bridge:=ours` (default) or `official`. `official` runs `roboracer_sim_autodrive_devkit`,
  which talks to the devkit's own bridge (a ROS 2 Humble container) over DDS instead of listening for the
  simulator itself, so `autodrive_port` does not apply to it. The devkit must run on its own ROS domain,
  `autodrive_devkit_domain:=<n>` (an integer 0-101, required with `official`, and different from the
  launch's `ROS_DOMAIN_ID`): the devkit publishes a global `/tf` with a `lidar` frame that would break
  `base_link -> lidar` on the stack's domain, so the launch refuses a shared domain. The contract topics
  are the same as `ours`; the commands reach the car one frame later (the devkit latches each command and
  applies it on the next frame).
- `autodrive_port:=` the port the server listens on (default `4567`, `bridge_port` in
  `config/autodrive/simulator.yaml`).

The server's vehicle values are in `config/vehicles/autodrive_roboracer/server.yaml`, one comment per
value, and where AutoDRIVE's world sits in the Porto map is in `config/autodrive/porto_frame.yaml`
(rotation 90 degrees, translation (-2.84, 1.17) m, measured from a live 12-lap run's lidar). The simulator has no time scaling and no held start, so `time_scale` other than 1 and
`start_held:=true` are errors; so are any vehicle but the four [AutoDRIVE files](#the-autodrive-vehicle) and any scenario but
`porto`, the only track the build has active. Every node then runs on wall time (`use_sim_time`
false), because AutoDRIVE publishes no clock. `seed` is accepted; a reset returns to the start pose.

- `laps:=<n>` (default `1`, every simulator) is how many laps end the run; `/scenario/metrics` then carries
  `laps_completed` and one `lap_times` entry per lap.
- `/roboracer_sim/autodrive_counters` (`roboracer_interfaces/SimCounters`) carries the simulator's own lap and collision
  counters. It is for debugging and cross-checks only (the league restricts these counters at race time), and no
  stack node reads it.
- `/roboracer_sim/stamp_status` (`diagnostic_msgs/DiagnosticStatus`, latched: reliable, transient_local) carries the
  server's `roboracer_sim: stamps` status. Published stamps never go backwards; `clamped_frames`, `step_backs` and
  `largest_behind_ms` say how often the host clock stepped back under them, and the level is WARN once any frame
  was clamped.

Status: the launch is tested against a recorded AutoDRIVE stream, through either bridge (with a
stand-in for the devkit under `official`), and live through `ours` on Porto by `scripts/autodrive_qualify.sh`
(see [running](running.md)). The capability table still lists it as in development: the unseen-map workflow is
not built.

## Runtime controls

- `simulator`, `seed` and `time_scale` (the ratio of simulated time to wall clock; 1 under `autodrive`).
- `recording_path`: where the run record is written.
- `drive_on_estimate` (racing only): drive on the estimator's pose instead of ground truth. It is
  ignored with `ground_truth`. `true` is acceptance-backed for `amcl`. No acceptance lap backs it
  for `slam_toolbox` or `mola`, which is measured open loop only, so use `false` there.
- `scenario` and `vehicle`: the track and sensor setup, and the vehicle parameter file.
- `slam_toolbox_config` (`slam_toolbox` only): the parameter file slam_toolbox loads. Empty (the default) lets
  the scenario's lidar choose: `config/localization/slam_toolbox_online.yaml` for 64 beams,
  `config/localization/slam_toolbox_online_1080.yaml` for 1080, and any other beam count is an error that
  names the override. A path replaces the choice (a real car with no scenario passes one). With any other
  pose source it is an error.
- `planner`, `raceline_optimizer` and `speed_source` (racing): which line `/trajectory` carries
  (`track_centerline` by default, or `optimized_raceline`), which optimizer's committed line
  (`tum_mincurv_iqp`, the default, or `tum_mintime`), and how the controller picks its speed (`curvature_schedule`
  or `trajectory`). `speed_source` is forwarded only when given: a given argument beats the vehicle
  file's `speed_source`, which beats the controller's default `curvature_schedule`.

Two launch arguments have no field. `start_held` holds physics and the clock at t=0 until the
first reset, which the test harness uses to define t=0. `estimate_topic` overrides which pose is
scored, and its default already follows the pose source. Both stay today-only advanced arguments.

## Visualization

`visualization.rviz` opens RViz (`use_rviz:=`). The supported mapping script always turns it off.

## MOLA mapping launch

`mola_mapping.launch.py` runs MOLA-LO's mapping lap and nothing else; `scripts/mola_map_track.sh`
starts it beside the held stack and is the supported entry point
([the MOLA map](workflows/mapping.md#the-mola-map)).

| Argument | Default | Meaning |
|---|---|---|
| `simplemap_output` | required | Where MOLA writes the lap's `.simplemap` when it is stopped. |
| `configuration` | `config/localization/mola_lidar2d_mapping.yaml` | MOLA-LO's launch arguments, as a yaml. |
| `simulator` | `f1tenth_gym_jax` | Decides `use_sim_time`: simulated time on the gym, wall time on `autodrive`. |

## Hand-driven SLAM launch

`slam.launch.py` maps or localizes the AutoDRIVE Porto track while you drive the car by hand. It
starts the AutoDRIVE server, `robot_state_publisher`, one SLAM method and a viewer. It starts no
controller, safety supervisor or support node, so the SLAM method alone owns `map -> odom`. It runs
on wall time and on the `porto` scenario only. Run it from the repository root (the config paths are
relative), then `scripts/autodrive_route.sh` on the host, then start the simulator and connect once.
The simulator connects only once, so restart it for every launch. A slam_toolbox map is saved before
Ctrl+C with `map_saver_cli` (the grid) and the `/slam_toolbox/serialize_map` service (the pose graph
`map:=` localizes on); MOLA writes its `.simplemap` on Ctrl+C.

There are two ways to drive:

- `drive:=window` (the default): nothing publishes `/drive`. Switch the simulator to **Manual** and
  drive from the AutoDRIVE window's arrow keys, which apply full throttle and steering in one step.
- `drive:=teleop`: one more node, `roboracer_bringup_teleop`, publishes `/drive` at 50 Hz from the
  `geometry_msgs/TwistStamped` messages on `/key_vel`, ramping speed and steering at the limits in
  `teleop_config`. Leave the simulator in **Autonomous**, and run the keyboard window in a second shell
  with the same `ROS_DOMAIN_ID` as the launch, or the node hears no key:
  `ros2 run roboracer_bringup roboracer_bringup_keyboard` (hold the arrows with its window focused; Up and Left/Right together work;
  parameters `speed` 1.0, `reverse_speed` 0.5, `steering` 0.35 rad).
  `linear.x` is read as the target speed in m/s (negative reverses) and `angular.z` as the target
  **steering angle** in rad, not a yaw rate. With no `/key_vel` for `input_timeout` (0.5 s) the
  target becomes zero and the car ramps to a stop. Release the keys and wait for the car to stop
  before Ctrl+C: a Ctrl+C of the whole launch is not guaranteed to stop the car.

| Argument | Default | Meaning |
|---|---|---|
| `method` | `slam_toolbox` | `slam_toolbox` or `mola`. `far_lio` is listed and refused: it is not integrated yet. |
| `mode` | `mapping` | `mapping` builds a map; `localization` localizes on the one `map:=` names. |
| `map` | empty | Localization only. `slam_toolbox`: the base path (no extension) of a pose graph serialized by a mapping run of this launch; required, and both `<base>.posegraph` and `<base>.data` must exist. `mola`: a `.mm` file (empty = the committed Porto map); a `<same stem>.yaml` beside it gives `map -> mola_map`, otherwise it is the identity. |
| `slam_toolbox_config` | empty | slam_toolbox's parameter file. Empty = `config/localization/slam_toolbox_online_1080.yaml` for mapping, `config/localization/slam_toolbox_localization_1080.yaml` for localization. |
| `simplemap_output` | `log/maps/mola_manual.simplemap` | MOLA mapping only: where MOLA writes the `.simplemap` on Ctrl+C. Its folder is created. |
| `vehicle` | `config/vehicles/autodrive_roboracer.yaml` | `autodrive_roboracer.yaml`, `autodrive_roboracer_fast.yaml`, `autodrive_roboracer_uncapped.yaml` or `autodrive_roboracer_uncapped_window050.yaml`; any other file is refused. |
| `port` | `4567` | The port the AutoDRIVE server listens on. |
| `visualization` | `rviz` | `rviz` opens RViz on `slam.rviz` (the map, the scan, the car, slam_toolbox's graph and MOLA's local map); `foxglove` starts `foxglove_bridge` on `ws://localhost:8767` for the Foxglove app; `none` opens nothing. |
| `drive` | `window` | `window`: nothing publishes `/drive`; drive from the AutoDRIVE window in Manual mode. `teleop`: publish `/drive` from `/key_vel` at limited rates, with the simulator in Autonomous mode and `roboracer_bringup_keyboard` in a second shell. |
| `teleop_config` | `config/teleop/autodrive_keyboard.yaml` | `drive:=teleop` only: the limits (`max_speed` 1.0 m/s, `max_reverse_speed` 0.5 m/s, `acceleration` 0.8 m/s², `deceleration` 1.5 m/s², `max_steering_angle` 0.35 rad, `steering_rate` 0.5 rad/s, `input_timeout` 0.5 s, `max_step` 0.1 s, `rate_hz` 50). Every value is a float (`1.0`, not `1`). A speed, acceleration, steering angle or steering rate above the vehicle file's `roboracer_safety_supervisor` caps is refused at launch. |

## Raceline launch

`raceline.launch.py` runs the offline raceline optimizer (`python -m raceline`) and, on request,
shows the line changing at every iteration. Run it from the repository root. The relay and the viewer
stay open after the optimizer ends, so the final line stays on screen until Ctrl+C.
[Path planning](path-planning.md#watching-the-optimizer) has the commands.

| Argument | Default | Meaning |
|---|---|---|
| `map` | empty | A `map_server` YAML to optimize on. Give exactly one of `map` and `track`. The live view and the replay draw it under the line. |
| `track` | empty | A committed track YAML, instead of `map`. |
| `start_pose` | empty | With `map`: a pose on the track, as `'x y yaw'` (m, m, rad). |
| `direction` | empty | With `map`: the driving direction, `cw` or `ccw`. |
| `vehicle` | required | The vehicle file with the limits. Not needed with `replay`. |
| `limit_set` | required | The folder the record is filed under. Not needed with `replay`. |
| `optimizer` | `tum_mincurv_iqp` | `tum_mincurv_iqp` (minimum curvature) or `tum_mintime` (minimum time). |
| `reference` | empty | `tum_mintime` only: seed from this minimum-curvature CSV instead of computing one. |
| `reprofile_speed` | `false` | Re-profile the solved speed on the exported path. |
| `timeout` | empty | Seconds each optimizer process may take. |
| `raceline_args` | empty | Any other `python -m raceline` flags, passed on as written. |
| `live_view` | `false` | `true` shows the line at every iteration and keeps the iterations in `log/raceline/live/<map>-<optimizer>-<time>.jsonl`. |
| `visualization` | `rviz` | The viewer of `live_view` and `replay`: `rviz` opens RViz on `raceline.rviz`; `foxglove` starts `foxglove_bridge` on `ws://localhost:8767` (import the layout `config/foxglove/raceline_view.json` in the Foxglove app); `none` opens nothing. |
| `replay` | empty | A live-view JSONL of a finished run: show it again, and start no optimizer. |
| `replay_rate` | `1.0` | The replay's speed; `2.0` is twice as fast. |

## Mapping example

> **Target contract, not yet executable.** No launcher reads this YAML yet. Run today's command shown beside it.

```yaml
# Mapping: survey a track and save its occupancy grid.
schema_version: 1  # Available: 1
workflow: mapping  # Available: mapping, racing
scenario: config/scenarios/spielberg_survey.yaml  # Available: config/scenarios/spielberg_survey.yaml (exact sensors)
vehicle: config/vehicles/f1tenth_default.yaml  # Available: config/vehicles/f1tenth_default.yaml, config/vehicles/f1tenth_gym_limits.yaml. Runs on `simulator: autodrive` only: config/vehicles/autodrive_roboracer.yaml (the AutoDRIVE car), config/vehicles/autodrive_roboracer_fast.yaml (the same car with the fast tyre set), config/vehicles/autodrive_roboracer_uncapped.yaml and autodrive_roboracer_uncapped_window050.yaml (no hand-set speed cap); the gym refuses all four. The RViz model follows the vehicle (`urdf/descriptions.yaml`); autodrive_roboracer draws the AutoDRIVE RoboRacer
stack:
  simulator: f1tenth_gym_jax  # Available: f1tenth_gym_jax, autodrive (in development; scenario porto and the four AutoDRIVE vehicle files only)
  pose_source: ground_truth  # Available: ground_truth (the survey drives on exact pose)
  mapper: slam_toolbox  # Available: slam_toolbox (survey mapper, never owns map -> odom)
  planner: track_centerline  # Available: track_centerline
  controller: pure_pursuit  # Available: pure_pursuit
runtime:
  seed: 42  # Available: any non-negative integer
  time_scale: 1.0  # Available: any positive number
  slam_toolbox_config: ""  # Available: empty (chosen by the scenario's num_beams, 64 or 1080) or a parameter file path; slam_toolbox only
  recording_path: log/mapping.jsonl  # Available: any writable path
mapping:
  output: log/maps/Spielberg  # Available: any path stem; writes <stem>.png and <stem>.yaml
visualization:
  rviz: false  # Available: true, false
```

Today, from `/ws` inside the container after the Quick Start:

```bash
# Mapping, supported entry point (headless; saves the map):
./scripts/map_track.sh config/scenarios/spielberg_survey.yaml log/maps/Spielberg
# Mapping with RViz (does not save; the mapping guide covers saving):
ros2 launch roboracer_bringup slam_toolbox_mapping.launch.py scenario:=config/scenarios/spielberg_survey.yaml seed:=42
```

The committed survey map is `third_party/GR-roboracer-data/tracks/Spielberg/maps/slam_toolbox/res_0050/Spielberg`, and overwriting it
is a reviewed diff. The example writes to `log/maps/Spielberg` so following it is harmless.

## Racing example

> **Target contract, not yet executable.** No launcher reads this YAML yet. Run today's command shown beside it.

```yaml
# Racing: one lap with a selected stack.
schema_version: 1  # Available: 1
workflow: racing  # Available: mapping, racing
scenario: config/scenarios/spielberg.yaml  # Available: config/scenarios/spielberg.yaml, config/scenarios/spielberg_1080.yaml (the same track with a 1080-beam, 270 degree lidar), config/scenarios/contract_test.yaml (no localization). Runs on `simulator: autodrive` only: config/scenarios/porto.yaml (the AutoDRIVE practice track; the gym has no map for it)
vehicle: config/vehicles/f1tenth_default.yaml  # Available: config/vehicles/f1tenth_default.yaml, config/vehicles/f1tenth_gym_limits.yaml. Runs on `simulator: autodrive` only: config/vehicles/autodrive_roboracer.yaml (the AutoDRIVE car), config/vehicles/autodrive_roboracer_fast.yaml (the same car with the fast tyre set), config/vehicles/autodrive_roboracer_uncapped.yaml and autodrive_roboracer_uncapped_window050.yaml (no hand-set speed cap); the gym refuses all four. The RViz model follows the vehicle (`urdf/descriptions.yaml`); autodrive_roboracer draws the AutoDRIVE RoboRacer
stack:
  simulator: f1tenth_gym_jax  # Available: f1tenth_gym_jax, autodrive (in development; scenario porto and the four AutoDRIVE vehicle files only)
  pose_source: amcl  # Available: ground_truth, slam_toolbox, amcl, mola
  planner: track_centerline  # Available: track_centerline, optimized_raceline
  raceline_optimizer: tum_mincurv_iqp  # Available: tum_mincurv_iqp (default), tum_mintime (used by optimized_raceline)
  controller: pure_pursuit  # Available: pure_pursuit, map (experimental; a car with tyres.yaml and a committed raceline)
  speed_source: curvature_schedule  # Available: curvature_schedule, trajectory (unset: the vehicle file's value, else curvature_schedule)
runtime:
  seed: 42  # Available: any non-negative integer
  time_scale: 1.0  # Available: any positive number
  drive_on_estimate: true  # Available: true, false (ignored with ground_truth)
  recording_path: log/recording.jsonl  # Available: any writable path
visualization:
  rviz: true  # Available: true, false
```

This is amcl closed loop, the demonstration configuration. Today, from `/ws`:

```bash
# Ground truth (the reference stack):
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml pose_source:=ground_truth seed:=42
# slam_toolbox, open loop:
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml pose_source:=slam_toolbox drive_on_estimate:=false seed:=42
# amcl, closed loop:
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml pose_source:=amcl drive_on_estimate:=true seed:=42
# The minimum-curvature line at its own speed, on ground truth:
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml planner:=optimized_raceline raceline_optimizer:=tum_mincurv_iqp speed_source:=trajectory seed:=42
# The minimum-time line, same stack:
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml planner:=optimized_raceline raceline_optimizer:=tum_mintime speed_source:=trajectory seed:=42
```

`contract_test.yaml` is the analytic circle. Never use it to judge localization: every point on it
looks the same to a scan matcher.

## From fields to today's arguments

| Field | Today | Notes |
|---|---|---|
| `schema_version` | none | Which command you run decides it. |
| `workflow` | none | `mapping` runs `slam_toolbox_mapping.launch.py` or `map_track.sh`; `racing` runs `roboracer-qualifying.launch.py`. |
| `scenario` | `scenario:=` | Also supplies amcl's map grid. |
| `vehicle` | `vehicle:=` | `map_track.sh` passes no vehicle, so it always uses the launch default `config/vehicles/f1tenth_default.yaml`. Another value needs the direct mapping launch, and that launch does not save a map: the mapping guide covers saving. |
| `stack.simulator` | `simulator:=` | `f1tenth_gym_jax` (default) or `autodrive`; anything else is an error. See [The AutoDRIVE simulator](#the-autodrive-simulator). |
| `stack.pose_source` | `pose_source:=` | Only `ground_truth`, `slam_toolbox`, `amcl` and `mola` are accepted; anything else is an error. |
| `stack.mapper` | choose `slam_toolbox_mapping.launch.py` or `map_track.sh` | Instead of `roboracer-qualifying.launch.py`. The mapping launch takes every racing argument. |
| `stack.planner` | `planner:=` | `track_centerline` (default) or `optimized_raceline`; anything else is an error. |
| `stack.raceline_optimizer` | `raceline_optimizer:=` | `tum_mincurv_iqp` (default) or `tum_mintime`; used only under `optimized_raceline`, but validated always. |
| `stack.controller` | `controller:=` | `pure_pursuit` (default) or `map` (experimental); anything else is an error. `map` needs a car with a `tyres.yaml` beside its vehicle file, a committed raceline (`planner:=optimized_raceline`) and never `speed_source:=curvature_schedule`. Its parameters are in `config/controllers/map.yaml`, not in the vehicle file: `lookahead_distance` (m), `lookahead_gain` (s; lookahead = max(distance, gain x speed)), `minimum_speed` (m/s; below it MAP steers by geometry) and `closed_trajectory`. The launch adds the car's tyre file and the supervisor's speed and steering limits. |
| `stack.speed_source` | `speed_source:=` | Also settable in the vehicle file's `roboracer_controller_baseline` block; a given argument wins. |
| `runtime.seed` | `seed:=` | `map_track.sh` forces `42`. |
| `runtime.time_scale` | `time_scale:=` | `map_track.sh` passes none, so it runs at the default `1.0`. |
| `runtime.slam_toolbox_config` | `slam_toolbox_config:=` | Empty by default: the scenario's `num_beams` picks the file. `slam_toolbox` only; an error with any other pose source. On `slam_toolbox_mapping.launch.py` it is the mapper's own parameter file (default `config/localization/slam_toolbox_survey.yaml`); the driving stack it starts gets an empty one and runs `ground_truth`. With `simulator:=autodrive` the mapper runs on wall time. |
| `runtime.drive_on_estimate` | `drive_on_estimate:=` | Ignored with `ground_truth`. |
| `runtime.recording_path` | `recording_path:=` | `map_track.sh` forces `log/mapping.jsonl`. |
| `mapping.output` | second argument of `map_track.sh` | No launch argument. |
| `visualization.rviz` | `use_rviz:=` | `map_track.sh` forces `false`. |
| (no field) | `start_held:=` | Harness control for t=0. |
| (no field) | `estimate_topic:=` | Overrides the scored pose; default follows the pose source. |

## Next

- [Create or update a map](workflows/mapping.md#survey-mapping)
- [Run a lap with a selected stack](workflows/racing.md#simulation)

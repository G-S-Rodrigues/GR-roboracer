# GR-roboracer

An autonomous racing software stack for the F1TENTH / RoboRacer platform, on ROS 2 Jazzy.

The goal is a vehicle that laps a track quickly and provably safely, with a development
loop that checks the claim automatically. Seeded runs through the real launch produce
metrics records compared against a committed golden baseline, so changes in speed,
tracking and wall clearance are visible in the tests.

## Demonstration

The demonstration is a Spielberg lap on the committed minimum-curvature raceline
(`optimized_raceline`, optimizer `tum_mincurv_iqp`), at the line's own speed, with pure pursuit
control and an independent safety supervisor. The vehicle drives on its own estimate: amcl
localizes it on the committed survey occupancy map, which RViz shows beneath the car. The
acceptance test ACC-4040 verifies that this seeded lap completes with zero collisions.

[![A Spielberg lap on the minimum-curvature raceline, driven on amcl's estimate, 10.0x playback](docs/assets/readme-amcl-mincurv-lap-preview.gif)](https://drive.google.com/file/d/1IJedgChhFwZTTnECqpwiOhcHvFv2167g/view)

▶ [Watch the full video (Google Drive)](https://drive.google.com/file/d/1IJedgChhFwZTTnECqpwiOhcHvFv2167g/view):
the complete lap at 4.0x simulated time (the preview above plays at 10.0x). Recorded with `ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml planner:=optimized_raceline raceline_optimizer:=tum_mincurv_iqp speed_source:=trajectory pose_source:=amcl drive_on_estimate:=true seed:=42`
on `config/scenarios/spielberg.yaml`, seed 42, at commit `49ba99e`.
Earlier videos, including the same raceline on ground-truth pose and the AMCL closed-loop lap on
the centerline, are in [demonstrations](docs/demonstrations.md).

## Capabilities and roadmap

Available means a supported current workflow or tool.
Experimental means merged and selectable, compared with its role's other implementations by the [benchmark command](docs/running.md#comparing-implementations) where the role has one (localization, planning), but not yet verified in the reference stack. In development means active
implementation; Not working means it runs but its result cannot be used; Planned means settled future work; Exploratory means research.
Roadmap entries are directions to investigate or build, with no runnable workflow yet.

| Group | Method | Status | Scope |
|---|---|---|---|
| Simulation | [`f1tenth_gym_jax`](docs/workflows/racing.md#simulation) | Available | ROS 2 simulation and headless JAX rollouts. |
| Simulation | AutoDRIVE | In development | Our stack drives 12 clockwise laps of Porto on the real AutoDRIVE simulator with no latch, and its lap times match the simulator's own counters within 0.09 s; a faster car drives a minimum-time line at 7.4 s a lap. Mapped tracks without ground truth are not yet driven. |
| Mapping and SLAM | [SLAM Toolbox survey mapping](docs/workflows/mapping.md#survey-mapping) | Available | Builds a map while the vehicle drives on ground truth. |
| Mapping and SLAM | SLAM Toolbox manual mapping (`slam.launch.py method:=slam_toolbox`) | Not working | Real SLAM (scan matching on `/odom`) while driving by hand in AutoDRIVE does not give a usable Porto map: `/odom` drifts with wheelspin and the scan matching cannot correct it. Map by hand with MOLA (`method:=mola`) instead. Survey mapping above is unaffected, because it uses ground-truth poses. |
| Mapping and SLAM | MOLA-LO manual mapping (`slam.launch.py method:=mola`) | In development | Maps while driving by hand in AutoDRIVE with no ground truth; the map is exported to an occupancy grid for the raceline tool ([AutoDRIVE notes](docs/agents/autodrive.md)). |
| Mapping and SLAM | [MOLA-LO mapping](docs/workflows/mapping.md#the-mola-map) | Available | Builds a 2D lidar map from one lap on ground truth, with no ground truth in the map; wall 95th-percentile deviation 0.79-1.57 m over ten laps ([Results](docs/results.md#mola-map-accuracy)), not survey quality. |
| Mapping and SLAM | FAR-LIO / LiDAR-inertial methods | Exploratory | Research direction; no current implementation. |
| Localization | [`ground_truth`](docs/workflows/racing.md#ground-truth-reference-stack) | Available | Exact simulator pose in the reference stack. |
| Localization | [`slam_toolbox`](docs/workflows/racing.md#online-slam-toolbox-evaluation) | Available | Online estimate evaluation while driving on ground truth, with parameter files for the 64- and 1080-beam lidar; driving on its estimate latches a `TRACK_LIMIT` stop. |
| Localization | [`amcl`](docs/workflows/racing.md#amcl-closed-loop) | Available | Saved-map localization and verified closed-loop driving on Spielberg. |
| Localization | [`mola`](docs/workflows/racing.md#mola-open-loop) | Available | MOLA-LO lidar localization on the map MOLA built itself, scored open loop on Spielberg (1080 beams, 1x); no closed-loop lap is backed. |
| Planning and raceline generation | [`track_centerline`](docs/workflows/racing.md#planning-and-raceline-generation) | Available | Default runtime planner (`planner:=track_centerline`): publishes the centerline at constant speed. Renamed from `track_raceline`. |
| Planning and raceline generation | [Offline centerline extraction and TUM minimum-curvature and minimum-time wrappers](docs/workflows/racing.md#planning-and-raceline-generation) | Available | Offline command `python -m raceline` (needs `--vehicle`, `--optimizer` and `--track` or `--map`; `--map` also needs `--start-pose` and `--direction`; full command and flags in [raceline/README.md](raceline/README.md#racelines-part-4)); min-curvature (`tum_mincurv_iqp`) and minimum-time (`tum_mintime`, on the owner's TUM fork) racelines committed under `third_party/GR-roboracer-data/tracks/Spielberg/racelines/`; the stack races them through `optimized_raceline` below. |
| Planning and raceline generation | [`optimized_raceline`](docs/workflows/racing.md#planning-and-raceline-generation) (racing integration) | Available | Selectable with `planner:=optimized_raceline speed_source:=trajectory`; follows the committed line chosen by `raceline_optimizer:=`: `tum_mincurv_iqp` (the default) laps Spielberg in 113.08 s and `tum_mintime` in 112.12 s, against 120.41 s for the centerline lap on the curvature schedule (seed 42, ground truth; see [path planning](docs/path-planning.md)). Only the default-vehicle line has a gate lap; [issue #12](https://github.com/G-S-Rodrigues/GR-roboracer/issues/12) stays open for the remaining stages. |
| Control | [`pure_pursuit`](docs/workflows/racing.md#control) | Available | Baseline controller with independent safety; by default ignores trajectory speed; `speed_source=trajectory` follows it (a constant 1.0 m/s in the published `<map>_raceline.csv`, which is the centerline; the line's own speed on a committed raceline), set by the launch argument `speed_source:=trajectory` or in the vehicle file, the argument winning; `lookahead_gain` defaults to 0 and is a vehicle-file parameter; opt-in is in [racing.md](docs/workflows/racing.md#control). |
| Control | [`map`](docs/workflows/racing.md#map-experimental) | Experimental | Model- and Acceleration-based Pursuit (`controller:=map`): aims from the rear axle and takes the steering angle from the car's tyre model, cut at the grip limit; speed is the line's. AutoDRIVE cars with a tyre file only; no tier-3 test. Driven on Porto, edition 2026-iros-practice, ground-truth pose; about 0.2 s a lap slower than Pure Pursuit on the same line. |
| Control | Tracking/dynamic MPC and MPCC | Exploratory | Controller research directions. |
| Learning-based methods | Trajectory-conditioned or residual control | Exploratory | Learned control around a trajectory or classical controller. |
| Learning-based methods | Localization/state estimation | Exploratory | Learned components inside a structured estimator. |
| Learning-based methods | End-to-end sensor-to-command driving | Exploratory | Learned mapping from observations to driving commands. |

The three learning directions may use reinforcement, imitation, supervised or
self-supervised learning. No learned implementation or training pipeline is available
yet. Classical implementations remain available as new methods are added, and the
independent safety supervisor remains part of the driving stack.

## Quick Start and guides

Start with [Quick Start](docs/quick-start.md) to set up the environment and run a
supported scenario. Then use the guides for the task at hand:

- [Configuration](docs/configuration.md): tracks, vehicle parameters and implementation selection.
- [Mapping](docs/workflows/mapping.md#survey-mapping): generate a survey map.
- [Racing](docs/workflows/racing.md#simulation): run and inspect the available implementations.
- [Results](docs/results.md): understand the measurements and current evidence.
- [Verification](docs/verification.md): reproduce the public checks.
- [Path planning](docs/path-planning.md): ground-truth centerline, survey map, extracted centerline and the minimum-curvature raceline compared.

## Licence

MIT — see [LICENSE](LICENSE).

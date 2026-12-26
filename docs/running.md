# Running the stack

## Host setup

First-run setup, with the clone, image build and launch, is in [Quick Start](quick-start.md). Host
requirements, GPU and display notes are in [Setup](setup.md#host-requirements).

## Running a scenario

The full graph, with RViz. Run it from `/ws` inside the container, after the build in
[Quick Start](quick-start.md):

```bash
cd /ws
source /ws/setup.sh
ros2 launch roboracer_bringup roboracer-qualifying.launch.py seed:=42
```

The AutoDRIVE simulator's Porto track (in development: the launch is tested against a recorded stream,
not yet against the live simulator). The server listens first and the simulator connects to it once;
see [Configuration](configuration.md#the-autodrive-simulator) for the arguments and refusals:

```bash
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive \
  vehicle:=config/vehicles/autodrive_roboracer.yaml scenario:=config/scenarios/porto.yaml \
  use_rviz:=false
```

The simulator's compose service (`autodrive-sim`, profile `autodrive`) connects to
`AUTODRIVE_BRIDGE_HOST`, which defaults to the official devkit container; pointing it at this server
is not yet a tested step. Never start the profile with a bare `up`, which also starts `dev`, `fast-sim`
and the devkit, and the devkit holds the same port 4567.

With the official devkit bridge instead of our server (`autodrive_bridge:=official`), start the devkit
container on its own ROS domain first, then the launch on another:

```bash
AUTODRIVE_ROS_DOMAIN_ID=64 docker compose -f docker/docker-compose.yaml --profile autodrive \
  up -d --no-deps autodrive-devkit
ROS_DOMAIN_ID=62 ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive \
  autodrive_bridge:=official autodrive_devkit_domain:=64 \
  vehicle:=config/vehicles/autodrive_roboracer.yaml scenario:=config/scenarios/porto.yaml use_rviz:=false
```

The simulator then connects to the devkit container's port 4567, not to the launch. Stop the container with
`docker compose ... stop autodrive-devkit`, never `down`.

The headless qualification run (12 clockwise Porto laps on the real simulator, about 3 minutes) is one command on the
host, with `dev` up and a free ROS domain in 60-69:

```bash
scripts/autodrive_qualify.sh --domain 64
```

It recreates the simulator container (each container serves one run), runs the stack in `dev`, prints the stack's and the
simulator's lap times, collisions and the qualification score (ten middle laps plus 10 s per collision), and stops the
container. Artifacts (`qualification.json`, `porto_run.npz`, `launch.log`) land in `.scratch-out/autodrive_qualify/`.
`--workdir` selects a checkout inside `dev` and `--dry-run` prints the three commands without running them.

`scripts/autodrive_qualify.sh --domain 64 --case fast_lap` runs the fast car on its committed minimum-time Porto line for two
laps (the drive is about 20 s; the command also recreates the simulator container and starts the stack, as qualification does) and prints the stack's and the simulator's lap times, collisions and peak speed; it writes `fast_lap.json`
to `.scratch-out/autodrive_fast_lap/`.

The minimum-curvature line from `third_party/GR-roboracer-data/tracks/<Map>/racelines/<optimizer>/<limit set>/`, raced at its own speed:

```bash
ros2 launch roboracer_bringup roboracer-qualifying.launch.py scenario:=config/scenarios/spielberg.yaml planner:=optimized_raceline raceline_optimizer:=tum_mincurv_iqp speed_source:=trajectory
```

The same stack with MAP, the experimental controller, instead of Pure Pursuit. It needs a car with a
`tyres.yaml` (today the two `_uncapped` AutoDRIVE cars) and a committed raceline, and runs on
`simulator:=autodrive` only ([racing.md](workflows/racing.md#map-experimental)):

```bash
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive \
  vehicle:=config/vehicles/autodrive_roboracer_uncapped_window050.yaml scenario:=config/scenarios/porto.yaml \
  planner:=optimized_raceline raceline_optimizer:=tum_mintime controller:=map use_rviz:=false
```

In RViz, `base_link` is the car's centre of gravity at height h; `rear_axle` is its TF child, lr behind,
and the drawing hangs off it (the gym car: h 0.074 m, lr 0.17145 m; the AutoDRIVE car: h 0.07354 m, lr 0.15532 m).

Headless, printing the run's metrics — this is what the nightly sweep drives:

```bash
./scripts/run_scenario.py --seed 42 --output log/scenario-seed-42.json
```

Add `--vehicle config/vehicles/f1tenth_gym_limits.yaml` to run another vehicle file (the launch's
`vehicle:=`; default `config/vehicles/f1tenth_default.yaml`).

Compare any two metrics records field by field, with the tolerances the tests use:

```bash
python3 scripts/compare_metrics.py tests/golden/baseline.json log/scenario-seed-42.json
```

Regenerating the golden baseline is a **reviewed diff**, run in `fast-sim`, and never a response to a
failing run:

```bash
# tests/golden/baseline.json (analytic_circle, SIM-3040)
docker compose -f docker/docker-compose.yaml run --rm -T fast-sim python -m sim.rollout \
  --track config/tracks/analytic_circle.yaml --maps-root config/scenarios/maps \
  --scenario baseline --seed 42 --max-steps 9000 \
  --image-digest "$(docker image inspect --format '{{.Id}}' gr-roboracer:fast-sim)" \
  --vehicle-parameter-version f1tenth-default-v1 --lookahead-distance 1.0 \
  --minimum-speed 0.5 --maximum-speed 3.0 --curvature-speed-gain 1.0 \
  --output tests/golden/baseline.json

# tests/golden/spielberg_baseline.json (SIM-3090): the same flags with
#   --track config/tracks/spielberg.yaml --scenario spielberg --max-steps 30000 \
#   --maps-root third_party/GR-roboracer-data/tracks
# (otherwise it writes an untracked config/scenarios/maps/Spielberg/)
```

The controller flags are `config/vehicles/f1tenth_default.yaml`'s values; `python sim/rollout.py`
fails with `ModuleNotFoundError: sim`, so run it as a module. It regenerates the gym map assets
under its `--maps-root` (`config/scenarios/maps` for analytic_circle, the data repo's `tracks` folder for a real track) from the canonical track, byte-identically. The live scenario must
not set physics parameters the rollout does not (SIMJAX-1060).

## When a run misbehaves

Symptoms and fixes (latched stop, silent topics, stale launches) are in
[Setup](setup.md#troubleshooting).

## Comparing implementations

`python3 scripts/benchmark.py run` drives every implementation of a role side by side and prints
implementation-by-seed tables. Roles: `localization` (every pose source on `spielberg` and
`spielberg_1080`, open loop) and `planning` (every committed Spielberg line on the default and
gym-limits vehicles). Default seeds are 42, 1030, 7 and 2026; `--role`, `--seeds` and `--scenarios`
narrow a run. Output goes to `log/benchmark/<role>/report.md` and `report.json`.
`benchmark.py render <report.json>` reprints a saved report and `benchmark.py history <dirs>` tabulates
saved ones.

The benchmark ranks nothing and gates nothing: a gym-limits run that does not finish is data. It
exits 1 on a structural failure: a default-vehicle run that does not finish, a latched, over-budget or
infrastructure-failed run on any row, a method it cannot run, or a missing record. Errors are scored against
simulator ground truth. A full run takes about 34 minutes (localization) and 15 minutes (planning) on a
CI runner; run it on a private `ROS_DOMAIN_ID`. The Benchmark workflow runs it on a PR that adds an
implementation to the reference stack, bumps the data submodule (any change to its maps or racelines; it then runs the planning benchmark), or edits
`scripts/benchmark_runs.py`, and by hand with `gh workflow run benchmark.yaml -f role=all`.

### Scoring a drive against its line

The planning report also scores each run against the line it was driving (the track centerline for a
`centerline` run): cross-track, heading and speed error, the share of time faster than the line, grip
used, jumps of the car (respawns) and how often each supervisor clamp switched on. The same score reads
one saved recording:

```bash
python3 scripts/benchmark.py score recording.jsonl \
    --line third_party/GR-roboracer-data/tracks/Porto/racelines/tum_mintime/autodrive-nominal-fast-const-gymfit-v1/raceline.csv \
    --ggv config/vehicles/autodrive_roboracer_fast/ggv.csv
```

`--line` also takes a track YAML, for its centerline; `--start` and `--end`, in seconds after the first
pose, narrow the recording; with `--start` inside a clamp that is already held, it counts as switched
on once. Without `--ggv` there is no grip number. Grip used is the car's acceleration,
fitted over +-0.12 s of ground-truth positions, over the a_y column of the vehicle's `ggv.csv` at that
speed. It is a comparison between runs, not an absolute grip measurement: read p95, since the maximum is
the noisiest number. A value that was not measured is `-`, never 0, and the command exits 0 whatever the
values are.

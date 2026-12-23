# Launch commands — hand-run loop on AutoDRIVE Porto

Goal: map by hand → raceline (min-curvature, then min-time) → autonomous lap.
State as of main `e9a4ed3` (2026-12-20): packages are `roboracer_*`, keyboard teleop is merged.

Legend: ✅ tested by me · ⬜ not tested yet · ⚠️ known gap

---

## 0. Every time: container, build, sim

Start the dev container (WSL, repo root):
```
docker compose -f docker/docker-compose.yaml up -d dev
```

Open a shell in it (do this for every "dev shell" below):
```
docker exec -it gr-roboracer-dev bash
```

⬜ First build after the rename: wipe the old `racing_*` build output first, or ROS still finds the stale packages. (`build/` and `install/` are Docker volumes: empty them with `/*`, don't remove the folders.)
```
cd /ws && rm -rf build/* install/* && source /ws/setup.sh && colcon build --base-paths ros_ws/src --symlink-install
```

In every dev shell before `ros2 ...`:
```
cd /ws && source /ws/setup.sh && source install/setup.bash
```

Clear a stale graph (kills every roboracer node on every domain — only when nothing else runs):
```
pkill -f 'install/roboracer[_]|mola-cl[i]'
```

Route the Windows sim to the server in `dev` — run in WSL **after** the ros2 launch, before the sim:
```
cd ~/gitroot/GR-roboracer && scripts/autodrive_route.sh
```
(`scripts/autodrive_route.sh stop` ends it. It refuses if port 4567 is taken.)

now launch the executor disered before the simulator on windows:

Simulator, Windows PowerShell — restart it for **every** launch (it connects only once):
```
& "C:\dev\Autodrive\autodrive_simulator\AutoDRIVE Simulator.exe" -ip 172.24.67.156 -port 4567
```
In the window: **Menu → Connection** once.

---

## 1. Map while driving by hand (MOLA) ⬜

Order: clean graph → ros2 launch (dev) → `autodrive_route.sh` (WSL) → sim (Windows, **Autonomous**).
MOLA is the default. slam_toolbox manual mapping doesn't give a usable map (README, Capabilities).

### 1a. Launch MOLA mapping + keyboard
```
pkill -f 'install/roboracer[_]|mola-cl[i]|roboracer_mola_map_alignmen[t]'
```
```
ros2 launch roboracer_bringup slam.launch.py method:=mola drive:=teleop
```
Sim: Connection, leave it in **Autonomous** (Manual ignores `/drive`).
Second dev shell, **same `ROS_DOMAIN_ID`** as the launch:
```
ros2 run roboracer_bringup roboracer_bringup_keyboard
```
A small window opens: **click it so it has focus**, then hold the arrows. Up + Left/Right
held together drive forward while turning; Down reverses (max 0.5 m/s). Releasing every key, or clicking
outside the window, ramps the car to a stop. Limits: 1.0 m/s, 0.35 rad, steering at 0.5 rad/s
(`config/teleop/autodrive_keyboard.yaml`, relaunch to apply; no rebuild).

RViz: red = `/scan`, blue = MOLA's map. Drive **one or two full laps**, pull away gently
(launch wheelspin is what offsets MOLA), and finish back where you started.

### 1b. Save the map — Ctrl+C the launch
Release the keys and let the car stop, close the keyboard window, then **Ctrl+C the launch**
(Ctrl+C doesn't stop the car, issue #110). MOLA writes `log/maps/mola_manual.simplemap` on exit;
a new run overwrites it, so copy it if you want to keep it. **Only after the launch has exited**
(until then the file is the *previous* run's). Check it covers the whole drive first:
```
sm-cli info log/maps/mola_manual.simplemap | grep -E "timestamp_span|bounding_box_span"
```
```
mkdir -p log/maps/manual && cp log/maps/mola_manual.simplemap log/maps/manual/Porto.simplemap
```

### 1c. Convert: MOLA map (.mm) + occupancy grid (.yaml/.png)
The `.mm` is for MOLA localization; the grid is what the raceline tool reads (step 2).
No ground truth, so the map stays in MOLA's frame (origin = where the car started).
```
cd /ws/log/maps/manual
```
```
sm2mm -i Porto.simplemap -o Porto.mm -p /ws/config/localization/mola_sm2mm.yaml
```
```
sm2mm -i Porto.simplemap -o Porto_gridlayer.mm -p /ws/config/localization/mola_sm2grid.yaml
```
```
mm2grid Porto_gridlayer.mm --occupied-thresh 0.65 --free-thresh 0.196 -o Porto && cd /ws
```
Result: `log/maps/manual/Porto.{mm,yaml,png}`. Copy the PNG out to look at it (in a **WSL** shell, not `dev`):
```
docker cp gr-roboracer-dev:/ws/log/maps/manual/Porto.png .
```
Before step 2 it must be a **closed** ring with both walls. A gap over 4 m makes step 2 exit 3: drive another lap closer to that wall.

### 1d. Check it localizes (restart the sim first)
```
ros2 launch roboracer_bringup slam.launch.py method:=mola mode:=localization map:=log/maps/manual/Porto.mm
```
Drive a bit; the red scan should stay on the blue map.

### 1e. slam_toolbox variant (not working for manual mapping)
Kept for reference; the map drifts (`/odom` wheelspin). Same flow with `method:=slam_toolbox`, saved before Ctrl+C:
```
ros2 run nav2_map_server map_saver_cli -f log/maps/manual/Porto_slamtb --ros-args -p use_sim_time:=false
```

All slam.launch.py args: `ros2 launch roboracer_bringup slam.launch.py -s`. ⚠️ `method:=far_lio` isn't integrated (issue #47).

---

## 2. Map → racelines ⬜

Runs offline in `dev` from `/ws`, no ROS, no sim. TUM runs one process at a time: mincurv ~13 min (2 passes), mintime up to 30 min.
To watch the iterations live, use `raceline.launch.py ... live_view:=true` (`docs/path-planning.md`). Plots are written at the end; `--no-plots` turns them off.

Output goes to `<out-dir>/Porto/racelines/<optimizer>/<limit-set>/{raceline.csv,raceline.yaml,limits.md}`.
Write to `log/tracks`, not the data submodule: putting a second line for the same vehicle into `third_party/GR-roboracer-data` makes the launch refuse ("two matches").

### 2a. Start pose check (do this first)
`--start-pose X Y YAW` is the car's start in **your map's frame**. A manual MOLA map (step 1) has its origin
where MOLA got its first scan, i.e. the car's start pose: use **`0 0 0`**. (The committed Porto maps are in
the world frame and use `0 0 3.14159`.) A wrong yaw gives the wrong direction or exit 3.

### 2b. Min-curvature
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 0 --direction cw \
  --vehicle config/vehicles/autodrive_roboracer.yaml \
  --limit-set autodrive-nominal-std-const-manual-v1 \
  --optimizer tum_mincurv_iqp --out-dir log/tracks --timeout 1800
```

### 2c. Min-time
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 0 --direction cw \
  --vehicle config/vehicles/autodrive_roboracer.yaml \
  --limit-set autodrive-nominal-std-const-manual-v1 \
  --optimizer tum_mintime --reprofile-speed --out-dir log/tracks --timeout 1800
```
Optional, to also check clearance against the real walls: `--ground-truth-track config/tracks/porto.yaml --ground-truth-map third_party/GR-roboracer-data/tracks/Porto/Porto.yaml`.

Exit codes: 0 written · 2 verifier rejected the line (nothing written) · 3 extractor refused the map (e.g. a wall gap > 4 m: drive another lap closer to it).

Inspect a line:
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline.diagnose log/tracks/Porto/racelines/tum_mintime/autodrive-nominal-std-const-manual-v1/raceline.csv --vehicle config/vehicles/autodrive_roboracer.yaml
```

### 2d. Fast car, min-curvature + speed reprofile
Without `--reprofile-speed` the verifier rejects this line: a huge a_x at the last point (a speed jump
where the lap closes, from tph).
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 0 --direction cw \
  --vehicle config/vehicles/autodrive_roboracer_fast.yaml \
  --limit-set autodrive-nominal-fast-const-manual-v1 \
  --optimizer tum_mincurv_iqp --reprofile-speed --out-dir log/tracks --timeout 1800
```
Fast min-time from it (capital `P` in `Porto`):
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 0 --direction cw \
  --vehicle config/vehicles/autodrive_roboracer_fast.yaml \
  --limit-set autodrive-nominal-fast-const-manual-v1 \
  --optimizer tum_mintime --reprofile-speed \
  --reference log/tracks/Porto/racelines/tum_mincurv_iqp/autodrive-nominal-fast-const-manual-v1/raceline.csv \
  --out-dir log/tracks --timeout 1800
```
Then rerun the 3b conversion so they land in `log/tracks_world` too.

Reference: the committed Porto min-time line (fast car) was made with
`--map third_party/GR-roboracer-data/tracks/Porto/Porto.yaml --start-pose 0 0 3.14159 --direction cw --vehicle config/vehicles/autodrive_roboracer_fast.yaml --limit-set autodrive-nominal-fast-const-gymfit-v1 --optimizer tum_mintime --reprofile-speed`.

---

## 3. Autonomous lap in AutoDRIVE

Order: ros2 launch (dev) → `autodrive_route.sh` (WSL) → sim (Windows), left in **Autonomous**.

### 3a. Committed lines (known good) ⬜
Centerline, slam_toolbox estimate only shown, steering on ground truth (✅ was working before the rename, as `racing_bringup`):
```
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer.yaml scenario:=config/scenarios/porto.yaml pose_source:=slam_toolbox drive_on_estimate:=false slam_toolbox_config:=config/localization/slam_toolbox_online_1080.yaml laps:=3
```

Committed min-time line on the fast car (the only Porto raceline in the data repo):
```
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer_fast.yaml scenario:=config/scenarios/porto.yaml planner:=optimized_raceline raceline_optimizer:=tum_mintime laps:=3
```
⚠️ `raceline_optimizer:=tum_mincurv_iqp` on Porto fails: no committed mincurv line exists for Porto.

### 3b. Your own line from step 2 ⬜
**Move the lines into the world frame first.** A line made on your step-1 MOLA map is in MOLA's frame
(origin = where the car was parked, yaw 0); `pose_source:=ground_truth` is in the world frame, so driven
as-is the car follows a line rotated ~126°. The script fits your MOLA map's walls onto Porto's committed
map (ICP), then writes a world-frame copy of every line under `log/tracks` to `log/tracks_world`
(originals untouched, a `TRANSFORM.txt` beside each) and the scenario `log/porto_manual_world.yaml`:
```
env -u PYTHONPATH uv run --offline --project raceline --locked python docs/GR-personal-notes/mola_line_to_world.py
```
Good output: wall residual median under ~0.1 m (it refuses above 0.15 m), and per line `along centreline 1.00`,
psi err a few degrees, a positive wall margin; `<-- CHECK` marks a line that fails one of those.
Last run (2026-12-21): x −7.71 y −0.45 yaw 125.6°, residual 0.067 m; fast min-time line margin 0.48 m, 7.38 s estimated.
Rerun it after every new map or line (a new MOLA map has a different frame).

The launch finds the line through the scenario's `map_directory` → `<dir>/Porto/racelines/<optimizer>/*/raceline.csv`,
matched on the vehicle version, so the `vehicle:=` file picks normal vs fast. Fast car, min-time, 11 laps:
```
ros2 launch roboracer_bringup roboracer-qualifying.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer_fast.yaml scenario:=log/porto_manual_world.yaml planner:=optimized_raceline raceline_optimizer:=tum_mintime laps:=11
```
Normal car: `vehicle:=config/vehicles/autodrive_roboracer.yaml`; min-curvature: `raceline_optimizer:=tum_mincurv_iqp`.
⚠️ Ground truth isn't race-legal: lap times from it are a ceiling, not a league time (gotcha 49). Keep the default `pose_source:=ground_truth` here anyway, because `amcl`/`mola` look for their maps under the same `map_directory` (`Porto/maps/...`), which `log/tracks` doesn't have.

### 3c. Next: drive on the estimate ⬜ ⚠️
`pose_source:=slam_toolbox|amcl|mola` with `drive_on_estimate:=true` (the default) steers on the localization instead of ground truth. It uses the committed maps, not your step-1 map; this hasn't been walked through by hand.

---

## Logs / where things go
- Maps: `/ws/log/maps/manual/` · racelines: `/ws/log/tracks/Porto/racelines/` (both `log/` = not committed)
- All `roboracer-qualifying.launch.py` args: `ros2 launch roboracer_bringup roboracer-qualifying.launch.py -s`
- Full docs: `docs/agents/autodrive.md` ("Mapping by hand"), `docs/configuration.md`, `raceline/README.md` ("Racelines (part 4)")

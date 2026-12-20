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

WSL IP for the sim's `-ip` (was 172.24.67.156; check, it can change after a reboot):
```
hostname -I | awk '{print $1}'
```

Pre-flight checks (each one, when skipped, has made a run fail with no error):
- Windows culture must be en-US, or the car never starts (gotcha 38). PowerShell: `Get-Culture`; if it's pt-PT, run `Set-Culture en-US` and restore it afterwards.
- WSL clock: if live runs latch STALE_INPUT at start-up, check `timedatectl timesync-status` in WSL; `wsl --shutdown` resets it (gotcha 45).
- Laptop on AC power (the sim's frame rate collapses otherwise, gotcha 31).

Simulator, Windows PowerShell — restart it for **every** launch (it connects only once):
```
& "C:\dev\Autodrive\autodrive_simulator\AutoDRIVE Simulator.exe" -ip 172.24.67.156 -port 4567
```
In the window: **Menu → Connection** once.

---

## 1. Map while driving by hand ⬜

Order: ros2 launch (dev) → `autodrive_route.sh` (WSL) → sim (Windows).

### 1a. Drive from the AutoDRIVE window (Manual mode)
```
ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox
```
Sim: Connection, then switch to **Manual**, drive 2 laps. RViz shows `/map` growing; the graph snaps when the loop closes.

### 1b. Or drive with the keyboard (smoother, rate-limited)
```
ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox drive:=teleop
```
Sim: Connection, leave it in **Autonomous** (Manual ignores `/drive`).
Second dev shell, **same `ROS_DOMAIN_ID`** as the launch:
```
ros2 run key_teleop key_teleop --ros-args -p forward_rate:=1.5 -p backward_rate:=0.5 -p rotation_rate:=0.35
```
Arrows drive, down = reverse (max 0.5 m/s), `q` quits. Release the keys and let the car stop **before** Ctrl+C on the launch (Ctrl+C doesn't stop the car, issue #110).

### 1c. Save the map — before Ctrl+C
Name the file `Porto` so step 2 writes the raceline under the folder name the launch looks for (`Porto`):
```
mkdir -p /ws/log/maps/manual
```
```
ros2 run nav2_map_server map_saver_cli -f log/maps/manual/Porto --ros-args -p use_sim_time:=false
```
```
ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph "{filename: '/ws/log/maps/manual/Porto'}"
```

### 1d. Check it localizes (restart the sim first)
```
ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox mode:=localization map:=/ws/log/maps/manual/Porto
```
Drive a bit; the scan should stay on the map walls.

### 1e. MOLA variant (optional)
```
ros2 launch roboracer_bringup slam.launch.py method:=mola
```
Ctrl+C writes `log/maps/mola_manual.simplemap`. Convert:
```
sm2mm -i log/maps/mola_manual.simplemap -o log/maps/mola_manual.mm -p config/localization/mola_sm2mm.yaml
```
```
ros2 launch roboracer_bringup slam.launch.py method:=mola mode:=localization map:=log/maps/mola_manual.mm
```

All slam.launch.py args: `ros2 launch roboracer_bringup slam.launch.py -s`. ⚠️ `method:=far_lio` isn't integrated (issue #47).

---

## 2. Map → racelines ⬜

Runs offline in `dev` from `/ws`, no ROS, no sim. TUM runs one process at a time: mincurv ~13 min (2 passes), mintime up to 30 min.
⚠️ No live view of the iterations yet (being designed in the raceline-live-view session). You only get plots at the end; `--no-plots` turns them off.

Output goes to `<out-dir>/Porto/racelines/<optimizer>/<limit-set>/{raceline.csv,raceline.yaml,limits.md}`.
Write to `log/tracks`, not the data submodule: putting a second line for the same vehicle into `third_party/GR-roboracer-data` makes the launch refuse ("two matches").

### 2a. Start pose check (do this first)
`--start-pose X Y YAW` is the car's start in **your map's frame**. The committed Porto map uses `0 0 3.14159`. A slam_toolbox map started at the spawn may be `0 0 0` instead. Read the car's pose in `map` in RViz at the start of step 1, or open `log/maps/manual/Porto.yaml` and compare the origin with the committed `third_party/GR-roboracer-data/tracks/Porto/Porto.yaml`. A wrong yaw gives the wrong direction or exit 3.

### 2b. Min-curvature
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 3.14159 --direction cw \
  --vehicle config/vehicles/autodrive_roboracer.yaml \
  --limit-set autodrive-nominal-std-const-manual-v1 \
  --optimizer tum_mincurv_iqp --out-dir log/tracks --timeout 1800
```

### 2c. Min-time
```
env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
  --map log/maps/manual/Porto.yaml --walls observed \
  --start-pose 0 0 3.14159 --direction cw \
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

Reference: the committed Porto min-time line (fast car) was made with
`--map third_party/GR-roboracer-data/tracks/Porto/Porto.yaml --start-pose 0 0 3.14159 --direction cw --vehicle config/vehicles/autodrive_roboracer_fast.yaml --limit-set autodrive-nominal-fast-const-gymfit-v1 --optimizer tum_mintime --reprofile-speed`.

---

## 3. Autonomous lap in AutoDRIVE

Order: ros2 launch (dev) → `autodrive_route.sh` (WSL) → sim (Windows), left in **Autonomous**.

### 3a. Committed lines (known good) ⬜
Centerline, slam_toolbox estimate only shown, steering on ground truth (✅ was working before the rename, as `racing_bringup`):
```
ros2 launch roboracer_bringup sim_pure_pursuit.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer.yaml scenario:=config/scenarios/porto.yaml pose_source:=slam_toolbox drive_on_estimate:=false slam_toolbox_config:=config/localization/slam_toolbox_online_1080.yaml laps:=3
```

Committed min-time line on the fast car (the only Porto raceline in the data repo):
```
ros2 launch roboracer_bringup sim_pure_pursuit.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer_fast.yaml scenario:=config/scenarios/porto.yaml planner:=optimized_raceline raceline_optimizer:=tum_mintime laps:=3
```
⚠️ `raceline_optimizer:=tum_mincurv_iqp` on Porto fails: no committed mincurv line exists for Porto.

### 3b. Your own line from step 2 ⬜
The launch finds the line through the scenario's `map_directory` → `<dir>/Porto/racelines/<optimizer>/*/raceline.csv`, matched on the vehicle version. Make a personal scenario that points at `log/tracks`:
```
sed -e 's#^track: .*#track: /ws/config/tracks/porto.yaml#' -e 's#^map_directory: .*#map_directory: /ws/log/tracks#' config/scenarios/porto.yaml > log/porto_manual.yaml
```
```
ros2 launch roboracer_bringup sim_pure_pursuit.launch.py simulator:=autodrive vehicle:=config/vehicles/autodrive_roboracer.yaml scenario:=log/porto_manual.yaml planner:=optimized_raceline raceline_optimizer:=tum_mintime laps:=3
```
(`raceline_optimizer:=tum_mincurv_iqp` for the 2b line.)
⚠️ Ground truth isn't race-legal: lap times from it are a ceiling, not a league time (gotcha 49). Keep the default `pose_source:=ground_truth` here anyway, because `amcl`/`mola` look for their maps under the same `map_directory` (`Porto/maps/...`), which `log/tracks` doesn't have.

### 3c. Next: drive on the estimate ⬜ ⚠️
`pose_source:=slam_toolbox|amcl|mola` with `drive_on_estimate:=true` (the default) steers on the localization instead of ground truth. It uses the committed maps, not your step-1 map; this hasn't been walked through by hand.

---

## Logs / where things go
- Maps: `/ws/log/maps/manual/` · racelines: `/ws/log/tracks/Porto/racelines/` (both `log/` = not committed)
- All `sim_pure_pursuit.launch.py` args: `ros2 launch roboracer_bringup sim_pure_pursuit.launch.py -s`
- Full docs: `docs/agents/autodrive.md` ("Mapping by hand"), `docs/configuration.md`, `raceline/README.md` ("Racelines (part 4)")

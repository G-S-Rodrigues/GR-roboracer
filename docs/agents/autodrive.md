# Launching and connecting the AutoDRIVE simulator (agents)

The competition simulator's window is a **Windows** build; an agent in WSL starts it through
`powershell.exe`. The measured route, rates and traps are in `docs/agents/running-wsl.md`
("AutoDRIVE GUI"); this page is what to do and what not to assume.

## Launch and connect

1. Start the bridge first (the sim connects once, gotcha 30):
   `AUTODRIVE_ROS_DOMAIN_ID=<not 42> scripts/autodrive_gui.sh` (it publishes `127.0.0.1:4567`).
2. Run the helper `scripts/windows/autodrive.ps1` (optional; it is a click automation, not CI):
   `powershell.exe -NoProfile -ExecutionPolicy Bypass -Command ". '<windows path of autodrive.ps1>'; autodrive -SimPath '<...\AutoDRIVE Simulator.exe>'"`.
   `-ExecutionPolicy Bypass` applies to that process only; it changes no machine setting.
   Parameters: `-SimPath` (or `$env:AUTODRIVE_SIM_EXE`), `-Ip` (default `127.0.0.1`; a recorder on
   the WSL host needs the WSL IP), `-Port`, `-NoConnect`, `-NoTrackcam`, `-LoadSeconds`.
3. Confirm the connection in a log, not the window label: `Connected!` in
   `docker logs autodrive-devkit-gui` on the devkit route, or a session id (`sid`) in our own
   server's or a probe recorder's log.

## Recording the GUI window

**Only the sim's window is ever saved (R-i, owner 2026-11-11):** never the desktop, never another
window, never `ddagrab` or any desktop capture, cropped or not. This binds probe and test captures
too. Record from WSL through interop; no Windows-side agent is needed (route A, decided
2026-11-11 from a measured comparison: a Windows Claude session still needs the clock offset, costs
~150-340 ms per cross-OS call, has a separate session registry and its own CLAUDE.md, so it
improves nothing). `VIDEO.md` has the encoding, label and placement.

- Windows ffmpeg 8.1.3 (`BtbN.FFmpeg.GPL.8.1`, installed 2026-11-10):
  `C:\Users\guilh\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe`. WSL's ffmpeg cannot see Windows windows.
- Run the whole job (stack and recording) inside the heavy lane (`scripts/heavy_lane.sh -- <recorder>`; run from the host it covers the stack and the recorder).
- Start ffmpeg Windows-native so its lifetime does not depend on any WSL process:
  `powershell.exe -NoProfile -Command "(Start-Process ffmpeg -ArgumentList '<args>' -WindowStyle Hidden -PassThru).Id"`,
  with `-filter_complex "gfxcapture=window_exe=AutoDRIVE Simulator:max_framerate=60:capture_cursor=0,hwdownload,format=bgra,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p,fps=60"`
  and an absolute `C:\...` output path (a fragmented mp4 survives a hard kill). **Never signal the
  interop wrapper**: it kills ffmpeg hard and leaves a 48-byte, unplayable mp4.
- The two filter-chain traps: `gfxcapture` emits only on change, so add `fps=`; D3D11 surfaces and
  odd sizes need `hwdownload,format=bgra` and the even-size `scale`.
- `window_exe=explorer` matched a 1x1 window in the install probe. Before any frame is written,
  confirm the matched window is the sim's, at the sim's size (output to `-f null`, or enumerate the
  sim's process windows). A capture of anything else is deleted and reported.
- Stop with `taskkill /PID <pid>` without `/F`, then `ffprobe` the file. ffmpeg finalises only while
  frames arrive: a window that presents nothing yields 0 frames and ignores `q`, `-t` and a plain
  taskkill. So watch the frame count, and `taskkill /F` at teardown if it has not exited.
- Never minimise the sim window: a minimised window gave usable frames in 1 of 5 runs. Overlapping
  windows do not appear in a `gfxcapture` recording.
- Measure the Windows-WSL clock offset before and after, with a ping-pong over one held
  `powershell.exe` pipe (about +7.2 ms here, stdev 0.02-0.05 ms). Per-call `powershell.exe` stamps
  are +-300 ms noise. The video has no time of day: align on an event visible in both streams.
- `cd /mnt/c` before interop calls. `powershell.exe` sometimes prints only
  `UtilAcceptVsock:273: accept4 failed 110` and returns nothing: retry once, and never read an empty
  reply as success. Copy results into `.scratch/` through `/mnt/c`, never into the repo.

**Unverified on the sim** (nothing here has recorded the real window yet): ffmpeg's start-to-first-frame
latency, so frame-0 wall time from a launcher stamp; whether the Unity sim renders while occluded
or unfocused; the sustained `gfxcapture` fps at 1920x991 with ~1.9 GB free RAM.

## The route to our own server (headless server in `dev`, Windows sim)

`dev` publishes no port (ADR 0002), so the Windows sim reaches the server in it through two hops:
`scripts/autodrive_route.sh` starts a relay container (`scripts/autodrive_relay.py`, publishing
`127.0.0.1:4567`) and a `socat` on the WSL IP. Start the server first, then the script, then the
sim with `-ip <WSL IP>`; `scripts/autodrive_route.sh stop` ends both. It refuses a taken 4567.

**Socat's `nodelay` is the one that matters; the relay sets TCP_NODELAY too, with no measurable
effect of its own.** Offline lock-step replay of the recorded W1a stream (3000 frames,
reply latency, p50 / p99 / max in ms), part 8:

| path | p50 | p99 | max |
|---|---|---|---|
| direct to the server | 3.7 | 9.4 | 59.6 |
| WSL IP -> socat -> relay -> server (part 7's route) | 48.2 | 59.6 | 144.9 |
| the same, relay `NODELAY`, socat without | 48.1 | 53.8 | 96.4 |
| the same, socat `nodelay` | 4.6 | 7.3 | 9.0 |
| socat `nodelay` and relay `NODELAY` (the script) | 4.3 | 7.0 | 8.3 |
| relay alone, `NODELAY` off, no socat (client on the host) | 4.4 | 6.8 | 9.3 |

asyncio enables TCP_NODELAY on every TCP connection by default, so the rows with relay `NODELAY` off did not actually turn it off, and "no measurable effect" means nothing was varied there, not that the option is inert.

Without `nodelay` on socat, Nagle and delayed ACK hold each small Engine.IO write about 45 ms. That
is consistent with the 11.5-14.7 Hz part 7 measured live only if the sim is lock-step (24.5 + 45 ms is
about 70 ms, 14 Hz); that is not established, and part 7's 1.1 s gaps are unexplained (the offline max
is 145 ms). The direct row's 59.6 ms max misses the 50 ms bar for the server alone; it is one outlier
and not the handler's (its own max is 4-13 ms), and it is unexplained. The direct row's client ran in
`dev`, the route rows' on the host, so they are not like for like. The server's own handler is not the bound: per frame it
takes p50 1.1 ms, p99 2.0-2.5 ms, max 4-13 ms (decode 0.3, session 0.6, all publishes 0.35, emit
0.05), with or without subscribers on `/scan` and `/odom`. Verifying the live rate through this
route needs the Windows sim running against it, not an offline replay.

## Facts (from the AutoDRIVE source @75b7df5 and live runs)

- `-ip` / `-port` only fill the address fields. The build connects alone only under `-batchmode`
  (no window). In the GUI, **one click on Menu > Connection** connects; a second click disconnects.
- No flag or setting selects a camera. Driver's Eye is the start view; **5 presses of Menu > Camera
  Switch** reach Trackcam (Bird's, God's, Dash, Rear, Track).
- The helper clicks at window-relative fractions (Menu 0.04,0.04; Connection 0.04,0.379; Camera
  Switch 0.04,0.563). **Verified at one 1920x991 window only**; another size or layout may miss.
- Timing: wait for the window (up to 60 s), then `-LoadSeconds` (default 12; raise it on a slow
  load), 1000 ms after the Menu click, 600 ms after every other. A press lost at 400 ms once
  landed on Rearcam instead of Trackcam, so do not shorten these.
- A test recorder standing in for the server must speak **Engine.IO v3**: python-socketio 4.2.0 /
  python-engineio 3.13.0. 5.x accepts the TCP connection but never yields a session.
- The Windows culture must be en-US while the sim runs (gotcha 38): a comma decimal stalls the
  bridge. The owner keeps it en-US.

## Do not

- Route around a permission block: if launching the sim or sending clicks is refused, stop and ask
  the owner. Only an explicit owner approval covers it.
- Leave a second listener on 4567 or a sim running when you are done.

## The launch switch (part 8b)

`simulator:=autodrive` on `roboracer-qualifying.launch.py` starts our server (`autodrive_bridge:=ours`);
the argument table and refusals are in `docs/configuration.md`. `config/autodrive/porto_frame.yaml`
is `measured: measured` (part 10: a fit of 29902 lidar endpoints of a live 12-lap run to the map image's walls, residual 0.062 m, +0.06 m in x against the derived value; `tools/autodrive_frame_measure.py` redoes it). SIM-3610 drives the
whole launch from the recorded stream on an ephemeral port and judges STALE_INPUT against the data,
not the replay process: any latch stamped at or before the last `/ground_truth/odom` fails, and the
end-of-stream latch (commands stop, the supervisor latches one stale timeout later, 200 ms on the AutoDRIVE files) must arrive. A mid-stream
latch after an odom gap of the timeout or more is reported as a stand-in stall. The
sim races the track clockwise while `porto.yaml`'s centerline is counter-clockwise (open topic
porto-race-direction); Pure Pursuit on that centerline is part 10's to settle.

## Front end B, the official devkit bridge (part 9)

`autodrive_bridge:=official` runs `roboracer_sim_autodrive_devkit` (node `roboracer_sim`) in place of the server.
The devkit container bridges the simulator's Socket.IO to 13 ROS topics on its own domain `D`; B holds two
rclpy contexts, the stack's and `D`, and feeds the same `BridgeSession` as A through `on_sim_frame`. Frames are
assembled by DDS `publication_sequence_number` (a gap is a lost frame, dropped and counted, never paired
across). A frame whose stamps spread beyond `SKEW_S` = 75 ms (a publisher stalled mid-burst; measured 2026-10-31 over ~3300 stand-in frames per condition, source_timestamp spread max 13.6 ms and p99 2.9 ms unloaded, max 36.7 ms and p99 18.8 ms under `taskset -c 0,1` plus 4 busy loops, bar one 276 ms outlier; 75 ms is 2x the loaded max) is dropped alone and
counted as `stamp_dropped`, with no resync; ips != odom, a sequence regression or a backlog still resyncs. The stamp and `dt` come from the devkit's `lidar` header stamp. Commands are latched on the devkit:
steering and throttle are published once per assembled frame (not as `/drive` arrives), and reset is held True until the session sees the reset take
effect, then False.

Three places hold its tests, by what each needs:
- CI-able: tier 1 `SIMAD-14xx`, tier 2 `SIMAD-22xx`, the conformance row `autodrive_official`, and tier 3
  `SIM-3620` (the whole launch against `roboracer_sim_autodrive.devkit_standin`).
- Local, with the devkit container and no simulator: `tests/autodrive/` holds `SIM-3710` (B equals A on the
  contract, command lag at most 3 frames) and `SIM-3720` (the stand-in equals the real devkit). They fail,
  never skip, while the container is down. Never move them under `tests/system/`. Run, from `dev`:
  `AUTODRIVE_ROS_DOMAIN_ID=64 docker compose -f docker/docker-compose.yaml --profile autodrive up -d --no-deps autodrive-devkit`,
  then `ROS_DOMAIN_ID=62 AUTODRIVE_ROS_DOMAIN_ID=64 python3 -m pytest tests/autodrive -s`. Run them on every
  edition bump.
- Live, with the simulator: a manual slot after the PR.

## First drive (part 10)

- Porto runs **clockwise** (the sim's lap counter increments 12 times with the regenerated `config/tracks/porto.yaml`).
  The spawn lands within 0.05 m of the mapped start. Measured live, three runs: lap 13.73 s, stack and sim lap times within
  0.05 s, 0 collisions, qualification score 137.3 s, `/ground_truth/odom` max gap 54-80 ms (median 6 ms), no STALE_INPUT.
- **Stale-input timeout and frame gaps (owner call #27).** All four AutoDRIVE vehicle files set the supervisor's
  `stale_input_timeout_ms` to 200 (the gym's stay 100). The sim runs on wall time and its frame gaps are delivery
  delays, not sim stalls; the car keeps moving on the last command through them. Measured max gaps: 97.6 ms for the
  sim alone at load 6.4 (395 s, none at 100 ms or more); 127 and 132 ms with the full stack plus MOLA (both latched at
  100 ms); 144.5 ms in the recorded fixture; 169 ms on the headless container with the stack at load 3.45 (b5 re-run); and, on the
  Windows GUI route (`--sim windows`), the supervisor latched twice on apparent 204 and 246 ms gaps that coincide with
  periodic dev clock steps (under investigation, open topic 2026-11-11-b6-respawn-kidnap-and-clock-steps). 200 ms is 0.6 m blind at 3.0 m/s and 0.9 m at 4.5 m/s. Gaps over 200 ms
  (0.3 s bursts at load 4-6, the Windows route's 1.1 s) still latch. Until a lane wrapper covers live runs, run one by
  hand under the host lane (`flock -x /tmp/gr-roboracer-lane/heavy.lock`) with nothing else heavy beside it and report
  load1 at start and end. Priority for the server, controller and supervisor is not set (dev has no `CAP_SYS_NICE`; a
  negative `nice` is a silent no-op); that is open. The organisers' host and load at the race are a risk.
- `tests/autodrive/test_sim_3750_porto_fast_mintime_lap.py` (`scripts/autodrive_qualify.sh --case fast_lap`) drives the fast
  car's min-time line for two laps through the shared driver `tests/autodrive/_porto_drive.py`; it gates on completion,
  collisions and latch, not lap time.
- `tests/autodrive/test_sim_3760_porto_corner_sweep.py` (`scripts/autodrive_qualify.sh --case corner_sweep --sweep-dir <dir>`)
  drives one rung of the corner sweep through the same driver and records the lateral channels. It asserts run validity
  only (spawn, no latch, a non-empty IMU channel); a collision is recorded, not failed, because it is the ladder's stop point.
- `tests/autodrive/test_sim_3730_porto_qualification.py` is the live check, run by `scripts/autodrive_qualify.sh`. It is in
  no gate (no gate has a sim), fails rather than skips, and the simulator container serves one run.
- `scripts/autodrive_qualify.sh --case survey|mola_map|fast_lap_amcl|fast_lap_mola` runs SIM-3770 (slam_toolbox survey map),
  SIM-3771 (MOLA map), SIM-3780 (fast lap on amcl) and SIM-3781 (fast lap on MOLA). `--sim container` (default) recreates the
  headless sim container; `--sim windows` drives the GUI build on the Windows host: it starts `scripts/autodrive_route.sh`,
  runs the test in dev, then runs `scripts/windows/autodrive.ps1` (needs `AUTODRIVE_SIM_EXE`, the Windows path of
  `Simulator.exe`; `AUTODRIVE_WSL_IP` overrides the address; the Windows culture must be en-US, gotcha #38). It refuses a
  running headless container (exit 5), needs `powershell.exe` (6), and the sim window stays open: close it yourself.
- `/roboracer_sim/autodrive_counters` is debug-only (league rules restrict the counters at race time).
- Published stamps never go backwards (the wall clock steps); the clamps are on `/roboracer_sim/stamp_status`, see gotcha #45.
- Known problems: `roboracer_metrics`' collision threshold (0.01 m) is below the AutoDRIVE lidar's 0.06 m `range_min`, so its count
  cannot see a contact and the sim's counter is the collision truth here; stack lap 1 is longer than the sim's (the stack
  times from the reset, the sim from the line) and is not compared; lap times are wall-clock in the stack and Unity time in the
  sim; SIM-3730 is not in CI; the official-bridge (front end B) run of this was not rehearsed.

## Mapping by hand

`slam.launch.py` maps or localizes Porto while you drive by hand: from the AutoDRIVE window in
**Manual** mode (`drive:=window`, the default, steps 1-10), or with the keyboard teleop in
**Autonomous** mode (`drive:=teleop`, "With the keyboard teleop" below). Its arguments are in
`docs/configuration.md` ("Hand-driven SLAM launch"). It starts no controller, supervisor or support
node. In Manual mode the window ignores our drive replies and
keeps streaming to the server: measured 2026-11-20, `/scan` and `/odom` never fell below 50 Hz over
4 minutes of driving (max `/scan` gap 0.19 s). Run every `ros2` command in `dev` from `/ws`.

1. Clear any stale graph first (gotcha 10): `pkill -f 'install/roboracer[_]|mola-cl[i]'`. It kills
   every session's nodes on every domain, so only when nothing else is running.
2. Start the launch: `ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox`.
3. On the host: `scripts/autodrive_route.sh` (server first, then the route, then the sim).
4. In Windows, start the simulator with `-ip <WSL IP>`, click **Menu → Connection** once, then switch
   to **Manual**. The sim connects once (gotcha 30): restart it for every launch.
5. Drive two laps. RViz shows `/map` growing, and slam_toolbox's graph markers snap into place when
   the loop closes.
6. Save, before Ctrl+C:
   - the grid: `ros2 run nav2_map_server map_saver_cli -f log/maps/porto_manual --ros-args -p use_sim_time:=false`
     (its own flags before `--ros-args`, gotcha 58);
   - the pose graph: `ros2 service call /slam_toolbox/serialize_map slam_toolbox/srv/SerializePoseGraph "{filename: '/ws/log/maps/porto_manual'}"`.
     Only a graph serialized from this launch's mapping run localizes; a survey graph
     (`slam_toolbox_survey*.yaml`, matcher off) segfaults slam_toolbox's localization mode.
7. Ctrl+C, restart the simulator, then
   `ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox mode:=localization map:=/ws/log/maps/porto_manual`.
   Drive, and check that the scan stays on the map's walls.
8. MOLA: `method:=mola` (mapping). The TF tree is `map -> mola_map` (identity) `-> odom ->
   base_link`, as under MOLA localization, so RViz's fixed frame `map` shows the cloud and the car.
   Watch the PointCloud2 local map grow; Ctrl+C writes
   `log/maps/mola_manual.simplemap` (`simplemap_output:=` moves it). Convert it to a map MOLA
   localizes on: `sm2mm -i log/maps/mola_manual.simplemap -o log/maps/mola_manual.mm -p config/localization/mola_sm2mm.yaml`.
9. `method:=mola mode:=localization` localizes on the committed Porto `.mm`;
   `map:=log/maps/mola_manual.mm` on your own, with `map -> mola_map` the identity unless a
   `mola_manual.yaml` provenance file sits beside it. No `/initialpose` is needed on a fresh sim: the
   AutoDRIVE spawn equals Porto.mm's start within 1 cm.
10. `ros2 launch roboracer_bringup slam.launch.py -s` prints every argument; `method:=far_lio` exits
    with "not integrated yet".

### With the keyboard teleop

Manual mode's arrow keys apply full throttle and steering in one step. `drive:=teleop` adds
`roboracer_bringup_teleop`, which turns the keyboard window's `/key_vel` into a rate-limited `/drive` at
50 Hz (limits in `config/teleop/autodrive_keyboard.yaml`; `angular.z` is read as a steering angle).
They replace steps 2-5 above; clearing the graph (1), saving (6) and localizing (7-9) are unchanged.

1. `ros2 launch roboracer_bringup slam.launch.py method:=slam_toolbox drive:=teleop`
2. On the host, `scripts/autodrive_route.sh`, then the simulator with `-ip <WSL IP>`, **Menu →
   Connection** once, and leave it in **Autonomous** (Manual ignores `/drive`).
3. In a second `dev` shell with the launch's `ROS_DOMAIN_ID` (another domain hears no key):
   `ros2 run roboracer_bringup roboracer_bringup_keyboard`. It opens a small window: keep it focused and hold the arrows. Up and
   Left/Right can be held together (a terminal reports only the last key held, so `key_teleop`
   dropped Up when a side arrow was pressed). Losing focus drops every key. The arrows drive; the down arrow reverses at up to 0.5 m/s (`max_reverse_speed`), and the
   AutoDRIVE server's `/odom` follows the car backward (signed wheel-encoder speed,
   `roboracer_sim_autodrive.core.encoder_speed`). Closing the window or Ctrl+C sends a zero; with no `/key_vel` for 0.5 s (`input_timeout`) the target
   becomes zero and the car ramps to a stop at 1.5 m/s² (`deceleration`).
4. Drive two laps, watching RViz as in step 5 above.
5. Release the keys and wait for the car to stop (about 0.5 s + v / 1.5 s), save as in step 6, then
   Ctrl+C. Ctrl+C is not a stop: the teleop node publishes zero on shutdown, but a whole-launch
   Ctrl+C signals the AutoDRIVE server at the same moment, the server may close before that zero
   reaches it, and the car keeps the last command (gotcha 41; issue #110). A `kill -9` of the
   teleop node leaves the car driving the same way.

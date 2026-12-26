# Repository gotchas

Traps any task in this repository can hit. Each one cost real time at least once. They share a shape:
**the wrong thing does not raise an error** — it warns, or silently produces a plausible number.

## Environment

1. **Never put the tree on `/mnt/c/`.** The 9p bridge makes `colcon build` roughly an order of
   magnitude slower and does not propagate `inotify`, so file watchers stop firing with no error.
   Symptom: "my rebuild didn't pick up the change." The tree lives on ext4 inside the distro.

2. **`git clean -xdf` destroys `.scratch/`** — every grill, spec and plan, with no git history to
   recover from. `.gitignore` gives no protection; `-x` exists precisely to ignore it. Use
   `git clean -e .scratch`.

3. **A missing CUDA jaxlib is a `WARNING`, not an error.** JAX falls back to CPU and returns correct
   results far more slowly. Assert the backend (`jax.default_backend() == "gpu"`), never just that
   the import worked. `sim/rollout.py` does this and refuses to run otherwise.

4. **`dev` stays CPU; CUDA goes in `gpu` or `fast-sim`; the gym's JAX stays on CPU in both `dev` and
   `gpu`.** This was tried and measured: on the committed one-agent/64-beam scenario the GPU is **5x
   slower per step** (8.36 ms vs 1.62 ms) — close enough to the 10 ms period to drop `/odom` below
   its rate. That measurement is the entire reason, and under ADR 0006's `time_scale > 1` it binds
   harder, because a slower step is what bounds an accelerated run. It is why `dev` stays CPU, and
   also why the gym node's JAX stays on CPU inside `gpu`, which is `FROM dev` by owner ruling. Its
   JAX is pinned to CPU by `docker/gym-cpu-overrides.txt`, and `gpu` installs no Python package
   (CHECK-1910; GPU-3010 asserts `cpu`). `gpu` exists for ROS nodes whose kernels are large enough to
   win, such as FAR-LIO's GICP. Installing a CUDA jaxlib into `gpu` would bring back the 5x step. (Until
   2026-09-10 this gotcha also argued that a wall-clock-timed sim node means a GPU cannot speed up a
   tier-3 run. `time_scale` ended that; the measurement above carries the decision now.) See ADR 0002
   and its 2026-10-25 amendment, ADR 0006, and the plan's D29.

5. **Clone with the SSH URL.** `gh auth`'s `Git operations protocol: ssh` does not rewrite an
   existing HTTPS remote; an HTTPS clone prompts for a username and password forever. Fix with
   `git remote set-url origin git@github.com:<owner>/<repo>.git`.

20. **A colcon build in a `.scratch/` worktree reads the wrong `config/`.** `roboracer_sim_gym_jax`'s
    `setup.py` installs `config/` from `parents[3]` of itself, which a symlink install inside
    `/ws/.scratch/<worktree>/` resolves through the build directory to `/ws/.scratch/config` — a
    shared path that may point at some other, possibly deleted, worktree. Every tier-2 adapter test
    there then dies with `FileNotFoundError` on a scenario file. Symptom: tests that pass in `/ws`
    fail in the worktree on a file that plainly exists. Point the worktree's
    `install/roboracer_sim_gym_jax/share/roboracer_sim_gym_jax/config` at its own `config/`.
    The remedy has its own trap: with that symlink in place, the next `colcon build` of
    `roboracer_sim_gym_jax` copies `config/` onto itself, fails with `cannot copy /ws/.scratch/config/...`,
    and deletes tracked files under the worktree's `config/` (seen 2026-10-30). Remove the link before
    rebuilding. To recover: `git checkout -- config/`, `rm -rf build/roboracer_sim_gym_jax
    install/roboracer_sim_gym_jax`, rebuild, link again.

21. **Rebuilding the image can strand the colcon build volume.** The apt layer resolves current
    Jazzy binaries, so a rebuild may bump a library the overlay linked against (seen: `libfastcdr`
    2.2.7 -> 2.2.8). `build/` and `install/` are named volumes that survive the rebuild, and the next
    `colcon build` fails with `No rule to make target '/opt/ros/jazzy/lib/libfastcdr.so.2.2.7'`.
    After any image rebuild, `rm -rf build/* install/*` inside `dev` before building. The `gpu` service
    has its own volumes (`ws-gpu-build`, `ws-gpu-install`), so the same remedy applies inside it.

27. **An unpinned install in the image is latent until the layer cache misses.** CI's gha cache
    replays a resolve from whenever the layer last ran (here 2026-10-02), so drift surfaces only when
    the upstream base tag moves, and then on every leg and every PR at once. Seen: the unpinned
    `pip3 install pre-commit` resolved `virtualenv 21.14.11`, which needs `packaging>=26.3`, and pip
    could not replace Debian's `packaging 24.0` (no RECORD file); three nightlies failed at "Build the
    dev image" before any test ran. Symptom: a Dockerfile untouched for weeks fails to build. Remedy:
    the dev tools are a full closure in `docker/dev-tools-requirements.txt`, installed `--no-deps`,
    then `pip3 check`; CHECK-1330/1340 guard it. Bumps are reviewed diffs. The `gpu` stage's apt closure
    follows the same rule (`docker/gpu-apt-pins.txt`, CHECK-1910/1920), and the trap was measured:
    unversioned `cuda-toolkit-config-common` resolved to 13.4.92 on 2026-10-25.
    Second occurrence, 2026-11-20: packages.ros.org dropped MOLA 3.3.0 for 3.4.0, and mola.pref's `-1`
    catch-all failed "Build the dev image" on every run, as designed (#109). 50 of the closure's 52 packages
    now come from the dated `snapshots.ros.org/jazzy/2026-10-05` source at `-1` (CHECK-1881/1882); only the
    1001 by-name pins select from it. `mola-common` and `mrpt-msgs` (same upstream version, newer rebuild)
    come from the live packages.ros.org index (`third_party/NOTICE.md`). The snapshot's signing key
    expires **2027-06-01**: then `apt-get update` fails in every image build. Re-export the same fingerprint into `docker/apt-sources/ros-snapshots.asc`
    (CHECK-1882 pins the fingerprint, not the expiry, and warns under 120 days).

48. **A lock file in `/tmp` is not shared between the host and a container.** Each has its own `/tmp`, so
    the host's `/tmp/x.lock` and `gr-roboracer-dev`'s `/tmp/x.lock` are two files, and three sessions each
    taking "the heavy lock" excluded nobody: a ready gate overran another's, load hit 12, the sim ran at
    1.9x instead of 5x and SIM-3080/3510 failed on a branch whose diff could not reach them. Symptom: a
    tier-3 failure with a latch or a drifting pose, and `uptime` high at the time. Remedy: every heavy run
    goes through `scripts/heavy_lane.sh -- <command>`, which takes `flock` on `/lane/heavy.lock`, the host's
    `/tmp/gr-roboracer-lane` mounted into `dev` and `fast-sim` (CHECK-2400; `gpu` and the autodrive services
    have no mount: wrap them from the host). A container made before the mount lacks `/lane` and the script
    exits 4 there (CHECK-2440); recreate it. Compose creates a missing `/tmp/gr-roboracer-lane` as `root`
    0755: the host then takes the lock through the readable `heavy.lock` but cannot stamp `owner`, and one
    wrapper run in `dev` opens the lane (CHECK-2441..2443); with neither a lock nor write access it exits 4
    and names `chmod 1777` (CHECK-2444). `fs.protected_regular` also refuses an `O_CREAT` open, root
    included, of another user's file in a sticky directory, so `owner` is stamped in place (`dd
    conv=nocreat`): a plain `>` would leave a stamp that is permanently stale and names the wrong holder,
    with no error (CHECK-2443; the CI runner's kernel has it 0, so `ci.yaml` sets it to 1 before `check.sh`). The host's systemd-tmpfiles cleans `/tmp` after 30 days and at boot, and a
    removed host lane leaves `dev`'s `/lane` a deleted directory: the script exits 4 there (CHECK-2445);
    `docs/agents/running-wsl.md` has the exclusion.
    `HEAVY_LANE_HELD` does not cross `docker exec`: a host wrapper around `docker exec ... heavy_lane.sh
    -- ...` leaves the inner wrapper waiting on its parent forever, so wrap once, on one side. Killing
    the `docker exec` client frees the lane while the run inside the container goes on. `--wait N`
    bounds only the lock wait; the load wait holds the lane with no bound, so load from outside the lane
    can hold it forever. A missing `flock` reads as "gave up" (rc 127).

57. **Run `git commit` on the host, never through `docker exec`.** `dev` runs as root on a bind mount of
    a tree owned by UID 1000, so a commit or a pre-commit hook run inside `dev` succeeds and writes
    root-owned files under `.git/objects`. The next `git add` on the host then fails with `insufficient
    permission for adding an object to repository database`, far from the cause (seen during issue #1).
    The host user cannot reclaim them without sudo, so repair from the container: `docker exec
    gr-roboracer-dev chown -R 1000:1000 /ws/.git`. Build, test and lint stay in `dev`; git writes stay on
    the host (#23 covers git reads in `dev` on a host worktree).

## ROS

6. **QoS mismatch looks like absent data, not an error.** A reliable subscriber never hears a
   best-effort publisher, and nothing anywhere says so. When a topic "isn't publishing", compare the
   two ends' QoS before you look at the code.

7. **clang-tidy needs `-p=build`** — run `colcon build` first, or it has no compilation database.

8. **`sim/`, `tools/`, `scripts/` and `raceline/` are excluded from `ament_lint`** and linted by `ruff` from
   `scripts/check.sh` instead. Do not remove the exclusion to "fix" a lint gap.

9. **Never add a ROS dependency to `roboracer_common`.** Tier 1 depends on it having none: that is what
   lets the whole track/Frenet/action layer be tested in milliseconds with no graph.

19. **A late-starting estimator latches an emergency stop before it ever publishes.**
    `stale_input_timeout_ms` is 100 ms on the gym's vehicle files (200 ms on AutoDRIVE's, owner call #27:
    wall-time delivery gaps, `docs/agents/autodrive.md`), and its comment in `config/vehicles/f1tenth_default.yaml`
    says — correctly — that widening it is the wrong response to a latch. But `nav2_amcl` is
    lifecycle-managed, and `slam_toolbox` needs several scans before it emits anything. Start the
    drive stream before the active pose source is up and publishing and the supervisor latches an
    unrecoverable stop during startup, on a graph that is otherwise perfectly healthy. Symptom: an
    emergency stop already latched at t=0, with no fault anywhere in the logs. The fix is a
    deterministic t=0 — wait for every participant, then call the sim node's `~/reset` — never a
    longer timeout. The working explanation, which the owner ruled on and nobody measured, is that a
    best-effort `/clock` writer matched after t=0 leaves the supervisor's clock at 0 and latches
    STALE with no gap in the drive stream (F1). The evidence is thin: 6 of 24 lag runs with no
    latch (Step 1) and 1 of 48 lag runs (Step A).
    The runner proves t=0 by delivery on each link a seeded metric reads, not by discovery (in 21 of
    72 launches the sim's endpoints took 0.15-1.07 s to match). The links: the supervisor's
    `~/clock_received` (its first `/clock` delivery), roboracer_metrics' `~/started` (its first
    accepted sample) and one `/controller/drive` (where the controller's input exists while held).
    The supervisor's `/drive` into the sim is not proven by a wait. `drive-start-missed` (a
    truth-driven car's first motion later than 3 ticks) is its only guard. Normal first motion is 1
    tick, measured in 55 of 55 launches; the model expected 2, and the mechanism that gets a
    non-zero velocity into the first step is not established (a `/drive` reaching the sim before
    its first step, or a non-zero velocity independent of `/drive`; a probe that stamps `/drive`
    writes around `~/reset` would tell them apart).
    Every gym runner in `tests/lib/roboracer_test_keywords/scenario_runner.py` takes this t=0 (SIM-3610/3620
    on AutoDRIVE launch free-running by design, ADR 0006). ACC-4020's injector ran free until F2 and
    latched in 4 of 15 runs on main, against 0 of 15 on the fix; CHECK-2250 fails a gym runner that
    does not.

10. **A stale ROS graph outlives the launch that started it.** `pkill -f 'ros2 launch'` kills the
    launcher and leaves every node running; they keep publishing on the same `ROS_DOMAIN_ID` and
    contaminate the next run with a *second* supervisor and controller. Symptom: impossible message
    rates, or an emergency stop latched before your run began. Kill `install/roboracer_` too, `lib/mola_launcher`, `mola-cli` (measured outliving `ros2 launch` by 15 minutes, `test_mola_map.py`) and `roboracer_mola_map_alignment` (`pose_source:=mola`'s `map -> mola_map` static_transform_publisher lives under `/opt/ros`, so the first pattern never matched it), and note
    that `ros2 node list` shows stale discovery entries for a few seconds after.
    The same shape in a test: `subprocess.Popen(["ros2", "run", ...]).terminate()` signals the Python
    `ros2` CLI and orphans the node, still active on the domain, and `subprocess.run(timeout=)` SIGKILLs
    only its direct child, so a script's EXIT trap never fires and its `setsid` stacks survive. Start it
    with `start_new_session=True`, signal its group and its children's groups, and check the groups are
    empty (SIM-3530; a leaked map_server fed amcl a second `/map`).
    Two gates on one `ROS_DOMAIN_ID` hear each other's graph: each `roboracer_metrics_node` received the
    other's `/track_relative_state` and aborted with `elapsed_time must be monotonic`, and 9 of 11
    tier-3 tests failed (2026-10-25); SIM-3060 run twice at once on one domain failed both times while
    each passed alone. Run gates through `scripts/heavy_lane.sh` (#48), which serializes them. A
    TaskStop on a runner does not kill what it started through `docker exec`, and a cleanup `pkill -f
    install/roboracer_` in `dev` kills every session's nodes, in every domain and worktree: kill your own
    process group instead.
    `pkill -f <pattern>` run through `docker exec ... bash -lc` matches its own command line and kills
    the `docker exec` that carries it, with no error. Bracket one character (`pkill -f
    'install/roboracer[_]'`).

47. **A process that launch escalates to SIGKILL loses its buffered tail, and the reader fails far from the cause.**
    In the 2026-11-05 SIM-3510 run the recorder was killed (exit -9) with a partly written line, and
    `read_recording` died with `JSONDecodeError` at char 271: one Odometry record less its closing `}`.
    Symptom: a parse error in a test far from the node that hung. Remedy: write and flush each record whole
    (REC-1010/2010); `read_recording` stays strict on purpose. `run_scenario` lists the escalations (CHECK-2370/2371).
    Any other buffered writer a launch can kill has the same trap.

50. **A pose-only `/odom` turns Pure Pursuit's speed-scaled lookahead off, silently.** The lookahead is
    max(`lookahead_distance`, `lookahead_gain` x `/odom`'s `twist.linear.x`), so a pose source that
    publishes a zero twist (robot_localization with twist off, a new bridge, a hand-written estimate)
    keeps the lookahead at its floor at every speed. Nothing errors: only a non-finite speed throws, and
    only when the gain is positive. Today every vehicle file has gain 0, the composed
    `/localization/odom` carries the dead-reckoning twist (`support_node.py`), and the AutoDRIVE bridge
    publishes its body twist, so the trap is latent. Any new `/odom` source the controller reads must
    carry the CoG speed; a real car's wheel speed is measured at the rear axle and must be moved to the
    CoG first (#26).

53. **MOLA's map and its localization score depend on the map instance, and a one-lap closure report
    lies.** The same `mola_map_track.sh` command at the same seed gives a different map each run (seed
    7: wall p95 0.51 vs 0.75 m), most likely from mola-cli dropping scans by thread timing. SIM-3510
    passed on one map and diverged 3 of 5 times on another at the same settings. Never compare two MOLA
    configurations on two freshly built maps; build one map and localize both on it.
    `mola_sm_loop_closure`'s "accepted loop-closures: 1" is counted before GNC: on the one-lap map the
    only closure was rejected and the graph moved 9e-5 m.

58. **`map_saver_cli` ignores its own flags placed after `--ros-args`, silently.** It then writes with
    defaults or fails with nothing on stderr (PR #9, D12, where an absolute output stem was also
    mis-resolved). Put its own flags before `--ros-args`; SIM-5010 guards `map_track.sh`.

59. **A Python node that keeps rclpy's default SIGINT handler can exit 1 out of `take_message` on
    shutdown.** Every pose source's runs ended non-zero 3 of 10 times until three nodes installed their
    own handling (PR #9, D9/D11; BRINGUP-1070, EVAL-1050, SIMJAX-1110 pin it). A new Python node
    repeats it unless it copies them.

## Simulation

11. **The gym_jax action mapping fails silently.** Never change it without re-running COMMON-1060.

12. **Call `step_env`, not `step`.** `step` auto-resets on termination without telling you.

18. **A rotationally symmetric map makes localization error unmeasurable, and it looks like
    success.** `analytic_circle` is a perfect annulus: every point on the centerline sees an
    identical scan, so scan matching has zero observability of position along the track. A SLAM or
    localization node run on it builds a plausible ring, converges, reports no fault, and lets its
    pose slide freely along `s`. Nothing errors and no metric objects. **Never measure localization
    on `analytic_circle`** — it is kept only because it is ~6.5x cheaper per lap than a league track
    (22.85 s vs ~147 s) and is the right track for everything that is not localization. The same trap
    in a subtler form is a long straight between parallel walls, which is why Monza was rejected as
    the league track and Spielberg chosen.

13. **Warm every JAX signature before the run, not just the first.** Stepping a freshly *reset* state
    and stepping an *already stepped* state are two signatures; warming only the first leaves a
    ~0.5s (CPU) / ~1.5s (GPU) compile stall on step 2 of a live run — long enough to trip the safety
    supervisor's stale-input timeout and latch an unrecoverable emergency stop.
    `GymBackend._warm` takes two chained steps for this reason.

22. **The gym's scan beams are not where a `LaserScan` of it says they are.** f1tenth_gym_jax passes
    jax_pf an increment of `fov/(N-1)`, and jax_pf's `get_scan` spreads N beams with
    `linspace(start, start + inc * N, num=N, endpoint=True)` — `inc * N/(N-1)` apart. Its sweep is
    4.775 rad for 64 beams, not 4.7; the last beam is 4.3 deg off. It also reads each angle from a
    `linspace(0, 2pi, theta_dis)` table (endpoint included) at a truncated index. Nothing errors:
    slam_toolbox built a warped, unclosed Spielberg map from it that looked like a tuning problem.
    `/scan` is therefore cast by `roboracer_sim_gym_jax.laser.cast_scan` at the declared angles
    (SIMJAX-1090); `/ground_truth/scan` keeps the gym's ranges (metrics and goldens read them) and
    declares the gym's spacing (SIMJAX-1100). Never compare two scans beam-by-index: read both at
    their declared angles. Plan D6 has the measurements.

25. **A map PNG's pixel is a cell, and PIL's polygon fill is not.** Row 0 is the bottom and cell (i, j) is
    centred at `origin + (j+0.5, i+0.5)*res`. PIL's `ImageDraw.polygon` centres pixels on integer
    coordinates and paints the outline. Until part 2.1 the importer drew the gym's walls up to 0.078 m
    off the committed track with no error (SIM-1030).

28. **An offset wall folds where the centerline's radius is under its width, and nothing errors.**
    Spielberg's hairpin (idx 275-282) turns at r 0.64 m against a 1.1 m half-width, so `xy +- w*n`
    crosses itself and the even-odd fill drew the swallowtail as a detached 11-cell occupied spur in
    the gym PNG. Symptom: a speck of wall beside the track, a wall polygon that crosses itself, a
    raceline that "touches" it. The importer's `_walls` now cuts each fold at its crossing
    (`_remove_folds`; SIM-1040/1050/1060/1070 guard it) and raises "self-intersect" past half the
    corridor. The yaml's curvature column is the *upstream raceline's* (it integrates to -394.4 deg
    per lap), so never rebuild a centerline from it.

52. **`/imu`'s orientation is the ground-truth orientation, in both simulators.** The gym copies
    `ground_truth.pose.pose.orientation` into the `Imu` message (`roboracer_sim_gym_jax/node.py`) and the
    AutoDRIVE contract node does the same (`contract_node.py`). Yaw rate and linear acceleration carry
    the scenario's noise; the orientation carries none and never drifts. An estimator that fuses `/imu`
    orientation is fusing truth, and its ATE comes out good with no error. Fuse only angular velocity
    and linear acceleration, or set `orientation_covariance[0] = -1` before an estimator may read it. A
    real IMU's orientation is its own filter's estimate and drifts in yaw.

56. **The gym loads its own bundled Spielberg, not ours.** In `dev` f1tenth_gym_jax searches
    `/usr/local/lib/python3.12/dist-packages/maps` before `F1TENTH_GYM_JAX_MAP_DIR`, so `Spielberg` is
    upstream's 2000x2000 PNG at 0.05796 m/px, never the committed 1344x2085 at 0.05 m. A change to the
    data repo's Spielberg gym PNG changes no gym lap, and nothing errors; for Porto and
    `analytic_circle` the gym tries a plain-HTTP download first. SIMJAX-1600 only proves our yaml
    exists. Fixing the order changes every Spielberg lap number (a reviewed golden diff, #14). Delete
    this entry when the map-search order is fixed.

## Visualization

16. **A missing mesh is invisible, not an error.** `robot_state_publisher` never loads geometry, so a
    URDF referencing meshes that do not exist starts cleanly and passes every structural test; only
    RViz shows the hole. Meshes other than `hokuyo.stl` and the two wheels are generated by
    `roboracer_vehicle_description/scripts/generate_f1tenth_meshes.py` — run it after changing the URDF's
    dimensions, and let `test_every_referenced_mesh_exists` confirm the set is complete. The AutoDRIVE meshes
    come from `import_autodrive_meshes.py` instead (DESC-1030 runs the same check over every URDF in
    `urdf/descriptions.yaml`).

## Metrics

14. **Golden baselines are regenerated as a reviewed diff, never to make a run pass.** The same goes
    for tolerances in `scripts/compare_metrics.py` and for the catastrophic bounds (ADR 0008):
    widening one to green a run silently removes the guard. Every tolerance there carries the
    measurement that justifies it; every catastrophic bound carries the geometric argument. A golden
    compares two pipelines running the same code (`sim/rollout.py` imports the controller core), so a
    change to that code regenerates the golden in the same PR, as its reviewed diff. ADR 0008 moved the
    tier-3/4/5 *quality* bounds (ATE, availability, lap time, map accuracy) to reported, once, from one
    inventory. That was a reclassification, not a widening, and it is never repeated test by test to
    green a run.

17. **Noise on `/scan` silently rewrites two metrics.** `roboracer_metrics` subscribes `/scan` and
    uses it for `minimum_wall_clearance` *and* for `collision_count`
    (`roboracer_metrics/src/node.cpp:105,132,160`). The moment `/scan` carries sensor noise, both
    measure the noise floor rather than the vehicle, and both then vary with the noise seed while
    passing every structural check. `roboracer_metrics` reads **`/ground_truth/scan`** for this reason.
    It is deliberately not switched to a geometry-derived clearance, which would be simpler: a
    scan-based clearance also detects obstacles that are not in the track geometry, which is what
    Stage 4-5 opponents will be.

15. **Lap distance comes from the track, never from a configured number.** A `track_length` that
    disagrees with the track is invisible — the run completes, publishes metrics and passes every
    structural check, while calling a fraction of a lap a lap and reporting a proportionally wrong
    `lap_time`. This actually happened (a 31.4159 default against a 61.23 m centerline) and cost a
    "still-unexplained" 2x discrepancy that sat in a test docstring for a while.
    The same trap sat in the golden generator: `sim/rollout.py` ended a lap on the gym's winding
    number (angle swept around a point beside s=0), which on a non-circular track fires early —
    after 331.6 m of Spielberg's 343.3 m — while `roboracer_metrics` ends it on centerline distance.
    The rollout now reuses `roboracer_metrics`' rule (`CenterlineLap`, SIM-1010). A generator and a
    live consumer that each define "a lap" will disagree, invisibly, on the first track where it
    matters.

23. **`check.sh --fast` is scoped, and can miss what only the whole tree catches.** It lints and
    tests the packages the branch touched. `clang-tidy` there sees one package's compilation
    database, so a header change that breaks a *dependent* package's tidy result passes `--fast` and
    fails `--ci`. The whole-tree trigger list in `scripts/changed_scope.py` is a hand-kept copy and
    goes stale: `ruff.toml` and `.clang-format` were missing until a review caught them, and any
    config file added later is missing the same way, so a change to only it lints nothing under
    `--fast`. Symptom: `--fast` green, `--ci` red. Remedy: `CHECK_SCOPE=all
    ./scripts/check.sh --fast`. The measurement procedure (a throwaway clone whose `main` is the
    branch head, since a branch that already touches `check.sh` or `config/` is always whole tree)
    is in the part-1 PR; inside `dev`, cloning `/ws` needs `git config --global --add safe.directory
    /ws/.git`.

    `config/reference_stack.yaml`'s `paths` / `verified_by` (ADR 0007) is the *second* hand-kept list.
    Unlike the first, it fails closed: an unplaced path or an unclaimed test widens `--ready` to the whole
    tree, so a stale map shows up as a slow `--ready`, never a skipped test. The exception is a path
    assigned to the *wrong* implementation, which nothing catches but review and the nightly.

    The scope's base is `refs/remotes/origin/main` when it exists (local `main` only when it is absent,
    and the line says `main (no origin/main)`); it is never fetched, and `; base <ref> <sha>` is printed
    on the scope and ready lines so a stale one shows. In `dev`, git fails twice over on a worktree made
    on the host: its `.git` file names a host path that does not exist (`not a git repository`), or, with
    a hand-rewritten relative path, root-vs-UID-1000 ownership that `safe.directory=/ws` does not cover
    (`dubious ownership`). `changed_scope.py` therefore, only when plain git fails, locates the git dir itself behind a trust gate
    (CHECK-1350..1370) and runs git with `GIT_DIR`/`GIT_WORK_TREE`; it logs `changed_scope: git dir ...`
    on stderr. Any other git in `dev` on a host worktree still needs the hand rewrite and a
    `safe.directory`. Never `git worktree prune/repair` in `dev`: it rewrites the host's back-pointers.

24. **The sourced ROS `PYTHONPATH` leaks into every uv venv run after it.** `check.sh` sources ROS and
    the overlay, and `PYTHONPATH` is honoured inside a uv venv, ahead of its site-packages. A
    `raceline/` run without `env -u PYTHONPATH` can import `rclpy` and `roboracer_common` (ADR 0003's
    no-ROS rule broken, no error) and pytest itself may die loading ROS's launch plugin. Run raceline
    code as `env -u PYTHONPATH uv run --project raceline --locked ...`. Guard: RACELINE-1020. The
    TUM optimizer runs in `raceline/tum_env/` (Python 3.8, original pins with two bumped: tph fork at 0.80+gr1 (b443551), quadprog 0.1.12; see the README), reached as a subprocess
    by `raceline.tum` (README there); never import it into the 3.12 env.

26. **`base_link` is the centre of gravity, not the rear axle.** The gym state, every published pose,
    z = h (0.074 m), and the supervisor/metrics point are the CoG; the URDF drawing and `laser_x` are
    authored in `rear_axle`, its TF child lr = 0.17145 m behind, and the sim converts the mount by lr.
    Reading 0.275 as CoG-relative put the beams 0.171 m ahead of the real lidar and nothing errored.
    Pure Pursuit's law is exact only at the rear axle and runs on the CoG by owner ruling (a small
    steering-angle bias). **A pose measured at the rear axle (AutoDRIVE's `roboracer_1`, a real car's
    wheel odometry) must be moved lr along heading and given z = h before it is published as
    `base_link`.** Under an estimator, `map -> base_link` z may be 0 and `map -> odom` carry -h (measured
    under amcl in part 3.1b); the car is then drawn 0.074 m low in RViz (numbers unaffected).
    `rear_axle` is the **ground point** under the rear-axle midpoint (z = -h from `base_link`), not
    the axle centre (a wheel radius higher), because every mesh is authored there. The AutoDRIVE
    description uses lr 0.15532 / h 0.07354, in its own URDF.
    The lidar's TF frame is lidar, renamed from laser on 2026-10-28 to match the AutoDRIVE devkit;
    device identifiers (laser_x, LaserMount, the roboracer_sim_gym_jax.laser module) keep the old word,
    and a bag or RViz config recorded before the rename still names laser.

51. **A gym body collision reads as 0 collisions and no TRACK_LIMIT.** `roboracer_metrics` counts a
    collision when a `/ground_truth/scan` range cast from the CoG is at or under `collision_threshold`
    (0.01 m), and the supervisor's TRACK_LIMIT tests the CoG point with `vehicle_half_width`. At a
    heading error the car's corner reaches the wall first. Seen in the 2026-11-11 ACC-4040 amcl failure
    (PR #95, "Ready gate history"): the body hit the wall at 97.03 s with `collision_count` 0, minimum
    clearance 0.208 m and no TRACK_LIMIT; only the runner's frozen-pose stop (`scripts/frozen_pose.py`;
    the gym keeps the old state on a collision) caught it. A test asserting `Collision Count Should Be
    0` cannot see this failure. Read a frozen pose as a likely wall hit.

## AutoDRIVE

29. **The official devkit stalls on a headless sim, silently.** Its `Bridge` handler reads every key
    unguarded (`autodrive_bridge.py:309-375`). The first `-batchmode -nographics` message has no
    `V1 LIDAR Range Array` (every later one does; `V1 Front Camera Image` is present on all), the
    handler raises `KeyError`, sends no reply, and the lock-step exchange stops: topics exist, nothing
    publishes. Seen live in `autodrive-devkit`'s log. Anything that stands in for the devkit must
    reply to the first message too (the recorded stream, `ros_ws/src/roboracer_sim_autodrive/test/fixtures/`).

30. **The sim connects once and never reconnects, and speaks an older Socket.IO than its URL says.** A
    bridge started late or restarted gets nothing; restart the sim (`autodrive-sim` waits for the
    bridge port for this). Its URL asks for `EIO=4`, but it sends Engine.IO v3 pings and no namespace
    CONNECT packet. python-socketio 5.17 / python-engineio 4.14 accepts the socket and drops every
    event ("None is not connected to namespace /"): no error, no data. python-socketio 4.2.0 /
    python-engineio 3.13.0 (the devkit's pair; gevent 26.9.0 and gevent-websocket 0.10.1 on Python
    3.12) held 200 s, 2782 messages, no disconnect. `tools/autodrive_record.py` pins that set.

31. **The sim's message rate follows host load, and every lidar frame after the first has `inf`.** A
    recording on a busy host (load 20-30 on 16 cores) had a median period of 18.2 ms (~55 Hz), a
    10-90 % range of 11-55 ms (~18-89 Hz) and a longest gap of 145 ms, not a fixed 20 Hz: do not
    assert a rate band on a recorded stream. The first frame has no lidar at all. In every later
    frame `inf` (no return) is ~1.9 % of the ranges; they are not faults, `NaN` would be.
    The rate can also collapse with the host idle. On 2026-11-01, after a Docker/WSL restart, the
    headless sim gave 6.6-11.1 Hz (median gap 94-155 ms) to a bare Socket.IO counter with no ROS, at
    load 3.4, against 126-192 Hz healthy; the Unity main thread spent ~100 ms of CPU per frame. GPU,
    cgroup limits, memory, network and cpuset were ruled out; the laptop was on battery (not proven the
    cause). Every live run then latches STALE at start and looks like a stack fault. Before a live
    AutoDRIVE run, count frames for 15 s with nothing else attached; below ~120 Hz, fix the host (AC
    power, recreate the sim) before debugging the stack.

32. **Jazzy-Humble DDS discovery is slow, and a loaded host drops 100+ ms of messages anyway.** With
    the devkit's QoS (reliable, volatile, depth 1) a Jazzy publisher and a Humble subscriber needed 0
    to 2.8 s after both were up before the first delivery (up to 55 messages lost). Some of the 20
    probe runs took over 1 s; the per-run logs were not kept, so no fraction is claimed. The
    `sequence size exceeds remaining buffer` warning appears once or more. After the first delivery
    the probe's own 20 Hz publish timer held (that is the probe's rate, not the sim's) but gaps over
    100 ms occurred (max 1.4 s, ~3.6 per minute on a host at load ~30); a Jazzy-to-Jazzy control
    under the same load had ~3 per minute (max 0.59 s), so they are load, not the distro pair. The
    fix is waiting for the first delivery, never a longer timeout (gotcha 19).

33. **`/ws/setup.sh` sources `/ws/install/setup.bash`, not the worktree's.** In a `.scratch/<worktree>`
    a build or test after `source setup.sh` can run on the main checkout's overlay, another branch's
    code, with no error. `source /ws/.scratch/<worktree>/install/setup.bash` after it and check
    `ros2 pkg prefix <pkg>` points under the worktree. (`check.sh` sources its own `repo_root`.)

34. **Compose projects are shared across worktrees.** `docker/docker-compose.yaml` sets
    `name: gr-roboracer`, so a worktree's compose file addresses the same containers as the main
    checkout's. `docker compose ... up -d dev` or `--force-recreate dev` from a worktree remounts `dev`
    onto that worktree, because `..` in the compose file resolves there. `up` with no service name or a
    changed `dev` definition can recreate it too; `--remove-orphans` removes containers, it does not
    recreate them. `dev` is the shared container, mounted on the worktree as `/ws`. Always name the
    autodrive service and pass `--no-deps`; never `down`.

35. **Receive time is not the AutoDRIVE sim's time.** Encoder speed on the recorded 3.5-4.9 s straight
    (16 frame pairs, wheel radius 0.059) differs from `V1 Linear Velocity` x by a median 0.006 m/s (max
    0.007) when dt is the `V1 Lap Time` delta, and by 0.106 (max 0.305) when dt is the receive time of
    the frame, 0.069 (max 0.214) over windows of at least 0.5 s. Sim time over wall time, over sliding 3 s
    windows within each stretch where the lap time rises (296 windows), ran 0.90-1.04, and the frame period was ~80 ms there against an 18 ms median overall. Nothing
    errors: a wall-clock dt gives a plausible speed. `roboracer_sim_autodrive.sim_dt` is the lap-time delta;
    it is `None` whenever the lap clock does not rise (40 pairs in the fixture, all while the reset
    level was held; a drop at the lap line is presumed, not recorded). Lap time is not a race-time
    input. Which clock a front end feeds the throttle loop is open topic autodrive-clock-for-dt.

36. **AutoDRIVE's pose, velocity and steering are three different things.** `V1 Position` is the rear
    axle (the frame `roboracer_1`), `V1 Linear Velocity` is the body's (about the CoG, 0.155 m ahead)
    velocity in the car frame, and `V1 Steering` is the slewed actual angle, not the command. Measured
    on the identification recording: pose lateral speed 0.0003 m/s, vy/omega 0.160 m. A converter or
    speed loop that treats them as one point is wrong by lr and nothing errors. The same file also
    cannot measure a top speed on Porto (about 8 m of straight; highest steady 2.977 m/s), and its
    braking depends on speed (8.4 / 5.8 / 6.0 m/s^2 from 0.5 / 3 / 4.9 m/s): never read one number
    from `identified.yaml` as the car's.

37. **The AutoDRIVE server's `/ground_truth/scan` is lidar-relative; the gym's is CoG-relative.**
    `roboracer_metrics` reads `/ground_truth/scan` for `minimum_wall_clearance` and `collision_count` (#17).
    The gym casts that scan from `base_link`, so those metrics measure the vehicle's CoG. The AutoDRIVE
    server (`roboracer_sim_autodrive`) republishes the sim's own scan, cast from its lidar mount, so the
    same two metrics would measure from the lidar (about 0.27 m ahead of the rear axle) with no error
    and no flag. Never compare clearance or collision counts across the two simulators as one number.
    The two truth scans also carry different labels, each honest: the gym stamps `/ground_truth/scan`
    `base_link`, the AutoDRIVE server stamps it `lidar`. `roboracer_metrics` ignores the label, so the
    origin mismatch still goes unflagged.

38. **The Windows AutoDRIVE sim writes and parses numbers in the Windows culture.** Under pt-PT it
    sent `'V1 Throttle': '0,0000'` and stalled on our reply of `0.0`: the car never starts, nothing
    errors. `Set-Culture en-US` fixed it (measured 2026-10-30, `docs/agents/running-wsl.md`). Set it
    for the sitting and restore the saved culture after; `Set-Culture` is a persistent per-user
    setting. A stand-in server or client for the sim should fail loudly on a comma decimal in the
    first message.

39. **A tier-2 test that starts a node on global names leaks into other packages' tests.** colcon runs
    packages' tests in parallel on one domain, so a wall-clock `/ground_truth/odom` from one test
    silently poisons another package's subscriber (the AutoDRIVE server test made EVAL-2020 fail
    "0 not >= 25" in 2 of 5 runs, 0 of 5 without it). Symptom: a cross-package flake that never
    reproduces alone. Remedy: a `PREFIX` constant, `namespace=PREFIX` **and** a remap for every
    absolute name (a namespace alone does not move `/x`), as METRICS-1030 and `_server_launch.py` do.
    SIMAD-2100 is the guard to copy on the sending side; on the receiving side
    `roboracer_evaluation/test/graph_isolation.py` (EVAL-2030) is. The
    `roboracer_sim_adapter` conformance servers run under `/test_adapt_gym` (its `/clock` remapped too) and
    `/test_adapt_autodrive`; ADAPT-2170 (backend side) and ADAPT-1060 (test sources) guard them. Still
    open: the gym node's `count_publishers("/drive")` (`node.py:283`) ignores remaps, so under the
    prefix it counts the global `/drive`, and another package's `/drive` publisher can make it
    lockstep-wait at `time_scale` 5.0. No endpoint exists for a probe to see; fixing it is a
    production-node change.

40. **The devkit's `/tf` claims `lidar`.** The official bridge publishes `world -> roboracer_1 -> lidar` on the
    global `/tf` of its domain. A stack on that domain gets a second parent for `lidar`, and
    `base_link -> lidar` breaks with no error. Symptom: a scan that jumps in RViz, or a TF lookup that
    flips between parents. Remedy: the devkit runs on its own domain and front end B reads it through a
    second context; the launch refuses `autodrive_devkit_domain` equal to the stack's (BRINGUP-1690;
    SIMAD-2250 guards the isolation).

41. **The devkit latches every command, so a dead consumer leaves the car driving or resetting.** Its
    steering, throttle and reset topics hold their last value and are replied on every frame. If B dies
    after publishing a throttle or a reset True, the car keeps that command. B zeroes the latch on
    shutdown (SIMAD-2230, own SIGINT handling); a SIGKILL cannot (by design: it is uncatchable), so
    after one, publish zero yourself on the devkit domain D, for each of the three topics:
    `ros2 topic pub --once /autodrive/roboracer_1/throttle_command std_msgs/msg/Float32 '{data: 0.0}'`,
    the same with `steering_command`, and `ros2 topic pub --once /autodrive/reset_command std_msgs/msg/Bool
    '{data: false}'`, each under `ROS_DOMAIN_ID=D`.

42. **The official bridge's commands lag one frame.** A command published for frame n reaches the car at
    frame n+1 (measured 1 frame in SIM-3710; accepted up to 3). Recorded and measured, not compensated.

43. **A reference CSV's rounding changes IPOPT's iteration path, and nothing errors.** The same
    minimum-time optimum took 817 iterations from the in-memory reference and 1715 from the one read
    back from a CSV (1e-9 rounding), then 1518 with the 0.01 m width extra (which also moves the line:
    objective 32.5316 to 32.5664). Why the counts differ is still open (topic
    2026-10-25-mintime-iteration-count-817-vs-1715). A test that checks only the result never notices
    the count. Hence the chain always writes the
    reference and seeds from the file on disk, and any iteration bound (`MINTIME_MAX_ITER`) is
    measured in `gr-roboracer-dev`, the nightly's image, never copied from the fork's container.

45. **The `dev` container's wall clock steps back, and a node that stamps with it publishes backwards
    stamps.** Measured 2026-11-10 in `gr-roboracer-dev` under WSL2 over 120 s, `time.time()` against
    `time.monotonic()`: steps of -18.27, -18.77, -17.05 and -15.31 ms at t = 25.65, 55.65, 85.65 and
    115.66 s, exactly every 30.0 s, and wall minus monotonic -74 ms over the run. The cause is presumed to be
    the WSL2 host's time sync, and was not measured. The host and other containers share the kernel clock and
    are presumed to step with it, also not measured. Under `simulator:=autodrive` every node runs on wall time
    (ADR 0006), and the AutoDRIVE server stamped each frame with its clock at receipt. A 300 s run's
    `/ground_truth/track_relative_state` stepped back 10-20 ms 9 times, `roboracer_metrics` threw `elapsed_time
    must be monotonic` and died, no `ScenarioMetrics` was published, and the runner drove to its budget.
    Nothing else errored. The gym is immune: it stamps from `/clock`. The server now publishes
    `max(now, last + 1 µs)`, one stamp per frame for every topic, and reports the clamps on
    `/roboracer_sim/stamp_status` (`roboracer_sim: stamps`; SIMAD-1490 and SIMAD-2310). Never make a consumer
    tolerate backwards stamps: that would hide a real ordering bug on the gym. Any other node that stamps from
    the wall clock under AutoDRIVE has the same trap. **On a real car**, run a time sync that slews (chrony,
    with `makestep` limited to start-up), never one that steps the clock mid-run.
    The clock also steps **forward**. On 2026-11-12 the WSL VM clock ran slow and systemd-timesyncd
    stepped it forward ~92-122 ms every 30 s (offset +203 ms and growing). Under AutoDRIVE the server's
    stamps and the supervisor's staleness check both read wall time, so a forward step reads as an input
    gap with no real pause: SIM-3750 latched STALE_INPUT in the first seconds in 16 of 16 runs (gaps
    108-288 ms, load 1.8-6.1), on main, on the last commit that had passed, and in a throwaway container
    from dev's image. The clamp above covers backward steps only. Symptom: AutoDRIVE live cases red at
    start-up on a host that passed them days earlier. Check `timedatectl timesync-status` (or the offset
    in `journalctl -u systemd-timesyncd`); `wsl --shutdown` resets the VM clock.

46. **The by-radius "peaks" in the AutoDRIVE limits files are not grip limits, and one a_y is unproven in
    tight corners; nothing errors either way.** `limits_peak.yaml`'s 5.10 to 7.33 m/s^2 are values reached by
    windows that still followed their demand, or never settled. Check that a_y stops rising with demand
    before calling a value a limit (`docs/agents_knowledge/simulation.md`, "Grip on the AutoDRIVE car"). That
    does not show grip is the same at every radius: **no limit is known under 2 m**, and the front tyre has
    let go there (4 of 81 laps at the 6.0 target, Porto s 8-11). So one a_y (`tyres.yaml`'s
    `grip.sustained`, or a GGV's) is unproven in tight corners; say which radius when quoting a measured
    one. TUM min-time reads only ggv row 0 (`optimize.py:168`).

49. **A node that works on AutoDRIVE today may read a topic the league forbids at race time.** The 2026
    rules allow only `/autodrive/roboracer_1/{lidar, front_camera, imu, left_encoder, right_encoder,
    steering, throttle}` in and `steering_command`, `throttle_command` out. `ips`, `odom`, `/tf`,
    `reset_command`, `collision_count`, `lap_count`, `lap_time`, `best_lap_time` and `last_lap_time` are
    debug-only, and ground truth is forbidden. Nothing errors in development:
    `pose_source:=ground_truth`, `roboracer_sim_autodrive.sim_dt` (the `V1 Lap Time` delta) and
    `/roboracer_sim/autodrive_counters` all run. PR #88's 7.38 s Porto lap ran on ground truth, so it is a
    ceiling, never a race-legal time. Any lap time quoted against the league names its pose source; the
    full list is in `docs/agents_knowledge/competition.md`.

54. **The AutoDRIVE collision respawn is a kidnap.** The car jumps 0.36-1.43 m back and up to 67 deg
    with v = 0. `/odom` sees no jump and integrates the spinning wheels (0.8-2.0 m of odometry against
    0.24-0.31 m real in 0.3 s). Each respawn adds 1-2 m of pose error, and the car re-crashes about
    every 0.5 s. A lap with one collision is not evidence about the pose source after it (b6,
    2026-11-11).

## Track data

44. **A checkout or `.scratch` worktree has no track data until the submodule is initialised.** Run
    `git submodule update --init third_party/GR-roboracer-data` **on the host**: in `dev` git fails on a
    host worktree (#23). Do it again in every new worktree and after merging a main that bumped the pin.
    Without it, real-track scenarios raise at load naming the init command (SIMJAX-1600), where the
    gym's bundled Spielberg would otherwise have masked the gap silently (G1). analytic_circle and
    contract_test still run. ADR 0009. Run `python -m raceline` only after the init: its default
    `--out-dir` is inside the submodule folder, so a run before init fills the empty folder and init
    then fails with `clone ... failed`. Never push from the submodule checkout: its `origin` is HTTPS
    and the push prompts forever (#5); push the data repo from a normal clone (`~/gitroot/GR-roboracer-data`).

55. **A raceline record pins the bytes of its inputs and code, comments included, and a `--track` run
    writes where nothing reads.** Every committed `raceline.yaml` holds the sha256 of its vehicle file,
    map and track and the git blob of every `CODE_FILES` member (`raceline/raceline/__main__.py`), so a
    comment-only edit to `config/vehicles/f1tenth_*.yaml`, `vehicle.py` or `optimize.py` turns
    RACELINE-1395 red and needs a reviewed regeneration of every record (about 40 min-1 h of TUM under
    the lane, a data-repo PR and a re-pin). Never edit those files to green a run or for a typo alone;
    queue the edit for the next regeneration. The one exception is a re-pin (hashes rewritten in place)
    instead of a regeneration, for a pure rename or move. It needs three proofs, recorded in the data
    repo's README: the data diff touches only hash fields, the verdict dumps before and after are
    byte-identical, and the changed files change no value the loaders read (`load_vehicle`, the track
    loader). RACELINE-1395 afterwards only shows the verifier reproduces the recorded verdict, so it
    proves none of them. A byte change to optimizer code (`optimize.py`, `tum.py`, `tum_env/*`) is never
    covered: it regenerates. One owner exception (2026-12-20, issue 114): the live view changed those
    files without a regeneration, since RACELINE-1660 shows the line is byte-identical on the oval. The
    test does not compare `code:`, so it stays green on such an edit; SIM-5040 reports the drift. A second
    exception (issue 117, a provisional call of 2026-12-25 the owner has not confirmed): the planning
    limits and curvature window changed those files without a regeneration, on proof that all five
    records' solver input, the oval line and the Porto fast line are byte-identical. #104's `racing_*` to `roboracer_*` is the first case. Separately, `python -m raceline --track
    config/tracks/<t>.yaml` writes `tracks/<t>/` with the track file's lower-case stem, but the launch
    looks the line up by map name (`Spielberg`): on Spielberg `planner:=optimized_raceline` silently
    keeps the pinned line, on Porto it raises `no committed raceline`. Generate a line meant for the
    launch with `--map`.
60. **The extractor's clean-up erases thin walls and small infields; use `drawn` for a map made from a
    model.** The 5x5 close removed the last 0.35-0.40 m of two barrier tips and a 7.7 m^2 infield was
    filled, and lines passed 0.15 m from a real wall while the input clearance read 0.527 m
    (RACELINE-1810, 1850). `--walls drawn` on the sim-league maps, never on a survey.

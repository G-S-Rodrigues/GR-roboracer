# raceline

Offline raceline generation for GR-roboracer: a ROS-free uv project. Nothing in
`ros_ws/` imports it; its output is files (committed under `third_party/GR-roboracer-data/tracks/<Map>/racelines/`). It runs with `uv` in the `dev` container (ADR 0002 as
amended 2026-10-13, ADR 0003): `colcon build --base-paths ros_ws/src` never
scans it, and it needs no CUDA.

## How to run

```bash
docker exec gr-roboracer-dev bash -lc 'cd /ws && env -u PYTHONPATH uv run --project raceline --locked pytest raceline/tests'
```

`env -u PYTHONPATH` is required: `check.sh` and `setup.sh` source ROS, and
`PYTHONPATH` sits ahead of a venv's site-packages, so without it `rclpy` imports
silently (RACELINE-1020, repo-gotchas #24).

`raceline/bench/upstream_baseline.py` measures unmodified upstream map
extraction beside ours (below). The gate never runs it, pytest does not collect
it, and it needs the network.

Two projects live here:

- `raceline/` (Python 3.12, numpy 2): our code. `raceline.tum` is the seam.
- `raceline/tum_env/` (Python 3.8, numpy 1.18.1): ForzaETH's
  `global_racetrajectory_optimization`, run by `tum_env/run_tum.py` (minimum
  curvature) and `tum_env/run_tum_mintime.py` (minimum time) as subprocesses;
  the exchange is CSV files. The minimum-curvature code is unmodified; the
  pin is now the owner's fork
  (`G-S-Rodrigues/GR-roboracer-global_racetrajectory_optimization`) at full
  SHA `9f20ef71334dcf7740b985664e488a9bb355e88c` (was `9fee753`), whose minimum-curvature path
  is byte-identical to upstream's b1b38ec (proved in the fork, TUMFORK-4010).
  What the fork adds, all minimum-time only: a solve seeded from a
  minimum-curvature line and its speed (`seed_line`, `mu_init` 1e-3, so a cold
  start's stall on Spielberg is avoided), exact arc-length for the closure,
  a periodic speed interpolation so the last row does not jump back to the
  first, and a yaw-rate bound read from the ini's `omega_z_max` (pi/2 without
  it).

## The install decision (spike, 2026-10-13)

The owner's order: current versions, then an isolated env on the original pins,
then a fork. Measured on Spielberg (`mincurv_iqp`, `config/tracks/spielberg.yaml`):

1. **Current versions failed, unmodified.** Python 3.12, numpy 2.5.4, scipy
   1.18.1, casadi 3.8.1, tph 0.79 (quadprog 0.1.13 override, since tph pins the
   sdist-only 0.1.7). `tph.spline_approximation` dies with `ValueError: The
   user-provided objective function must return a scalar value`. scipy 1.13.1
   fails too (`Input vector should be 1-D`). Cause: numpy 2 / scipy strictness
   inside tph. No rule-1 line exists, so no comparison between the two
   environments could be made.
2. **The original pins run with two exceptions** (coordinator ruling
   2026-10-13, open topic part1-tum-install-pins). TUM's code is unmodified in
   both:
   - `trajectory-planning-helpers`: the owner's fork at **0.80+gr1**
     (`G-S-Rodrigues/GR-roboracer-trajectory_planning_helpers` @ `b443551`;
     upstream 0.80 plus an `iqp_handler` `callback`), not 0.76; 0.78 was the
     first release that fixed this: TUM's code at b1b38ec
     passes `spline_len` to `tph.iqp_handler`, which 0.76 and 0.77 reject
     (`TypeError ... unexpected keyword argument 'spline_len'`); its
     requirements.txt is out of step with its code.
   - `quadprog` **>=0.1.8** (locks to 0.1.12), not 0.1.7: 0.1.7 builds from
     sdist but fails to import (`undefined symbol _Z7qpgen2_...`).
   - Everything else is requirements.txt: numpy 1.18.1, scipy 1.3.3, casadi
     3.5.1, matplotlib 3.3.1, scikit-learn 0.23.1. Python 3.8 is the oldest
     interpreter uv offers and the newest those wheels exist for.
3. **Spielberg `mincurv_iqp`** in that env: lap time 30.15 s, 3392 points, path
   length 339.04 m, max |kappa| 0.653 rad/m, speed 4.29..15.0 m/s (v_max 15 from
   the ForzaETH ini), final IQP curvature error 0.0257 rad/m, wall time 447.8 s
   (old scipy is slow; hence the tests use a small oval).
4. **`mintime`** on Spielberg in that env (unseeded, upstream code), tried
   once: IPOPT did not converge in 25 min (still in its restoration phase, no
   result), killed by the 1500 s timeout. Part 8 made it work: on the fork,
   seeded from the minimum-curvature line, it converges (see "Racelines").
5. **RACELINE-1010** (60 m asymmetric oval, `mincurv_iqp`) takes about 5 s.
   Worst overshoot of the corridor bound between QP nodes: 0.0009 m.

**Re-locking `tum_env`.** After any change to `tum_env/pyproject.toml` (a new
fork SHA), regenerate the lock and commit it with the change:

```bash
docker exec gr-roboracer-dev bash -lc 'cd /ws && env -u PYTHONPATH uv lock --project raceline/tum_env'
```

`uv sync --locked` (what the tests use) fails if the lock is stale.

`trajectory_optimizer` creates its own `outputs/` directory, so no workaround
was needed. It writes into the venv's site-packages, so do not run two at once.

## Gym vehicle parameters

Read 2026-10-13 from `f1tenth_gym_jax/envs/utils.py:61-78` (class `Param`)
@1b4eb3f in the `dev` install.

- Part 3 (limits): mu 1.0489, a_max 9.51 m/s^2, v_max 20.0 m/s, s_max 0.4189 rad,
  sv_max 3.2 rad/s.
- Minimum time (`config/vehicles/tum_mintime/`): m 3.74 kg, I 0.04712, C_Sf 4.718, C_Sr 5.4562, h 0.074,
  lf 0.15875, lr 0.17145, width 0.31, length 0.58.
- lf + lr = 0.3302 against the default vehicle file's 0.33. Part 3 sets the
  gym-limits file to 0.3302; its header records the reference point (the gym's
  state is the centre of gravity). The loader is `raceline.vehicle`
  (`load_vehicle`), which reads the supervisor's and controller's keys and the
  GGV tables beside the file.

## Does the gym read `<map>_raceline.csv`?

Yes (`envs/track/track.py:194-208`): `;`-delimited, 7 columns
`[s, x, y, psi, kappa, vx, ax]`; without the file it falls back to the
centerline. **The first two raceline points also set the reset pose and racing
direction** (`f110_env.py:218-225`). Part 6 must know this.

## Map -> track (part 2)

`raceline.extract.extract_track(grid, resolution, origin, start_pose, direction)`
turns an occupancy grid (`load_map` reads a map_server YAML + PNG) into a
`raceline.track.Track`: centerline at 0.1 m, widths to each wall, curvature
computed from the path (never copied). It is a port of ForzaETH's map to
centerline code (`NOTICE.md`), plus a clean-up pre-pass the committed maps
needed: stray wall islands and corridor patches are filled, free space is
closed 5x5 before upstream's class-default 3x3 opening (its shipped config uses 9x9; `NOTICE.md`), skeleton spurs are pruned, and the
loop is the closed skeleton contour near `start_pose` that encloses the largest
area. `start_pose.yaw` is the gym/ROS yaw (0 = +x), not TUM's psi. Per the
spec, part 4's runner takes its input from `extract_track` on the map (with
`walls="observed"`); the
committed `config/tracks/` file stays the gym's world, except where a map has no
upstream centerline: `config/tracks/porto.yaml` is extracted from AutoDRIVE's
official Porto map (`third_party/GR-roboracer-data/tracks/Porto/NOTICE.md`; before D2 it was in `maps/Porto/`, which the file's own header still names) and committed unedited.

```python
from pathlib import Path
from raceline.extract import Pose2D, extract_track, load_map

grid = load_map(
    Path("third_party/GR-roboracer-data/tracks/Spielberg/Spielberg.yaml")
)
track = extract_track(
    grid, grid.resolution, grid.origin, Pose2D(0.0, 0.0, -2.879), "cw"
)
```

To write a track YAML from a map (how `porto.yaml` was made; exit 3 when the
extractor refuses):

```bash
env -u PYTHONPATH uv run --project raceline --locked python -m raceline.track_from_map \
  --map third_party/GR-roboracer-data/tracks/Porto/Porto.yaml --start-pose 0 0 3.14159 --direction cw \
  --walls observed --name Porto --out config/tracks/porto.yaml
```

**What it is judged against.** The committed `spielberg.yaml` centerline is
not ground truth for the extracted centerline: a medial axis cannot follow a
centerline through a hairpin tighter than half the corridor width (the
committed track has a 0.165 m radius at the top-left corner), so a first
measurement against it failed (lateral max 0.89 m, length 1.3 % short, owner
ruling 2026-10-13). RACELINE-1110 judges the extracted left and right bounds
against the gym PNG's own free-cell wall edges, and RACELINE-1120 judges the
survey's against the same edges. Measured (2026-10-13, 0.05 m cells; the gym column
is before part 2.1 redrew the PNG, see the note under the table):

| | gym PNG | survey |
|---|---|---|
| bound to own edge, max | 0.034 (left), 0.000 (right) | 0.129 (left), 0.114 (right) |
| edge to bound, max | 0.049 (left), 0.000 (right) | 0.114 (right); left: 98.0 % of edge points within 0.15 m |
| centerline / committed length (medial axis alone) | 0.9863 | 0.9882 |
| centerline / committed length (shipped, re-centred) | 0.9986 | 1.0017 |
| tolerance | 0.05 m | 0.15 m, 97 % coverage, <= 10 % of the bound on the frame |

After part 2.1 (2026-10-14, gym PNG redrawn in the ROS convention): gym bound to
own edge 0.036 (left) / 0.000 (right), edge to bound 0.049 / 0.000, length
0.9981; survey bound to edge 0.090 / 0.092 against the new edges, left
coverage 97.85 % within 0.15 m, length 1.0017.

Until part 2.3 the survey's free space leaked past the wall at the top-left
hairpin out to the map frame (up to 0.96 m beyond the true wall); see "Observed
walls" below, which fixes it and keeps the leaking behaviour as
`walls="non_free"`. The medial axis cuts hairpins whatever the
cell size, so the shipped centerline is re-centred after the bounds are known:
at a corner it is the outer bound moved inward by the half-width (the inner
wall is clipped, the outer one is intact), on straights the mean of both
bounds' offsets (RACELINE-1130; assumes a constant half-width). Lateral
distance to the committed centerline, medial axis alone -> shipped:

| | gym lap p95 | gym corner p95 | gym max | survey lap p95 | survey corner p95 | survey max |
|---|---|---|---|---|---|---|
| m | 0.272 -> 0.081 | 0.649 -> 0.082 | 1.025 -> 0.622 | 0.273 -> 0.053 | 0.649 -> 0.413 | 0.817 -> 0.705 |

"Corner" is the committed track's |kappa| >= 0.1 (about 500 of 3400 points).
The remaining max is the 0.165 m hairpin near (-75.4, 52.3); the survey's corner
p95 is its top-left leak. The length ceiling went 1.5 % -> 0.3 %.

**Observed walls (part 2.3).** `extract_track` and `track_bounds` take
`walls="observed"` (the default) or `"non_free"` (part 2's behaviour, byte for
byte, kept as the baseline: ADR 0005).

- *Why the survey leaked.* The survey did record the top-left outer wall (2
  occupied cells), but the map frame cuts a strip of 4-13 unknown cells off
  from the unknown outside. `_fill_patches` saw a small patch and filled it as
  corridor, wall included, so the image edge became the bound. `observed`
  pads the grid with 10 unknown cells before binarizing and crops after. Survey
  numbers, `non_free` -> `observed`: largest total width 3.158 -> 2.502 m (gym
  2.525); left edge to bound 0.987 -> 0.091; coverage 97.85 % -> 100 %; left
  bound on the frame 6.03 % -> 3.28 %; corner lateral p95 0.413 -> 0.063;
  bound points with no occupied cell within 0.15 m: 74 -> 0. The gym is unchanged.
- *Open walls.* A gap the lidar saw through leaves bound stretches with no
  occupied cell near them. `observed` finds them (`OBSERVED_TOL` 0.15 m),
  replaces each with a cubic Hermite curve between the observed walls at its
  ends (grown 0.3 m onto solid wall, tangents from the next 0.5 m) and extracts
  again. Bridged sides come out narrower than truth (down to 0.74 of it for a
  gap on both walls), never wider by more than 0.034. A Hermite curve lies inside
  the arc it replaces, which on an inner wall is a wider corridor: R_in 4 with a
  90 deg gap reads +0.074 and 120 deg +0.183. So a bridge is capped at an
  end-tangent turn of 70 deg and a chord of 4.0 m (`MAX_BRIDGE_TURN_DEG`,
  `MAX_BRIDGE_M`); past either the extractor raises `ValueError` naming
  "unobserved". The chord is the primary limit: the end tangents' error grows
  with the chord, and from 4.38 m a bridged side read up to +0.066 wider than
  truth (outer and inner gaps, at turns of only 42-67 deg). The measured turn includes the 0.3 m extensions (a nominal 20 deg gap
  reads 36 deg at R 4). A gap on a non-circular wall (straight to arc) is not
  swept; real maps are its check.
- *No ground truth.* `observed_mask(grid, pts)` says which points of a bound
  have an occupied cell near them. The False ones are bridged or on the frame;
  a large share, or one long run, means the map does not support a raceline
  (RACELINE-1170 pins the survey at 0). Repeating the extraction on two SLAM
  runs of one track, and counting contacts in simulation, wait for the
  AutoDRIVE map workflow.
- *The frame.* If the true wall lies beyond the map frame, the frame stays the
  bound under both selectors and the track errs narrow (left 0.815 against 1.0
  on a ring cropped at x = 5.8; cropped at 5.6, chord 4.73 m, it raises), never wide; `observed_mask` flags those
  points. Padding can also narrow a bound next to the frame, never widen one (a
  frame-touching 0.3 m unknown patch: right width min 0.937 -> 0.621).

**Against unmodified upstream (part 2.2).** The same metrics as RACELINE-1110
to 1130, run on ForzaETH's `extract_centerline` / `smooth_centerline` /
`extract_track_bounds` at `202450f` by `raceline/bench/upstream_baseline.py`
(2026-10-13; numpy 2.5, OpenCV 4.14, scikit-image 0.26 from `uv.lock`). Lateral
and length columns are the centerline vs the committed one; bound columns are
the bounds vs the gym PNG's own free-cell edges (survey: coverage within 0.15 m
instead of edge to bound). Re-run it, and refresh this table, whenever the
extractor changes. The "part 2" rows are `walls="non_free"` (the bench pins it).

| map | extractor | lap p95 | corner p95 | lateral max | length ratio | bound->edge max (L / R) | edge->bound max (gym) or coverage within 0.15 m (survey) (L / R) | bound on frame (L / R) | side share left (L / R) | s |
|---|---|---|---|---|---|---|---|---|---|---|
| gym | part 2 | 0.081 | 0.082 | 0.622 | 0.9986 | 0.034 / 0.000 | 0.049 / 0.000 | 0.000 / 0.000 | 1.000 / 0.000 | 0.63 |
| gym | upstream @202450f K=9 | 0.303 | 0.676 | 0.881 | 0.9873 | 0.100 / 0.494 | 0.100 / 0.126 | 0.000 / 0.000 | 1.000 / 0.000 | 0.32 |
| gym | upstream @202450f K=3 | 0.303 | 0.676 | 0.881 | 0.9873 | failed [1] | failed [1] | failed [1] | failed [1] | 0.33 |
| survey | part 2 | 0.053 | 0.413 | 0.705 | 1.0017 | 0.129 / 0.113 | 0.980 / 1.000 | 0.060 / 0.000 | 1.000 / 0.000 | 0.64 |
| survey | upstream @202450f K=9 | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | 0.20 |
| survey | upstream @202450f K=3 | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | failed [2] | 0.30 |

[1] upstream raised OSError: More than two track bounds detected! Check input

[2] upstream raised ValueError: Only invalid closed contour line lengths

Reading it:

- `cent_length` is the committed Spielberg centerline length, which **favours
  upstream**: it gets the true lap length, part 2 gets only `start_pose`.
- Upstream is run twice: `K=9`, the opening kernel its shipped stack config sets
  (`global_planner_params.yaml:8`), and `K=3`, the class default that part 2
  ported. Part 2 opens 3x3.
- Upstream's bounds are in its cell-corner convention (`px * res + origin`), so
  up to half a cell (0.025 m per axis) of its bound error is that convention.
- Upstream raised where a cell reads `failed`. On the gym map with `K=3` it
  still produced a centerline (those columns are filled) but its bounds step
  raised `OSError` ("More than two track bounds detected"). On the survey it produced nothing:
  upstream does not produce a track from the survey, `K=9` or `K=3`.
- Not compared: width medians (upstream's `dist_to_bounds` needs TUM's LGPL
  `interp_track`), the start-pose and heading checks (upstream orients its
  centerline later), curvature (upstream computes none in these functions).
- Part 2's rows reproduce the tables above to 3 decimals, except the survey
  right bound's 0.1135 m (printed 0.113; the table above rounds it 0.114).
- Stand-ins: `ament_index_python`, `matplotlib`, `trajectory_planning_helpers`,
  `global_racetrajectory_optimization`, `geometry_msgs`, `f110_msgs`,
  `visualization_msgs`; each raises if upstream calls it. The only argument
  preparation is the skeleton cast from bool to uint8 0/255. Upstream's source
  is fetched at the pinned SHA and its sha256 checked; nothing is edited.

**Finer cells (scratch study, owner ask).** The gym PNG regenerated at finer
resolution with `sim/track_importer.py` (not committed):

Measured before part 2.1 (2026-10-14) fixed the importer's convention; the shift column is historical.

| cell | bound to own edge, max (left) | time | length ratio | shift of the PNG vs the committed walls |
|---|---|---|---|---|
| 0.05 m | 0.050 | 0.36 s | 0.9863 | (-0.02, +0.05) m |
| 0.025 m | 0.021 | 1.8 s | 0.9859 | (-0.01, +0.03) m |
| 0.0125 m | 0.010 | 11 s | 0.9858 | (+0.00, +0.015) m |

Errors scale with the cell; the length shortfall does not. The PNG's offset from
the committed walls was `sim/track_importer.py`'s pixel convention, fixed by
part 2.1 (SIM-1030): the importer now fills cells by their ROS-convention
centres, so the gym collides with the committed walls to within a cell. Part 4's
verifier gives the ground-truth walls `EXTRACTION_ALLOWANCE` (0.15 m) less
clearance than the walls the optimizer saw (see "Racelines").

Cost: `extract_track` takes ~0.4 s per Spielberg map at 0.05 m. The three new
dependencies add ~116 MB of wheels to a cold `uv sync` (331 MB installed).

**Drawn walls (`walls="drawn"`, `--walls drawn`).** For a map made from a track model, never for a
survey. Every non-free cell is a wall as it is drawn (no filling, closing, opening or bridging) and the
centerline is re-centred with a local half-width. The other two modes' clean-up erases thin barrier tips
and small infields, which these maps have.

**Sim-league maps.** `tools/import_league_racetrack.py MODEL.fbx --name NAME --out DIR` turns an ASCII
FBX track model of AutoDRIVE-RoboRacer-Racetracks into a map_server map at 0.05 m per cell; its docstring
holds the pinned upstream commit, each model's sha256, the start poses and the run command. Four are in
`third_party/GR-roboracer-data/tracks/SRL_*/`, with centerlines `config/tracks/srl_*.yaml`.

## Racelines (part 4)

`python -m raceline` optimizes a line, verifies it and writes
`third_party/GR-roboracer-data/tracks/<Map>/racelines/<optimizer>/<limit set>/{raceline.csv,raceline.yaml,limits.md}`. `--limit-set NAME` is required: it names the folder (`<sim>-<source>-<caps>-<grip>[-<qualifier>]-v<N>`, the grammar in the data repo's README) and is recorded as `limit_set:` beside `vehicle_version:`. `limits.md` is the set's limits table (rendered from the record and the vehicle tables between its `limits:begin`/`limits:end` markers) above a hand-written `## Provenance`. `--out-dir` names the tracks root (default `third_party/GR-roboracer-data/tracks`, and then it is left out of the recorded `command:`); a record goes to `<out-dir>/<Map>/racelines/<optimizer>/<limit set>/`, `<Map>` being the `--map` file's stem with its case kept. `--track` writes `tracks/<stem>/` with the lower-case track-file stem, which the launch's lookup (it reads the map name) never finds, so generate a line for the launch with `--map`. Spielberg,
both vehicles (run from the repo root in `dev`, TUM one process at a time; each
run is ~13 min, two TUM passes):

```bash
for v in f1tenth_default:gym-nominal-std-const-v1 f1tenth_gym_limits:gym-model-std-const-v1; do
  env -u PYTHONPATH uv run --project raceline --locked python -m raceline \
    --map third_party/GR-roboracer-data/tracks/Spielberg/maps/slam_toolbox/res_0050/Spielberg.yaml --walls observed \
    --start-pose 0 0 -2.879 --direction cw \
    --ground-truth-track config/tracks/spielberg.yaml \
    --ground-truth-map third_party/GR-roboracer-data/tracks/Spielberg/Spielberg.yaml \
    --vehicle config/vehicles/${v%%:*}.yaml --limit-set ${v##*:} --optimizer tum_mincurv_iqp --timeout 1800 || exit 1
done
```

- *Format.* The CSV is the gym's `<map>_raceline.csv` shape: `;`-delimited, no
  header, `s;x;y;psi;kappa;v;a`, psi in ROS yaw (TUM's is 0 = north; the writer
  adds pi/2), no repeated closing point. The yaml records the command, the
  sha256 of every input, the code blob SHAs, the TUM pin, the parameters and the
  verdict; there are no timestamps, so a regeneration diffs clean.
- *Reference point.* The line is a CoG path (`base_link`); nothing converts it.
  `vehicle.kappa_max` (tan(delta)/L) is exact at the rear axle; the CoG form is
  ~2.5 % tighter, and the measured maximum (0.50) leaves ~60 % headroom.
- *Two passes.* Pass 1 is `mincurv_iqp` on the extracted track; its line becomes
  the centerline of pass 2, widths measured to the same walls. This follows the
  spec; ForzaETH's shipped global line is one pass (`--passes 1`).
- *Margin.* `--margin` (default 0.30 m per side for `tum_mincurv_iqp`, 0.40 m
  for `tum_mintime`): the survey extraction
  allowance 0.15 plus 0.15 for Pure Pursuit's tracking error. TUM gets
  `safety_width = 2 (half_width + margin)`. Part 6's lap rules the value.
- *What the verifier checks* (TUM's own `check_traj` only prints warnings):
  closure, direction, psi, kappa against `kappa_max`, v^2 |kappa| against the
  GGV a_y, a_x against the GGV and the engine table, and signed clearance to two
  wall sets. **Input walls** (the extracted bounds the optimizer saw):
  `half_width + margin - INPUT_BOUND_TOL`, 0.025 m. Measured on Spielberg: the
  line is 0.4330 m (gym-limits, target 0.455) and 0.4288 m (default, target
  0.45) from the survey bound at idx 290, a 0.022 / 0.021 m shortfall (TUM's
  overshoot between nodes plus the bound's stair-step; the 60 m oval measured
  0.0009 m). **Ground-truth walls** (`--ground-truth-track`): `half_width +
  margin - 0.15 - 0.02` = 0.285 m (gym-limits).
- *The clean ground-truth polygon.* The committed inner offset wall `xy - w n`
  folds over itself at Spielberg idx 275-282 (gotcha 28), which gives a false
  clearance. `verify.track_walls` cuts the fold (a loop that fits in a disc
  narrower than the corridor); a loop that could hold the corridor raises.
- *The sharp tip (owner ruling E9 = c).* The cut leaves a point where the two
  offset legs cross, at (-74.878, 52.090), reach 0.326 m. For line points whose
  nearest wall point is within that reach, the 0.285 rule is judged against the
  `--ground-truth-map` occupied cells, measured to the cell edge, where the
  polygon's mathematical tip is a point the real wall does not reach. Beyond the
  reach the clean polygon governs, the input rule is never relieved, and a
  point past the polygon still fails. Spielberg, gym-limits: polygon minimum
  0.2856, cells minimum 0.3233, judged 0.3233; default: 0.2819, 0.3196, 0.3196.
- *Exit codes.* 0 written; 2 the verifier rejected the line (nothing written);
  3 the extractor refused the input, e.g. an "unobserved" gap wider than 4 m
  (nothing written, TUM never run). `_unobserved` clearances and
  `unobserved_share` report wall points the map does not show; they are not
  failures.
- *Spielberg results.* Gym-limits: input minimum 0.4330, lap 29.60 s, length
  338.68 m, max |kappa| 0.4997. Default (3 m/s): input minimum 0.4288, lap
  112.89 s, length 338.66 m, max |kappa| 0.5017. Step 1 (fresh TUM, gym-limits
  inputs): kappa sign matches the geometry, psi offset pi/2 to 0.0005 rad,
  |ds - |dxy|| <= 7e-5 m, a_y and a_x at the GGV limit exactly.
- *Minimum time (`--optimizer tum_mintime`).* One command, end to end: the
  track is extracted, the minimum-curvature reference is made at the min-time
  margin (two passes), written to disk and read back, then one seeded
  minimum-time solve runs on the fork. It writes `raceline.{csv,yaml}` and
  the reference it was seeded from, `reference.csv`, in the set's folder.
  `--passes` must be 1 for it. `--reference LINE.csv` skips the reference
  stages and seeds from that line (SIM-5060 uses it with the committed
  reference); `--margin` and `--passes` default per optimizer. Vehicle
  dynamics and tyre sets come from `config/vehicles/<vehicle>/tum_mintime.yaml`
  and the tyre files beside it (set `gym_fit` by default; the keys are listed,
  values-free and commented, in `config/vehicles/tum_mintime/reference.yaml`).
  A new vehicle needs `config/vehicles/<stem>.yaml` and its own directory
  `config/vehicles/<stem>/` holding `tum_mintime.yaml` (`load_vehicle` reads
  the tables from the yaml path minus `.yaml`).
  `autodrive_roboracer` has one, derived from AutoDRIVE's source, identification
  and simulator code (each value's provenance is in
  `config/vehicles/tum_mintime/reference.yaml`), and a tyre set,
  `tum_mintime_tyres_gym_fit.yaml`: a stand-in copied from the F1TENTH gym fit,
  not identified from AutoDRIVE (its provenance and AutoDRIVE's WheelCollider
  friction curves are in `reference.yaml`), so `--optimizer tum_mintime` runs
  on it; no minimum-time line is committed for it. `autodrive_roboracer_fast` (higher caps, its own tables) has one for Porto, and the uncapped car has six (below). Its min-curv ini
  records mass 3.47 and length 0.50 (inert there, as the comment above
  `tum_ini` says).
  The solver's outcome is the yaml's top-level `solver:` (status, iterations,
  wall time), outside the inputs a regeneration must reproduce. The solve is
  bounded at 3036 iterations and 1200 s. A width extra of 0.01 m per side is
  added to the corridor so the line passes the verifier's input-wall check.
  `--reprofile-speed` (opt-in) re-profiles the speed on the exported path to
  0.995 x the GGV a_y and 0.995 x the GGV / machines a_x (geometry unchanged).
  The exported path is more curved than the solver's own states (Porto cw, fast
  car, margin 0.40: kappa -0.663 against the model's -0.357 at s 26.5 m), so the
  solver's speed on it reached 1.052 x the GGV a_y and the verifier rejected it;
  the cause is the solver's 2 m curvature window (below). The flag is recorded in `command`
  and `parameters.speed_reprofile`. The Porto fast line uses it; the Spielberg
  lines do not.
  `--share-grip DRAG` (opt-in, with `--reprofile-speed` only) also makes
  braking or accelerating share the grip with cornering: at the start of every
  step `hypot(v^2 |kappa|, a + DRAG v)` is at most 0.995 x the GGV a_y. `DRAG`
  is the car's linear drag in 1/s (0 for none; `linear_drag` in the car's
  `source.yaml`), finite and at least 0; it has no default. It only lowers
  speeds. Recorded as `parameters.speed_reprofile.shared_grip.linear_drag` and
  in `command`; without it the record is as before. stderr gets a `grip shared`
  line with the tyre demand before and after, computed with the typed `DRAG`,
  so it does not show a mistyped one.
  `--reprofile-speed` also works with `tum_mincurv_iqp`. There it repairs a speed jump at
  the lap closure: tph 0.78's closed speed solver keeps the copy of its
  backward (braking) pass that never braked for the start, so a line whose end
  is faster than its start jumps between the last and first point. Seen on the
  hand-made MOLA Porto map with `autodrive_roboracer_fast`: 3.95 -> 3.52 m/s
  over 0.1 m, a_x 3.99 x the limit, rejected; re-profiled, it passes with the
  lap estimate 6.959 -> 6.964 s. The base car hides it (3.0 m/s at both ends).
  Porto, clockwise, `autodrive_roboracer_fast`, margin 0.40, `--reprofile-speed`:
  143 iterations, 1.6 s of solve, TUM's lap estimate 7.303 s re-profiled to
  7.306 s (the line's `command` is the exact invocation).
  Spielberg: default vehicle 170 iterations, 42 s of solve, ~16 min for the
  command, TUM's lap estimate 111.88 s (measured in the sim: 112.12 s, SIM-3120);
  gym-limits 1518 iterations, 328 s of solve, ~20 min, estimate 32.37 s.
- *Curvature window (`--curvature-window M`, `tum_mintime` only).* The solver's
  curvature preview and review, 2 m by default, recorded as
  `parameters.curvature_window` when given. At 2 m the solver sees a smoothed
  corner (0.72 1/m where the exported line has 1.08, in the 2026-12-25 spike)
  and plans too fast there.
- *Planning limits (`config/vehicles/<stem>/planning.yaml`, optional).*
  `maximum_speed` (both speed clamps must be at or above it) and
  `maximum_yaw_rate`, the solver's `omega_z_max`. Without the file a line is
  planned to the supervisor's `maximum_speed` and a pi/2 rad/s yaw rate. With it
  the record also carries `planning_sha256` and `report`, and the CLI prints the
  report: lap estimate, the share of solver nodes at each limit (grip, drive,
  braking, steering, speed cap, yaw rate) and the line's combined grip
  (`hypot(a_x, a_y)` over the a_y limit). It is reported, never judged: the
  verifier checks a_x and a_y separately. `--share-grip` (above) limits it when
  the speeds are re-profiled, with the drag taken out of `a_x`; this report
  leaves the drag in, so it can still read over 1.
- *Margin auto, repair, no line.* `--margin auto` takes the largest margin from 0.40 m down in 0.05 m
  steps that the narrowest corridor has room for, then steps down again while the line is rejected, to
  0.20 m; the record and `command` hold the number used. `--repair` (`tum_mintime` with `--map` and
  `--walls drawn` only) smooths a rejected line to the turning circle within a narrow band and verifies it
  again. Exit code 4 means the run ended with no verdict on a line (any solver end that does not say
  "there is no line"): nothing is written, so look at stderr.
- *The uncapped AutoDRIVE car* (`autodrive_roboracer_uncapped.yaml` and `_uncapped_window050.yaml`, equal
  but for the version) has six minimum-time lines, all planned at a_y 7.2 m/s^2 with `--reprofile-speed
  --share-grip 0.273` (provisional grip): Porto with both curvature windows, and the four sim-league tracks
  with 0.5 m, the owner's window for them (2026-12-26). Limit sets `autodrive-identified-full-const-window<050|200>cm-v2`. Margin is
  0.40 m on Porto and `auto` with `--repair` on the league tracks. The tyre demand,
  `hypot(a_y, a_x + 0.273 v)`, peaks at 7.164 m/s^2 at the start of a step (up to 7.53 at its far end).

  | Track | Window | Lap estimate | Margin | Repaired | Smallest radius | Share below 1.3 m | Driven |
  |---|---|---|---|---|---|---|---|
  | Porto | 0.5 m | 7.036 s | 0.40 m | no | 0.96 m | 7.1 % | 7.068 s, 27 flying laps, no slide |
  | Porto | 2 m | 6.925 s | 0.40 m | no | 0.86 m | 9.1 % | 6.962 s without a slide, 27 flying laps, 2 slides (one wall hit) |
  | SRL_2025_CDC_TF | 0.5 m | 9.263 s | 0.35 m | yes | 0.57 m | 6.6 % | no |
  | SRL_2025_ICRA | 0.5 m | 12.017 s | 0.35 m | yes | 0.72 m | 4.7 % | no |
  | SRL_2026_ICRA | 0.5 m | 11.679 s | 0.40 m | no | 0.68 m | 8.0 % | no |
  | SRL_2026_IROS | 0.5 m | 10.545 s | 0.40 m | yes | 0.57 m | 10.1 % | no, held out of controller runs |

  Nothing near 7.2 m/s^2 has been shown below 1.3 m radius; each line's `limits.md` states its share.
  Porto was driven on the AutoDRIVE simulator with Pure Pursuit and ground-truth pose. Over two sets of valid drives the 2 m line slid in 8 of 52 passes of the corner at s 8-11 (2 of 36, then 6 of 16) and the 0.5 m line in none of 48. All 8 slides followed late or slow simulator frames: 5 of 5 passes with a mean frame gap over 30 ms, 3 of 10 with only a single gap over 45 ms, none of 37 with neither. The 0.5 m line met a gap over 45 ms in 14 passes but a mean over 30 ms in only one, so the drives do not show that it slides less under the same frames. The lap times and the table's Driven column are the first set's (9 drives, 27 flying laps per line). The solver brakes
  at 5.29 m/s^2; drive and brake above 4.92 m/s are extrapolated.
- *Plots.* The CLI writes diagnostic plots (overview, curvature, usage,
  clearance and speed, and what binds each node: wall bound, tyre or speed
  cap) on success and when the verifier rejects, to `log/raceline/<track>/
  <optimizer>/<limit set>/` (`--plots DIR`, `--no-plots`), never under
  `third_party/GR-roboracer-data/tracks/<Map>/racelines/`. `python -m raceline.diagnose LINE.csv --vehicle
  config/vehicles/<v>.yaml (--track T.yaml | --map M.yaml ...)` plots a
  committed line.
- *Pictures of a line (`raceline.draw`).* `raceline.diagnose` answers "is this line feasible, and
  what binds it"; `raceline.draw` shows what the lap looks like. One line (its folder or its
  `raceline.csv`) gives one PNG with four panels: planned speed on the map, slowing down and speeding
  up on the map, speed along the lap, tyre grip along the lap. The map, vehicle and drag are the ones
  the line's `raceline.yaml` names; the closest wall is `limits.md`'s "Closest approach", from the
  car's centre line. Several lines of one track are drawn together, and `--driven [N=]CSV` (rows of
  `time,x,y`; `N` is the line the car followed) adds driven positions on an enlarged corner.

  ```bash
  docker exec gr-roboracer-dev bash -lc 'cd /ws && env -u PYTHONPATH uv run --project raceline \
    --locked python -m raceline.draw third_party/GR-roboracer-data/tracks/<Map>/racelines/<optimizer>/<limit set> \
    --out .scratch-out/<Map>.png'
  ```

  Without `--out` the PNG goes to `log/raceline/<track>/draw/`, which in the container is a volume
  the host does not see. `--title`, `--label` and `--zoom-at` are in `--help`.
- *Live view (`--live-view PATH`).* Appends every optimizer iteration to a JSONL file, copied to
  `live_view.jsonl` beside the plots once the verifier has ruled (a solver failure leaves it only at
  PATH; `--no-plots` skips the copy). It does not change the line (RACELINE-1660: the CSVs are
  byte-identical with and without it) and is left out of the recorded `command:`.
  `ros2 launch roboracer_bringup raceline.launch.py live_view:=true` shows it while it runs, and
  `replay:=PATH` afterwards. Schema v1: the first line is the manifest (`record_type`,
  `schema_version`, `writer`); every other line has `stage`, `kind` and `t_wall`. Stages are
  `mincurv_pass<k>` for a minimum-curvature run, and `mintime_seed` then `mintime` for a minimum-time
  one. NaN and inf are `null`, a field that does not apply is absent, and the number of points in `xy`
  may change from one iteration to the next.

  | `kind` | Holds |
  |---|---|
  | `stage_start` | `passes` |
  | `bounds` | `left`, `right` (the walls) and `corridor_left`, `corridor_right` (where the line may go) |
  | `reference` | the line the stage starts from: `xy`, `w_left`, `w_right` |
  | `iter` | `iter`, `xy`, `dt_iter`; minimum curvature adds `kappa`, `curv_error_max`; minimum time adds `v`, `objective`, `lap_time`, `max_violation` |
  | `pass_end` | `pass`, the number of the pass that ended (1 for minimum time) |
  | `stage_end` | `verdict`: `done`, or for minimum time the solver's status, with `iterations`; not the verifier's verdict |
  | `stopped` | the solver failed: `reason`, and for minimum time `status` and `iterations` |
- *Regeneration.* RACELINE-1395 turns red when the survey, the gym PNG, the
  vehicle or the tables change. The fix is a reviewed regeneration (gotcha 14),
  never a hash edit.
- *Nightly regeneration.* SIM-5040 re-runs every committed minimum-curvature
  line's recorded `command:` each night. SIM-5060 does the same for the
  minimum-time lines, from their committed reference, but only on a night the
  optimizer code changed (the fork pin or `MINTIME_CODE_FILES`); otherwise it
  records that it did not run. Both compare the inputs exactly, except the TUM
  pins, and the line within a measured tolerance (nearest point, position and
  speed); `tum:` differences, `verdict` deltas and `code:` drift are reported,
  not asserted.

## Licences

TUM `global_racetrajectory_optimization` and `trajectory_planning_helpers` are
LGPL-3.0, installed and not vendored. The fixture inputs are ForzaETH MIT; see
`NOTICE.md`.

# GR-roboracer

An autonomous racing stack for F1TENTH / RoboRacer on ROS 2 Jazzy, plus a headless JAX simulator.

@docs/agents/repo-gotchas.md

## The rule

**`./scripts/check.sh --ready` must pass once at the end of an implementation (and again after a
failure), and CI must be green on the PR head, before any change is described as done.** CI means the `CI` workflow; a check whose name contains `(non-blocking)` (the Benchmark workflow) is never waited on and never stops a merge (ADR 0008 section 5). In a `GR-manage` run a part
merges on its ready gate without waiting for CI: the coordinator reads CI after the merge, and a red one
becomes a fix part. The part is done once its CI is green, or its fix part's is. Not "the tests
I touched" — the gate. It runs in the `dev` container:

```bash
docker exec gr-roboracer-dev bash -lc 'cd /ws && scripts/heavy_lane.sh -- ./scripts/check.sh --ready'
```

`--ready` is `--fast`'s scoped tiers 0–2, the seeded lap, and the tier-3/4 tests that
`config/reference_stack.yaml` selects for the implementations the branch touched; whatever the map
cannot place runs the whole tree (ADR 0007). `--full` is no longer in the development loop: the nightly
runs it, and ADR 0007 says why. `--fast` (tiers 0–1, the pre-commit hook) and `--ci` (the PR job: adds
tier 2 and one seeded lap) are faster loops. A gate nobody runs is worse than no gate (ADR 0005, ADR
0007). A docs-only PR is the one exception: the `gr-roboracer-docs` skill says what
that means and what it runs instead.

**Nor is a change done while a user-facing doc it made untrue is unfixed.** The docs change in the
same PR as the code; the `gr-roboracer-docs` skill says which pages and when a video is due.

**Tests decide whether it works; how well it works is reported.** A tier-3, -4 or -5 test fails only on
a gate: it builds, the lap completes, 0 collisions, no supervisor latch, the instrument recorded data,
two runs or pipelines of the same code agree, or one loose catastrophic bound per quality metric
(localization RMSE 5 m, availability 0.90; the table is in ADR 0008). ATE, availability, lap time,
clearance and map accuracy are printed and written to `log/reports/`, never asserted against a measured
number. Do not add a pass/fail quality bound: a comparison belongs in a benchmark. Benchmarks never
block. They run on demand, or as a non-required CI job on a PR that adds an implementation, never
nightly.

**A red nightly does not block development.** The nightly is watched, not waited on: a PR merges on
its ready gate and green PR CI (in a `GR-manage` run, on its ready gate alone), never on a nightly run, and a red nightly halts no branch in flight. A
nightly is red only on a gate. A quality regression ("amcl got worse") is a trend in its reports, which
is read, not fixed in the next plan. The fix for a red nightly is carried into the next plan written, as
one of its steps or as a fix part at the head of the queue. A fix part for a broken or flaky gate may be
light: a short plan, review, fix, gate, PR. It is still reviewed.

## Algorithms are added, never replaced

This is a research stack. When a better method lands, **the one it beat stays** — deleting it
destroys the baseline the next comparison needs. Improvement work on an existing algorithm is
welcome; substitution is not. Selecting between implementations is a launch argument with a default,
never a code deletion.

The rule that keeps this affordable: **every implementation is verified once, against ground truth,
inside the reference stack current when it lands.** It passes the gates there, and its quality numbers
are reported, not bounded. It is never verified against every peer, and never against its predecessors.
Combinations are not tested. Test count grows linearly with implementations, not quadratically.
ADR 0005 has the reasoning and what it gives up. The reference stack is named in
`config/reference_stack.yaml` and composed by `roboracer_bringup/launch/roboracer-qualifying.launch.py`
(BRINGUP-1030 fails if they disagree). Changing what it names is a reviewed decision. An implementation
may land **experimental** first: selectable and benchmarked, gated by tiers 0-2, never a default
(`status: experimental` in the map). It is promoted to verified by a reviewed PR that adds its tier-3
test (ADR 0008).

## Built for the real car

Today's track is a known simulator map; next is the competition's unseen map, then our own car.
Design every implementation for that last case: a map built by SLAM with no ground-truth centerline,
walls that may be open in places, a track that may pass over itself, and walls that move — a car hits
a barrier and whoever resets it does not put it back exactly where it was, so the map is a snapshot
the track drifts from. Each spec states how its feature will be validated without ground truth; that
validation is built once a mapped-map workflow exists (AutoDRIVE), not before.

## Where you are

Everything runs in containers. `docker compose -f docker/docker-compose.yaml up -d dev` starts the
long-lived `dev` container; `test -f /.dockerenv` tells you whether you are inside one. ROS nodes,
`colcon`, lint and every test tier run in `dev`. The headless GPU simulator runs in `fast-sim`, which
has no ROS in it at all — that split is deliberate and load-bearing (ADR 0002, ADR 0003). GPU ROS
nodes run in `gpu` (`dev` + CUDA), on the owner's machine only.

## Read before you do

| Before... | Read |
|---|---|
| a grill, spec or plan, or a feature's close-out harvest | `docs/agents_knowledge/README.md`, then each concern file it names for the work |
| writing or moving any test | `docs/agents/testing.md` |
| touching `docker/`, or adding a dependency to an image | `docs/adr/0002-development-environment.md` |
| changing anything under `sim/`, or "unifying" it with `ros_ws/` | `docs/adr/0003-sim-outside-ros-workspace.md` |
| adding a `.robot` suite | `docs/adr/0004-robot-framework-at-tiers-3-4.md` |
| touching the gym action mapping | `docs/adr/0001-simulator-action-contract.md` |
| working in any `ros_ws/src/<package>/` | that package's own `CLAUDE.md` |
| adding a second implementation of anything, or wondering whether to delete the old one | `docs/adr/0005-algorithms-are-added-not-replaced.md` |
| adding or changing an assert in a tier-3/4/5 test, a catastrophic bound, a benchmark, or an experimental implementation | `docs/adr/0008-gates-decide-quality-is-reported.md` |
| touching message stamps, timers, `use_sim_time`, or anything that reads the clock | `docs/adr/0006-simulated-time-is-the-time-base.md` |
| changing `check.sh --ready`'s selection, or a `paths` / `verified_by` in `config/reference_stack.yaml` | `docs/adr/0007-ready-is-a-scoped-local-run.md` |
| changing anything a user can see or run (a launch argument, an implementation, a command, a capability status, a result) | the `gr-roboracer-docs` skill (`.claude/skills/gr-roboracer-docs/`) |
| adding or changing a map or raceline | `docs/adr/0009-track-data-lives-in-gr-roboracer-data.md`, `third_party/NOTICE.md` and the data repo's README |
| launching, connecting or recording the AutoDRIVE simulator | `docs/agents/autodrive.md` |
| regenerating `tests/golden/baseline.json` | `docs/agents/repo-gotchas.md` #14 — it is a reviewed diff, never a way to green a run |

## Git

Work goes on a branch off `main` and lands by PR. PRs land as merge commits
(`gh pr merge --merge`). The one standing exception, authorized by the owner: **the
`1-stack-bootstrap` work may push directly to `main`**, because it is what created the default
branch. That authorization does not extend past it.

Host setup and the first run are in `docs/setup.md` and `docs/quick-start.md`, driving a scenario by
hand is in `docs/running.md`, and the WSL2 quirks (WSLg display, Windows shell) are in
`docs/agents/running-wsl.md`.

## Conventions

- **C++:** Google style, `IndentWidth: 4`, `ColumnLimit: 80`, clang-tidy
  `readability-identifier-naming`. Carried over from the Evo repos so both codebases match.
- **Python:** `ruff`, 80 columns, double quotes.
- **Per-package `CLAUDE.md` is capped at ~20 lines.** Purpose, public contract, language and why, the
  test command, the one trap. Boilerplate there is worse than nothing: it gets loaded into every
  session in that directory and then ignored, which teaches the reader to ignore all of them.

## Repository layout

```
ros_ws/src/     ROS 2 packages. Each is a thin shell over a ROS-free core.
sim/            Headless GPU rollout + golden generation. uv project, no ROS. (ADR 0003)
config/         Tracks, scenarios, and one versioned vehicle parameter file.
tests/          Tier 3 (pytest), tier 4 (Robot Framework), shared keywords, golden baseline.
raceline/       Offline raceline generation (TUM optimizer). uv project, no ROS, runs in dev.
scripts/        check.sh (the gate), run_scenario.py, compare_metrics.py.
docker/         Multi-stage image: base → underlay → dev (→ gpu) / fast-sim / runtime.
third_party/    Referenced upstream sources and the track data (GR-roboracer-data), git submodules; NOTICE.md says what and why.
docs/           ADRs, agent-facing notes (agents/), what the repo has learned (agents_knowledge/), research.
.scratch/       Worktrees, each named after its branch. Gitignored; `git clean -e .scratch`.
```

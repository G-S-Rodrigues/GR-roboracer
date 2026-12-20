# Setup

Secondary setup and troubleshooting. The first run itself is in [Quick Start](quick-start.md); this
page does not repeat its build and launch sequence.

## Host requirements

- Linux (Ubuntu 24.04 is the one in use) with Docker and Compose v2, usable by your user without
  `sudo`. Check with `docker compose version`.
- SSH access to GitHub (`ssh -T git@github.com`). Clone with the SSH URL; an HTTPS clone prompts for
  credentials forever.
- The working tree on a local Linux filesystem, such as `~/gitroot/GR-roboracer`. On a network or
  FUSE-mounted filesystem a colcon build can be much slower and file watchers can stop firing
  without any error.
- **Required:** `git submodule update --init third_party/GR-roboracer-data` after the clone, and in
  every new `.scratch` worktree (on the host; ADR 0009, repo-gotchas #44). It holds the Spielberg and
  Porto maps and the Spielberg and Porto racelines. Without it the seeded lap on `analytic_circle` still runs,
  but every scenario that reads a real track fails at load, naming this command.
- Optional: `git submodule update --init third_party/f1tenth_racetracks` fetches the upstream
  racetracks, which only the planning benchmark reads (its upstream reference row). Nothing
  else needs it, and the report says "not available" without it.
- Only the optional GPU simulator and the optional GPU image need an NVIDIA GPU with the container
  toolkit.

## Display

The RViz display path has not yet been validated on a native Linux desktop. If the window does not
open, run the headless commands in [Running](running.md) instead, or raise it in the repository's
issues.

## Optional: the GPU simulator

The headless simulator runs in a separate `fast-sim` container with JAX on CUDA, with no ROS in it.
Build the `dev` workspace first (see [Quick Start](quick-start.md)), because `fast-sim` reads its
build artifacts read-only. Then build the image and check the device:

```bash
docker compose -f docker/docker-compose.yaml build fast-sim
docker compose -f docker/docker-compose.yaml run --rm fast-sim \
  python -c "import jax; print(jax.devices())"
```

The output must not be `CpuDevice`. That means the GPU setup failed and JAX fell back to the CPU,
which gives correct results far more slowly. It is not a successful GPU run.

## Optional: the GPU image

The `gpu` image is `dev` plus the CUDA 12.8 compiler and runtime (nvcc, cudart), for ROS nodes that
run on the GPU. Nothing you can select uses it yet. It is not built by default or by the devcontainer;
build it on a machine with an NVIDIA GPU and check it with the smoke test:

```bash
docker compose -f docker/docker-compose.yaml build gpu
docker compose -f docker/docker-compose.yaml run --rm gpu bash /ws/docker/gpu/smoke.sh
```

The output must end with `GPU-3010 PASS`. The `gpu` service keeps its own build volumes
(`ws-gpu-build`, `ws-gpu-install`), so build the workspace inside it separately from `dev`.

## Troubleshooting

- **The vehicle sits still with `active_clamps=64`.** A latched emergency stop: the command stream
  stalled for longer than `stale_input_timeout_ms`. Find the stall; do not widen the timeout.
- **A topic "isn't publishing".** Compare the QoS of both ends before reading code: a reliable
  subscriber never hears a best-effort publisher, and nothing says so.
- **`vehicle file not found: config/vehicles/f1tenth_default.yaml`.** The launch was started
  outside `/ws`. `cd /ws` and launch again.
- **Impossible message rates, or a stop latched before your run began.** A previous launch is still
  alive on the same `ROS_DOMAIN_ID`. List what is running with `ps aux | grep -E 'install/roboracer_|ros2 launch'`,
  then stop only those processes, for example `pkill -f 'install/roboracer_'` and then
  `pkill -f 'ros2 launch'` from inside the container. Nodes can show in `ros2 node list` for a few
  seconds after they exit.
- **Packages still named `racing_*` after the rename to `roboracer_*`.** Stop any live stack started
  before it (`pkill -f 'install/roboracer_'` does not match `install/racing_`). In `dev`, and in the
  `gpu` volumes, run `rm -rf /ws/build/* /ws/install/*` and build again, so no `install/racing_*`
  stays importable. Recreate `fast-sim`: `docker compose -f docker/docker-compose.yaml up -d
  --no-deps --force-recreate fast-sim`.
- **`colcon build` fails with `No rule to make target '/opt/ros/jazzy/lib/...so'` after an image
  rebuild.** The build volumes hold artifacts linked against the old image. Inside the container,
  clear this workspace's generated trees and build again: `rm -rf /ws/build/* /ws/install/*`.

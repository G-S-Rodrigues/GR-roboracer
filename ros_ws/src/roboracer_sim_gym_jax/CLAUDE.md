# roboracer_sim_gym_jax

Purpose: expose one warmed `f1tenth_gym_jax` environment through the backend-neutral ROS contract.

Public contract: noisy `/scan` and `/odom` (frame `odom`, plus TF `odom -> base_link`), exact
`/ground_truth/scan` and `/ground_truth/odom` (frame `map`), `/imu` (`base_link`, with
`linear_acceleration` = (Δv/dt, v·ω, +g); scenario `noise.imu` is off by default), `/drive`, `~/reset`, and `~/step_mode`.
It declares every capability read-only (`capabilities.py`, ADAPT-2140).
base_link is the centre of gravity (z = h); `rear_axle` is its URDF child. `/scan` (frame `lidar`) is cast
at `laser_x/y/yaw` measured from the rear axle, minus lr (BRINGUP-1050, ADAPT-2120); `/ground_truth/scan`
stays cast from, and labelled, `base_link`.
Above 1x, while a `/drive` publisher exists, each step waits up to one 1x tick for a `/drive` stamped
at or after the tick last published (SIMJAX-1070): a commander must stamp `/drive` with the tick it answers.
Known limitation: the supervisor restamps `/drive` on its own timer, so the gate syncs to that phase, not the controller's answer (plan D1).

Language: Python because the simulator is JAX; keep all state evolution in the ROS-free backend.

Test: `colcon test --packages-select roboracer_sim_adapter --event-handlers console_direct+`.

Trap: call `step_env`, not `step`; `step` silently auto-resets on termination.

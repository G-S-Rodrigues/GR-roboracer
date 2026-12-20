# roboracer_sim_autodrive

Purpose: the ROS-free core both AutoDRIVE front ends share (our Socket.IO server, the official devkit bridge), so
neither duplicates a conversion. No network code, no clock, no rclpy.

Public contract: `core.decode_frame` (Socket.IO strings) and `core.frame_from_devkit(DevkitSample)` -> `SimFrame`;
`rear_axle_to_cog`, `frame_pose`, `sim_dt`, `encoder_speed` (signed), `encoders_reset`; `lidar.decode_lidar`; `control.ThrottleLoop`,
`steering_to_normalized`, `ResetLatch`. Vehicle values (lr, wheel radius, throttle gain, max steering angle, PI
gains) are arguments with no defaults. dt is the caller's. A missing key other than the lidar raises `FrameError`.

Also `bridge.BridgeSession` (frame -> reply; `on_sim_frame` is shared), `contract_node` (publishing,
params, services), `server_node` (A, script `roboracer_sim_autodrive_server`) and `devkit_node` (B, official bridge,
`roboracer_sim_autodrive_devkit`, needs `devkit_domain_id`), `replay` and `devkit_standin`. Trap (A): gevent serves on the MAIN
thread, the rclpy executor in a daemon thread (a spin_once loop that sleeps 1 ms between callbacks, so a
/drive flood cannot starve the hub, SIMAD-2080), no monkey-patching; join it before exit. The launch
and its caller each send SIGINT, so teardown ignores signals (`_ignore_signals`, SIMAD-2110): a
KeyboardInterrupt there exits -2, which a launch reports as a dead process.

Python. Test: `colcon test --packages-select roboracer_sim_autodrive --event-handlers console_direct+`
(replays `test/fixtures/porto_stream.jsonl.gz`); needs the Socket.IO closure on `PYTHONPATH` (testing.md).

Trap: `V1 Position` is the rear axle; publish `rear_axle_to_cog`, never the raw pose (gotcha 26).
SIMAD-1320 reads `roboracer_sim_adapter/test/conformance.py`; a change to only that file does not select it outside the nightly.

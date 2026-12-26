# roboracer_tyre_model

Tyre curves, the steering lookup and the live grip limit, from a car's
`tyres.yaml` (C++17, ROS-free, so controllers and MPC can both link it).

Public contract: `include/roboracer_tyre_model/tyre_model.hpp`.
`tyres.yaml` is written by `tools/autodrive_identify.py tyres`; never edit it.

- Keep it ROS-free.
- `steering_for` does not know a_x: a braking caller cuts its demand with
  `lateral_accel_limit` first.
- Test: build the package, then run
  `./build/roboracer_tyre_model/tyre_model_test`.

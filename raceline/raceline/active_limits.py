"""Which limit a minimum-time solve ran into, and the grip its line asks for.

``active_limits`` reads the CSVs the fork exports for its solver nodes;
``diagnose.binding_masks`` works from the line alone, which has no tyre
forces, steering or yaw rate. Both are reports: nothing here rejects a line.
"""

from pathlib import Path

import numpy as np

from raceline.limits import _ini_number
from raceline.optimize import Raceline
from raceline.vehicle import VehicleLimits

# The solver's limits are 0.98 of the car's; a node this close counts as at
# the limit.
AT_LIMIT = 0.97
_TUM_YAW_RATE_MAX = 0.5 * np.pi  # the bound when the ini has no omega_z_max


def _csv(export_dir: Path, name: str) -> np.ndarray:
    return np.loadtxt(
        Path(export_dir) / "mintime" / f"{name}.csv",
        comments="#",
        delimiter=";",
        ndmin=2,
    )


def active_limits(export_dir: Path, ini: str) -> dict[str, float]:
    """The share (0..1) of solver nodes at each limit of ``ini``.

    A node may count under several names; ``none`` is the share at no limit.
    Columns, by the fork's ``export_mintime_solution``: states ``s, t, v,
    beta, omega_z, n, xi``; controls ``s, t, delta, f_drive, f_brake,
    gamma_y``; tire forces ``s, t`` and ``fx, fy, fz`` per wheel fl, fr, rl,
    rr.
    """

    def limit(key):
        return float(_ini_number(ini, key))

    states = _csv(export_dir, "states")
    controls = _csv(export_dir, "controls")
    n = len(controls)
    _, t, delta, drive, brake = controls.T[:5]
    v, omega = states[:n, 2], states[:n, 4]
    wheels = _csv(export_dir, "tire_forces")[:n, 2:14].reshape(n, 4, 3)
    fx, fy, fz = wheels[..., 0], wheels[..., 1], wheels[..., 2]

    circle = limit("mue") * fz
    eps = np.array([limit("eps_front")] * 2 + [limit("eps_rear")] * 2)
    peak = circle * (1.0 + eps * fz / limit("f_z0"))
    grip = (fz > 0) & (
        (np.hypot(fx, fy) >= AT_LIMIT * circle)
        | (np.abs(fy) >= AT_LIMIT * peak)
    )
    # A node's rate is over the interval to the next one.
    rate = np.r_[np.abs(np.diff(delta)) / np.diff(t), 0.0]
    delta_max = limit("delta_max")
    yaw_max = (
        limit("omega_z_max") if '"omega_z_max"' in ini else _TUM_YAW_RATE_MAX
    )
    masks = {
        "grip": grip.any(axis=1),
        "drive": (drive >= AT_LIMIT * limit("f_drive_max"))
        | (drive * v >= AT_LIMIT * limit("power_max")),
        "braking": -brake >= AT_LIMIT * limit("f_brake_max"),
        "steering": (np.abs(delta) >= AT_LIMIT * delta_max)
        | (rate >= AT_LIMIT * delta_max / limit("t_delta")),
        "speed_cap": v >= AT_LIMIT * limit("v_max"),
        "yaw_rate": np.abs(omega) >= AT_LIMIT * yaw_max,
    }
    masks["none"] = ~np.any(list(masks.values()), axis=0)
    return {name: float(np.mean(mask)) for name, mask in masks.items()}


def combined_grip(line: Raceline, vehicle: VehicleLimits) -> dict[str, float]:
    """``hypot(a, v^2 |kappa|)`` over the GGV a_y limit on ``line``: its
    maximum, and the share of lap length above 1 (a friction circle)."""
    ay_max = np.interp(line.v, vehicle.ggv[:, 0], vehicle.ggv[:, 2])
    used = np.hypot(line.a, line.v**2 * np.abs(line.kappa)) / ay_max
    ds = np.hypot(*(np.roll(line.xy, -1, 0) - line.xy).T)
    return {
        "max": float(used.max()),
        "share_over": float(ds[used > 1.0].sum() / ds.sum()),
    }

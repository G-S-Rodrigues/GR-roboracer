"""Tier 1: which limit is active, and grip used by the line (RACELINE-1685).

The export CSVs are hand-written in the fork's format: states and tire forces
have one row more than controls.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from raceline.active_limits import active_limits, combined_grip
from raceline.optimize import Raceline
from raceline.vehicle import load_vehicle

VEHICLES = Path(__file__).resolve().parents[2] / "config" / "vehicles"
NAMES = ("grip", "drive", "braking", "steering", "speed_cap", "yaw_rate")


def _ini(yaw=12.0):
    """The limits the solver was given: rate bound 0.5 / 0.25 = 2 rad/s."""
    bound = "" if yaw is None else f', "omega_z_max": {yaw}'
    return (
        'veh_params={"v_max": 10.0}\n'
        'optim_opts_mintime={"mue": 1.0}\n'
        'vehicle_params_mintime={"delta_max": 0.5, "t_delta": 0.25, '
        '"f_drive_max": 20.0, "f_brake_max": 20.0, "power_max": 150.0'
        f"{bound}}}\n"
        'tire_params_mintime={"f_z0": 10.0, "eps_front": -0.1, '
        '"eps_rear": -0.2}\n'
    )


class _Export:
    """N solver nodes, all far from every limit until one is set."""

    def __init__(self, n):
        self.t = np.arange(n + 1.0)
        self.v = np.full(n + 1, 2.0)
        self.omega = np.zeros(n + 1)
        self.delta = np.zeros(n)
        self.drive = np.zeros(n)
        self.brake = np.zeros(n)
        # per wheel (fl, fr, rl, rr): fx, fy, fz
        self.tyres = np.tile([0.0, 0.0, 10.0], (n + 1, 4))

    def write(self, export_dir: Path) -> Path:
        folder = export_dir / "mintime"
        folder.mkdir(parents=True)
        n = len(self.delta)
        zero = np.zeros(n + 1)
        s = np.arange(n + 1.0)
        states = [s, self.t, self.v, zero, self.omega, zero, zero]
        controls = [s[:n], self.t[:n], self.delta, self.drive, self.brake]
        controls.append(zero[:n])
        for name, columns in (
            ("states", states),
            ("controls", controls),
            ("tire_forces", [s, self.t, self.tyres]),
        ):
            np.savetxt(
                folder / f"{name}.csv",
                np.column_stack(columns),
                delimiter="; ",
                header="a header; line",
            )
        return export_dir


def _shares(tmp_path, export, ini=None):
    return active_limits(export.write(tmp_path / "export"), ini or _ini())


def _expect(shares, n, **counts):
    want = {name: counts.get(name, 0) / n for name in (*NAMES, "none")}
    assert shares == pytest.approx(want)


def test_raceline_1685_a_node_far_from_every_limit_is_none(tmp_path):
    _expect(_shares(tmp_path, _Export(4)), 4, none=4)


def test_raceline_1685_a_wheel_on_the_friction_circle_is_grip(tmp_path):
    export = _Export(4)
    export.tyres[1, 6:8] = [9.8, 0.0]  # rear left, fx alone

    _expect(_shares(tmp_path, export), 4, grip=1, none=3)


@pytest.mark.parametrize("wheel,fy", [(0, 8.8), (3, 7.8)])
def test_raceline_1685_a_tyre_at_its_lateral_peak_is_grip(tmp_path, wheel, fy):
    # peak = mue fz (1 + eps fz / f_z0): 9 N in front, 8 N at the rear
    export = _Export(4)
    export.tyres[2, 3 * wheel + 1] = -fy

    _expect(_shares(tmp_path, export), 4, grip=1, none=3)


def test_raceline_1685_drive_is_the_force_bound_or_the_power_bound(tmp_path):
    export = _Export(5)
    export.drive[1] = 19.5  # of 20 N
    export.drive[3], export.v[3] = 17.0, 9.0  # 153 W of 150 W

    _expect(_shares(tmp_path, export), 5, drive=2, none=3)


def test_raceline_1685_braking_is_the_brake_force_bound(tmp_path):
    export = _Export(4)
    export.brake[2] = -19.5

    _expect(_shares(tmp_path, export), 4, braking=1, none=3)


def test_raceline_1685_steering_is_the_angle_or_the_rate_bound(tmp_path):
    export = _Export(6)
    export.delta[1] = -0.49  # of 0.5 rad, reached at 0.49 rad/s
    export.t[4:] -= 0.9  # one interval of 0.1 s, from node 3 to node 4
    export.delta[4:] = 0.2  # 2 rad/s across it

    _expect(_shares(tmp_path, export), 6, steering=2, none=4)


def test_raceline_1685_the_speed_cap_and_the_yaw_bound(tmp_path):
    export = _Export(5)
    export.v[1] = 9.8  # of 10 m/s
    export.omega[3] = -11.7  # of 12 rad/s

    _expect(_shares(tmp_path, export), 5, speed_cap=1, yaw_rate=1, none=3)


def test_raceline_1685_without_a_yaw_key_the_bound_is_half_pi(tmp_path):
    export = _Export(4)
    export.omega[0] = 1.55

    shares = _shares(tmp_path, export, _ini(yaw=None))

    _expect(shares, 4, yaw_rate=1, none=3)


def test_raceline_1685_a_node_at_two_limits_counts_under_both(tmp_path):
    export = _Export(4)
    export.drive[2], export.v[2] = 19.5, 9.8

    _expect(_shares(tmp_path, export), 4, drive=1, speed_cap=1, none=3)


def test_raceline_1685_combined_grip_on_a_circle():
    vehicle = dataclasses.replace(
        load_vehicle(VEHICLES / "f1tenth_gym_limits.yaml"),
        ggv=np.array([[0.0, 5.0, 10.0], [20.0, 5.0, 10.0]]),
    )
    n, radius, v = 40, 2.0, 4.0  # v^2 kappa = 8 m/s^2
    angle = np.arange(n) * 2.0 * np.pi / n
    a = np.where(np.arange(n) < n // 2, -8.0, 0.0)  # half brake at 8 m/s^2
    line = Raceline(
        angle * radius,
        radius * np.cos(angle),
        radius * np.sin(angle),
        angle + np.pi / 2,
        np.full(n, 1.0 / radius),
        np.full(n, v),
        a,
    )

    grip = combined_grip(line, vehicle)

    assert grip["max"] == pytest.approx(np.hypot(8.0, 8.0) / 10.0)
    assert grip["share_over"] == pytest.approx(0.5)

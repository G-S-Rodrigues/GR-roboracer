"""Pure tests for scenario-owned environment identifiers."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from roboracer_sim_gym_jax.scenario import load_scenario


def _scenario():
    root = Path(__file__).resolve().parents[4]
    return load_scenario(root / "config/scenarios/contract_test.yaml")


def test_env_id_supports_all_three_upstream_arities():
    scenario = _scenario()
    stem = "analytic_circle_1_scan_collision_progress_velocity+steeringangle"
    assert (
        replace(scenario, timestep_ratio_value=None, max_steps=None).env_id
        == f"{stem}_v0"
    )
    assert (
        replace(scenario, timestep_ratio_value=2, max_steps=None).env_id
        == f"{stem}_2_v0"
    )
    assert (
        replace(scenario, timestep_ratio_value=2, max_steps=500).env_id
        == f"{stem}_2_500_v0"
    )


def test_max_steps_requires_timestep_ratio():
    scenario = replace(_scenario(), timestep_ratio_value=None, max_steps=500)
    with pytest.raises(ValueError, match="timestep_ratio"):
        _ = scenario.env_id


def test_scenario_records_effective_timestep_ratio():
    scenario = _scenario()
    assert scenario.timestep_ratio == 1
    assert scenario.control_period == pytest.approx(0.01)


def test_simjax_1050_committed_scenarios_carry_noise():
    """SIMJAX-1050: every committed scenario configures non-zero sensor and
    odometry noise. A scenario without it makes every localization test
    vacuous and still green (SIM-3100 catches it live; this, in ms)."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    for name in ("contract_test.yaml", "spielberg.yaml"):
        scenario = load_scenario(root / name)
        assert scenario.scan_noise_sigma_m > 0.0, name
        odometry = scenario.odometry_noise
        assert odometry.distance_scale_sigma > 0.0, name
        assert odometry.yaw_scale_sigma > 0.0, name
        assert odometry.distance_noise_density > 0.0, name
        assert odometry.yaw_noise_density > 0.0, name


def test_simjax_1055_noise_section_is_optional_and_validated(tmp_path):
    """SIMJAX-1055: no `noise` section means exact sensors; a negative
    magnitude is rejected rather than silently clamped."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    document = yaml.safe_load(
        (root / "contract_test.yaml").read_text(encoding="utf-8")
    )
    document.pop("noise")
    document["track"] = str(root / document["track"])
    document["map_directory"] = str(root / document["map_directory"])
    quiet = tmp_path / "quiet.yaml"
    quiet.write_text(yaml.safe_dump(document), encoding="utf-8")
    scenario = load_scenario(quiet)
    assert scenario.scan_noise_sigma_m == 0.0
    assert scenario.odometry_noise.distance_scale_sigma == 0.0

    document["noise"] = {"scan": {"sigma_m": -0.1}}
    quiet.write_text(yaml.safe_dump(document), encoding="utf-8")
    with pytest.raises(ValueError, match="noise"):
        load_scenario(quiet)


def test_simjax_1550_imu_noise_is_optional_zero_default_and_validated(
    tmp_path,
):
    """SIMJAX-1550: `noise.imu.{gyro_sigma, accel_sigma, gyro_bias,
    accel_bias}` parse; absent, every one is zero (exact); a negative one is
    rejected."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    document = yaml.safe_load(
        (root / "contract_test.yaml").read_text(encoding="utf-8")
    )
    document["track"] = str(root / document["track"])
    document["map_directory"] = str(root / document["map_directory"])
    path = tmp_path / "imu.yaml"

    def load(imu):
        document["noise"] = {**(document.get("noise") or {})}
        document["noise"].pop("imu", None)
        if imu is not None:
            document["noise"]["imu"] = imu
        path.write_text(yaml.safe_dump(document), encoding="utf-8")
        return load_scenario(path).imu_noise

    exact = load(None)
    assert (
        exact.gyro_sigma,
        exact.accel_sigma,
        exact.gyro_bias,
        exact.accel_bias,
    ) == (0.0, 0.0, 0.0, 0.0)
    noisy = load(
        {
            "gyro_sigma": 0.01,
            "accel_sigma": 0.2,
            "gyro_bias": 0.002,
            "accel_bias": 0.05,
        }
    )
    assert (
        noisy.gyro_sigma,
        noisy.accel_sigma,
        noisy.gyro_bias,
        noisy.accel_bias,
    ) == (0.01, 0.2, 0.002, 0.05)
    for key in ("gyro_sigma", "accel_sigma", "gyro_bias", "accel_bias"):
        with pytest.raises(ValueError, match="non-negative"):
            load({key: -0.1})


def test_simjax_1550_no_committed_scenario_sets_imu_noise():
    """D1: IMU noise is off in every committed scenario, so no golden and no
    existing run changes."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    for path in sorted(root.glob("*.yaml")):
        scenario = load_scenario(path)
        assert not any(vars(scenario.imu_noise).values()), path.name


def _flatten(node, prefix=""):
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            out.update(_flatten(value, f"{prefix}{key}."))
        return out
    return {prefix[:-1]: node}


def test_simjax_1500_the_1080_scenario_differs_only_in_the_lidar():
    """SIMJAX-1500: spielberg_1080 is spielberg with a 1080-beam, exactly
    270 degree lidar (UST-10LX class), so a method's 64-vs-1080 row differs
    in the sensor and nothing else (noise, track, map, timestep)."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    base = _flatten(
        yaml.safe_load((root / "spielberg.yaml").read_text(encoding="utf-8"))
    )
    wide = _flatten(
        yaml.safe_load(
            (root / "spielberg_1080.yaml").read_text(encoding="utf-8")
        )
    )
    differing = {
        key
        for key in base.keys() | wide.keys()
        if base.get(key, "<absent>") != wide.get(key, "<absent>")
    }
    assert differing == {
        "scenario_id",
        "metrics.scenario_id",
        "parameters.num_beams",
        "parameters.fov",
    }
    assert wide["parameters.num_beams"] == 1080
    assert wide["parameters.fov"] == pytest.approx(4.712389)


def test_simjax_1600_a_scenario_whose_map_is_missing_fails_closed(tmp_path):
    """SIMJAX-1600: a `map_directory` without `<map>/<map>.yaml` raises at
    load, naming the file and the submodule init command. Without it the
    gym would run Spielberg on its bundled map, or try to download one."""
    root = Path(__file__).resolve().parents[4] / "config" / "scenarios"
    document = yaml.safe_load(
        (root / "contract_test.yaml").read_text(encoding="utf-8")
    )
    document["track"] = str(root / document["track"])
    document["map_directory"] = str(tmp_path / "maps")
    (tmp_path / "maps").mkdir()
    missing = tmp_path / "missing.yaml"
    missing.write_text(yaml.safe_dump(document), encoding="utf-8")

    expected = tmp_path / "maps" / "analytic_circle" / "analytic_circle.yaml"
    with pytest.raises(FileNotFoundError) as error:
        load_scenario(missing)
    assert str(expected) in str(error.value)
    assert "git submodule update --init third_party/GR-roboracer-data" in str(
        error.value
    )

"""Tier 1: the vehicle-limits loader and the gym-limits tables TUM reads."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_smoke import INPUTS, W_LEFT, W_RIGHT, _oval

VEHICLES = Path(__file__).resolve().parents[2] / "config" / "vehicles"

# The gym-limits GGV (ay = mu * g) and the supervisor acceleration (9.51).
GYM_AY = 1.0489 * 9.81
GYM_AX = 9.51
# Measured on the oval: max v^2*|kappa| = 10.289709000000002 against 10.289709
# (excess 2e-15, float noise: the profile sits exactly on the table), max |ax|
# 5.1536 against 9.51 (no excess). Both tolerances rounded up to 1e-6.
AY_TOL = 1e-6
AX_TOL = 1e-6


def _tum_inputs(tmp_path, veh_dyn_info):
    inputs = tmp_path / "inputs"
    shutil.copytree(veh_dyn_info, inputs / "veh_dyn_info")
    shutil.copy(INPUTS / "racecar_f110.ini", inputs)
    return inputs


def test_raceline_1250_tum_accepts_the_gym_limits_ggv(tmp_path):
    from raceline.tum import run_tum, write_tum_track

    inputs = _tum_inputs(tmp_path, VEHICLES / "f1tenth_gym_limits")
    track = write_tum_track(_oval(), W_RIGHT, W_LEFT, tmp_path / "oval.csv")
    traj = run_tum(track, inputs, "mincurv_iqp", 0.3, timeout=120)

    assert traj.ndim == 2 and traj.shape[1] == 7
    assert np.isfinite(traj).all()
    ay = (traj[:, 5] ** 2 * np.abs(traj[:, 4])).max()
    ax = np.abs(traj[:, 6]).max()
    print(f"max ay {ay:.4f} (bound {GYM_AY:.4f}), max |ax| {ax:.4f}")
    assert ay <= GYM_AY + AY_TOL
    assert ax <= GYM_AX + AX_TOL
    # Grip-limited: the bound is actually exercised, not just respected.
    assert ay > 9.0


GYM_LIMITS = VEHICLES / "f1tenth_gym_limits.yaml"


def _copy_vehicle(tmp_path, edit=None, ggv=None, machines=None):
    """A tmp_path copy of the gym-limits yaml and tables, optionally edited.

    ``edit(document)`` mutates the parsed yaml; ``ggv``/``machines`` replace
    the table text.
    """
    document = yaml.safe_load(GYM_LIMITS.read_text())
    if edit:
        edit(document)
    path = tmp_path / "vehicle.yaml"
    path.write_text(yaml.safe_dump(document))
    tables = tmp_path / "vehicle"
    shutil.copytree(VEHICLES / "f1tenth_gym_limits", tables)
    if ggv is not None:
        (tables / "ggv.csv").write_text(ggv)
    if machines is not None:
        (tables / "ax_max_machines.csv").write_text(machines)
    return path


def _controller(key, value):
    def edit(document):
        document["roboracer_controller_baseline"]["ros__parameters"][key] = (
            value
        )

    return edit


def _supervisor(key, value):
    def edit(document):
        document["roboracer_safety_supervisor"]["ros__parameters"][key] = value

    return edit


def _speed_cap(value):
    """Both maximum_speed keys, which the loader requires to agree."""

    def edit(document):
        _controller("maximum_speed", value)(document)
        _supervisor("maximum_speed", value)(document)

    return edit


def test_raceline_1210_gym_limits_vehicle_loads_its_own_numbers():
    from raceline.vehicle import load_vehicle

    limits = load_vehicle(GYM_LIMITS)

    assert limits.version == "f1tenth-gym-limits-v1"
    assert limits.half_width == 0.155
    assert limits.wheelbase == 0.3302
    assert limits.max_steering_angle == 0.4189
    assert limits.kappa_max == pytest.approx(np.tan(0.4189) / 0.3302)
    assert limits.v_max == 20.0
    assert limits.a_x_max == 9.51
    assert limits.ggv.shape == (21, 3)
    assert limits.ax_max_machines.shape[1] == 2
    assert limits.ggv_path.name == "ggv.csv"
    assert limits.safety_width(0.1) == pytest.approx(0.51)
    with pytest.raises(ValueError, match="margin"):
        limits.safety_width(-0.1)


def test_raceline_1220_every_committed_vehicle_loads():
    from raceline.vehicle import load_vehicle

    files = sorted(VEHICLES.glob("*.yaml"))
    assert len(files) >= 2
    versions = [load_vehicle(path).version for path in files]
    assert len(set(versions)) == len(versions)


def test_raceline_1540_fast_file_is_the_base_file_but_four_values():
    """The fast car differs from the base car in exactly four values."""
    base = yaml.safe_load((VEHICLES / "autodrive_roboracer.yaml").read_text())
    fast = yaml.safe_load(
        (VEHICLES / "autodrive_roboracer_fast.yaml").read_text()
    )
    base["roboracer_controller_baseline"]["ros__parameters"][
        "maximum_speed"
    ] = 4.5
    sup = base["roboracer_safety_supervisor"]["ros__parameters"]
    sup["maximum_speed"] = 4.5
    sup["maximum_acceleration"] = 4.0
    for section in ("roboracer_metrics", "roboracer_recording"):
        base[section]["ros__parameters"]["vehicle_parameter_version"] = (
            "autodrive-roboracer-fast-v1"
        )
    assert fast == base
    assert sup["maximum_steering_rate"] == 1.5


def _table_rows(path):
    rows = [
        line.split(",")
        for line in path.read_text().splitlines()
        if line and not line.startswith("#")
    ]
    return [[float(x) for x in row] for row in rows]


def test_raceline_1550_fast_tables_track_the_base():
    """Dynamics and tyre files are byte-equal; ax is the fast cap."""
    base_dir = VEHICLES / "autodrive_roboracer"
    fast_dir = VEHICLES / "autodrive_roboracer_fast"
    for name in ("tum_mintime.yaml", "tum_mintime_tyres_gym_fit.yaml"):
        assert (fast_dir / name).read_bytes() == (base_dir / name).read_bytes()
    cap = yaml.safe_load(
        (VEHICLES / "autodrive_roboracer_fast.yaml").read_text()
    )["roboracer_safety_supervisor"]["ros__parameters"]["maximum_acceleration"]
    for name in ("ggv.csv", "ax_max_machines.csv"):
        base = _table_rows(base_dir / name)
        fast = _table_rows(fast_dir / name)
        assert len(base) == len(fast)
        for b, f in zip(base, fast, strict=True):
            assert f[0] == b[0]
            assert f[1] == cap
            assert f[2:] == b[2:]  # ay column, where present


@pytest.mark.parametrize(
    ("edit", "field", "value"),
    [
        (_speed_cap(7.0), "v_max", 7.0),
        (_supervisor("maximum_acceleration", 9.6), "a_x_max", 9.6),
        (_supervisor("vehicle_half_width", 0.2), "half_width", 0.2),
        (
            _supervisor("maximum_steering_angle", 0.3),
            "max_steering_angle",
            0.3,
        ),
    ],
    ids=["v_max", "a_x_max", "half_width", "max_steering_angle"],
)
def test_raceline_1230_a_changed_key_moves_the_loaded_limit(
    tmp_path, edit, field, value
):
    from raceline.vehicle import load_vehicle

    limits = load_vehicle(_copy_vehicle(tmp_path, edit))
    unedited = load_vehicle(GYM_LIMITS)

    assert getattr(limits, field) == value
    for other in ("v_max", "a_x_max", "half_width", "max_steering_angle"):
        if other != field:
            assert getattr(limits, other) == getattr(unedited, other)
    assert limits.wheelbase == unedited.wheelbase


def test_raceline_1230_a_changed_wheelbase_moves_wheelbase_and_kappa(
    tmp_path,
):
    from raceline.vehicle import load_vehicle

    def edit(document):
        document["roboracer_controller_baseline"]["ros__parameters"][
            "wheelbase"
        ] = 0.5

    limits = load_vehicle(_copy_vehicle(tmp_path, edit))

    assert limits.wheelbase == 0.5
    assert limits.kappa_max == pytest.approx(np.tan(0.4189) / 0.5)


def _drop(section, key):
    def edit(document):
        del document[section]["ros__parameters"][key]

    return edit


def _metrics_version(document):
    document["roboracer_metrics"]["ros__parameters"][
        "vehicle_parameter_version"
    ] = "other-v1"


GGV_OK = "0,9.51,10.0\n20,9.51,10.0\n"
MACHINES_OK = "0,9.51\n20,3.0\n"


@pytest.mark.parametrize(
    ("kwargs", "cause"),
    [
        ({"ggv": "0,9.6,10\n20,9.6,10\n"}, "ggv ax"),
        ({"machines": "0,9.6\n20,3\n"}, "ax_max_machines"),
        ({"ggv": "0,9.51,10\n7,9.51,10\n"}, "cover"),
        ({"machines": "0,9.51\n7,3\n"}, "cover"),
        ({"ggv": "-1,9.51,10\n20,9.51,10\n"}, "negative"),
        ({"ggv": "0,-1,10\n20,9.51,10\n"}, "negative"),
        ({"ggv": "0,9.51,10\n20,9.51,60\n"}, "above 50"),
        (
            {
                "edit": _supervisor("maximum_acceleration", 25.0),
                "machines": "0,21\n20,3\n",
            },
            "above 20",
        ),
        ({"ggv": "0,9.51\n20,9.51\n"}, "column"),
        ({"machines": "0,9.51,1\n20,3,1\n"}, "column"),
        ({"edit": _metrics_version}, "version"),
        ({"edit": _controller("maximum_speed", 5.0)}, "differs"),
        (
            {"ggv": "0,9.51,10\n10,9.51,10\n5,9.51,10\n20,9.51,10\n"},
            "increasing",
        ),
        ({"machines": "0,9.51\n10,3\n10,3\n20,3\n"}, "increasing"),
        (
            {"edit": _drop("roboracer_safety_supervisor", "maximum_speed")},
            "maximum_speed",
        ),
        (
            {"edit": _drop("roboracer_controller_baseline", "wheelbase")},
            "wheelbase",
        ),
    ],
    ids=[
        "ggv_ax_over_cap",
        "machines_over_cap",
        "ggv_short_of_vmax",
        "machines_short_of_vmax",
        "negative_v",
        "negative_ax",
        "ggv_over_50",
        "machines_ax_over_20",
        "ggv_columns",
        "machines_columns",
        "version_mismatch",
        "controller_speed_differs",
        "ggv_v_not_increasing",
        "machines_v_not_increasing",
        "missing_supervisor_key",
        "missing_controller_key",
    ],
)
def test_raceline_1240_loader_raises_on_an_inconsistent_vehicle(
    tmp_path, kwargs, cause
):
    from raceline.vehicle import load_vehicle

    kwargs = (
        {"ggv": GGV_OK, "machines": MACHINES_OK, **kwargs}
        if ("edit" not in kwargs)
        else kwargs
    )
    path = _copy_vehicle(tmp_path, **kwargs)

    with pytest.raises(ValueError, match=cause):
        load_vehicle(path)


def test_raceline_1240_loader_raises_on_a_missing_table_directory(tmp_path):
    from raceline.vehicle import load_vehicle

    path = _copy_vehicle(tmp_path)
    shutil.rmtree(tmp_path / "vehicle")

    with pytest.raises(ValueError, match="ggv.csv"):
        load_vehicle(path)


def test_raceline_1240_loader_raises_on_a_missing_vehicle_file(tmp_path):
    from raceline.vehicle import load_vehicle

    with pytest.raises(ValueError, match="no_such.yaml"):
        load_vehicle(tmp_path / "no_such.yaml")


# --- RACELINE-1410: TUM minimum-time dynamics and tyre files (part 8) --------

REFERENCE = VEHICLES / "tum_mintime/reference.yaml"
STEMS = ("f1tenth_default", "f1tenth_gym_limits")
# Every committed vehicle needs a dynamics file (load_vehicle requires it); the
# tyre sets stay on STEMS.
DYNAMICS_STEMS = sorted(p.stem for p in VEHICLES.glob("*.yaml"))
TYRE_SETS = ("forzaeth_f110", "gym_fit")
# Only sizes the reference-key check below (len(DYNAMICS) + 9): the value pin
# was removed by owner ruling 2026-11-01. The values come from the gym's
# Param @1b4eb3f (the reference file's sources).
DYNAMICS = {
    "mass": 3.74,
    "I_z": 0.04712,
    "wheelbase_front": 0.15875,
    "wheelbase_rear": 0.17145,
    "cog_z": 0.074,
    "length": 0.58,
    "track_width_front": 0.281,
    "track_width_rear": 0.281,
    "k_brake_front": 0.5,
    "k_drive_front": 0.0,
    "k_roll": 0.5,
    "t_delta": 0.1,
    "t_drive": 0.1,
    "t_brake": 0.1,
    "c_roll": 0.0,
    "liftcoeff_front": 0.0,
    "liftcoeff_rear": 0.0,
}


def _reference_keys(section):
    return set(yaml.safe_load(REFERENCE.read_text())[section])


def _gaps(runtime: Path, section: str) -> list[str]:
    """Both directions of the key-set check, each naming key and file."""
    have = set(yaml.safe_load(runtime.read_text()))
    want = _reference_keys(section)
    gaps = [
        f"{key!r} is in {runtime.name} but not documented in {REFERENCE.name}"
        for key in sorted(have - want)
    ]
    gaps += [
        f"{key!r} is documented in {REFERENCE.name} but missing from "
        f"{runtime.name}"
        for key in sorted(want - have)
    ]
    return gaps


def _dynamics_files():
    for stem in DYNAMICS_STEMS:
        yield stem, VEHICLES / stem / "tum_mintime.yaml", "dynamics"


def _runtime_files():
    yield from _dynamics_files()
    for stem in STEMS:
        for name in TYRE_SETS:
            yield (
                stem,
                VEHICLES / stem / f"tum_mintime_tyres_{name}.yaml",
                "tyres",
            )


def _assert_exists(stem, runtime):
    assert runtime.is_file(), (
        f"{stem} has no {runtime.relative_to(VEHICLES)}: "
        "every committed vehicle needs one"
    )


@pytest.mark.parametrize(
    ("stem", "runtime", "section"),
    list(_runtime_files()),
    ids=lambda value: value.name if isinstance(value, Path) else str(value),
)
def test_raceline_1410_runtime_keys_equal_the_reference_keys_both_ways(
    stem, runtime, section
):
    _assert_exists(stem, runtime)
    assert _gaps(runtime, section) == []


def test_raceline_1410_the_key_check_names_key_and_file_in_each_direction(
    tmp_path,
):
    extra = tmp_path / "tum_mintime.yaml"
    document = yaml.safe_load(
        (VEHICLES / "f1tenth_default" / "tum_mintime.yaml").read_text()
    )
    document["undocumented_key"] = 1.0
    del document["mass"]
    extra.write_text(yaml.safe_dump(document))

    gaps = _gaps(extra, "dynamics")

    assert len(gaps) == 2
    assert any(
        "'undocumented_key'" in g and "tum_mintime.yaml" in g for g in gaps
    )
    assert any("'mass'" in g and REFERENCE.name in g for g in gaps)


@pytest.mark.parametrize(
    "runtime",
    [path for _, path, _ in _runtime_files()],
    ids=lambda path: f"{path.parent.name}/{path.name}",
)
def test_raceline_1410_runtime_files_carry_no_comment(runtime):
    _assert_exists(runtime.parent.name, runtime)
    assert "#" not in runtime.read_text()


def test_raceline_1410_reference_keys_are_values_free_with_a_comment():
    lines = [
        line
        for line in REFERENCE.read_text().splitlines()
        if line.startswith("  ") and ":" in line
    ]
    assert len(lines) == len(DYNAMICS) + 9
    document = yaml.safe_load(REFERENCE.read_text())
    for section in ("dynamics", "tyres"):
        for key, value in document[section].items():
            assert value is None, f"{section}.{key} carries a value"
    for line in lines:
        key, _, rest = line.strip().partition(":")
        _, hash_, comment = rest.partition("#")
        assert hash_ and comment.strip(), f"{key!r} has no comment"
        assert rest.partition("#")[0].strip() == "", f"{key!r} has a value"


def _dynamics_copy(tmp_path, edit):
    path = _copy_vehicle(tmp_path)
    runtime = tmp_path / "vehicle" / "tum_mintime.yaml"
    document = yaml.safe_load(runtime.read_text())
    edit(document)
    runtime.write_text(yaml.safe_dump(document))
    return path


@pytest.mark.parametrize(
    ("key", "value"),
    [("mass", 0.0), ("mass", -1.0), ("I_z", 0.0), ("I_z", -0.1)],
)
def test_raceline_1410_loader_raises_on_a_non_positive_mass_or_inertia(
    tmp_path, key, value
):
    from raceline.vehicle import load_vehicle

    path = _dynamics_copy(tmp_path, lambda d: d.update({key: value}))

    with pytest.raises(ValueError, match=key):
        load_vehicle(path)


def test_raceline_1410_loader_raises_when_lf_plus_lr_is_off_the_wheelbase(
    tmp_path,
):
    from raceline.vehicle import check_dynamics, load_vehicle

    path = _dynamics_copy(tmp_path, lambda d: d.update({"wheelbase_rear": 0.2}))

    # Lazy (owner ruling): the loader still loads, the check raises.
    limits = load_vehicle(path)
    with pytest.raises(ValueError, match="wheelbase"):
        check_dynamics(limits)


@pytest.mark.parametrize("stem", DYNAMICS_STEMS)
def test_raceline_1410_committed_dynamics_match_their_wheelbase(stem):
    from raceline.vehicle import check_dynamics, load_vehicle

    _assert_exists(stem, VEHICLES / stem / "tum_mintime.yaml")

    # default: 0.33 against lf + lr 0.3302 (0.2 mm), inside the 1 mm tolerance.
    check_dynamics(load_vehicle(VEHICLES / f"{stem}.yaml"))


def test_raceline_1410_loader_raises_on_a_missing_or_unknown_dynamics_key(
    tmp_path,
):
    from raceline.vehicle import load_vehicle

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    missing = _dynamics_copy(tmp_path / "a", lambda d: d.pop("k_roll"))
    with pytest.raises(ValueError, match="k_roll"):
        load_vehicle(missing)
    unknown = _dynamics_copy(tmp_path / "b", lambda d: d.update({"zzz": 1.0}))
    with pytest.raises(ValueError, match="zzz"):
        load_vehicle(unknown)


def test_raceline_1410_an_unknown_tyre_set_names_the_known_sets():
    from raceline.vehicle import load_tyres, load_vehicle

    limits = load_vehicle(GYM_LIMITS)

    with pytest.raises(ValueError, match="forzaeth_f110.*gym_fit|gym_fit"):
        load_tyres(limits, "nope")
    with pytest.raises(ValueError, match="nope"):
        load_tyres(limits, "nope")


# -- planning limits, <stem>/planning.yaml (RACELINE-1675) --------------------


def _planned_vehicle(tmp_path, planning, controller=20.0, supervisor=20.0):
    """The gym-limits copy with a planning sidecar and these clamps; the
    tables reach 20 m/s."""

    def edit(document):
        _controller("maximum_speed", controller)(document)
        _supervisor("maximum_speed", supervisor)(document)

    path = _copy_vehicle(tmp_path, edit)
    if planning is not None:
        (tmp_path / "vehicle" / "planning.yaml").write_text(planning)
    return path


PLANNING = "maximum_speed: 15.0\nmaximum_yaw_rate: 12.0\n"


def test_raceline_1675_planning_limits_set_the_planned_speed_and_yaw(tmp_path):
    from raceline.vehicle import load_vehicle

    vehicle = load_vehicle(_planned_vehicle(tmp_path, PLANNING))

    assert vehicle.v_max == 15.0
    assert vehicle.yaw_rate_max == 12.0
    assert vehicle.planning_path == tmp_path / "vehicle" / "planning.yaml"


def test_raceline_1675_without_a_sidecar_nothing_is_planned(tmp_path):
    from raceline.vehicle import load_vehicle

    vehicle = load_vehicle(_planned_vehicle(tmp_path, None))

    assert vehicle.v_max == 20.0
    assert vehicle.yaw_rate_max is None
    assert vehicle.planning_path is None


@pytest.mark.parametrize("clamp", ["controller", "supervisor"])
def test_raceline_1675_a_clamp_below_the_plan_is_refused(tmp_path, clamp):
    from raceline.vehicle import load_vehicle

    path = _planned_vehicle(tmp_path, PLANNING, **{clamp: 14.0})

    with pytest.raises(
        ValueError, match=f"{clamp} maximum_speed 14.*planning.*15"
    ):
        load_vehicle(path)


def test_raceline_1675_clamps_at_or_above_the_plan_may_differ(tmp_path):
    from raceline.vehicle import load_vehicle

    path = _planned_vehicle(tmp_path, PLANNING, controller=16.0, supervisor=18)

    assert load_vehicle(path).v_max == 15.0


def test_raceline_1675_the_tables_must_cover_the_planned_speed(tmp_path):
    from raceline.vehicle import load_vehicle

    path = _planned_vehicle(tmp_path, PLANNING)
    (tmp_path / "vehicle" / "ax_max_machines.csv").write_text(
        "0, 1.0\n14, 1.0\n"
    )

    with pytest.raises(ValueError, match="does not cover maximum_speed 15"):
        load_vehicle(path)


@pytest.mark.parametrize(
    "planning,key",
    [
        ("maximum_speed: 15.0\n", "maximum_yaw_rate"),
        ("maximum_yaw_rate: 12.0\n", "maximum_speed"),
        (PLANNING + "maximum_jerk: 1.0\n", "maximum_jerk"),
        ("maximum_speed: 0.0\nmaximum_yaw_rate: 12.0\n", "maximum_speed"),
        ("maximum_speed: 15.0\nmaximum_yaw_rate: -1\n", "maximum_yaw_rate"),
    ],
)
def test_raceline_1675_a_bad_sidecar_names_the_key(tmp_path, planning, key):
    from raceline.vehicle import load_vehicle

    path = _planned_vehicle(tmp_path, planning)

    with pytest.raises(ValueError, match=f"planning.yaml.*{key}"):
        load_vehicle(path)


@pytest.mark.parametrize("key", ["maximum_speed", "maximum_yaw_rate"])
@pytest.mark.parametrize(
    "value", [".inf", "-.inf", ".nan", "true", "fast", "'12'", "[12]", "null"]
)
def test_raceline_1675_only_a_finite_positive_number_is_a_limit(
    tmp_path, key, value
):
    from raceline.vehicle import load_vehicle

    good = {"maximum_speed": "15.0", "maximum_yaw_rate": "12.0", key: value}
    path = _planned_vehicle(
        tmp_path, "".join(f"{k}: {v}\n" for k, v in good.items())
    )

    with pytest.raises(ValueError, match=f"planning.yaml.*{key}"):
        load_vehicle(path)


# -- the uncapped AutoDRIVE car, one vehicle file per line (RACELINE-1695) ----

UNCAPPED = "autodrive_roboracer_uncapped"
UNCAPPED_050 = "autodrive_roboracer_uncapped_window050"
UNCAPPED_VERSIONS = {
    UNCAPPED: "autodrive-roboracer-uncapped-v2",
    UNCAPPED_050: "autodrive-roboracer-uncapped-window050-v2",
}
AUTODRIVE = VEHICLES / "autodrive_roboracer"


def _document(stem):
    return yaml.safe_load((VEHICLES / f"{stem}.yaml").read_text())


def _set_version(document, version):
    for section in ("roboracer_metrics", "roboracer_recording"):
        document[section]["ros__parameters"]["vehicle_parameter_version"] = (
            version
        )


def test_raceline_1695_the_uncapped_file_is_the_base_car_but_listed_values():
    base = _document("autodrive_roboracer")
    _controller("maximum_speed", 23.0)(base)
    _supervisor("maximum_speed", 23.0)(base)
    _supervisor("maximum_acceleration", 11.7)(base)
    _supervisor("maximum_steering_rate", 3.2)(base)
    _set_version(base, UNCAPPED_VERSIONS[UNCAPPED])

    assert _document(UNCAPPED) == base


def test_raceline_1695_the_two_files_are_one_car_under_two_versions():
    other = _document(UNCAPPED)
    _set_version(other, UNCAPPED_VERSIONS[UNCAPPED_050])

    assert _document(UNCAPPED_050) == other
    folders = [VEHICLES / stem for stem in UNCAPPED_VERSIONS]
    names = [sorted(p.name for p in folder.iterdir()) for folder in folders]
    assert (
        names[0]
        == names[1]
        == [
            "ax_max_machines.csv",
            "ggv.csv",
            "planning.yaml",
            "tum_mintime.yaml",
            "tum_mintime_tyres_gym_fit.yaml",
            "tyres.yaml",
        ]
    )
    for name in names[0]:
        assert (folders[0] / name).read_bytes() == (
            folders[1] / name
        ).read_bytes(), name


def test_raceline_1695_the_uncapped_tables_are_the_identified_laws():
    """a_y is ``grip.sustained`` of the ``tyres.yaml`` beside the table
    (RACELINE-1710 of the tyre model is folded in here)."""
    tyres = yaml.safe_load((VEHICLES / UNCAPPED / "tyres.yaml").read_text())
    sustained = tyres["grip"]["sustained"]["value"]
    laws = yaml.safe_load((AUTODRIVE / "limits_sliding.yaml").read_text())
    drive, brake = laws["drive_ax"], laws["braking_ax"]
    speeds = [float(v) for v in range(24)]
    ggv = _table_rows(VEHICLES / UNCAPPED / "ggv.csv")
    machines = _table_rows(VEHICLES / UNCAPPED / "ax_max_machines.csv")

    assert [row[0] for row in ggv] == speeds
    assert [row[0] for row in machines] == speeds
    for v, ax, ay in ggv:
        want = brake["intercept"] + brake["slope"] * v
        assert ax == pytest.approx(want, abs=1e-6), v
        assert ay == sustained, v
    for v, ax in machines:
        want = max(0.0, drive["intercept"] + drive["slope"] * v)
        assert ax == pytest.approx(want, abs=1e-6), v


def test_raceline_1695_the_solver_gets_the_identified_steering_slew():
    identified = yaml.safe_load((AUTODRIVE / "identified.yaml").read_text())
    slew = identified["measurements"]["steering"]["slew"]["value"]
    sup = _document(UNCAPPED)["roboracer_safety_supervisor"]["ros__parameters"]
    base = yaml.safe_load((AUTODRIVE / "tum_mintime.yaml").read_text())
    uncapped = yaml.safe_load(
        (VEHICLES / UNCAPPED / "tum_mintime.yaml").read_text()
    )

    assert sup["maximum_steering_rate"] == slew
    assert uncapped["t_delta"] == pytest.approx(
        sup["maximum_steering_angle"] / slew, abs=1e-9
    )
    assert uncapped == {**base, "t_delta": uncapped["t_delta"]}
    tyres = "tum_mintime_tyres_gym_fit.yaml"
    assert (VEHICLES / UNCAPPED / tyres).read_bytes() == (
        AUTODRIVE / tyres
    ).read_bytes()


def test_raceline_1695_the_uncapped_files_are_planned_to_23_mps():
    from raceline.vehicle import load_vehicle

    for stem, version in UNCAPPED_VERSIONS.items():
        vehicle = load_vehicle(VEHICLES / f"{stem}.yaml")
        assert vehicle.version == version
        assert (vehicle.v_max, vehicle.yaw_rate_max) == (23.0, 12.0)


def test_raceline_1695_tum_accepts_the_uncapped_tables(tmp_path):
    from raceline.tum import run_tum, write_tum_track

    inputs = _tum_inputs(tmp_path, VEHICLES / UNCAPPED)
    track = write_tum_track(_oval(), W_RIGHT, W_LEFT, tmp_path / "oval.csv")
    traj = run_tum(track, inputs, "mincurv_iqp", 0.3, timeout=120)

    assert traj.ndim == 2 and traj.shape[1] == 7
    assert np.isfinite(traj).all()

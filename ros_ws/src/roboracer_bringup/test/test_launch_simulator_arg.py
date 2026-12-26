"""Tier 1: `simulator:=` and `autodrive_bridge:=` on the Pure Pursuit launch
(#44 part 8). Every case runs `_launch_nodes` without a graph, like
BRINGUP-1090/1170; none starts a process.

A separate file from test_bringup_contract.py so the launch edits of the other
open branches (V1, SLAM-8) do not collide with these tests' hunks.
"""

import ast
from pathlib import Path

import pytest
import yaml
from test_bringup_contract import (
    LAUNCH_FILE,
    NOT_GYM_CAST,
    REPOSITORY_ROOT,
    _launch_context,
    _launched,
    _merged,
)

AUTODRIVE_VEHICLE = "config/vehicles/autodrive_roboracer.yaml"
FAST_VEHICLE = "config/vehicles/autodrive_roboracer_fast.yaml"
PORTO = "config/scenarios/porto.yaml"
AUTODRIVE = {
    "simulator": "autodrive",
    "vehicle": AUTODRIVE_VEHICLE,
    "scenario": PORTO,
}
PORTO_START = REPOSITORY_ROOT / "config" / "autodrive" / "porto_frame.yaml"


@pytest.fixture(autouse=True)
def _repository_root(monkeypatch):
    monkeypatch.chdir(REPOSITORY_ROOT)


def _nodes(module, context) -> list:
    return [
        node
        for node in module._launch_nodes(context, "", "")
        if hasattr(node, "_Node__package")
    ]


def _packages(nodes) -> list[str]:
    return [node._Node__package for node in nodes]


def _declared(module) -> dict:
    return {
        entity.name: entity
        for entity in module.generate_launch_description().entities
        if hasattr(entity, "default_value")
    }


def _roles() -> dict:
    return yaml.safe_load(
        (REPOSITORY_ROOT / "config" / "reference_stack.yaml").read_text(
            encoding="utf-8"
        )
    )["roles"]


def test_bringup_1600_simulator_choices_are_the_reference_stack_ones() -> None:
    """BRINGUP-1600: `simulator` is a launch argument whose choices are
    exactly the implementations `reference_stack.yaml` names for the role,
    the default being the reference one; every alternative's package is a
    literal `Node(package=...)` in the launch (BRINGUP-1030 checks only the
    default's), and the pointer to the image digests resolves to the file
    that carries them (plan D2)."""
    module, _ = _launch_context()
    argument = _declared(module)["simulator"]
    simulator = _roles()["simulator"]
    named = [
        simulator["implementation"],
        *(a["implementation"] for a in simulator.get("alternatives", [])),
    ]
    assert sorted(argument.choices) == sorted(named)
    default = "".join(part.text for part in argument.default_value)
    assert default == simulator["implementation"] == "f1tenth_gym_jax"
    tree = ast.parse(LAUNCH_FILE.read_text(encoding="utf-8"))
    literal_packages = {
        keyword.value.value
        for call in ast.walk(tree)
        if isinstance(call, ast.Call) and getattr(call.func, "id", "") == "Node"
        for keyword in call.keywords
        if keyword.arg == "package" and isinstance(keyword.value, ast.Constant)
    }
    for alternative in simulator.get("alternatives", []):
        assert alternative["package"] in literal_packages, alternative
    images = REPOSITORY_ROOT / simulator["alternatives"][0]["images"]
    text = images.read_text(encoding="utf-8")
    assert text.count("@sha256:") >= 2
    port = yaml.safe_load(text)["x-autodrive"]["bridge_port"]
    assert "".join(
        p.text for p in _declared(module)["autodrive_port"].default_value
    ) == str(port)


def test_bringup_1610_autodrive_bridge_offers_ours_and_official() -> None:
    """BRINGUP-1610: `autodrive_bridge` offers `ours` (default) and
    `official`; both launch (`official` is built by BRINGUP-1690, which
    replaces this case's old refusal of it)."""
    module, context = _launch_context(**AUTODRIVE)
    argument = _declared(module)["autodrive_bridge"]
    assert list(argument.choices) == ["ours", "official"]
    assert "".join(p.text for p in argument.default_value) == "ours"
    _nodes(module, context)
    module, context = _launch_context(
        autodrive_bridge="official", autodrive_devkit_domain="7", **AUTODRIVE
    )
    assert "roboracer_sim_autodrive" in _packages(_nodes(module, context))


def test_bringup_1620_autodrive_launches_our_server_and_no_gym() -> None:
    """BRINGUP-1620: `simulator:=autodrive` starts
    roboracer_sim_autodrive_server
    (node name roboracer_sim) with the server values file, the Porto track and
    frame, the scenario's id and `autodrive_port`, and no gym node; the
    default launches the gym and no server."""
    module, context = _launch_context()
    default = _packages(_nodes(module, context))
    assert "roboracer_sim_gym_jax" in default
    assert "roboracer_sim_autodrive" not in default
    # The server's own inputs are read only when it launches: a bad port
    # cannot break a gym launch that never uses it.
    module, context = _launch_context(autodrive_port="not-a-port")
    assert _packages(_nodes(module, context)) == default

    module, context = _launch_context(autodrive_port="4999", **AUTODRIVE)
    nodes = _nodes(module, context)
    assert "roboracer_sim_gym_jax" not in _packages(nodes)
    servers = [
        n for n in nodes if n._Node__package == "roboracer_sim_autodrive"
    ]
    assert len(servers) == 1
    server = servers[0]
    assert server._Node__node_executable == "roboracer_sim_autodrive_server"
    assert server._Node__node_name == "roboracer_sim"
    parameters = _merged(context, server)
    frame = yaml.safe_load(PORTO_START.read_text(encoding="utf-8"))
    assert parameters["world_to_map.x"] == frame["world_to_map"]["x"]
    assert parameters["world_to_map.y"] == frame["world_to_map"]["y"]
    assert parameters["world_to_map.yaw"] == frame["world_to_map"]["yaw"]
    assert parameters["track_path"] == str(
        REPOSITORY_ROOT / "config" / "tracks" / "porto.yaml"
    )
    assert parameters["scenario_id"] == "porto"
    assert int(parameters["port"]) == 4999
    files = [
        "".join(part.text for part in entry.param_file)
        for entry in server._Node__parameters
        if not isinstance(entry, dict)
    ]
    assert [Path(name).name for name in files] == ["server.yaml"]
    assert Path(files[0]).parent.name == "autodrive_roboracer"


def _sim_time(context, node) -> object:
    return _merged(context, node).get("use_sim_time", "absent")


def test_bringup_1630_use_sim_time_follows_the_clock_capability() -> None:
    """BRINGUP-1630: every node but the simulator reads `/clock` exactly when
    the simulator owns it (the gym: yes; AutoDRIVE, free-running: no), the
    simulator itself setting no `use_sim_time` (ADR 0006). Replaces the
    literal-`True` reading of the launch source; `time_scale` is still a
    launch-time control."""
    module, context = _launch_context()
    gym = _nodes(module, context)
    # The exact graph (the removed test pinned the 9-node set): the gym
    # launch, and the autodrive one with its server in the gym's place.
    gym_packages = sorted(_packages(gym))
    assert gym_packages == [
        "roboracer_bringup",
        "roboracer_controller_baseline",
        "roboracer_evaluation",
        "roboracer_metrics",
        "roboracer_recording",
        "roboracer_safety_supervisor",
        "roboracer_sim_gym_jax",
        "robot_state_publisher",
        "rviz2",
    ]
    for node in gym:
        if node._Node__package == "roboracer_sim_gym_jax":
            assert _sim_time(context, node) == "absent"
        else:
            assert _sim_time(context, node) is True, node._Node__package

    module, context = _launch_context(**AUTODRIVE)
    autodrive = _nodes(module, context)
    assert sorted(_packages(autodrive)) == sorted(
        "roboracer_sim_autodrive" if name == "roboracer_sim_gym_jax" else name
        for name in gym_packages
    )
    for node in autodrive:
        if node._Node__package == "roboracer_sim_autodrive":
            assert _sim_time(context, node) == "absent"
        else:
            assert _sim_time(context, node) is False, node._Node__package

    assert 'DeclareLaunchArgument("time_scale"' in LAUNCH_FILE.read_text(
        encoding="utf-8"
    )


def test_bringup_1640_estimators_follow_the_simulator_clock() -> None:
    """BRINGUP-1640: slam_toolbox, nav2_amcl, MOLA's launch arguments and its
    map alignment node take `use_sim_time` from the caller (default True,
    which is what the gym's goldens ran on)."""
    from roboracer_bringup.estimators import (
        amcl,
        mola,
        mola_launch_arguments,
        slam_toolbox,
    )
    from roboracer_bringup.scenario_parameters import track_parameters

    config = REPOSITORY_ROOT / "config" / "localization"
    for node in slam_toolbox(
        "mapping", [str(config / "slam_toolbox_online.yaml")]
    ):
        if hasattr(node, "_Node__package"):
            assert _sim_time_of(node) is True
    for node in slam_toolbox(
        "mapping",
        [str(config / "slam_toolbox_online.yaml")],
        use_sim_time=False,
    ):
        if hasattr(node, "_Node__package"):
            assert _sim_time_of(node) is False

    scenario = REPOSITORY_ROOT / "config/scenarios/spielberg_1080.yaml"
    parameters = track_parameters(scenario)
    grid = parameters["map_server"]["yaml_filename"]
    track = parameters["track_data"]["directory"]
    for use_sim_time in (True, False):
        for node in amcl(
            [str(config / "amcl.yaml")], grid, use_sim_time=use_sim_time
        ):
            assert _sim_time_of(node) is use_sim_time, node._Node__package
        static, _include = mola(
            str(config / "mola_lidar2d.yaml"), track, use_sim_time=use_sim_time
        )
        assert _sim_time_of(static) is use_sim_time
    assert (
        mola_launch_arguments(
            str(config / "mola_lidar2d.yaml"), "x.mm", use_sim_time=False
        )["use_sim_time"]
        == "False"
    )

    module, context = _launch_context(pose_source="slam_toolbox", **AUTODRIVE)
    slam = [
        n for n in _nodes(module, context) if n._Node__package == "slam_toolbox"
    ]
    assert len(slam) == 1
    assert _sim_time(context, slam[0]) is False


def _sim_time_of(node) -> object:
    """`use_sim_time` of a Node whose parameters are files and dicts: the
    last dict that names it wins, as in the launch's list order."""
    from launch import LaunchContext

    context = LaunchContext()
    return _merged(context, node).get("use_sim_time", "absent")


def test_bringup_1650_the_gym_refuses_a_vehicle_it_cannot_cast() -> None:
    """BRINGUP-1650: `vehicle:=autodrive_roboracer.yaml` with the gym is an
    error naming `simulator:=autodrive` (the gym would cast /scan from a
    mount that is not that car's); the production list of such vehicles
    equals the contract test's NOT_GYM_CAST."""
    module, context = _launch_context(vehicle=AUTODRIVE_VEHICLE)
    with pytest.raises(RuntimeError, match=r"simulator:=autodrive"):
        module._launch_nodes(context, "", "")
    assert frozenset(module.GYM_INCOMPATIBLE_VEHICLES) == NOT_GYM_CAST


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"vehicle": "config/vehicles/f1tenth_default.yaml"}, "vehicle"),
        ({"scenario": "config/scenarios/contract_test.yaml"}, "scenario"),
        ({"start_held": "true"}, "start_held"),
        ({"time_scale": "2.0"}, "time_scale"),
    ],
)
def test_bringup_1660_autodrive_refuses_what_it_cannot_do(
    overrides, message
) -> None:
    """BRINGUP-1660: `simulator:=autodrive` refuses a vehicle other than
    the AutoDRIVE car files, a scenario other than porto (the build has one
    active track), `start_held:=true` and `time_scale` other than 1, each
    naming the argument; the valid combination launches."""
    module, context = _launch_context(**{**AUTODRIVE, **overrides})
    with pytest.raises(RuntimeError, match=message):
        module._launch_nodes(context, "", "")
    module, context = _launch_context(**AUTODRIVE)
    assert module._launch_nodes(context, "", "")


def test_bringup_1830_autodrive_accepts_the_fast_car_and_the_gym_does_not():
    """BRINGUP-1830: `simulator:=autodrive` launches the fast car file on
    Porto; the gym refuses it, naming `simulator:=autodrive`."""
    fast = {**AUTODRIVE, "vehicle": FAST_VEHICLE}
    module, context = _launch_context(**fast)
    assert module._launch_nodes(context, "", "")
    module, context = _launch_context(vehicle=FAST_VEHICLE)
    with pytest.raises(RuntimeError, match=r"simulator:=autodrive"):
        module._launch_nodes(context, "", "")


def test_bringup_1840_the_fast_car_has_its_own_porto_raceline():
    """BRINGUP-1840: the min-time line is keyed on the vehicle version, so
    the fast car resolves its committed Porto line and the base car on the
    same arguments is refused for having none."""
    line = {
        "planner": "optimized_raceline",
        "raceline_optimizer": "tum_mintime",
        "speed_source": "trajectory",
    }
    module, context = _launch_context(
        **{**AUTODRIVE, "vehicle": FAST_VEHICLE, **line}
    )
    support = _launched(context, module, "roboracer_bringup")
    assert support["raceline_path"] == str(
        REPOSITORY_ROOT
        / "third_party"
        / "GR-roboracer-data"
        / "tracks"
        / "Porto"
        / "racelines"
        / "tum_mintime"
        / "autodrive-nominal-fast-const-gymfit-v1"
        / "raceline.csv"
    )
    module, context = _launch_context(**{**AUTODRIVE, **line})
    with pytest.raises(RuntimeError, match="no committed raceline"):
        module._launch_nodes(context, "", "")


@pytest.mark.parametrize(
    ("vehicle", "limit_set"),
    [
        ("autodrive_roboracer_uncapped", "window200cm"),
        ("autodrive_roboracer_uncapped_window050", "window050cm"),
    ],
)
def test_bringup_1845_each_uncapped_car_has_its_own_porto_raceline(
    vehicle, limit_set
):
    """BRINGUP-1845: the two uncapped files differ only in their version,
    and each resolves the Porto line of its own limit set."""
    module, context = _launch_context(
        **{
            **AUTODRIVE,
            "vehicle": str(Path(FAST_VEHICLE).with_name(f"{vehicle}.yaml")),
            "planner": "optimized_raceline",
            "raceline_optimizer": "tum_mintime",
            "speed_source": "trajectory",
        }
    )
    support = _launched(context, module, "roboracer_bringup")
    assert support["raceline_path"] == str(
        REPOSITORY_ROOT
        / "third_party"
        / "GR-roboracer-data"
        / "tracks"
        / "Porto"
        / "racelines"
        / "tum_mintime"
        / f"autodrive-identified-full-const-{limit_set}-v1"
        / "raceline.csv"
    )


def test_bringup_1670_server_values_are_part_4s_numbers() -> None:
    """BRINGUP-1670: config/vehicles/autodrive_roboracer/server.yaml carries
    the server's seven vehicle values, and each is the number its source
    states (lr, wheel_radius: source.yaml; throttle_gain, h, the steering
    limit: identified.yaml; kp and ki, untuned until part 10, are pinned
    here), so the launch cannot start the server on a drifted copy."""
    directory = REPOSITORY_ROOT / "config" / "vehicles" / "autodrive_roboracer"
    server = yaml.safe_load((directory / "server.yaml").read_text())[
        "roboracer_sim"
    ]["ros__parameters"]
    source = yaml.safe_load((directory / "source.yaml").read_text())["values"]
    identified = yaml.safe_load((directory / "identified.yaml").read_text())
    assert set(server) == {
        "lr",
        "h",
        "wheel_radius",
        "throttle_gain",
        "max_steering_angle",
        "kp",
        "ki",
    }
    assert server["lr"] == source["com_x_lr_m"]["value"]
    assert server["wheel_radius"] == source["wheel_radius_m"]["value"]
    assert (
        server["throttle_gain"]
        == identified["measurements"]["throttle_gain"]["value"]
    )
    assert server["h"] == identified["measurements"]["rest_height"]["value"]
    assert (
        server["max_steering_angle"]
        == identified["measurements"]["steering"]["limit"]["value"]
    )
    # No source states the gains: they are part 10's to tune, and a change
    # here is a reviewed one.
    assert (server["kp"], server["ki"]) == (0.02, 0.05)


def test_bringup_1680_trajectory_speed_is_refused_on_a_map_with_no_raceline():
    """BRINGUP-1680: `speed_source:=trajectory` on a map whose raceline_path
    resolves empty (Porto has no `<map>_raceline.csv`, so `track_centerline`
    drives the centerline at speed 0) is an error naming the map, instead of
    a car that never moves; the curvature schedule and a map with a raceline
    still launch."""
    module, context = _launch_context(speed_source="trajectory", **AUTODRIVE)
    with pytest.raises(RuntimeError, match=r"porto.*no raceline") as refused:
        module._launch_nodes(context, "", "")
    assert "speed_source" in str(refused.value)
    module, context = _launch_context(**AUTODRIVE)
    assert module._launch_nodes(context, "", "")
    module, context = _launch_context(
        speed_source="trajectory",
        scenario="config/scenarios/spielberg.yaml",
    )
    assert module._launch_nodes(context, "", "")


def test_bringup_1690_official_bridge_launches_the_devkit_node(
    monkeypatch,
) -> None:
    """BRINGUP-1690: `autodrive_bridge:=official` starts
    roboracer_sim_autodrive_devkit (node name roboracer_sim, no server) with the
    server values file, the Porto frame, track and scenario id, and
    `devkit_domain_id` = `autodrive_devkit_domain`; `autodrive_port` is
    not read. The argument defaults to $AUTODRIVE_ROS_DOMAIN_ID, and each
    refusal names it: missing, not an integer 0-101, or equal to the
    launch's own `ROS_DOMAIN_ID` (unset = 0), which would put the devkit's
    global /tf (world -> roboracer_1 -> lidar) in the stack's TF tree.
    Replaces BRINGUP-1610's old refusal of `official`: that one guarded
    "official never silently runs nothing"; this asserts the exact node it
    runs, its parameters and domain, and every way it refuses.
    """
    monkeypatch.setenv("ROS_DOMAIN_ID", "62")
    official = {**AUTODRIVE, "autodrive_bridge": "official"}
    module, context = _launch_context(
        autodrive_devkit_domain="64", autodrive_port="not-a-port", **official
    )
    nodes = _nodes(module, context)
    packages = _packages(nodes)
    assert packages.count("roboracer_sim_autodrive") == 1
    assert "roboracer_sim_gym_jax" not in packages
    node = next(
        n for n in nodes if n._Node__package == "roboracer_sim_autodrive"
    )
    assert node._Node__node_executable == "roboracer_sim_autodrive_devkit"
    assert node._Node__node_name == "roboracer_sim"
    parameters = _merged(context, node)
    frame = yaml.safe_load(PORTO_START.read_text(encoding="utf-8"))
    assert parameters["world_to_map.x"] == frame["world_to_map"]["x"]
    assert parameters["track_path"] == str(
        REPOSITORY_ROOT / "config" / "tracks" / "porto.yaml"
    )
    assert parameters["scenario_id"] == "porto"
    assert int(parameters["devkit_domain_id"]) == 64
    assert "port" not in parameters
    files = [
        "".join(part.text for part in entry.param_file)
        for entry in node._Node__parameters
        if not isinstance(entry, dict)
    ]
    assert [Path(name).name for name in files] == ["server.yaml"]

    declared = _declared(module)["autodrive_devkit_domain"]
    monkeypatch.setenv("AUTODRIVE_ROS_DOMAIN_ID", "71")
    module, _ = _launch_context()
    default = _declared(module)["autodrive_devkit_domain"].default_value
    assert "".join(p.text for p in default) == "71"
    assert declared is not None

    for value, _why in (
        ("", "missing"),
        ("abc", "not an integer"),
        ("102", "above 101"),
        ("-1", "negative"),
        ("62", "equal to the launch's ROS_DOMAIN_ID"),
    ):
        module, context = _launch_context(
            autodrive_devkit_domain=value, **official
        )
        with pytest.raises(RuntimeError, match="autodrive_devkit_domain"):
            module._launch_nodes(context, "", "")

    # unused under `ours`: a bad domain cannot break a launch that never
    # reads it
    module, context = _launch_context(
        autodrive_devkit_domain="abc", **AUTODRIVE
    )
    assert "roboracer_sim_autodrive" in _packages(_nodes(module, context))


def test_bringup_1910_laps_reaches_the_metrics_node() -> None:
    """BRINGUP-1910: `laps:=` (default 1, #44 part 10) is how many laps
    complete the run; it is forwarded to roboracer_metrics and to no other node,
    and the default leaves today's single lap."""
    module, context = _launch_context()
    assert "laps" in _declared(module)
    metrics = [
        n
        for n in _nodes(module, context)
        if n._Node__package == "roboracer_metrics"
    ]
    assert len(metrics) == 1
    assert int(_merged(context, metrics[0])["laps"]) == 1

    module, context = _launch_context(laps="12")
    nodes = _nodes(module, context)
    carrying = [
        n._Node__package for n in nodes if "laps" in _merged(context, n)
    ]
    assert carrying == ["roboracer_metrics"]
    metrics = [n for n in nodes if n._Node__package == "roboracer_metrics"]
    assert int(_merged(context, metrics[0])["laps"]) == 12


def test_bringup_2005_the_viewer_is_the_shared_one() -> None:
    """BRINGUP-2005: `use_rviz:=` picks the shared viewer
    (`visualization.nodes`): true starts exactly one rviz2 node on the config
    the launch was given, with the clock's `use_sim_time`; false starts none."""
    module, context = _launch_context(use_rviz="true")
    rviz = [
        n
        for n in module._launch_nodes(context, "", "/x/sim.rviz")
        if getattr(n, "_Node__package", None) == "rviz2"
    ]
    assert len(rviz) == 1
    assert rviz[0]._Node__arguments == ["-d", "/x/sim.rviz"]
    assert _merged(context, rviz[0])["use_sim_time"] is True
    assert rviz[0].condition is None

    module, context = _launch_context(use_rviz="false")
    assert not [
        n
        for n in module._launch_nodes(context, "", "/x/sim.rviz")
        if getattr(n, "_Node__package", None) == "rviz2"
    ]


# The car with a tyres.yaml, on a track that has a line for it.
MAP_CAR = {
    "simulator": "autodrive",
    "vehicle": "config/vehicles/autodrive_roboracer_uncapped.yaml",
    "scenario": PORTO,
    "planner": "optimized_raceline",
    "raceline_optimizer": "tum_mintime",
}
MAP_CONFIG = "config/controllers/map.yaml"


def _controllers(context, module) -> dict:
    return {
        node._Node__package: node
        for node in _nodes(module, context)
        if node._Node__package.startswith("roboracer_controller_")
    }


def _remappings(context, node) -> list[tuple[str, str]]:
    from launch.utilities import perform_substitutions

    return [
        tuple(perform_substitutions(context, list(side)) for side in rule)
        for rule in node._Node__remappings
    ]


def _parameter_files(context, node) -> list[str]:
    return [
        str(entry.evaluate(context))
        for entry in node._Node__parameters
        if not isinstance(entry, dict)
    ]


def test_bringup_2610_the_default_controller_is_pure_pursuit() -> None:
    """BRINGUP-2610: without `controller:=` Pure Pursuit starts, MAP does
    not, and Pure Pursuit's parameters and remap are unchanged."""
    module, context = _launch_context(**MAP_CAR)
    argument = _declared(module)["controller"]
    assert "".join(p.text for p in argument.default_value) == "pure_pursuit"
    controllers = _controllers(context, module)
    assert list(controllers) == ["roboracer_controller_baseline"]
    pursuit = controllers["roboracer_controller_baseline"]
    assert _parameter_files(context, pursuit) == [MAP_CAR["vehicle"]]
    assert _merged(context, pursuit) == {"use_sim_time": False}
    assert _remappings(context, pursuit) == [("/odom", "/ground_truth/odom")]


@pytest.mark.parametrize(
    ("overrides", "odometry"),
    [
        ({}, "/ground_truth/odom"),
        ({"pose_source": "amcl"}, "/localization/odom"),
    ],
)
def test_bringup_2611_controller_map_starts_map_alone(
    overrides, odometry
) -> None:
    """BRINGUP-2611: `controller:=map` starts MAP and not Pure Pursuit, with
    map.yaml, the car's tyre file and supervisor limits, `use_sim_time`, and
    the same `/odom` remap."""
    module, context = _launch_context(controller="map", **MAP_CAR, **overrides)
    assert "controller" in _declared(module)
    controllers = _controllers(context, module)
    assert list(controllers) == ["roboracer_controller_map"]
    node = controllers["roboracer_controller_map"]
    assert _parameter_files(context, node) == [MAP_CONFIG]
    assert _merged(context, node) == {
        "tyre_file": "config/vehicles/autodrive_roboracer_uncapped/tyres.yaml",
        "maximum_speed": 23.0,
        "maximum_steering_angle": 0.5236,
        "use_sim_time": False,
    }
    assert _remappings(context, node) == [("/odom", odometry)]


@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        ({"controller": "stanley"}, "unknown controller: stanley"),
        (
            {"vehicle": "config/vehicles/autodrive_roboracer.yaml"},
            "autodrive_roboracer/tyres.yaml",
        ),
        (
            {"vehicle": FAST_VEHICLE},
            "autodrive_roboracer_fast/tyres.yaml",
        ),
        (
            {
                "simulator": "f1tenth_gym_jax",
                "vehicle": "config/vehicles/f1tenth_default.yaml",
                "scenario": "config/scenarios/spielberg.yaml",
            },
            "f1tenth_default/tyres.yaml",
        ),
        (
            {
                "simulator": "f1tenth_gym_jax",
                "vehicle": "config/vehicles/f1tenth_gym_limits.yaml",
                "scenario": "config/scenarios/spielberg.yaml",
            },
            "f1tenth_gym_limits/tyres.yaml",
        ),
        (
            {"speed_source": "curvature_schedule"},
            "speed_source:=curvature_schedule",
        ),
        ({"planner": "track_centerline"}, "raceline"),
    ],
)
def test_bringup_2612_map_refuses_what_it_cannot_drive(
    overrides, named
) -> None:
    """BRINGUP-2612: an unknown controller, a car with no tyres.yaml, the
    curvature speed schedule and a centerline with no speeds are each refused
    by name."""
    module, context = _launch_context(
        **{**MAP_CAR, "controller": "map", **overrides}
    )
    with pytest.raises(RuntimeError, match=named):
        module._launch_nodes(context, "", "")

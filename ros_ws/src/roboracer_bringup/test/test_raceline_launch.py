"""raceline.launch.py: the offline optimizer, its live view and its replay."""

import ast
import importlib.util
from pathlib import Path

import pytest
import yaml
from launch import LaunchContext
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
)
from launch.utilities import perform_substitutions
from launch_ros.actions import Node
from roboracer_bringup import visualization
from roboracer_bringup.scenario_parameters import RACELINE_OPTIMIZERS
from test_bringup_contract import _merged

REPOSITORY_ROOT = Path(__file__).parents[1].parents[2]
LAUNCH_FILE = Path(__file__).parents[1] / "launch" / "raceline.launch.py"
RACELINE = REPOSITORY_ROOT / "raceline" / "raceline"
PREFIX = [
    "env",
    "-u",
    "PYTHONPATH",
    "uv",
    "run",
    "--project",
    "raceline",
    "--locked",
    "python",
    "-m",
    "raceline",
]
RUN = {
    "map": "maps/Porto.yaml",
    "start_pose": "0 -1.5 3.14",
    "direction": "cw",
    "vehicle": "config/vehicles/v.yaml",
    "limit_set": "gym-model-std-const-v1",
}


def _description():
    spec = importlib.util.spec_from_file_location(
        "raceline_launch", LAUNCH_FILE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.generate_launch_description()


def _declared() -> dict[str, DeclareLaunchArgument]:
    return {
        e.name: e
        for e in _description()[1].entities
        if isinstance(e, DeclareLaunchArgument)
    }


def _launched(**arguments):
    """(context, actions) from the declared defaults; starts nothing."""
    context = LaunchContext()
    context.launch_configurations.update(arguments)
    actions = []
    for entity in _description()[1].entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, OpaqueFunction):
            actions += entity.execute(context)
    return context, actions


def _commands(context, actions) -> list[list[str]]:
    return [
        [perform_substitutions(context, word) for word in a.cmd]
        for a in actions
        if isinstance(a, ExecuteProcess) and not isinstance(a, Node)
    ]


def _nodes(actions) -> dict:
    return {a._Node__node_executable: a for a in actions if isinstance(a, Node)}


def _relay(context, actions) -> dict:
    return _merged(context, _nodes(actions)["roboracer_bringup_raceline_view"])


def _raceline_parser_flags() -> set[str]:
    """Every flag of raceline's `_parser()`, read from its source: raceline
    is not importable from the ROS environment (ADR 0003)."""
    tree = ast.parse((RACELINE / "__main__.py").read_text(encoding="utf-8"))
    (parser,) = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_parser"
    ]
    return {
        call.args[0].value
        for call in ast.walk(parser)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "add_argument"
    }


def test_bringup_1870_every_argument_is_described_with_its_choices() -> None:
    """BRINGUP-1870: `-s` lists exactly these arguments, each described; the
    viewers are visualization.VIEWERS and the optimizers raceline's own."""
    declared = _declared()
    assert set(declared) == {
        "map",
        "track",
        "start_pose",
        "direction",
        "vehicle",
        "optimizer",
        "limit_set",
        "reference",
        "reprofile_speed",
        "timeout",
        "raceline_args",
        "live_view",
        "visualization",
        "replay",
        "replay_rate",
    }
    for name, argument in declared.items():
        assert argument.description.strip(), name
        assert argument.description != "no description given", name
    assert list(declared["visualization"].choices) == list(
        visualization.VIEWERS
    )
    tree = ast.parse((RACELINE / "optimize.py").read_text(encoding="utf-8"))
    (optimizers,) = [
        n.value
        for n in tree.body
        if isinstance(n, ast.AnnAssign) and n.target.id == "OPTIMIZERS"
    ]
    names = {key.value for key in optimizers.keys}
    assert set(declared["optimizer"].choices) == names
    assert set(RACELINE_OPTIMIZERS) == names


def test_bringup_1871_named_arguments_are_raceline_flags() -> None:
    """BRINGUP-1871: each named argument maps to a flag raceline's parser
    has, reaches the command line, and an empty one passes nothing."""
    module, _ = _description()
    flags = {**module.FLAGS, **module.SWITCHES}
    assert set(flags.values()) <= _raceline_parser_flags()
    assert set(flags) <= set(_declared())
    assert "--live-view" in _raceline_parser_flags()

    (command,) = _commands(
        *_launched(
            **RUN,
            optimizer="tum_mintime",
            reference="line.csv",
            reprofile_speed="true",
            timeout="1800",
            raceline_args="--walls observed --name 'My Porto'",
        )
    )
    given = command[len(PREFIX) :]
    pose = given.index("--start-pose")
    assert given[pose + 1 : pose + 4] == ["0", "-1.5", "3.14"]
    for flag, value in {
        "--map": RUN["map"],
        "--direction": "cw",
        "--vehicle": RUN["vehicle"],
        "--optimizer": "tum_mintime",
        "--limit-set": RUN["limit_set"],
        "--reference": "line.csv",
        "--timeout": "1800",
        "--walls": "observed",
        "--name": "My Porto",
    }.items():
        assert given[given.index(flag) + 1] == value
    assert "--reprofile-speed" in given
    assert "--track" not in given


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({**RUN, "track": "t.yaml"}, "exactly one of map"),
        ({**RUN, "map": ""}, "exactly one of map"),
        ({**RUN, "vehicle": ""}, "vehicle:="),
        ({**RUN, "limit_set": ""}, "limit_set:="),
        ({"replay": "/no/such.jsonl"}, "/no/such.jsonl"),
    ],
)
def test_bringup_1871_an_incomplete_run_is_refused(arguments, message) -> None:
    """BRINGUP-1871: refused at launch by name, not by a viewer left open on
    an optimizer that never started."""
    with pytest.raises(RuntimeError, match=message):
        _launched(**arguments)


def test_bringup_1872_without_the_live_view_only_raceline_runs() -> None:
    """BRINGUP-1872: by default, one process: raceline outside the sourced
    PYTHONPATH (gotcha 24), with no `--live-view`."""
    context, actions = _launched(**RUN)
    assert len(actions) == 1
    (command,) = _commands(context, actions)
    assert command[: len(PREFIX)] == PREFIX
    assert "--live-view" not in command


def test_bringup_1873_the_relay_reads_the_file_raceline_writes() -> None:
    """BRINGUP-1873: both get one path, under log/raceline/live/ and named
    for the map and optimizer; the map is served; the viewer is started."""
    context, actions = _launched(**RUN, live_view="true")
    (command,) = _commands(context, actions)
    jsonl = command[command.index("--live-view") + 1]
    relay = _relay(context, actions)
    assert relay["jsonl"] == jsonl
    assert relay["mode"] == "live"
    assert Path(jsonl).parent == Path("log/raceline/live")
    assert Path(jsonl).name.startswith("Porto-tum_mincurv_iqp-")
    nodes = _nodes(actions)
    assert set(nodes) == {
        "roboracer_bringup_raceline_view",
        "map_server",
        "lifecycle_manager",
        "rviz2",
    }
    served = _merged(context, nodes["map_server"])
    assert served["yaml_filename"] == RUN["map"]


def test_bringup_1873_a_track_run_serves_no_map() -> None:
    """BRINGUP-1873: with track:= there is no grid to serve, and
    `visualization:=none` leaves the relay alone."""
    arguments = {**RUN, "map": "", "track": "config/tracks/porto.yaml"}
    _, actions = _launched(**arguments, live_view="true", visualization="none")
    assert set(_nodes(actions)) == {"roboracer_bringup_raceline_view"}


def test_bringup_1873_foxglove_replaces_rviz() -> None:
    """BRINGUP-1873: `visualization:=foxglove` starts foxglove_bridge, not
    rviz2."""
    _, actions = _launched(**RUN, live_view="true", visualization="foxglove")
    nodes = _nodes(actions)
    assert nodes["foxglove_bridge"]._Node__package == "foxglove_bridge"
    assert "rviz2" not in nodes


def test_bringup_1874_replay_starts_no_optimizer(tmp_path: Path) -> None:
    """BRINGUP-1874: `replay:=` needs no raceline argument and runs none; the
    relay replays that file at `replay_rate`."""
    recording = tmp_path / "x.jsonl"
    recording.write_text("", encoding="utf-8")
    context, actions = _launched(replay=str(recording), replay_rate="2.5")
    assert _commands(context, actions) == []
    relay = _relay(context, actions)
    assert relay["mode"] == "replay"
    assert relay["jsonl"] == str(recording)
    assert relay["rate"] == 2.5


def test_bringup_1873_rviz_shows_the_relays_topic() -> None:
    """BRINGUP-1873: raceline.rviz draws the map and the relay's markers in
    `map`, latched as they are published, so a late RViz shows them."""
    document = yaml.safe_load(
        (
            REPOSITORY_ROOT
            / "ros_ws/src/roboracer_vehicle_description/rviz/raceline.rviz"
        ).read_text(encoding="utf-8")
    )
    manager = document["Visualization Manager"]
    assert manager["Global Options"]["Fixed Frame"] == "map"
    topics = {d["Topic"]["Value"]: d["Topic"] for d in manager["Displays"]}
    assert set(topics) == {"/map", "/raceline_view/markers"}
    for topic in topics.values():
        assert topic["Durability Policy"] == "Transient Local"

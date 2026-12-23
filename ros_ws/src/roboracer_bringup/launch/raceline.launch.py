"""Run the offline raceline optimizer, and watch it work.

Starts `python -m raceline` with the arguments given here. With
`live_view:=true` it also starts the relay that turns the optimizer's
iterations into markers and plots, a viewer, and nav2_map_server on `map` so
the line sits on the map. The relay and the viewer outlive the optimizer, so
the final line stays on screen until Ctrl+C. `replay:=<jsonl>` shows a finished
run again and starts no optimizer.

Run from the repository root: the paths here are relative to the working
directory. Arguments: `ros2 launch roboracer_bringup raceline.launch.py -s`.
"""

import shlex
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from roboracer_bringup import visualization
from roboracer_bringup.scenario_parameters import RACELINE_OPTIMIZERS

# PYTHONPATH is unset because a sourced ROS leaks into the uv venv (gotcha 24).
RACELINE = (
    *("env", "-u", "PYTHONPATH"),
    *("uv", "run", "--project", "raceline", "--locked"),
    *("python", "-m", "raceline"),
)
LIVE_DIRECTORY = Path("log/raceline/live")
# Launch argument to raceline flag; an empty argument passes no flag.
FLAGS = {
    "map": "--map",
    "track": "--track",
    "start_pose": "--start-pose",
    "direction": "--direction",
    "vehicle": "--vehicle",
    "optimizer": "--optimizer",
    "limit_set": "--limit-set",
    "reference": "--reference",
    "timeout": "--timeout",
}
SWITCHES = {"reprofile_speed": "--reprofile-speed"}


def _raceline_flags(value) -> list[str]:
    """raceline's command line; `value(name)` is a launch argument's text."""
    if bool(value("map")) == bool(value("track")):
        raise RuntimeError("give exactly one of map:= and track:=")
    for name in ("vehicle", "limit_set"):
        if not value(name):
            raise RuntimeError(f"{name}:= is required (unless replay:=)")
    flags = []
    for name, flag in FLAGS.items():
        if value(name):
            # start_pose is "x y yaw", three words of one flag.
            words = (
                value(name).split() if name == "start_pose" else [value(name)]
            )
            flags += [flag, *words]
    for name, flag in SWITCHES.items():
        if value(name) == "true":
            flags.append(flag)
    return flags + shlex.split(value("raceline_args"))


def _view(jsonl: str, mode: str, value, rviz_config: str) -> list:
    """The relay on `jsonl`, the map when there is one, and the viewer."""
    nodes = [
        Node(
            package="roboracer_bringup",
            executable="roboracer_bringup_raceline_view",
            name="raceline_view",
            parameters=[
                {
                    "jsonl": jsonl,
                    "mode": mode,
                    "rate": float(value("replay_rate")),
                }
            ],
            output="screen",
        )
    ]
    if value("map"):
        nodes += [
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                parameters=[{"yaml_filename": value("map")}],
                output="screen",
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="raceline_lifecycle_manager",
                parameters=[{"autostart": True, "node_names": ["map_server"]}],
                output="screen",
            ),
        ]
    return nodes + visualization.nodes(
        value("visualization"), rviz_config, False
    )


def _launch_described(context, rviz_config: str) -> list:
    def value(name: str) -> str:
        return LaunchConfiguration(name).perform(context)

    replay = value("replay")
    if replay:
        if not Path(replay).is_file():
            raise RuntimeError(f"replay:= file not found: {replay}")
        return _view(replay, "replay", value, rviz_config)
    command = [*RACELINE, *_raceline_flags(value)]
    if value("live_view") != "true":
        return [ExecuteProcess(cmd=command, output="screen")]
    stem = Path(value("map") or value("track")).stem
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    jsonl = str(LIVE_DIRECTORY / f"{stem}-{value('optimizer')}-{stamp}.jsonl")
    return [
        ExecuteProcess(cmd=[*command, "--live-view", jsonl], output="screen"),
        *_view(jsonl, "live", value, rviz_config),
    ]


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("roboracer_vehicle_description"))
    arguments = {
        "map": (
            "",
            "A map_server YAML to optimize on; exactly one of map and track. "
            "The live view and the replay draw it under the line.",
        ),
        "track": ("", "A committed track YAML, instead of map."),
        "start_pose": (
            "",
            "With map: a pose on the track, as 'x y yaw' (m, m, rad).",
        ),
        "direction": ("", "With map: the driving direction, cw or ccw."),
        "vehicle": ("", "The vehicle file with the limits (required)."),
        "limit_set": (
            "",
            "The folder the record is filed under (required): "
            "<sim>-<source>-<caps>-<grip>[-<qualifier>]-v<N>.",
        ),
        "reference": (
            "",
            "tum_mintime only: seed from this min-curv CSV instead of "
            "computing one.",
        ),
        "timeout": ("", "Seconds each optimizer process may take."),
        "raceline_args": (
            "",
            "Any other `python -m raceline` flags, passed on as written.",
        ),
        "replay": (
            "",
            "A live-view JSONL of a finished run: show it again, and start "
            "no optimizer.",
        ),
        "replay_rate": ("1.0", "The replay's speed; 2.0 is twice as fast."),
    }
    choices = {
        "optimizer": (
            "tum_mincurv_iqp",
            RACELINE_OPTIMIZERS,
            "The optimizer: minimum curvature or minimum time.",
        ),
        "reprofile_speed": (
            "false",
            ("true", "false"),
            "tum_mintime only: re-profile the solved speed on the exported "
            "path.",
        ),
        "live_view": (
            "false",
            ("true", "false"),
            "Show the line at every iteration, and keep the iterations in "
            f"{LIVE_DIRECTORY}/<map>-<optimizer>-<time>.jsonl.",
        ),
        "visualization": (
            "rviz",
            visualization.VIEWERS,
            "The viewer of live_view and replay: rviz on raceline.rviz, "
            "foxglove (foxglove_bridge on ws://localhost:8765, layout "
            "config/foxglove/raceline_view.json), or none.",
        ),
    }
    return LaunchDescription(
        [
            *(
                DeclareLaunchArgument(name, default_value=d, description=text)
                for name, (d, text) in arguments.items()
            ),
            *(
                DeclareLaunchArgument(
                    name, default_value=d, choices=list(c), description=text
                )
                for name, (d, c, text) in choices.items()
            ),
            OpaqueFunction(
                function=_launch_described,
                args=[str(share / "rviz" / "raceline.rviz")],
            ),
        ]
    )

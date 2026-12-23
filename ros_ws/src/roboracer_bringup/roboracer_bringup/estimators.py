"""Launch actions for the pose estimators the bringup can start.

slam_toolbox (jazzy) is a lifecycle node: nothing subscribes, publishes or
broadcasts until it is configured and activated. Its own launch files drive
those transitions with launch events rather than a lifecycle manager, and so
does this module, so the node is active - and publishing - before the
scenario runner's deterministic reset (repo-gotchas #19).

nav2_amcl and nav2_map_server are lifecycle nodes too, but nav2 ships a
manager for exactly this and orders the transitions across both of them
(map_server before amcl, which reads the map on configure). That manager is
used rather than a second hand-rolled copy of the event chain above.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import (
    EmitEvent,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
)
from launch.events import matches_action
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import get_logger
from launch_ros.actions import LifecycleNode, Node
from launch_ros.event_handlers import OnStateTransition
from launch_ros.events.lifecycle import ChangeState
from lifecycle_msgs.msg import Transition

from roboracer_bringup import track_data

LOGGER = get_logger("roboracer_bringup.estimators")

SLAM_TOOLBOX_EXECUTABLES = {
    "mapping": "async_slam_toolbox_node",
    "localization": "localization_slam_toolbox_node",
}


def autostarted(node: LifecycleNode) -> list:
    """`node`, configured on launch and activated once it is inactive."""
    configure = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(node),
            transition_id=Transition.TRANSITION_CONFIGURE,
        )
    )
    activate = RegisterEventHandler(
        OnStateTransition(
            target_lifecycle_node=node,
            start_state="configuring",
            goal_state="inactive",
            entities=[
                EmitEvent(
                    event=ChangeState(
                        lifecycle_node_matcher=matches_action(node),
                        transition_id=Transition.TRANSITION_ACTIVATE,
                    )
                )
            ],
        )
    )
    return [node, activate, configure]


def slam_toolbox(
    mode: str, parameters: list, use_sim_time: bool = True
) -> list:
    """slam_toolbox in `mode` ("mapping" | "localization"), autostarted.

    `use_sim_time` is appended after the yaml, so it wins: the yaml says true,
    which is the gym; a simulator without /clock passes false.
    """
    node = LifecycleNode(
        package="slam_toolbox",
        executable=SLAM_TOOLBOX_EXECUTABLES[mode],
        name="slam_toolbox",
        namespace="",
        parameters=[
            *parameters,
            {"use_lifecycle_manager": False, "use_sim_time": use_sim_time},
        ],
        output="screen",
    )
    return autostarted(node)


def amcl(parameters: list, map_yaml: str, use_sim_time: bool = True) -> list:
    """nav2_amcl localizing against `map_yaml`, served by nav2_map_server.

    The grid is the track's committed survey
    (<data>/tracks/<Map>/maps/<Map>/slam/), named by the caller from the
    scenario, so a run can only ever be localized against its own track.
    `use_sim_time` is appended after the yaml (which says true), so it wins.
    """
    clock = {"use_sim_time": use_sim_time}
    return [
        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            parameters=[*parameters, {"yaml_filename": map_yaml}, clock],
            output="screen",
        ),
        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            parameters=[*parameters, clock],
            output="screen",
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="amcl_lifecycle_manager",
            parameters=[*parameters, clock],
            output="screen",
        ),
    ]


def mola_launch_arguments(
    configuration: str,
    mm_file: str | None = None,
    use_sim_time: bool = True,
) -> dict:
    """The launch arguments of MOLA-LO's ros2-lidar-odometry launch file.

    `configuration` is config/localization/mola_lidar2d.yaml (or the mapping
    copy); a relative `mola_lo_pipeline` in it is relative to that file.
    `mm_file` is the map MOLA localizes on; None, the mapping form, names no
    initial map. Pure: it reads committed files and starts nothing.
    """
    path = Path(configuration).resolve()
    arguments = {
        key: str(value)
        for key, value in yaml.safe_load(path.read_text("utf-8")).items()
    }
    arguments["mola_lo_pipeline"] = str(
        path.parent / arguments["mola_lo_pipeline"]
    )
    if mm_file is not None:
        arguments["mola_initial_map_mm_file"] = mm_file
    # The yaml says "True" (the gym); a simulator without /clock overrides it.
    arguments["use_sim_time"] = str(use_sim_time)
    return arguments


def mola_alignment_arguments(provenance_yaml: str) -> list[str]:
    """`static_transform_publisher` arguments for `map -> mola_map`: the
    provenance's T, which relates MOLA's map frame (wherever its mapping lap
    started) to the world frame. Used to score against ground truth, and the
    only way `/initialpose` (frame `map`) reaches MOLA."""
    transform = yaml.safe_load(Path(provenance_yaml).read_text("utf-8"))[
        "T_map_mola"
    ]
    return [
        "--x",
        str(transform["x"]),
        "--y",
        str(transform["y"]),
        "--z",
        str(transform["z"]),
        "--yaw",
        str(transform["yaw"]),
        "--frame-id",
        "map",
        "--child-frame-id",
        "mola_map",
    ]


def identity_alignment_arguments() -> list[str]:
    """`static_transform_publisher` arguments for an identity
    `map -> mola_map`: a map with no provenance, whose `map` frame is where
    its mapping lap started."""
    return [
        "--x",
        "0.0",
        "--y",
        "0.0",
        "--z",
        "0.0",
        "--yaw",
        "0.0",
        "--frame-id",
        "map",
        "--child-frame-id",
        "mola_map",
    ]


def mola(
    configuration: str,
    track_directory: str,
    use_sim_time: bool = True,
    mm_file: str | None = None,
) -> list:
    """MOLA-LO localizing on the map it built itself for `track_directory`,
    or on `mm_file` when one is given.

    MOLA owns `mola_map -> odom`; the static `map -> mola_map` joins that to
    the world frame (BRINGUP-2010), so the support node's `map -> odom`
    lookup resolves through the chain unchanged. A given `mm_file` is
    aligned by the `<same stem>.yaml` beside it when there is one, else by
    the identity (its `map` is where its mapping lap started), which is
    logged. Reads files only and spawns nothing at description time.
    """
    if mm_file is None:
        mm_file, provenance = track_data.mola_files(Path(track_directory))
        alignment = mola_alignment_arguments(provenance)
    else:
        provenance = Path(mm_file).with_suffix(".yaml")
        if provenance.is_file():
            alignment = mola_alignment_arguments(str(provenance))
        else:
            LOGGER.info(
                f"{mm_file} has no provenance {provenance}: map -> mola_map "
                "is the identity (map is where its mapping lap started)"
            )
            alignment = identity_alignment_arguments()
    share = Path(get_package_share_directory("mola_lidar_odometry"))
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            # The stock executable lives under /opt/ros, so the documented
            # `pkill -f install/roboracer_` never matched it; the name is on its
            # command line (gotcha #10).
            name="roboracer_mola_map_alignment",
            arguments=alignment,
            parameters=[{"use_sim_time": use_sim_time}],
            output="screen",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(share / "ros2-launchs" / "ros2-lidar-odometry.launch.py")
            ),
            launch_arguments=mola_launch_arguments(
                configuration, mm_file, use_sim_time
            ).items(),
        ),
    ]


def mola_mapping(
    configuration: str,
    simplemap_output: str,
    use_sim_time: bool = True,
    publish_into_map: bool = False,
) -> list:
    """MOLA-LO mapping one lap, saving its simplemap to `simplemap_output`.

    `configuration` is config/localization/mola_lidar2d_mapping.yaml. MOLA
    defines the frame here, so there is no alignment publisher and no initial
    map. `MOLA_SIMPLEMAP_OUTPUT` is an environment variable the pipeline reads
    (pipelines/blocks/simplemap.yaml), not a launch argument. The time base
    (`use_sim_time`) defaults to True, the gym's and the yaml's; a simulator
    without /clock passes False. Reads committed files only
    and spawns nothing at description time.

    `publish_into_map` (slam.launch.py, where nothing else owns `map ->
    odom`): MOLA owns `mola_map -> odom` and an identity `map -> mola_map`
    joins it to `map`, the tree MOLA localization has, so every method shows
    in RViz's fixed frame `map`. Off (mola_mapping.launch.py beside the
    ground-truth stack, which owns `map -> odom`), MOLA keeps `mola_odom`.
    """
    share = Path(get_package_share_directory("mola_lidar_odometry"))
    arguments = mola_launch_arguments(configuration, None, use_sim_time)
    actions = []
    if publish_into_map:
        arguments["mola_bridge_odometry_frame"] = "odom"
        actions.append(
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="roboracer_mola_map_alignment",  # gotcha #10
                arguments=identity_alignment_arguments(),
                parameters=[{"use_sim_time": use_sim_time}],
                output="screen",
            )
        )
    return [
        SetEnvironmentVariable("MOLA_SIMPLEMAP_OUTPUT", simplemap_output),
        *actions,
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                str(share / "ros2-launchs" / "ros2-lidar-odometry.launch.py")
            ),
            launch_arguments=arguments.items(),
        ),
    ]

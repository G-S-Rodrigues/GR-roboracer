"""The viewer slam.launch.py, roboracer-qualifying.launch.py and
raceline.launch.py start beside the graph."""

from launch_ros.actions import Node

VIEWERS = ("rviz", "foxglove", "none")


def nodes(kind: str, rviz_config: str, use_sim_time: bool) -> list:
    """The nodes `visualization:=<kind>` adds; none for `none`.

    Every member of VIEWERS has a branch here: one added to the choices
    without one is refused rather than silently starting nothing.
    """
    if kind == "none":
        return []
    if kind == "rviz":
        return [
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_config],
                parameters=[{"use_sim_time": use_sim_time}],
            )
        ]
    if kind == "foxglove":
        # A websocket server on its default port, 8765; the Foxglove app
        # connects to it, so `rviz_config` does not apply.
        return [
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                parameters=[{"use_sim_time": use_sim_time}],
            )
        ]
    raise RuntimeError(
        f"visualization:={kind} is not one of {', '.join(VIEWERS)}"
    )

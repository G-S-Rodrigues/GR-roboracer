"""The viewer slam.launch.py, roboracer-qualifying.launch.py and
raceline.launch.py start beside the graph."""

from launch_ros.actions import Node

VIEWERS = ("rviz", "foxglove", "none")

# Not foxglove_bridge's default 8765: GR-roboracer-3d's simulator container
# publishes 8765 and 8766 on the same host. docker-compose.yaml publishes this
# one from `dev`.
FOXGLOVE_PORT = 8767
FOXGLOVE_URL = f"ws://localhost:{FOXGLOVE_PORT}"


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
        # A websocket server; the Foxglove app connects to it at FOXGLOVE_URL,
        # so `rviz_config` does not apply.
        return [
            Node(
                package="foxglove_bridge",
                executable="foxglove_bridge",
                parameters=[
                    {"use_sim_time": use_sim_time, "port": FOXGLOVE_PORT}
                ],
            )
        ]
    raise RuntimeError(
        f"visualization:={kind} is not one of {', '.join(VIEWERS)}"
    )

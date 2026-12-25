"""The Foxglove viewer's port."""

from pathlib import Path

from launch import LaunchContext
from roboracer_bringup import visualization
from test_bringup_contract import _merged

LAUNCH = Path(__file__).parents[1] / "launch"


def test_bringup_1875_foxglove_bridge_listens_on_the_named_port() -> None:
    """BRINGUP-1875: foxglove_bridge gets FOXGLOVE_PORT, which is not its
    default 8765 (the 3D simulator's replay viewer publishes that one), and
    both launch files' help names the port through FOXGLOVE_URL."""
    (bridge,) = visualization.nodes("foxglove", "", False)
    parameters = _merged(LaunchContext(), bridge)
    assert parameters["port"] == visualization.FOXGLOVE_PORT
    assert visualization.FOXGLOVE_PORT not in (8765, 8766)
    assert visualization.FOXGLOVE_URL.endswith(
        f"localhost:{visualization.FOXGLOVE_PORT}"
    )
    for name in ("slam.launch.py", "raceline.launch.py"):
        text = (LAUNCH / name).read_text()
        assert "visualization.FOXGLOVE_URL" in text, name
        assert "ws://localhost" not in text, name

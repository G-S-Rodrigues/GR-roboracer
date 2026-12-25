"""Guard on the ports `dev` publishes to the host.

A plain file parse, like test_autodrive_compose.py: there is no docker CLI in
`dev`, so what is checked is the text, not what compose resolves it to.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE = REPO_ROOT / "docker" / "docker-compose.yaml"
VIEWER = (
    REPO_ROOT
    / "ros_ws/src/roboracer_bringup/roboracer_bringup/visualization.py"
)
DOCS = REPO_ROOT / "docs" / "configuration.md"


def test_check_3120_dev_publishes_the_foxglove_port_on_loopback_only() -> None:
    """CHECK-3120: `dev` publishes the port foxglove_bridge listens on
    (FOXGLOVE_PORT), and the docs name the same one, so their address works
    from the host. Every port `dev` publishes is bound to 127.0.0.1: the
    bridge has no authentication."""
    match = re.search(r"^FOXGLOVE_PORT = (\d+)$", VIEWER.read_text(), re.M)
    assert match, "no FOXGLOVE_PORT in visualization.py"
    port = match[1]
    services = yaml.safe_load(COMPOSE.read_text())["services"]
    ports = services["dev"].get("ports", [])
    assert f"127.0.0.1:{port}:{port}" in ports, ports
    assert all(str(p).startswith("127.0.0.1:") for p in ports), ports
    named = re.findall(r"ws://localhost:(\d+)", DOCS.read_text())
    assert named and set(named) == {port}, named

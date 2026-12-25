"""BRINGUP-1865: the relay node stops cleanly on the launcher's SIGINT."""

from roboracer_bringup import raceline_view_node, support_node


class _Node:
    def __init__(self) -> None:
        self.destroyed = False

    def destroy_node(self) -> None:
        self.destroyed = True


def test_bringup_1865_main_uses_the_shared_sigint_handling(monkeypatch) -> None:
    """BRINGUP-1865: main installs rclpy's SIGINT ownership before init,
    spins through support_node.spin_until_shutdown (a take after shutdown is
    a clean stop, BRINGUP-1070) and destroys the node on the way out."""
    calls: list[str] = []
    node = _Node()
    monkeypatch.setattr(
        raceline_view_node,
        "let_rclpy_own_sigint",
        lambda: calls.append("sigint"),
    )
    monkeypatch.setattr(
        raceline_view_node.rclpy,
        "init",
        lambda args=None: calls.append("init"),
    )
    monkeypatch.setattr(raceline_view_node, "RacelineViewNode", lambda: node)
    monkeypatch.setattr(
        raceline_view_node,
        "spin_until_shutdown",
        lambda n: calls.append("spin") if n is node else None,
    )
    monkeypatch.setattr(raceline_view_node.rclpy, "ok", lambda: False)
    raceline_view_node.main([])
    assert calls == ["sigint", "init", "spin"]
    assert node.destroyed


def test_bringup_1865_shared_helpers_are_support_nodes() -> None:
    """BRINGUP-1865: the node imports support_node's helpers, not copies."""
    assert (
        raceline_view_node.let_rclpy_own_sigint
        is support_node.let_rclpy_own_sigint
    )
    assert (
        raceline_view_node.spin_until_shutdown
        is support_node.spin_until_shutdown
    )

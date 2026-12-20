import math

import pytest
from roboracer_bringup.support_node import _planar_compose, _planar_correction


def _compose(first, second):
    x, y, yaw = first
    return (
        x + math.cos(yaw) * second[0] - math.sin(yaw) * second[1],
        y + math.sin(yaw) * second[0] + math.cos(yaw) * second[1],
        yaw + second[2],
    )


@pytest.mark.parametrize(
    ("truth", "dead_reckoning"),
    [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((10.0, -2.0, 0.3), (10.0, -2.0, 0.3)),
        ((10.0, -2.0, 0.3), (10.4, -1.7, 0.25)),
        ((-3.0, 5.0, -2.9), (-2.1, 4.2, 3.0)),
    ],
)
def test_bringup_1020_map_odom_composes_dead_reckoning_to_truth(
    truth, dead_reckoning
) -> None:
    """BRINGUP-1020: the support node's map -> odom, composed with the sim's
    odom -> base_link dead reckoning, is exactly the ground-truth pose, and
    identity when the two agree.

    The numeric half of repo-gotchas #16: identity here would leave the
    vehicle on its drifting estimate, and the ground-truth pose here would
    double-count it; both look like a working TF tree.
    """
    correction = _planar_correction(truth, dead_reckoning)
    composed = _compose(correction, dead_reckoning)

    assert composed[0] == pytest.approx(truth[0], abs=1e-12)
    assert composed[1] == pytest.approx(truth[1], abs=1e-12)
    assert math.remainder(composed[2] - truth[2], 2 * math.pi) == (
        pytest.approx(0.0, abs=1e-12)
    )
    if truth == dead_reckoning:
        assert correction == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)


@pytest.mark.parametrize(
    ("map_to_odom", "dead_reckoning", "expected"),
    [
        ((0.0, 0.0, 0.0), (4.0, -1.0, 0.7), (4.0, -1.0, 0.7)),
        ((1.0, 2.0, 0.0), (4.0, -1.0, 0.7), (5.0, 1.0, 0.7)),
        (
            (1.0, 2.0, math.pi / 2),
            (4.0, -1.0, 0.7),
            (2.0, 6.0, 0.7 + math.pi / 2),
        ),
    ],
)
def test_bringup_1040_composed_estimate_is_map_to_odom_after_odometry(
    map_to_odom, dead_reckoning, expected
) -> None:
    """BRINGUP-1040: the pose the controller drives on under an estimator is
    (map -> odom) composed with the /odom dead reckoning - the same chain as
    map -> odom -> base_link in TF, so it cannot disagree with RViz. With
    the ground-truth correction it is exactly the ground-truth pose.
    """
    composed = _planar_compose(map_to_odom, dead_reckoning)

    assert composed[0] == pytest.approx(expected[0], abs=1e-12)
    assert composed[1] == pytest.approx(expected[1], abs=1e-12)
    assert math.remainder(composed[2] - expected[2], 2 * math.pi) == (
        pytest.approx(0.0, abs=1e-12)
    )
    truth = (10.0, -2.0, 0.3)
    correction = _planar_correction(truth, dead_reckoning)
    assert _planar_compose(correction, dead_reckoning) == pytest.approx(
        truth, abs=1e-12
    )

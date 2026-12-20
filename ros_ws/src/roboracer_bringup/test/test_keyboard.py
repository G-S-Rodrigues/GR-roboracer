"""keyboard.py: held arrow keys to /key_vel targets, ROS- and Tk-free."""

import pytest
from roboracer_bringup import keyboard

GAINS = keyboard.Gains(speed=1.0, reverse_speed=0.5, steering=0.35)


def test_bringup_2040_up_and_left_held_together_drive_forward_left() -> None:
    """BRINGUP-2040: Up held, then Left pressed: the car keeps the forward
    target and adds steering (the terminal key_teleop dropped Up)."""
    held = keyboard.HeldKeys()
    held.press("Up")
    assert keyboard.targets(held, GAINS) == (1.0, 0.0)
    held.press("Left")
    assert keyboard.targets(held, GAINS) == (1.0, 0.35)
    held.release("Left")
    assert keyboard.targets(held, GAINS) == (1.0, 0.0)
    held.release("Up")
    assert keyboard.targets(held, GAINS) == (0.0, 0.0)


def test_bringup_2040_down_reverses_right_steers_negative() -> None:
    """BRINGUP-2040: Down is the reverse speed, Right a negative angle
    (angular.z is the steering angle, left positive)."""
    held = keyboard.HeldKeys()
    held.press("Down")
    held.press("Right")
    assert keyboard.targets(held, GAINS) == (-0.5, -0.35)


@pytest.mark.parametrize("pair", [("Up", "Down"), ("Left", "Right")])
def test_bringup_2040_opposite_keys_cancel(pair: tuple) -> None:
    """BRINGUP-2040: both keys of one axis held give zero on that axis."""
    held = keyboard.HeldKeys()
    for key in pair:
        held.press(key)
    assert keyboard.targets(held, GAINS) == (0.0, 0.0)


def test_bringup_2040_other_keys_and_clear() -> None:
    """BRINGUP-2040: a non-arrow key is ignored; clear() (focus lost)
    drops every held key."""
    held = keyboard.HeldKeys()
    held.press("a")
    assert keyboard.targets(held, GAINS) == (0.0, 0.0)
    held.press("Up")
    held.press("Left")
    held.clear()
    assert keyboard.targets(held, GAINS) == (0.0, 0.0)


def test_bringup_2040_a_release_followed_by_a_press_is_autorepeat() -> None:
    """BRINGUP-2040: X11 auto-repeat sends release+press pairs; a release
    only counts once no press of that key came within the debounce."""
    debounce = keyboard.Debounce(window=0.05)
    assert debounce.release("Up", now=1.00) is None
    assert debounce.press("Up", now=1.01) == "Up"  # repeat: still held
    assert debounce.due(now=1.10) == []
    assert debounce.release("Up", now=2.00) is None
    assert debounce.due(now=2.03) == []
    assert debounce.due(now=2.06) == ["Up"]  # a real release
    assert debounce.due(now=2.20) == []

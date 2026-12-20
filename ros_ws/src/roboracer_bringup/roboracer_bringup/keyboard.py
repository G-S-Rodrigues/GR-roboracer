"""Held arrow keys to /key_vel targets. ROS- and Tk-free.

A terminal reports only the last key held, so key_teleop drops Up the moment
Left is pressed. A window gets press and release events for every key, so
`HeldKeys` can hold Up and Left together. X11 auto-repeat sends a release
and a press for a held key; `Debounce` treats a release followed by a press
of the same key within `window` seconds as the key still held.
"""

from dataclasses import dataclass, field

ARROWS = ("Up", "Down", "Left", "Right")


@dataclass(frozen=True)
class Gains:
    """What a held key asks for; the teleop node's limiter still caps it."""

    speed: float  # m/s, Up
    reverse_speed: float  # m/s, positive, Down
    steering: float  # rad, Left (+) / Right (-)


@dataclass
class HeldKeys:
    keys: set = field(default_factory=set)

    def press(self, key: str) -> None:
        if key in ARROWS:
            self.keys.add(key)

    def release(self, key: str) -> None:
        self.keys.discard(key)

    def clear(self) -> None:
        self.keys.clear()


def targets(held: HeldKeys, gains: Gains) -> tuple:
    """(linear.x, angular.z): speed in m/s and steering angle in rad."""
    keys = held.keys
    speed = (gains.speed if "Up" in keys else 0.0) - (
        gains.reverse_speed if "Down" in keys else 0.0
    )
    if "Up" in keys and "Down" in keys:
        speed = 0.0
    steering = (gains.steering if "Left" in keys else 0.0) - (
        gains.steering if "Right" in keys else 0.0
    )
    return (speed, steering)


@dataclass
class Debounce:
    """Delays each release by `window` s and drops it if the key is pressed
    again first (auto-repeat)."""

    window: float
    pending: dict = field(default_factory=dict)  # key -> release time

    def press(self, key: str, now: float) -> str:
        self.pending.pop(key, None)
        return key

    def release(self, key: str, now: float) -> None:
        self.pending[key] = now
        return None

    def due(self, now: float) -> list:
        """The keys whose release is real by `now`, each reported once."""
        done = [k for k, t in self.pending.items() if now - t >= self.window]
        for key in done:
            del self.pending[key]
        return done

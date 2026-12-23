"""raceline_view: the live-view relay's ROS-free core.

Tails raceline's schema-v1 JSONL (``raceline/tum_env/live_sink.py`` and
``raceline/raceline/live_view.py`` write it) and turns each record into a
``MarkerArray`` in frame ``map``. It imports message types only, no rclpy, so
tier 1 tests it without a graph.

The point count of a line may change between iterations, even within a stage:
every ``iter`` line is drawn from its own record. Only the colour scale (v or
|kappa|) is fixed per stage, from the stage's first record.
"""

import json
import math
from collections import deque
from pathlib import Path

from geometry_msgs.msg import Point
from roboracer_interfaces.msg import RacelineIteration
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

SCHEMA_VERSION = 1
FRAME = "map"
GHOST_ALPHA = 0.3


class JsonlTail:
    """Incremental reader: ``poll()`` returns the records appended since.

    A trailing partial line stays buffered until its newline arrives
    (gotcha 47). The manifest is checked, not returned.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._offset = 0
        self._buffer = b""

    def poll(self) -> list[dict]:
        try:
            with self.path.open("rb") as f:
                f.seek(self._offset)
                chunk = f.read()
        except FileNotFoundError:
            return []
        self._offset += len(chunk)
        self._buffer += chunk
        *lines, self._buffer = self._buffer.split(b"\n")
        records = []
        for raw in lines:
            if not raw.strip():
                continue
            record = json.loads(raw)
            if record.get("record_type") == "manifest":
                version = record.get("schema_version")
                if version != SCHEMA_VERSION:
                    raise ValueError(
                        f"unknown schema_version {version!r} in {self.path}"
                        f" (this relay reads {SCHEMA_VERSION})"
                    )
                continue
            records.append(record)
        return records


class Pacer:
    """Replay delays: the `t_wall` gap to the previous record, over `rate`."""

    def __init__(self, rate: float) -> None:
        if not rate > 0.0:
            raise ValueError(f"replay rate must be > 0, got {rate}")
        self.rate = rate
        self._last = None

    def delay(self, t_wall: float) -> float:
        last, self._last = self._last, t_wall
        if last is None:
            return 0.0
        return max(0.0, (t_wall - last) / self.rate)


class Replay:
    """The records of a finished file, released on their own clock.

    Each record is due its `t_wall` gap after the previous one was *due*, not
    after it was released, so a slow tick releases several and never drifts.
    """

    def __init__(self, rate: float) -> None:
        self._pacer = Pacer(rate)
        self._pending: deque[dict] = deque()
        self._due: float | None = None  # when the head record is due
        self._clock: float | None = None  # when the last one was due

    def extend(self, records: list[dict]) -> None:
        self._pending.extend(records)

    def release(self, now: float) -> list[dict]:
        """The records due by `now` (s, monotonic), in order."""
        released = []
        while self._pending:
            if self._due is None:
                start = now if self._clock is None else self._clock
                gap = self._pacer.delay(self._pending[0]["t_wall"])
                self._due = start + gap
            if now < self._due:
                break
            released.append(self._pending.popleft())
            self._clock, self._due = self._due, None
        return released


class ViewState:
    """What the view holds between records."""

    def __init__(self) -> None:
        self.scale: dict[str, tuple[float, float]] = {}
        self.last_line: list | None = None
        self.scene: dict[str, Marker] = {}


def _colour(r, g, b, a=1.0) -> ColorRGBA:
    return ColorRGBA(r=float(r), g=float(g), b=float(b), a=float(a))


def _ramp(t: float) -> ColorRGBA:
    """Blue (low) through green to red (high), t in [0, 1]."""
    t = min(max(t, 0.0), 1.0)
    if t < 0.5:
        return _colour(0.0, 2 * t, 1.0 - 2 * t)
    return _colour(2 * t - 1.0, 2 - 2 * t, 0.0)


def _points(xy) -> list[Point]:
    return [Point(x=float(p[0]), y=float(p[1]), z=0.0) for p in xy]


def _strip(ns, xy, colour, width) -> Marker:
    m = Marker()
    m.header.frame_id = FRAME
    m.ns = ns
    m.id = 0
    m.type = Marker.LINE_STRIP
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    m.scale.x = width
    m.color = colour
    m.points = _points(xy)
    return m


def _values(record: dict):
    if "v" in record:
        return record["v"]
    if "kappa" in record:
        return [None if k is None else abs(k) for k in record["kappa"]]
    return None


def _finite(x) -> bool:
    return x is not None and math.isfinite(x)


def _iter_line(record: dict, state: ViewState) -> Marker:
    xy = record["xy"]
    values = _values(record)
    marker = _strip("iter", xy, _colour(1, 1, 1), 0.08)
    if values is None:
        return marker
    stage = record["stage"]
    if stage not in state.scale:
        finite = [x for x in values if _finite(x)]
        if finite:
            state.scale[stage] = (min(finite), max(finite))
    lo, hi = state.scale.get(stage, (0.0, 0.0))
    span = hi - lo
    marker.colors = [
        _ramp(0.0 if not _finite(x) or span <= 0.0 else (x - lo) / span)
        for x in values
    ]
    return marker


def markers(record: dict, state: ViewState) -> MarkerArray:
    """Update ``state`` with ``record``; return the whole current scene.

    The scene is returned whole so a late viewer of a depth-1 latched topic
    still gets the bounds and ghosts. ``bounds`` markers change only on a
    ``bounds`` record.
    """
    kind = record.get("kind")
    scene = state.scene
    if kind == "iter":
        scene["iter"] = _iter_line(record, state)
        state.last_line = record["xy"]
    elif kind == "bounds":
        for key, rgb in (
            ("left", (0.9, 0.9, 0.9)),
            ("right", (0.9, 0.9, 0.9)),
            ("corridor_left", (0.2, 0.8, 0.8)),
            ("corridor_right", (0.2, 0.8, 0.8)),
        ):
            name = key if key.startswith("corridor") else f"bounds_{key}"
            scene[name] = _strip(name, record[key], _colour(*rgb), 0.03)
    elif kind == "reference":
        scene["reference"] = _strip(
            "reference", record["xy"], _colour(1, 1, 1, GHOST_ALPHA), 0.05
        )
    elif kind in ("pass_end", "stage_end") and state.last_line is not None:
        scene["ghost"] = _strip(
            "ghost", state.last_line, _colour(1, 0.6, 0, GHOST_ALPHA), 0.05
        )
    array = MarkerArray()
    array.markers = list(scene.values())
    return array


def iteration(record: dict) -> RacelineIteration:
    """The plot message of an ``iter`` record; the caller stamps the header.

    A field the record lacks, or carries as null, is NaN.
    """
    message = RacelineIteration()
    message.stage = record["stage"]
    message.iter = int(record["iter"])
    for name in (
        "objective",
        "lap_time",
        "max_violation",
        "curv_error_max",
        "dt_iter",
    ):
        value = record.get(name)
        setattr(message, name, float("nan") if value is None else float(value))
    return message

"""Pictures of a committed raceline: ``python -m raceline.draw LINE [...]``.

One line gives four panels: planned speed on the map, what the car is doing,
speed along the lap and tyre grip along the lap. Several lines of one track,
or driven positions (``--driven``), give the lines drawn together on the map,
with the tightest corner enlarged under it for the driven ones.

``raceline.diagnose`` asks whether a line is feasible and what binds it; this
asks what the lap looks like. The speeds, curvature and lateral limit come
from ``verify.profile``, as there. The map, vehicle and drag are the ones the
line's own ``raceline.yaml`` names. The closest wall is measured to the
occupied cell squares of the original map, not to the verifier's cleaned
walls: it is ``limits.md``'s "Closest approach".
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from raceline import verify
from raceline.__main__ import PACKAGE, _sha256
from raceline.extract import OccupancyGrid, load_map
from raceline.geometry import cell_edge_distance
from raceline.optimize import load_raceline_csv
from raceline.vehicle import load_vehicle

TIGHT_RADIUS = 1.3  # m, the default of --tight-radius
MODE_ACCEL = 0.5  # m/s^2: beyond this the car is slowing or speeding up
CORNER_REACH = 1.2  # m: a corner's slowest point is the slowest this near it
CORNER_GAP = 2.0  # m: between two numbered corners
CORNER_DIP = 0.05  # m/s: less than this below its surroundings is no corner
# A driven step is a jump when it is longer than the fastest the car could go
# for its duration plus this much position noise; a longer pause also breaks.
JUMP_SLACK = 0.1  # m
JUMP_PAUSE = 0.5  # s
ZOOM_REACH = 3.5  # m of lap each side of the enlarged corner
MODES = {
    "brake": ("#d62828", "slowing down"),
    "drive": ("#1f77d0", "speeding up"),
    "hold": ("#8a8a8a", "holding speed"),
}
LINE_COLOURS = ("#1f77d0", "#e36414", "#2a9d8f", "#7b2cbf", "#c1121f")
TIGHT_COLOUR, CLOSEST_COLOUR = "#ffb703", "#7b2cbf"


@dataclass
class Line:
    """One committed line and what its record says about it."""

    folder: Path
    track: str
    limit_set: str
    optimizer: str
    lap: float | None  # s, the record's estimate, where it has one
    length: float  # m, the closing step included
    s: np.ndarray
    xy: np.ndarray
    v: np.ndarray
    a: np.ndarray
    kappa: np.ndarray
    ay_limit: np.ndarray  # the GGV's lateral limit at each speed
    drag: float | None  # 1/s, the record's shared-grip drag
    grip: np.ndarray  # hypot(v^2 kappa, a + drag v)
    grid: OccupancyGrid  # the original map
    map_sha: str
    tyres: Path
    notes: list[str] = field(default_factory=list)


def _root(folder: Path, needed: Sequence[str]) -> Path:
    """The tree the record's repo-relative paths are read from: the nearest
    parent of the line that holds them, else this package's."""
    missing = {
        base: [name for name in needed if not (base / name).is_file()]
        for base in (*folder.resolve().parents, PACKAGE.parent)
    }
    base = min(missing, key=lambda b: len(missing[b]))
    if missing[base]:
        names = ", ".join(str(base / name) for name in missing[base])
        raise ValueError(f"not found: {names}")
    return base


def _mapping(path: Path) -> dict:
    try:
        document = yaml.safe_load(path.read_text())
    except yaml.YAMLError as err:
        raise ValueError(f"{path}: broken yaml: {err}") from err
    if not isinstance(document, dict):
        raise ValueError(f"{path}: not a yaml mapping")
    return document


def load(path: Path) -> Line:
    """A line from its folder or its ``raceline.csv``."""
    path = Path(path)
    csv = path / "raceline.csv" if path.is_dir() else path
    if csv.name != "raceline.csv":
        raise ValueError(f"{csv}: give a line's folder or its raceline.csv")
    record = _mapping(csv.parent / "raceline.yaml")
    try:
        return _load(csv, record)
    except (KeyError, TypeError, AttributeError) as err:
        raise ValueError(
            f"{csv.parent / 'raceline.yaml'}, or a yaml it names, is "
            f"incomplete: {type(err).__name__}: {err}"
        ) from err


def _load(csv: Path, record: dict) -> Line:
    original = record.get("ground_truth_map") or record["source"]
    vehicle_record = record["vehicle"]
    base = _root(csv.parent, (original["path"], vehicle_record["path"]))
    map_yaml = base / original["path"]
    vehicle_yaml = base / vehicle_record["path"]
    image = map_yaml.parent / _mapping(map_yaml)["image"]
    _mapping(vehicle_yaml)
    vehicle = load_vehicle(vehicle_yaml)
    grid = load_map(map_yaml)
    notes = [
        f"the {what} changed since this line was made"
        for what, file, recorded in (
            ("map image", image, original.get("image_sha256")),
            ("map yaml", map_yaml, original.get("sha256")),
            ("vehicle file", vehicle_yaml, vehicle_record.get("sha256")),
            ("ggv.csv", vehicle.ggv_path, vehicle_record.get("ggv_sha256")),
        )
        if recorded and _sha256(file) != recorded
    ]
    try:
        line = load_raceline_csv(csv)
        columns = [line.s, line.xy, line.v, line.a, line.kappa]
        if not all(np.isfinite(column).all() for column in columns):
            raise ValueError("a value is NaN or infinite")
    except (ValueError, IndexError) as err:
        raise ValueError(f"{csv}: {err}") from err
    prof = verify.profile(line, vehicle, [])
    reprofile = record["parameters"].get("speed_reprofile") or {}
    drag = (reprofile.get("shared_grip") or {}).get("linear_drag")
    v, a, kappa = prof["v"], prof["a"], prof["kappa"]
    closing = float(np.hypot(*(line.xy[0] - line.xy[-1])))
    return Line(
        folder=csv.parent,
        track=record["track"],
        limit_set=record["limit_set"],
        optimizer=record["optimizer"],
        lap=(record.get("report") or {}).get("lap_estimate_s"),
        length=float(line.s[-1]) + closing,
        s=prof["s"],
        xy=line.xy,
        v=v,
        a=a,
        kappa=kappa,
        ay_limit=prof["ay_limit"],
        drag=drag,
        grip=np.hypot(v**2 * kappa, a + (drag or 0.0) * v),
        grid=grid,
        map_sha=original.get("image_sha256") or str(image),
        tyres=vehicle_yaml.with_suffix("") / "tyres.yaml",
        notes=notes,
    )


def _lap(line: Line) -> str:
    if line.lap is None:
        return "no lap estimate in the record"
    return f"planned lap {line.lap:.2f} s"


def closest_wall(line: Line) -> tuple[float, int, np.ndarray]:
    """(distance, line index, cell centre) of the closest approach to an
    occupied cell square of the original map."""
    cells = verify.observed_cells(line.grid, "original map")
    distance = cell_edge_distance(line.xy, cells.centres, cells.resolution)
    i = int(np.argmin(distance))
    gap = np.abs(cells.centres - line.xy[i]) - cells.resolution / 2.0
    k = int(np.argmin(np.hypot(*np.maximum(gap, 0.0).T)))
    return float(distance[i]), i, cells.centres[k]


def grip_title(line: Line) -> str:
    title = "Tyre grip used along the lap"
    if line.drag is None:
        return (
            f"{title} (drag is not taken out)\nThe line does not share its "
            "grip: the area may pass the limit"
        )
    return f"{title} (drag of {line.drag:g} v taken out)"


def limit_text(line: Line) -> str:
    low, high = f"{line.ay_limit.min():.3g}", f"{line.ay_limit.max():.3g}"
    value = low if low == high else f"{low} to {high}"
    kind = "planned" if line.drag is not None else "lateral"
    return f"{kind} grip limit {value}"


def tight_label(line: Line) -> str:
    """The legend of the tight corners. Only the measured car has a
    ``tyres.yaml``; its planned grip was not reached in corners this tight."""
    label = f"corner tighter than {TIGHT_RADIUS:g} m"
    if line.tyres.is_file():
        return f"{label} (no such grip has been measured there)"
    return label


def _lap_distance(a, b, length: float):
    d = np.abs(a - b)
    return np.minimum(d, length - d)


def slow_corners(s: np.ndarray, v: np.ndarray, length: float) -> list[int]:
    """One index per corner: the local speed minima, the slowest kept where
    two are within ``CORNER_GAP``."""
    found = []
    for i in range(len(v)):
        near = v[_lap_distance(s, s[i], length) <= CORNER_REACH]
        if v[i] <= near.min() and near.max() - v[i] >= CORNER_DIP:
            found.append(i)
    kept: list[int] = []
    for i in sorted(found, key=lambda i: v[i]):
        if all(_lap_distance(s[i], s[j], length) > CORNER_GAP for j in kept):
            kept.append(i)
    return sorted(kept)


def modes(a: np.ndarray) -> np.ndarray:
    return np.where(
        a < -MODE_ACCEL, "brake", np.where(a > MODE_ACCEL, "drive", "hold")
    )


def labels(lines: Sequence[Line]) -> list[str]:
    """Each line's name by the words the others do not share."""
    words = [[li.optimizer, *li.limit_set.split("-")] for li in lines]
    common = set(words[0]).intersection(*words[1:]) if len(lines) > 1 else []
    out = ["-".join(w for w in own if w not in common) for own in words]
    if len(set(out)) < len(out) or not all(out):
        return [f"line {n + 1}" for n in range(len(lines))]
    return out


def check_same_track(lines: Sequence[Line]) -> None:
    first = lines[0]
    for line in lines[1:]:
        if (line.track, line.map_sha) != (first.track, first.map_sha):
            raise ValueError(
                f"not the same track and map: {first.folder} ({first.track}) "
                f"and {line.folder} ({line.track})"
            )


def read_driven(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``time,x,y`` rows (seconds, map metres); a header line is skipped."""
    wrong = f"{path}: expected rows of time,x,y, finite and time not falling"
    try:
        text = Path(path).read_text().splitlines()
        rows = [row.split(",") for row in text if row.strip()]
        if rows and rows[0][0].strip() in ("t", "time"):
            rows = rows[1:]
        data = np.array(rows, dtype=float)
    except ValueError as err:
        raise ValueError(f"{wrong}: {err}") from err
    if data.ndim != 2 or data.shape[1] != 3:
        raise ValueError(wrong)
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) < 0):
        raise ValueError(wrong)
    return data[:, 0], data[:, 1:]


def break_jumps(
    t: np.ndarray, xy: np.ndarray, max_speed: float
) -> list[np.ndarray]:
    """The trace cut where the car could not have moved that far (the
    simulator putting it back after a hit) or where the record pauses."""
    dt = np.diff(t)
    step = np.hypot(*np.diff(xy, axis=0).T)
    jump = step > max_speed * np.maximum(dt, 0.0) + JUMP_SLACK
    return np.split(xy, np.flatnonzero(jump | (dt > JUMP_PAUSE)) + 1)


def driven_trace(path: Path, lines: Sequence[Line]) -> list[np.ndarray]:
    """A driven CSV in pieces, cut at what these lines' car could not move."""
    fastest = max(line.v.max() for line in lines)
    return break_jumps(*read_driven(path), 1.5 * fastest)


def default_out(lines: Sequence[Line], driven: bool) -> Path:
    stem = "__".join(f"{li.optimizer}-{li.limit_set}" for li in lines)
    log = PACKAGE.parent / "log" / "raceline" / lines[0].track / "draw"
    return log / f"{stem}{'-driven' if driven else ''}.png"


def _wrap(text: str) -> str:
    """A long title or label on several lines: it must not squeeze the map."""
    return "\n".join(textwrap.fill(part, 90) for part in str(text).split("\n"))


# --- drawing -----------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def _halo():
    from matplotlib import patheffects

    return [patheffects.withStroke(linewidth=3.5, foreground="white")]


def _closed(xy: np.ndarray) -> np.ndarray:
    return np.vstack([xy, xy[:1]])


def _segments(xy: np.ndarray) -> np.ndarray:
    return np.stack([xy, np.roll(xy, -1, axis=0)], axis=1)


def _draw_map(ax, grid: OccupancyGrid) -> None:
    occupied = grid.data == 100
    rgba = np.zeros((*occupied.shape, 4))
    rgba[occupied] = (0.12, 0.12, 0.12, 1.0)
    h, w = occupied.shape
    x, y, r = grid.origin.x, grid.origin.y, grid.resolution
    ax.imshow(
        rgba,
        extent=(x, x + w * r, y, y + h * r),
        origin="lower",
        interpolation="nearest",
        zorder=1,
    )
    ax.set_aspect("equal")


def _extent(line: Line, pad: float = 1.6) -> tuple[float, float, float, float]:
    low, high = line.xy.min(axis=0) - pad, line.xy.max(axis=0) + pad
    return low[0], high[0], low[1], high[1]


def _frame(ax, line: Line) -> None:
    x0, x1, y0, y1 = _extent(line)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    metres = 2 if x1 - x0 < 40 else 10
    left, up = x0 + 0.015 * (x1 - x0), y0 + 0.025 * (y1 - y0)
    ax.plot([left, left + metres], [up] * 2, "k-", lw=3)
    ax.text(
        left + metres / 2,
        up + 0.01 * (y1 - y0),
        f"{metres} m",
        ha="center",
        va="bottom",
        fontsize=11,
        path_effects=_halo(),
    )


def _start(ax, line: Line) -> None:
    """A bar across the start, and arrows the way of travel."""
    xy = line.xy
    t = xy[3 % len(xy)] - xy[0]
    n = np.array([-t[1], t[0]]) / np.hypot(*t) * 0.55
    ax.plot(*np.array([xy[0] - n, xy[0] + n]).T, color="k", lw=3, zorder=6)
    for share in np.arange(6) / 6 + 0.02:
        i = int(share * len(xy))
        ax.annotate(
            "",
            xy[(i + 4) % len(xy)],
            xy[i],
            arrowprops={
                "arrowstyle": "-|>",
                "color": "k",
                "lw": 0,
                "mutation_scale": 20,
            },
            zorder=7,
        )


def _label(ax, line: Line, i: int, text: str, offset: float, **style) -> None:
    """``text`` beside point ``i``: inside the corner for ``offset`` > 0."""
    xy = line.xy
    t = xy[(i + 2) % len(xy)] - xy[i - 2]
    n = np.array([-t[1], t[0]]) / np.hypot(*t)
    at = xy[i] + n * np.sign(line.kappa[i] or 1) * offset
    ax.text(
        *at,
        text,
        ha="center",
        va="center",
        path_effects=_halo(),
        zorder=9,
        **style,
    )


def _map_height(line: Line, width: float) -> float:
    x0, x1, y0, y1 = _extent(line)
    return float(min(0.9 * width * (y1 - y0) / (x1 - x0), 16.0))


def _sheet(plt, line: Line, title: str):
    """The four panels of one line."""
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    width = 13.0
    height = _map_height(line, width)
    fig, ax = plt.subplots(
        4,
        1,
        figsize=(width, 2 * height + 9),
        gridspec_kw={"height_ratios": [height, height, 2.7, 2.2]},
        layout="constrained",
    )
    head = f"{title}   {_lap(line)}, {line.length:.1f} m"
    fig.suptitle(
        _wrap("\n".join([head, line.limit_set, *line.notes])),
        fontsize=16,
        weight="bold",
    )
    tight = np.abs(line.kappa) > 1.0 / TIGHT_RADIUS
    colours = [MODES[m][0] for m in modes(line.a)]
    segments = _segments(line.xy)

    top = ax[0]
    _draw_map(top, line.grid)
    speed = LineCollection(
        segments,
        array=line.v,
        cmap="turbo",
        norm=plt.Normalize(
            np.floor(line.v.min()), 5 * np.ceil(line.v.max() / 5)
        ),
        lw=6,
        capstyle="round",
        zorder=4,
    )
    top.add_collection(speed)
    _frame(top, line)
    _start(top, line)
    fig.colorbar(
        speed, ax=top, label="planned speed, m/s", shrink=0.8, pad=0.01
    )
    top.set_title(
        "Speed. Numbers: slowest speed in each corner, m/s", loc="left"
    )
    for i in slow_corners(line.s, line.v, line.length):
        _label(top, line, i, f"{line.v[i]:.1f}", 0.75, weight="bold")

    doing = ax[1]
    _draw_map(doing, line.grid)
    doing.add_collection(
        LineCollection(
            segments[tight],
            color=TIGHT_COLOUR,
            lw=17,
            capstyle="round",
            zorder=3,
        )
    )
    doing.add_collection(
        LineCollection(
            segments, colors=colours, lw=5, capstyle="round", zorder=4
        )
    )
    _frame(doing, line)
    _start(doing, line)
    every = 5 * int(np.ceil(line.length / 250))
    for metre in range(0, int(line.length), every):
        i = int(np.abs(line.s - metre).argmin())
        _label(doing, line, i, str(metre), -0.5, fontsize=10, color="#444")
    distance, i, cell = closest_wall(line)
    doing.plot(
        *np.array([line.xy[i], cell]).T,
        color=CLOSEST_COLOUR,
        lw=4,
        zorder=8,
    )
    handles = [
        Line2D([], [], color=c, lw=5, label=t) for c, t in MODES.values()
    ]
    handles.append(
        Line2D(
            [],
            [],
            color=TIGHT_COLOUR,
            lw=12,
            label=tight_label(line),
        )
    )
    handles.append(
        Line2D(
            [],
            [],
            color=CLOSEST_COLOUR,
            lw=4,
            label=f"closest wall, from the car's centre line: {distance:.3f} m",
        )
    )
    doing.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        ncol=2,
        frameon=False,
    )
    doing.set_title(
        "What the car is doing. Small numbers: metres into the lap", loc="left"
    )

    along, grip = ax[2], ax[3]
    s = np.append(line.s, line.length)
    for panel in (along, grip):
        for j in np.flatnonzero(tight):
            panel.axvspan(s[j], s[j + 1], color=TIGHT_COLOUR, alpha=0.45, lw=0)
        panel.set_xlim(0, line.length)
        panel.grid(alpha=0.3)
    v = np.append(line.v, line.v[0])
    along.add_collection(
        LineCollection(
            np.stack(
                [np.c_[s[:-1], v[:-1]], np.c_[s[1:], v[1:]]],
                axis=1,
            ),
            colors=colours,
            lw=3.5,
        )
    )
    along.set_ylim(0, 1.05 * line.v.max() + 0.5)
    along.set_ylabel("speed, m/s")
    along.set_title("Speed along the lap", loc="left")
    grip.fill_between(line.s, line.grip, color="#2a9d8f", alpha=0.75, lw=0)
    grip.plot(line.s, line.ay_limit, color="k", lw=1.6)
    top_of = 1.2 * max(line.grip.max(), line.ay_limit.max())
    grip.set_ylim(0, top_of)
    grip.text(
        line.length * 0.995,
        top_of * 0.98,
        limit_text(line),
        ha="right",
        va="top",
        fontsize=11,
    )
    grip.set_ylabel("tyre grip used, m/s²")
    grip.set_xlabel("distance along the lap, m")
    grip.set_title(grip_title(line), loc="left")
    return fig


def _zoom_box(line: Line, at: float | None):
    """The box around the lap near ``at`` m (default: the smallest radius)."""
    if at is None:
        at = float(line.s[np.argmax(np.abs(line.kappa))])
    near = line.xy[_lap_distance(line.s, at, line.length) <= ZOOM_REACH]
    low, high = near.min(axis=0) - 1.1, near.max(axis=0) + 1.1
    return low[0], high[0], low[1], high[1]


def _together(
    plt,
    lines: Sequence[Line],
    names: Sequence[str],
    driven: Sequence[tuple[int, str, list[np.ndarray]]],
    title: str,
    at: float | None,
):
    """The lines drawn together; the driven positions on an enlarged corner."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    first = lines[0]
    width = 13.0
    height = _map_height(first, width)
    heights = [height, 1.6 * height] if driven else [height]
    fig, axes = plt.subplots(
        len(heights),
        1,
        figsize=(width, sum(heights)),
        gridspec_kw={"height_ratios": heights},
        layout="constrained",
        squeeze=False,
    )
    notes = [
        f"{name}: {n}"
        for name, line in zip(names, lines, strict=True)
        for n in line.notes
    ]
    head = fig.suptitle(
        _wrap("\n".join([title, *notes])), fontsize=17, weight="bold"
    )
    top = axes[0, 0]
    _draw_map(top, first.grid)
    handles = []
    for k, (line, name) in enumerate(zip(lines, names, strict=True)):
        colour = LINE_COLOURS[k % len(LINE_COLOURS)]
        top.plot(*_closed(line.xy).T, color=colour, lw=2.5, zorder=4)
        text = f"{name}: {_lap(line)}, {line.length:.1f} m"
        handles.append(Line2D([], [], color=colour, lw=3, label=_wrap(text)))
    _frame(top, first)
    _start(top, first)
    top.set_title("Planned lines", loc="left")
    if driven:
        x0, x1, y0, y1 = _zoom_box(first, at)
        top.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                ec="k",
                ls="--",
                lw=1.5,
                zorder=8,
            )
        )
        zoom = axes[1, 0]
        _draw_map(zoom, first.grid)
        for k, line in enumerate(lines):
            colour = LINE_COLOURS[k % len(LINE_COLOURS)]
            zoom.plot(
                *_closed(line.xy).T, color=colour, lw=1.8, ls="--", zorder=7
            )
        for number, stem, pieces in driven:
            colour = LINE_COLOURS[(number - 1) % len(LINE_COLOURS)]
            for piece in pieces:
                zoom.plot(*piece.T, color=colour, lw=1, alpha=0.6, zorder=4)
            text = f"driven, {stem} (following {names[number - 1]})"
            handles.append(
                Line2D([], [], color=colour, lw=1, label=_wrap(text))
            )
        zoom.set_xlim(x0, x1)
        zoom.set_ylim(y0, y1)
        zoom.set_xticks([])
        zoom.set_yticks([])
        zoom.set_title(
            "Dashed box, enlarged. Dashed: planned. Solid: driven", loc="left"
        )
    # Room for the wrapped text, so that it does not squeeze the maps.
    rows = head.get_text().count("\n") + sum(
        h.get_label().count("\n") + 1 for h in handles
    )
    fig.set_figheight(sum(heights) + 1.2 + 0.3 * rows)
    axes[-1, 0].legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=1,
        frameon=False,
    )
    return fig


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m raceline.draw",
        description="Draw committed racelines on their map.",
    )
    p.add_argument(
        "lines",
        type=Path,
        nargs="+",
        metavar="LINE",
        help="a line's folder or its raceline.csv; several of one track are "
        "drawn together",
    )
    p.add_argument("--out", type=Path, help="the PNG to write")
    p.add_argument("--title", help="default: the record's track name")
    p.add_argument(
        "--label",
        action="append",
        help="a line's name, once per LINE in order (default: what differs "
        "between their limit sets)",
    )
    p.add_argument(
        "--driven",
        action="append",
        default=[],
        metavar="[N=]CSV",
        help="driven positions, rows of time,x,y; N is the number of the LINE "
        "the car followed (default 1); repeatable",
    )
    p.add_argument(
        "--zoom-at",
        type=float,
        help="m into the first line's lap to enlarge under --driven (default: "
        "its tightest corner)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.label and len(args.label) != len(args.lines):
        parser.error("--label: once per LINE")
    try:
        lines = [load(path) for path in args.lines]
        check_same_track(lines)
        driven = []
        for item in args.driven:
            number, path = 1, item
            if found := re.fullmatch(r"(\d+)=(.+)", item):
                number, path = int(found[1]), found[2]
            if not 1 <= number <= len(lines):
                raise ValueError(f"--driven {item}: there is no line {number}")
            driven.append((number, Path(path).stem, driven_trace(path, lines)))
        at, lap = args.zoom_at, lines[0].length
        if at is not None and not 0 <= at <= lap:
            raise ValueError(f"--zoom-at {at}: the lap is 0 to {lap:.1f} m")
        out = args.out or default_out(lines, bool(driven))
        if out.suffix.lower() != ".png":
            raise ValueError(f"--out {out}: give a .png file")
        if any((up / "raceline.yaml").exists() for up in out.resolve().parents):
            raise ValueError(f"--out {out}: inside a line's folder")
    except (OSError, ValueError) as err:
        print(f"input: {err}", file=sys.stderr)
        return 3
    names = args.label or labels(lines)
    title = args.title or lines[0].track
    plt = _pyplot()
    if len(lines) == 1 and not driven:
        fig = _sheet(plt, lines[0], title)
    else:
        fig = _together(plt, lines, names, driven, title, args.zoom_at)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=95)
    plt.close(fig)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

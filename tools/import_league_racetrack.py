#!/usr/bin/env python3
"""A sim-league track model (ASCII FBX) -> a map_server map (PNG + YAML).

    env -u PYTHONPATH uv run --project raceline --locked python -I \\
        tools/import_league_racetrack.py MODEL.fbx --name NAME --out DIR

The model's vertices are millimetres, y up; the map is its projection
``(x, -z)``. Every triangle is drawn at 5x5 sub-cells and a 0.05 m cell is a
wall if any sub-cell is. The track is the enclosed free region with an
infield; all else is wall (0 wall, 254 free). The origin is the model's lower
corner less 1 m. A binary FBX, or a model with no enclosed ring, exits 1 with
the reason and writes nothing. Use ``--walls drawn`` on these maps.

The models are not committed. They come from
AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Racetracks at
cf3cf1e5d37489f4768c8041706e53977e4d6bc7 (BSD-2-Clause), under
``Sim Racing Tracks/``. They are downloaded data: keep them in a directory of
their own. The start poses (x, y, yaw; clockwise) are for
``raceline.track_from_map``; this tool does not compute them.

SRL_2025_ICRA    start pose 2.176 7.223 -0.7854
  SRL 2025 ICRA Track/SRL 2025 ICRA Track.fbx
  sha256 334d4406a6f72c0c5af2127f30b06a2b8d23d17515c5c755907ff677d1c5381c
SRL_2025_CDC_TF  start pose 7.709 5.572 0.0
  SRL 2025 CDC-TF Track/SRL 2025 CDC-TF Track.fbx
  sha256 9df3f8c3da18ca407529e41c996a5a6d1fefb7c494a134d29f9e3905891f14a5
SRL_2026_ICRA    start pose 12.203 8.005 -0.3059
  SRL 2026 ICRA Track/SRL 2026 ICRA Track.fbx
  sha256 47c6e62e6f1f9518ffa3d8644a5f5329a34dc061679a00c4405394a87e2411e2
SRL_2026_IROS    start pose 8.725 5.975 0.0
  SRL 2026 IROS Track/SRL 2026 IROS Track.fbx
  sha256 80b5547bb61c23a8b124250272b9a332d15050e3bf1ac3bddfc4a63df65a49cf
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import label

RESOLUTION = 0.05  # m per cell
SUB = 5  # sub-cells per cell side
PAD_M = 1.0  # wall around the model
FREE = 254


def _array(text: str, key: str) -> np.ndarray:
    """The one ``<key>: *N { a: ... }`` array of an ASCII FBX."""
    found = re.findall(rf"\b{key}: \*\d+\s*\{{\s*a:([^}}]*)\}}", text)
    if len(found) != 1:
        raise ValueError(f"expected one {key} array, found {len(found)}")
    return np.array(found[0].replace("\n", "").split(","), dtype=float)


def load_model(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(points, triangles)``: world (x, y) in metres, vertex indices."""
    raw = Path(path).read_bytes()
    if raw.startswith(b"Kaydara FBX Binary"):
        raise ValueError("a binary FBX; only ASCII FBX is read")
    text = raw.decode("utf-8", errors="replace")
    vertices = _array(text, "Vertices").reshape(-1, 3) / 1000.0
    triangles, polygon = [], []
    for i in _array(text, "PolygonVertexIndex").astype(int):
        polygon.append(i if i >= 0 else ~i)  # ~i closes a polygon
        if i < 0:
            triangles += [
                (polygon[0], polygon[k], polygon[k + 1])
                for k in range(1, len(polygon) - 1)
            ]
            polygon = []
    triangles = np.array(triangles, dtype=int)
    if not len(triangles) or triangles.min() < 0:
        raise ValueError("no polygons")
    if triangles.max() >= len(vertices):
        raise ValueError("a polygon index is past the vertices")
    return np.column_stack([vertices[:, 0], -vertices[:, 2]]), triangles


def rasterize(
    points: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(wall, origin)``: bool cells, row 0 at the top (max y)."""
    origin = points.min(0) - PAD_M
    size = np.ceil((points.max(0) + PAD_M - origin) / RESOLUTION).astype(int)
    image = np.zeros((size[1] * SUB, size[0] * SUB), np.uint8)
    pixels = (points - origin) / RESOLUTION * SUB
    pixels[:, 1] = image.shape[0] - pixels[:, 1]
    fixed = np.round(pixels * 16).astype(np.int32)  # shift=4: 1/16 px
    for t in triangles:
        cv2.fillConvexPoly(image, fixed[t], 255, shift=4)
    cells = image.reshape(size[1], SUB, size[0], SUB).max((1, 3))
    return cells > 0, origin


def track_region(wall: np.ndarray) -> np.ndarray:
    """The largest enclosed free region that has an infield."""
    labels, n = label(~wall)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    outside = set(
        np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]].tolist()
    )
    for i in np.argsort(-sizes):
        if i == 0 or int(i) in outside:
            continue
        region = labels == i
        # its complement: the outside, plus one component per hole. Joined by
        # corners too: a wall cell touching by one corner is no hole
        if label(~region, structure=np.ones((3, 3)))[1] > 1:
            return region
    raise ValueError("the model has no enclosed ring (a track with an infield)")


def write_map(
    region: np.ndarray, origin: np.ndarray, name: str, out: Path
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    image = np.where(region, FREE, 0).astype(np.uint8)
    if not cv2.imwrite(str(out / f"{name}.png"), image):
        raise ValueError(f"could not write {out / name}.png")
    (out / f"{name}.yaml").write_text(
        f"image: {name}.png\n"
        f"resolution: {RESOLUTION:.6f}\n"
        f"origin: [{origin[0]:.6f}, {origin[1]:.6f}, 0.000000]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="ASCII FBX")
    parser.add_argument("--name", required=True, help="the map's name")
    parser.add_argument("--out", type=Path, required=True, help="directory")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"\w+", args.name):
        parser.error(f"--name must be letters, digits and _: {args.name!r}")
    try:
        wall, origin = rasterize(*load_model(args.model))
        write_map(track_region(wall), origin, args.name, args.out)
    except (OSError, ValueError) as err:
        print(f"{args.model}: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

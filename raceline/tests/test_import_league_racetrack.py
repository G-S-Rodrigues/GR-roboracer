"""Tier 1: the league model -> map importer (tools/, run as a command)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from raceline.extract import load_map

TOOL = (
    Path(__file__).resolve().parents[2] / "tools" / "import_league_racetrack.py"
)


def _box(x0, x1, y0, y1):
    """A wall slab's four corners, in world metres."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _fbx(path, quads):
    """A minimal ASCII FBX: millimetres, y up, so world (x, y) is (x, -z)."""
    verts = [v for q in quads for x, y in q for v in (x * 1000, 0, -y * 1000)]
    # the last index of a polygon is stored bit-inverted
    index = [
        v
        for k in range(len(quads))
        for v in (4 * k, 4 * k + 1, 4 * k + 2, ~(4 * k + 3))
    ]
    path.write_text(
        "; FBX 7.5.0 project file\n"
        "Objects:  {\n"
        '\tGeometry: 1, "Geometry::", "Mesh" {\n'
        f"\t\tVertices: *{len(verts)} {{\n"
        f"\t\t\ta: {','.join(f'{v:g}' for v in verts)}\n\t\t}}\n"
        f"\t\tPolygonVertexIndex: *{len(index)} {{\n"
        f"\t\t\ta: {','.join(str(v) for v in index)}\n\t\t}}\n"
        "\t}\n}\n"
    )
    return path


def _run(model, out, name="RING"):
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), str(model), "--name", name]
        + ["--out", str(out)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _walls():
    """A rectangular ring (outer 8 x 6 m, infield 4 x 2 m, 0.1 m walls) with
    one notch hanging from the top wall on the +x side."""
    out = []
    for hx, hy in ((4.0, 3.0), (2.0, 1.0)):
        out += [
            _box(-hx, hx, hy - 0.1, hy),
            _box(-hx, hx, -hy, -hy + 0.1),
            _box(-hx, -hx + 0.1, -hy, hy),
            _box(hx - 0.1, hx, -hy, hy),
        ]
    out.append(_box(2.5, 3.0, 2.0, 2.9))
    return out


def test_raceline_1800_a_model_becomes_the_grid_the_right_way_round(tmp_path):
    """RACELINE-1800: scale, axes, origin and the infield."""
    done = _run(_fbx(tmp_path / "ring.fbx", _walls()), tmp_path / "out")
    assert done.returncode == 0, done.stderr
    png = cv2.imread(str(tmp_path / "out" / "RING.png"), cv2.IMREAD_UNCHANGED)
    grid = load_map(tmp_path / "out" / "RING.yaml")

    def free(x, y):
        col = int((x - grid.origin.x) / grid.resolution)
        row = int((y - grid.origin.y) / grid.resolution)
        return grid.data[row, col] == 0

    # the notch is at +x, +y: neither mirrored nor x/y swapped
    assert not free(2.75, 2.4)
    for x, y in ((-2.75, 2.4), (2.75, -2.4), (2.4, -2.75), (0.0, 2.4)):
        assert free(x, y), (x, y)
    assert not free(0.0, 0.0), "the infield is wall"
    assert not free(4.5, 0.0), "outside the ring is wall"

    assert set(np.unique(png).tolist()) == {0, 254}
    assert grid.resolution == 0.05
    rows, cols = np.nonzero(grid.data == 0)
    res = grid.resolution
    cell = res + 1e-9  # within one cell, plus float noise
    # the free region runs between the outer walls' inner faces
    assert abs(grid.origin.x + cols.min() * res - -3.9) <= cell
    assert abs(grid.origin.x + (cols.max() + 1) * res - 3.9) <= cell
    assert abs(grid.origin.y + rows.min() * res - -2.9) <= cell
    assert abs(grid.origin.y + (rows.max() + 1) * res - 2.9) <= cell
    # the origin is the model's lower corner less 1 m
    assert abs(grid.origin.x - -5.0) <= 1e-6
    assert abs(grid.origin.y - -4.0) <= 1e-6


def test_raceline_1805_a_model_without_a_ring_is_refused(tmp_path):
    """RACELINE-1805: no ring and a binary FBX exit non-zero with a reason."""
    no_ring = _fbx(tmp_path / "noring.fbx", _walls()[:4])  # no infield
    binary = tmp_path / "binary.fbx"
    binary.write_bytes(b"Kaydara FBX Binary  \x00\x1a\x00" + bytes(64))
    for model, reason in ((no_ring, "enclosed ring"), (binary, "binary FBX")):
        out = tmp_path / f"out_{model.stem}"
        done = _run(model, out)
        assert done.returncode != 0, model
        assert reason in done.stderr, done.stderr
        assert not out.exists() or not list(out.iterdir())


def test_raceline_1805_a_wall_touching_by_a_corner_is_no_infield():
    """A room whose one extra wall cell touches the wall only diagonally: the
    cell is not a hole in the room, so there is no ring."""
    spec = importlib.util.spec_from_file_location("league_importer", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    wall = np.zeros((10, 10), dtype=bool)
    wall[[0, -1]] = wall[:, [0, -1]] = True
    wall = np.pad(wall, 2, constant_values=True)
    wall[3, 3] = wall[4, 4] = True  # one step, then one more, diagonally

    with pytest.raises(ValueError, match="enclosed ring"):
        tool.track_region(wall)

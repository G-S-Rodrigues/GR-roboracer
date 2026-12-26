"""Tier 1: the four sim-league maps, their tracks and lines (RACELINE-1850,
#117).

The maps are made from the track models of AutoDRIVE-RoboRacer-Racetracks at a
pinned commit by ``tools/import_league_racetrack.py``; their tracks are
``python -m raceline.track_from_map --walls drawn --direction cw``.
"""

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from raceline.extract import Pose2D, extract_track, load_map
from raceline.geometry import cell_edge_distance
from raceline.optimize import load_raceline_csv
from raceline.track import load_track
from raceline.vehicle import load_vehicle

from raceline import verify

REPO = Path(__file__).resolve().parents[2]
TRACKS = REPO / "third_party" / "GR-roboracer-data" / "tracks"

UPSTREAM_SHA = "cf3cf1e5d37489f4768c8041706e53977e4d6bc7"
LICENSE_SHA256 = (
    "928db06fa55c94014ac8cc807b7d4ac884ca96ca2977f0f8dc49d7e551f158bb"
)
DIRECTION = "cw"
# Listed, not globbed: a missing track fails. Start pose and model sha256 are
# the importer's table; the map sha256s are its output on those models.
LEAGUE = {
    "SRL_2025_ICRA": {
        "start": (2.176, 7.223, -0.7854),
        "model": (
            "334d4406a6f72c0c5af2127f30b06a2b8d23d17515c5c755907ff677d1c5381c"
        ),
        "png": (
            "f54c899f76157fcbb7cbe96c03b21574b0d8676834ba448f3986cb7b18988863"
        ),
        "yaml": (
            "60b2d7417fb639df96767a4c3fa87ec9a30cb1d06f8b8d1a3a6d618b435c8cdf"
        ),
    },
    "SRL_2025_CDC_TF": {
        "start": (7.709, 5.572, 0.0),
        "model": (
            "9df3f8c3da18ca407529e41c996a5a6d1fefb7c494a134d29f9e3905891f14a5"
        ),
        "png": (
            "f3202e09b3d0c8c4c36a4087f4fe482c70dd3492b8698c017dfc80dfca504c27"
        ),
        "yaml": (
            "7cd903e4418cabbf157488e6f896848057938adb187f6a6c489f505be46c75bc"
        ),
    },
    "SRL_2026_ICRA": {
        "start": (12.203, 8.005, -0.3059),
        "model": (
            "47c6e62e6f1f9518ffa3d8644a5f5329a34dc061679a00c4405394a87e2411e2"
        ),
        "png": (
            "3925160df1ba4df2d4b5b0bd1ec2fdf0e7612b0c69d62a5654365d58e8fa0acd"
        ),
        "yaml": (
            "63cf106a9a8bd27fa98245ff55b6f71568fff8db8a9842b9d3bc75ad37c8ab01"
        ),
    },
    "SRL_2026_IROS": {
        "start": (8.725, 5.975, 0.0),
        "model": (
            "80b5547bb61c23a8b124250272b9a332d15050e3bf1ac3bddfc4a63df65a49cf"
        ),
        "png": (
            "3d1e85c11bf7889f17a3a9427b68a69717e2c3ad920530da1e659afb2f99503b"
        ),
        "yaml": (
            "b24778dfdf320d4ff47f2c0b9041681a28191c54ceabf85ed24d1f0bde8b2644"
        ),
    },
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _map_yaml(name: str) -> Path:
    return TRACKS / name / f"{name}.yaml"


@pytest.mark.parametrize("name", LEAGUE)
def test_raceline_1850_the_map_is_the_listed_one_with_its_notice(name):
    folder = TRACKS / name
    notice = (folder / "NOTICE.md").read_bytes()
    for kind in ("png", "yaml"):
        got = _sha((folder / f"{name}.{kind}").read_bytes())
        assert got == LEAGUE[name][kind], f"{name}.{kind}: {got}"
        assert got.encode() in notice, f"{name}.{kind} sha256 not in NOTICE"
    assert LEAGUE[name]["model"].encode() in notice
    assert UPSTREAM_SHA.encode() in notice
    block = notice.split(b"<!-- LICENSE begin -->\n", 1)[1]
    block = block.split(b"<!-- LICENSE end -->", 1)[0]
    assert _sha(block) == LICENSE_SHA256, f"licence block {_sha(block)}"


@pytest.mark.parametrize("name", LEAGUE)
def test_raceline_1850_the_track_regenerates_from_the_map(name):
    grid = load_map(_map_yaml(name))
    extracted = extract_track(
        grid,
        grid.resolution,
        grid.origin,
        Pose2D(*LEAGUE[name]["start"]),
        DIRECTION,
        name=name,
        walls="drawn",
    )
    got = load_track(REPO / "config" / "tracks" / f"{name.lower()}.yaml")
    assert len(got.xy) == len(extracted.xy)
    for field in ("xy", "curvature", "w_left", "w_right"):
        np.testing.assert_allclose(
            getattr(got, field), getattr(extracted, field), atol=1e-6
        )


@pytest.mark.parametrize("name", LEAGUE)
def test_raceline_1850_every_line_keeps_clear_of_the_raw_wall_cells(name):
    """Independent of the extractor's clean-up, which once erased real walls:
    the distance is to the PNG's own occupied cells. The extracted wall cuts
    each cell corner by at most ``resolution / (2 sqrt 2)``."""
    grid = load_map(_map_yaml(name))
    cells = verify.observed_cells(grid, name).centres
    corner = grid.resolution / (2.0 * math.sqrt(2.0))
    lines = sorted((TRACKS / name).glob("racelines/*/*/raceline.csv"))
    assert lines, f"{name} has no committed line"
    for csv in lines:
        record = yaml.safe_load((csv.parent / "raceline.yaml").read_text())
        vehicle = load_vehicle(REPO / record["vehicle"]["path"])
        margin = record["parameters"]["margin"]
        # the distance below follows the record's margin, so it needs a floor:
        # 0.35 is the lowest a committed league line uses
        assert margin >= 0.35, f"{csv.parent}: margin {margin} < 0.35"
        need = verify.required_clearances(vehicle, margin)["input"] - corner
        line = load_raceline_csv(csv)
        least = cell_edge_distance(line.xy, cells, grid.resolution).min()
        assert least >= need, f"{csv.parent}: {least:.3f} m < {need:.3f} m"

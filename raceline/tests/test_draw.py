"""Tier 1: the raceline pictures of ``python -m raceline.draw``."""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from raceline import draw

REPO = Path(__file__).resolve().parents[2]
TRACKS = REPO / "third_party" / "GR-roboracer-data" / "tracks"


def _porto(window: str) -> Path:
    found = TRACKS.glob(f"Porto/racelines/tum_mintime/*window{window}cm-v*")
    return sorted(found)[-1]


def _copy(tmp_path, drag, name="line") -> Path:
    """The Porto 0.5 m line with a record that does or does not share grip."""
    out = tmp_path / name
    shutil.copytree(_porto("050"), out)
    record = yaml.safe_load((out / "raceline.yaml").read_text())
    reprofile = record["parameters"].setdefault("speed_reprofile", {})
    reprofile.pop("shared_grip", None)
    if drag is not None:
        reprofile["shared_grip"] = {"linear_drag": drag}
    (out / "raceline.yaml").write_text(yaml.safe_dump(record))
    return out


def _ay() -> str:
    """The lateral limit of the Porto 0.5 m line's GGV, which is constant."""
    record = yaml.safe_load((_porto("050") / "raceline.yaml").read_text())
    vehicle = REPO / record["vehicle"]["path"]
    ggv = np.loadtxt(vehicle.with_suffix("") / "ggv.csv", delimiter=",")
    return f"{ggv[0, 2]:.3g}"


def test_raceline_1900_a_folder_and_its_csv_load_the_same_line():
    folder = _porto("050")
    line = draw.load(folder)
    np.testing.assert_array_equal(draw.load(folder / "raceline.csv").v, line.v)
    csv = np.loadtxt(folder / "raceline.csv", delimiter=";", comments="#")
    np.testing.assert_array_equal(line.v, csv[:, 5])
    record = yaml.safe_load((folder / "raceline.yaml").read_text())
    assert line.lap == record["report"]["lap_estimate_s"]
    closing = np.hypot(*(csv[0, 1:3] - csv[-1, 1:3]))
    assert line.length == pytest.approx(csv[-1, 0] + closing)
    assert line.track == record["track"]


def test_raceline_1901_the_closest_wall_is_the_one_limits_md_states():
    for window in ("050", "200"):
        folder = _porto(window)
        stated = re.search(
            r"Closest approach[^\n]*?: ([\d.]+) m at line point .*?"
            r"s ([\d.]+) m, the cell at \(([-\d.]+), ([-\d.]+)\)",
            (folder / "limits.md").read_text(),
        )
        line = draw.load(folder)
        distance, i, cell = draw.closest_wall(line)
        d, s, x, y = (float(g) for g in stated.groups())
        assert distance == pytest.approx(d, abs=5e-4)
        assert line.s[i] == pytest.approx(s, abs=5e-3)
        assert cell == pytest.approx((x, y), abs=5e-3)


def test_raceline_1902_drag_comes_from_the_record_and_is_taken_out(tmp_path):
    line = draw.load(_copy(tmp_path, 0.5), root=REPO)
    lateral = line.v**2 * np.abs(line.kappa)
    np.testing.assert_allclose(
        line.grip, np.hypot(lateral, line.a + 0.5 * line.v)
    )
    assert "not taken out" not in draw.grip_title(line)
    assert draw.limit_text(line) == f"planned grip limit {_ay()}"


def test_raceline_1903_without_shared_grip_the_chart_says_so(tmp_path):
    line = draw.load(_copy(tmp_path, None), root=REPO)
    lateral = line.v**2 * np.abs(line.kappa)
    np.testing.assert_allclose(line.grip, np.hypot(lateral, line.a))
    assert "drag is not taken out" in draw.grip_title(line)
    assert draw.limit_text(line) == f"lateral grip limit {_ay()}"


def test_raceline_1904_grip_not_shown_only_where_tyres_yaml_says_so(tmp_path):
    line = draw.load(_porto("050"))
    plain = "corner tighter than 1.3 m"
    unshown = "(grip not shown in tighter corners)"
    assert draw.tight_label(line, 1.3) == f"{plain} {unshown}"
    assert draw.tight_label(line, 1.0).endswith(unshown)
    assert draw.tight_label(line, 2.0) == "corner tighter than 2 m"
    silent = tmp_path / "tyres.yaml"
    silent.write_text("grip:\n  sustained:\n    value: 7.2\n")
    line.tyres = silent
    assert draw.tight_label(line, 1.3) == plain
    line.tyres = tmp_path / "absent.yaml"
    assert draw.tight_label(line, 1.3) == plain


def test_raceline_1905_one_slowest_speed_per_corner():
    s = np.arange(0.0, 40.0, 0.1)
    v = np.full(len(s), 8.0)
    for centre, low in ((0.0, 3.0), (15.0, 2.0), (16.0, 2.5), (30.0, 4.0)):
        away = np.minimum(np.abs(s - centre), 40.0 - np.abs(s - centre))
        v = np.minimum(v, low + 3.0 * away)
    picked = draw.slow_corners(s, v, 40.0)
    assert [round(float(s[i]), 1) for i in picked] == [0.0, 15.0, 30.0]


def test_raceline_1906_braking_speeding_up_and_holding():
    a = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    assert list(draw.modes(a)) == ["brake", "hold", "hold", "hold", "drive"]


def test_raceline_1907_compared_lines_are_labelled_by_what_differs():
    lines = [draw.load(_porto(w)) for w in ("050", "200")]
    first, second = draw.labels(lines)
    assert first.startswith("window050cm")
    assert second.startswith("window200cm")


def test_raceline_1908_lines_of_different_maps_are_refused(tmp_path):
    other = next(TRACKS.glob("Spielberg/racelines/tum_mintime/*"))
    with pytest.raises(ValueError, match="same track"):
        draw.check_same_track([draw.load(_porto("050")), draw.load(other)])


def test_raceline_1909_a_driven_trace_breaks_where_the_car_is_put_back(
    tmp_path,
):
    path = tmp_path / "driven.csv"
    path.write_text(
        "time,x,y\n0.0,0.0,0.0\n0.1,0.5,0.0\n0.2,1.0,0.0\n"
        "0.3,9.0,0.0\n0.4,9.5,0.0\n5.0,9.6,0.0\n"
    )
    t, xy = draw.read_driven(path)
    np.testing.assert_allclose(t, [0.0, 0.1, 0.2, 0.3, 0.4, 5.0])
    pieces = draw.break_jumps(t, xy, max_speed=10.0)
    assert [len(p) for p in pieces] == [3, 2, 1]
    np.testing.assert_allclose(np.vstack(pieces), xy)


def test_raceline_1910_writes_the_four_panels_of_a_committed_line(tmp_path):
    out = tmp_path / "line.png"
    assert draw.main([str(_porto("050")), "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_raceline_1911_writes_a_comparison_with_driven_positions(tmp_path):
    line = draw.load(_porto("050"))
    path = tmp_path / "driven.csv"
    t = line.s / 3.0
    np.savetxt(path, np.c_[t, line.xy], delimiter=",")
    out = tmp_path / "both.png"
    args = [str(_porto("050")), str(_porto("200")), "--driven", f"1={path}"]
    assert draw.main([*args, "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_raceline_1912_draws_a_line_whose_record_has_no_lap_estimate(
    tmp_path,
):
    folder = next(TRACKS.glob("Spielberg/racelines/tum_mincurv_iqp/*"))
    record = yaml.safe_load((folder / "raceline.yaml").read_text())
    assert "report" not in record
    assert draw.load(folder).lap is None
    out = tmp_path / "gym.png"
    assert draw.main([str(folder), "--out", str(out)]) == 0
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

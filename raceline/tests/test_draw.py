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


def _tree(tmp_path, window="050") -> Path:
    """A private tree holding one Porto line and the files its record names,
    at the paths it names them; returns the line's folder."""
    out = tmp_path / "tree" / "line"
    shutil.copytree(_porto(window), out)
    record = yaml.safe_load((out / "raceline.yaml").read_text())
    for name in (record["ground_truth_map"]["path"], record["vehicle"]["path"]):
        (tmp_path / "tree" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / name, tmp_path / "tree" / name)
    vehicle = Path(record["vehicle"]["path"]).with_suffix("")
    shutil.copytree(REPO / vehicle, tmp_path / "tree" / vehicle)
    track = Path(record["ground_truth_map"]["path"]).parent
    shutil.copytree(REPO / track, tmp_path / "tree" / track, dirs_exist_ok=True)
    return out


def _copy(tmp_path, drag, name="line") -> Path:
    """The Porto 0.5 m line with a record that does or does not share grip."""
    out = _tree(tmp_path / name)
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
    line = draw.load(_copy(tmp_path, 0.5))
    lateral = line.v**2 * np.abs(line.kappa)
    np.testing.assert_allclose(
        line.grip, np.hypot(lateral, line.a + 0.5 * line.v)
    )
    assert "not taken out" not in draw.grip_title(line)
    assert draw.limit_text(line) == f"planned grip limit {_ay()}"


def test_raceline_1903_without_shared_grip_the_chart_says_so(tmp_path):
    line = draw.load(_copy(tmp_path, None))
    lateral = line.v**2 * np.abs(line.kappa)
    np.testing.assert_allclose(line.grip, np.hypot(lateral, line.a))
    assert "drag is not taken out" in draw.grip_title(line)
    assert draw.limit_text(line) == f"lateral grip limit {_ay()}"


def test_raceline_1904_the_tight_corners_are_named_by_their_radius():
    plt = draw._pyplot()
    fig = draw._sheet(plt, draw.load(_porto("050")), "Porto")
    legend = [t.get_text() for t in fig.axes[1].get_legend().get_texts()]
    plt.close(fig)
    assert "corner tighter than 1.3 m" in legend


def test_raceline_1905_one_slowest_speed_per_corner():
    s = np.arange(0.0, 40.0, 0.1)
    v = np.full(len(s), 8.0)
    for centre, low in ((0.0, 3.0), (15.0, 2.0), (16.0, 2.5), (30.0, 4.0)):
        away = np.minimum(np.abs(s - centre), 40.0 - np.abs(s - centre))
        v = np.minimum(v, low + 3.0 * away)
    picked = draw.slow_corners(s, v, 40.0)
    assert [round(float(s[i]), 1) for i in picked] == [0.0, 15.0, 30.0]


def test_raceline_1906_braking_speeding_up_and_holding():
    a = np.array([-0.6, -0.5, 0.0, 0.5, 0.6])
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


def _driven(tmp_path, line, name="driven.csv") -> Path:
    path = tmp_path / name
    np.savetxt(path, np.c_[line.s / 3.0, line.xy], delimiter=",")
    return path


def _sizes(fig) -> list[tuple[float, float]]:
    """Each panel's (width, height) as a share of the page's width."""
    fig.canvas.draw()
    page = fig.get_size_inches()[0] * fig.dpi
    return [
        (box.width / page, box.height / page)
        for box in (ax.get_window_extent() for ax in fig.axes)
    ]


@pytest.mark.parametrize(
    "windows,names",
    [
        (("050",), None),
        (("050", "200"), None),
        (("050",), ["a very long name " * 20]),
        (("050", "200"), ["x" * 300, "y" * 300]),
    ],
)
def test_raceline_1913_a_long_label_does_not_shrink_the_map(
    tmp_path, windows, names
):
    lines = [draw.load(_porto(w)) for w in windows]
    trace = [(1, "n1-G1", [lines[0].xy])]
    plt = draw._pyplot()
    fig = draw._together(
        plt, lines, names or draw.labels(lines), trace, "t " * 100, None
    )
    (top, _), (zoom, _) = _sizes(fig)
    plt.close(fig)
    assert top > 0.8
    assert zoom > 0.4


def test_raceline_1914_no_two_pictures_share_a_default_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(draw, "PACKAGE", tmp_path / "raceline")
    found = TRACKS.glob("Spielberg/racelines/*/gym-model-std-const-v1")
    lines = [draw.load(folder) for folder in sorted(found)]
    assert len(lines) == 2
    names = [draw.default_out([one], False) for one in lines]
    names.append(draw.default_out([lines[0]], True))
    names.append(draw.default_out(lines, False))
    assert len(set(names)) == 4
    assert names[0].parent == tmp_path / "log" / "raceline" / "spielberg" / (
        "draw"
    )
    assert names[0].name == "tum_mincurv_iqp-gym-model-std-const-v1.png"
    assert names[2].name.endswith("-driven.png")


def test_raceline_1915_every_changed_input_is_noted(tmp_path):
    assert draw.load(_porto("050")).notes == []
    clean = _tree(tmp_path / "clean")
    assert draw.load(clean).notes == []
    record = yaml.safe_load((clean / "raceline.yaml").read_text())
    truth = Path(record["ground_truth_map"]["path"])
    image = yaml.safe_load((REPO / truth).read_text())["image"]
    vehicle = Path(record["vehicle"]["path"])
    changed = {
        "map image": truth.parent / image,
        "map yaml": truth,
        "vehicle file": vehicle,
        "ggv.csv": vehicle.with_suffix("") / "ggv.csv",
    }
    for what, name in changed.items():
        folder = _tree(tmp_path / what.replace(" ", "_"))
        path = folder.parent / name
        tail = b"\n" if what != "ggv.csv" else b"# edited\n"
        path.write_bytes(path.read_bytes() + tail)
        assert draw.load(folder).notes == [
            f"the {what} changed since this line was made"
        ]


def test_raceline_1916_the_four_panels_draw_the_lines_own_values():
    folder = _porto("050")
    line = draw.load(folder)
    record = yaml.safe_load((folder / "raceline.yaml").read_text())
    plt = draw._pyplot()
    from matplotlib.colors import to_hex

    fig = draw._sheet(plt, line, "Porto")
    top, doing, along, grip = fig.axes[:4]
    assert f"{record['report']['lap_estimate_s']:.2f} s" in fig.get_suptitle()

    np.testing.assert_array_equal(top.collections[0].get_array(), line.v)
    corners = draw.slow_corners(line.s, line.v, line.length)
    assert [
        t.get_text() for t in top.texts if t.get_fontweight() == "bold"
    ] == [f"{line.v[i]:.1f}" for i in corners]

    tight = 1.0 / np.abs(line.kappa) < 1.3
    assert 0 < tight.sum() < len(tight) / 2
    amber, coloured = doing.collections[:2]
    np.testing.assert_allclose(
        [seg[0] for seg in amber.get_segments()], line.xy[tight]
    )
    colours = [to_hex(c) for c in coloured.get_colors()]
    for colour, mask in (
        ("#d62828", line.a < -0.5),
        ("#1f77d0", line.a > 0.5),
        ("#8a8a8a", np.abs(line.a) <= 0.5),
    ):
        assert [c == colour for c in colours] == list(mask)

    limits = (folder / "limits.md").read_text()
    stated = re.search(
        r"Closest approach[^\n]*?: ([\d.]+) m .*?"
        r"the cell at \(([-\d.]+), ([-\d.]+)\)",
        limits,
    )
    distance, x, y = (float(g) for g in stated.groups())
    legend = [t.get_text() for t in doing.get_legend().get_texts()]
    assert legend[:3] == ["slowing down", "speeding up", "holding speed"]
    assert legend[-1] == (
        f"closest wall, from the car's centre line: {distance:.3f} m"
    )
    (wall,) = [p for p in doing.lines if to_hex(p.get_color()) == "#7b2cbf"]
    _, i, _ = draw.closest_wall(line)
    np.testing.assert_allclose(wall.get_xydata()[0], line.xy[i])
    np.testing.assert_allclose(wall.get_xydata()[1], (x, y), atol=5e-3)

    # the wall cell of limits.md is dark where the map is drawn
    image = doing.images[0]
    left, right, bottom, high = image.get_extent()
    alpha = np.asarray(image.get_array())[..., 3]
    res = (right - left) / alpha.shape[1]
    up = y - bottom if image.origin == "lower" else high - y
    assert alpha[int(up / res), int((x - left) / res)] == 1.0

    np.testing.assert_allclose(
        [seg[0, 1] for seg in along.collections[0].get_segments()], line.v
    )
    csv = np.loadtxt(folder / "raceline.csv", delimiter=";", comments="#")
    s = csv[:, 0]
    length = s[-1] + np.hypot(*(csv[0, 1:3] - csv[-1, 1:3]))
    ends = np.append(s[1:], length)
    np.testing.assert_allclose(
        [seg[:, 0] for seg in along.collections[0].get_segments()],
        np.c_[s, ends],
    )
    for panel in (along, grip):
        assert panel.get_xlim() == pytest.approx((0.0, length))
        np.testing.assert_allclose(
            [(p.get_x(), p.get_x() + p.get_width()) for p in panel.patches],
            np.c_[s, ends][tight],
        )
    metres = [t for t in doing.texts if t.get_text().isdigit()]
    assert [t.get_text() for t in metres] == [
        str(m) for m in range(0, int(length), 5)
    ]
    for label in metres:
        at = np.abs(s - int(label.get_text())).argmin()
        away = np.hypot(*(np.array(label.get_position()) - csv[at, 1:3]))
        assert away == pytest.approx(0.5)
    filled = grip.collections[0].get_paths()[0].vertices[:, 1]
    assert np.isin(line.grip, filled).all()
    np.testing.assert_array_equal(grip.lines[0].get_ydata(), line.ay_limit)
    assert [t.get_text() for t in grip.texts] == [draw.limit_text(line)]
    assert grip.get_title(loc="left") == draw.grip_title(line)
    plt.close(fig)


def test_raceline_1917_each_trace_takes_its_lines_colour():
    lines = [draw.load(_porto(w)) for w in ("050", "200")]
    plt = draw._pyplot()
    from matplotlib.colors import to_hex

    piece = lines[1].xy[:50] + 0.01
    fig = draw._together(
        plt, lines, draw.labels(lines), [(2, "h", [piece])], "Porto", None
    )
    top, zoom = fig.axes
    colours = [to_hex(p.get_color()) for p in top.lines[:2]]
    assert colours[0] != colours[1]
    np.testing.assert_allclose(top.lines[1].get_xydata()[:-1], lines[1].xy)
    (trace,) = [
        p
        for p in zoom.lines
        if len(p.get_xdata()) == 50 and np.allclose(p.get_xydata(), piece)
    ]
    assert to_hex(trace.get_color()) == colours[1]
    legend = [t.get_text() for t in zoom.get_legend().get_texts()]
    assert "window200cm" in legend[-1]
    tightest = lines[0].xy[np.argmax(np.abs(lines[0].kappa))]
    for axis, value in zip(
        (zoom.get_xlim(), zoom.get_ylim()), tightest, strict=True
    ):
        assert axis[0] < value < axis[1]
    assert np.diff(zoom.get_xlim()) < np.ptp(lines[0].xy[:, 0])
    plt.close(fig)


def test_raceline_1918_main_refuses_two_tracks(tmp_path, capsys):
    other = next(TRACKS.glob("Spielberg/racelines/tum_mintime/*"))
    out = tmp_path / "no.png"
    args = [str(_porto("050")), str(other), "--out", str(out)]
    assert draw.main(args) == 3
    assert "same track" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize(
    "rows",
    [
        "0,0,0\n1,nan,0\n",
        "nan,0,0\n1,1,0\n",
        "0,0,0\n2,1,0\n1,2,0\n",
        "0,0,0\n1,,0\n",
        "0,0,0\n1,here,0\n",
        "0,0\n",
        "time,x,y\n",
    ],
)
def test_raceline_1919_a_bad_driven_csv_is_refused_by_name(tmp_path, rows):
    path = tmp_path / "bad.csv"
    path.write_text(rows)
    with pytest.raises(ValueError, match="bad.csv"):
        draw.read_driven(path)


def _refused(capsys, args) -> str:
    """``main``'s message for input it refuses, exit 3 and no traceback."""
    assert draw.main([str(a) for a in args]) == 3
    return capsys.readouterr().err


def test_raceline_1920_nothing_is_written_into_a_lines_folder(tmp_path, capsys):
    folder = _tree(tmp_path)
    before = sorted(p.name for p in folder.iterdir())
    for out in (folder / "x.png", folder / "sub" / "x.png"):
        message = _refused(capsys, [folder, "--out", out])
        assert "line's folder" in message
    assert ".png" in _refused(capsys, [folder, "--out", tmp_path / "x"])
    assert sorted(p.name for p in folder.iterdir()) == before


def test_raceline_1921_the_reference_line_is_not_a_line(tmp_path, capsys):
    message = _refused(capsys, [_porto("050") / "reference.csv"])
    assert "raceline.csv" in message


@pytest.mark.parametrize("text", ["a: [", "", "track: porto\n", "- 1\n- 2\n"])
def test_raceline_1922_a_broken_record_is_named(tmp_path, capsys, text):
    folder = _tree(tmp_path)
    (folder / "raceline.yaml").write_text(text)
    assert "raceline.yaml" in _refused(capsys, [folder])


def test_raceline_1923_a_broken_line_csv_is_named(tmp_path, capsys):
    folder = _tree(tmp_path)
    csv = folder / "raceline.csv"
    rows = csv.read_text().splitlines()
    cells = rows[-1].split(";")
    cells[5] = "nan"
    csv.write_text("\n".join([*rows[:-1], ";".join(cells)]) + "\n")
    assert "raceline.csv" in _refused(capsys, [folder])


def test_raceline_1924_only_the_missing_file_is_named(
    tmp_path, capsys, monkeypatch
):
    folder = _tree(tmp_path)
    record = yaml.safe_load((folder / "raceline.yaml").read_text())
    (folder.parent / record["vehicle"]["path"]).unlink()
    monkeypatch.setattr(draw, "PACKAGE", tmp_path / "nowhere" / "raceline")
    message = _refused(capsys, [folder])
    assert record["vehicle"]["path"] in message
    assert record["ground_truth_map"]["path"] not in message


@pytest.mark.parametrize("at", ["nan", "500", "-1"])
def test_raceline_1925_zoom_at_is_a_place_on_the_lap(tmp_path, capsys, at):
    path = _driven(tmp_path, draw.load(_porto("050")))
    args = [_porto("050"), "--driven", path, f"--zoom-at={at}"]
    out = tmp_path / "z.png"
    assert "--zoom-at" in _refused(capsys, [*args, "--out", out])


def test_raceline_1926_a_jump_is_judged_by_the_fastest_planned_speed(
    tmp_path,
):
    line = draw.load(_porto("050"))
    far = 3 * line.v.max() * 0.02 + 0.1
    path = tmp_path / "driven.csv"
    path.write_text(f"0,0,0\n0.02,0.1,0\n0.04,{0.1 + far},0\n")
    assert [len(p) for p in draw.driven_trace(path, [line])] == [2, 1]


def test_raceline_1927_the_top_speed_is_not_a_corners_slowest():
    s = np.arange(0.0, 40.0, 0.1)
    v = np.full(len(s), 4.5)
    v[50] -= 0.001  # rounding on the speed cap
    v -= np.maximum(0.0, 1.0 - np.abs(s - 20.0))
    assert [round(float(s[i]), 1) for i in draw.slow_corners(s, v, 40.0)] == [
        20.0
    ]


def test_raceline_1928_the_grip_title_says_when_it_may_pass_the_limit(
    tmp_path,
):
    shared = draw.load(_copy(tmp_path, 0.273, "shared"))
    apart = draw.load(_copy(tmp_path, None, "apart"))
    assert "may pass the limit" not in draw.grip_title(shared)
    assert "may pass the limit" in draw.grip_title(apart)
    shared.ay_limit = np.linspace(7.0, 8.0, len(shared.s))
    assert draw.limit_text(shared) == "planned grip limit 7 to 8"


def test_raceline_1929_the_driven_number_names_the_line_followed(
    tmp_path, monkeypatch
):
    seen = []
    drawn = draw._together

    def spy(plt, lines, names, driven, *rest):
        seen.extend((number, stem) for number, stem, _ in driven)
        return drawn(plt, lines, names, driven, *rest)

    monkeypatch.setattr(draw, "_together", spy)
    path = _driven(tmp_path, draw.load(_porto("200")))
    args = [str(_porto(w)) for w in ("050", "200")]
    args += ["--driven", f"2={path}", "--driven", str(path)]
    assert draw.main([*args, "--out", str(tmp_path / "n.png")]) == 0
    assert seen == [(2, "driven"), (1, "driven")]


def test_raceline_1930_zoom_at_moves_the_enlarged_part(tmp_path, monkeypatch):
    views = []
    drawn = draw._together

    def spy(*args):
        fig = drawn(*args)
        views.append((fig.axes[1].get_xlim(), fig.axes[1].get_ylim()))
        return fig

    monkeypatch.setattr(draw, "_together", spy)
    line = draw.load(_porto("050"))
    tightest = float(line.s[np.argmax(np.abs(line.kappa))])
    at = (tightest + line.length / 2) % line.length
    args = [str(_porto("050")), "--driven", str(_driven(tmp_path, line))]
    args += ["--out", str(tmp_path / "z.png")]
    assert draw.main(args) == 0
    assert draw.main([*args, f"--zoom-at={at}"]) == 0
    assert views[0] != views[1]
    point = line.xy[np.abs(line.s - at).argmin()]
    for limits, value in zip(views[1], point, strict=True):
        assert limits[0] < value < limits[1]

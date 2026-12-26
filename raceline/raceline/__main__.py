"""``python -m raceline``: optimize a raceline, verify it, write it.

Exit codes; nothing is written unless the code is 0:

0  written
2  no line passed: the verifier rejected it or, with ``--margin auto`` or
   ``--repair``, the solver said there is none (infeasible, not solvable)
   (also argparse's code for a bad argument)
3  the input was refused, by the extractor, by ``--margin auto`` finding no
   room, or ``--ground-truth-map`` without ground-truth walls (TUM never run)
4  a solve ended without a verdict: out of time (``--timeout``, or the
   solver's own limit), killed, or any failure that is not the solver saying
   there is no line

Any other code is an error: options that do not go together, or, without
``--margin auto`` or ``--repair``, a solver that said there is no line.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

import numpy as np
import yaml

from raceline import diagnose, limits, verify
from raceline.active_limits import active_limits, combined_grip
from raceline.extract import (
    Pose2D,
    extract_track,
    load_map,
    observed_mask,
    track_bounds,
)
from raceline.layout import (
    LIMITS_MD,
    RACELINE_CSV,
    RACELINE_YAML,
    REFERENCE_CSV,
    check_limit_set,
    record_dir,
)
from raceline.optimize import (
    DEFAULT_MARGINS,
    DEFAULT_PASSES,
    MARGIN_FLOOR_M,
    MARGIN_STEP_M,
    MINTIME_CURV_WINDOW,
    MINTIME_MAX_ITER,
    MINTIME_MAX_WALL_S,
    MINTIME_MU_INIT,
    MINTIME_THREADS,
    MINTIME_TYRE_SET,
    OPTIMIZERS,
    REPAIR_BAND_M,
    REPAIR_WIDTH_EXTRA,
    REPROFILE_LIMIT_SCALE,
    Raceline,
    _lap_time,
    margin_for_width,
    mintime_chain,
    optimize,
    repair_line,
    reprofile_speed,
    tum_ini,
    tum_mintime_ini,
    write_raceline_csv,
)
from raceline.track import load_track
from raceline.tum import MintimeFailed, SolverInfeasible
from raceline.vehicle import VehicleLimits, load_tyres, load_vehicle

PACKAGE = Path(__file__).resolve().parents[1]
# The data repo's tracks root: a record goes to
# `<out-dir>/<Map>/racelines/<optimizer>/<limit set>/` (ADR 0009, D2).
DEFAULT_OUT = PACKAGE.parent / "third_party" / "GR-roboracer-data" / "tracks"
CODE_FILES = (
    "raceline/__main__.py",
    "raceline/extract.py",
    "raceline/geometry.py",
    "raceline/live_view.py",
    "raceline/optimize.py",
    "raceline/track.py",
    "raceline/tum.py",
    "raceline/vehicle.py",
    "raceline/verify.py",
    "tum_env/live_sink.py",
    "tum_env/pyproject.toml",
    "tum_env/run_tum.py",
    "tum_env/run_tum_mintime.py",
    "tum_env/uv.lock",
)
# The "optimizer code" a committed min-time line was proven with (Q8, owner
# ruling E-3): all of it, since extract, track, geometry, vehicle and the
# runner shape the min-time inputs as much as the wrapper does.
MINTIME_CODE_FILES = CODE_FILES
DEFAULT_PLOTS = PACKAGE.parent / "log" / "raceline"
EXIT_NO_VERDICT = 4


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _blob(path: Path) -> str:
    """Git's blob SHA, equal to ``git rev-parse HEAD:<path>`` when clean."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _tum_pin() -> dict[str, str]:
    deps = tomllib.loads((PACKAGE / "tum_env" / "pyproject.toml").read_text())[
        "project"
    ]["dependencies"]
    return {
        d.split("@")[0].split("=")[0].strip(): d
        for d in deps
        if "global-racetrajectory" in d or "trajectory-planning" in d
    }


def _limit_set(value: str) -> str:
    try:
        return check_limit_set(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _margin(value: str) -> float | str:
    return value if value == "auto" else float(value)


def _recorded_command(argv: list[str]) -> str:
    """The command as recorded: ``--out-dir`` is left out when it is the
    default, so the record replays on any checkout (and in a worktree), and
    ``--live-view`` always (a viewer's file, not an input)."""
    kept, skip = [], False
    for i, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg == "--live-view":
            skip = True
            continue
        if arg.startswith("--live-view="):
            continue
        if (
            arg == "--out-dir"
            and i + 1 < len(argv)
            and Path(argv[i + 1]).resolve() == Path(DEFAULT_OUT).resolve()
        ):
            skip = True
            continue
        if (
            arg.startswith("--out-dir=")
            and Path(arg.split("=", 1)[1]).resolve()
            == Path(DEFAULT_OUT).resolve()
        ):
            continue
        kept.append(arg)
    return "python -m raceline " + " ".join(kept)


def _with_margin(argv: list[str], margin: float) -> list[str]:
    """``argv`` with every ``auto`` given to ``--margin`` (also abbreviated, or
    as ``--margin=auto``) replaced by ``margin``: the record's command must
    replay the line without the retries."""
    out = list(argv)
    for i, arg in enumerate(out):
        flag, eq, value = arg.partition("=")
        if not (len(flag) >= len("--mar") and "--margin".startswith(flag)):
            continue
        if eq and value == "auto":
            out[i] = f"{flag}={margin:g}"
        elif not eq and out[i + 1 : i + 2] == ["auto"]:
            out[i + 1] = f"{margin:g}"
    return out


def _margins(vehicle: VehicleLimits, width: float) -> list[float]:
    """The margins ``--margin auto`` tries: what the narrowest ``width`` has
    room for, then, the line still rejected, one step lower down to the floor
    (GR-roboracer#117 call 6)."""
    start = margin_for_width(vehicle, width)
    steps = round((start - MARGIN_FLOOR_M) / MARGIN_STEP_M)
    return [round(start - k * MARGIN_STEP_M, 6) for k in range(steps + 1)]


def _out_of_time(err: Exception) -> bool:
    """``--timeout``, or IPOPT's wall or CPU time limit."""
    return isinstance(err, subprocess.TimeoutExpired) or (
        isinstance(err, MintimeFailed)
        and str(err.status).endswith("Time_Exceeded")
    )


def _rejected(err: Exception) -> bool:
    """The solver itself saying there is no line: the only solver failure that
    counts as a rejected attempt. Anything else says nothing about the line."""
    return isinstance(err, SolverInfeasible) or (
        isinstance(err, MintimeFailed)
        and err.status == "Infeasible_Problem_Detected"
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m raceline", description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--track", type=Path, help="a committed track YAML")
    src.add_argument("--map", type=Path, help="a map_server YAML")
    p.add_argument(
        "--start-pose", type=float, nargs=3, metavar=("X", "Y", "YAW")
    )
    p.add_argument("--direction", choices=("cw", "ccw"))
    p.add_argument(
        "--walls", choices=("observed", "non_free", "drawn"), default=None
    )
    p.add_argument("--vehicle", type=Path, required=True)
    p.add_argument("--optimizer", required=True, choices=sorted(OPTIMIZERS))
    p.add_argument(
        "--limit-set",
        required=True,
        type=_limit_set,
        help="the folder this record is filed under: "
        "<sim>-<source>-<caps>-<grip>[-<qualifier>]-v<N> (data repo README)",
    )
    p.add_argument("--ground-truth-track", type=Path)
    p.add_argument(
        "--ground-truth-map",
        type=Path,
        help="a map_server YAML whose occupied cells judge a sharp tip (D16)",
    )
    p.add_argument(
        "--margin",
        type=_margin,
        metavar="M|auto",
        help="m per side; default per optimizer (optimize.DEFAULT_MARGINS). "
        "auto: what the narrowest corridor has room for "
        "(optimize.margin_for_width), then 0.05 m lower while the line is "
        "rejected, down to 0.20; the record holds the number",
    )
    p.add_argument(
        "--repair",
        action="store_true",
        help="tum_mintime with --map and --walls drawn only: a rejected line "
        "is smoothed in a narrow band (optimize.repair_line) and verified "
        "again",
    )
    p.add_argument(
        "--passes",
        type=int,
        help="min-curv passes; default per optimizer (optimize.DEFAULT_PASSES)",
    )
    p.add_argument(
        "--reference",
        type=Path,
        help="tum_mintime only: seed from this min-curv line (a CSV) instead "
        "of computing one",
    )
    p.add_argument(
        "--curvature-window",
        type=float,
        metavar="M",
        help="tum_mintime only: the solver's curvature preview and review, m "
        f"(default {MINTIME_CURV_WINDOW}); recorded when given",
    )
    p.add_argument(
        "--plots",
        type=Path,
        help="where the diagnostic plots go (default log/raceline/<track>/"
        "<optimizer>/<limit set>/, never the data repo)",
    )
    p.add_argument(
        "--reprofile-speed",
        action="store_true",
        help="re-profile the solved speed on the exported path to 0.995 x "
        "the GGV a_y and 0.995 x the GGV / machines a_x "
        "(optimize.reprofile_speed); for tum_mincurv_iqp it also removes "
        "tph's speed jump at the lap closure",
    )
    p.add_argument(
        "--share-grip",
        type=float,
        metavar="DRAG",
        help="with --reprofile-speed: braking or accelerating and cornering "
        "share the GGV a_y (optimize.reprofile_speed). DRAG is the car's "
        "linear drag in 1/s, 0 for none; recorded when given",
    )
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--live-view",
        type=Path,
        metavar="PATH",
        help="append the optimizer's iterations and stage events to this "
        "JSONL as it runs (schema v1, raceline/live_view.py), and copy it "
        "beside the plots at the end; not recorded in the command",
    )
    p.add_argument("--name")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--timeout", type=float)
    return p


def _input_map(args, name: str):
    """(track, input WallSet), or raises ValueError (the extractor's)."""
    grid = load_map(args.map)
    x, y, yaw = args.start_pose
    track = extract_track(
        grid,
        grid.resolution,
        grid.origin,
        Pose2D(x, y, yaw),
        args.direction,
        name=name,
        walls=args.walls,
    )
    right, left = track_bounds(grid, track.xy, walls=args.walls)
    return track, verify.WallSet(
        "input",
        left,
        right,
        left_observed=observed_mask(grid, left),
        right_observed=observed_mask(grid, right),
    )


def _verdict_doc(v: verify.Verdict) -> dict:
    return {
        "ok": v.ok,
        "min_clearance": {k: float(x) for k, x in v.min_clearance.items()},
        "max_abs_kappa": float(v.max_abs_kappa),
        "max_ay_ratio": float(v.max_ay_ratio),
        "max_ax_ratio": float(v.max_ax_ratio),
        "unobserved_share": {
            k: float(x) for k, x in v.unobserved_share.items()
        },
        "tips": v.tips,
    }


def _repo_path(path: Path) -> str:
    """``path`` as the yaml records it: repo-relative when it lies inside the
    repo (a worktree under ``/ws/.scratch/`` and the checkout then agree),
    else as given."""
    path = Path(path)
    if path.is_absolute():
        try:
            return str(path.resolve().relative_to(PACKAGE.parent.resolve()))
        except ValueError:
            pass
    return str(path)


def _curvature_window(args) -> float:
    if args.curvature_window is None:
        return MINTIME_CURV_WINDOW
    return args.curvature_window


def _mintime_parameters(args, vehicle, reference_csv: Path) -> dict:
    """The min-time run's own parameters. The reference's margin, passes and
    ini are the min-curv stage's whether it ran or was handed in, so a run
    with ``--reference`` records what the end-to-end run recorded."""
    given = args.curvature_window
    return {
        "ini": tum_mintime_ini(
            vehicle, args.margin, curv_window=_curvature_window(args)
        ),
        **({} if given is None else {"curvature_window": given}),
        "tyre_set": MINTIME_TYRE_SET,
        "solver_options": {
            "mu_init": MINTIME_MU_INIT,
            "max_iter": MINTIME_MAX_ITER,
            "max_wall_time_s": MINTIME_MAX_WALL_S,
            "threads": MINTIME_THREADS,
            "exact_arc_length": True,
        },
        "reference": {
            "path": _repo_path(args.reference or reference_csv),
            "sha256": _sha256(reference_csv),
            "margin": args.margin,
            "passes": DEFAULT_PASSES["tum_mincurv_iqp"],
            "ini": tum_ini(vehicle),
        },
    }


def _tyre_demand(line: Raceline, linear_drag: float) -> float:
    """The most ``optimize.reprofile_speed``'s shared demand asks, m/s^2."""
    ax = line.a + linear_drag * line.v
    return float(np.hypot(line.v**2 * line.kappa, ax).max())


def _reprofiled(args, raw: Raceline, vehicle: VehicleLimits) -> Raceline:
    """``reprofile_speed`` on the solved line, with its summary on stderr.
    For min-curvature it also removes tph 0.78's speed jump at the lap
    closure (its closed solver keeps the unpropagated copy of the backward
    pass: Porto, the fast car, 3.95 -> 3.52 m/s over 0.1 m)."""
    drag = args.share_grip
    shared = {} if drag is None else {"linear_drag": drag}
    line = reprofile_speed(raw, vehicle, **shared)
    raw_r = verify._limit_ratios(raw, vehicle)
    print(
        f"speed reprofile: lap estimate {_lap_time(raw):.3f} -> "
        f"{_lap_time(line):.3f} s, "
        f"{int(np.sum(line.v < raw.v))} points lowered, raw max "
        f"a_y ratio {raw_r['ay_ratio'].max():.4f}, a_x ratio "
        f"{raw_r['ax_ratio'].max():.4f}",
        file=sys.stderr,
    )
    if shared:
        print(
            f"grip shared (drag {drag:g} 1/s): tyre demand max "
            f"{_tyre_demand(raw, drag):.3f} -> {_tyre_demand(line, drag):.3f} "
            "m/s^2",
            file=sys.stderr,
        )
    return line


def _report(line: Raceline, vehicle, export_dir: Path, ini: str) -> dict:
    """What a planned line runs into and assumes, printed to stderr. The
    shares are the solver's own, read before any reprofile; the rest is the
    final line's."""
    hardest = int(np.argmin(line.a))
    report = {
        "lap_estimate_s": _lap_time(line),
        "active_limits": active_limits(export_dir, ini),
        "combined_grip": combined_grip(line, vehicle),
        "top_speed_mps": float(line.v.max()),
        "hardest_braking": {
            "decel_mps2": float(-line.a[hardest]),
            "speed_mps": float(line.v[hardest]),
        },
    }
    grip = report["combined_grip"]
    print(
        f"lap estimate {report['lap_estimate_s']:.3f} s; active limits "
        f"(share of solver nodes): {limits.shares(report)}; combined grip "
        f"max {grip['max']:.3f}, {100 * grip['share_over']:.0f} % of the lap "
        "over 1",
        file=sys.stderr,
    )
    return report


def _provenance(
    args, vehicle, track, line, verdict, argv, mintime=None
) -> dict:
    source = args.map or args.track
    src = {"path": str(source), "sha256": _sha256(source)}
    if args.map:
        image = yaml.safe_load(Path(args.map).read_text())["image"]
        src["image_sha256"] = _sha256(Path(args.map).parent / image)
    gt = args.ground_truth_track
    gt_map = args.ground_truth_map
    gt_map_doc = None
    if gt_map:
        image = yaml.safe_load(Path(gt_map).read_text())["image"]
        gt_map_doc = {
            "path": str(gt_map),
            "sha256": _sha256(gt_map),
            "image_sha256": _sha256(Path(gt_map).parent / image),
        }
    tables = {
        "ggv_sha256": _sha256(vehicle.ggv_path),
        "ax_max_machines_sha256": _sha256(vehicle.ax_max_machines_path),
    }
    params = {
        "margin": args.margin,
        "safety_width": vehicle.safety_width(args.margin),
        "passes": args.passes,
        "allowance": verify.EXTRACTION_ALLOWANCE,
        "walls": args.walls,
    }
    if args.map:
        params["start_pose"] = list(args.start_pose)
        params["direction"] = args.direction
    vehicle_doc = {
        "path": str(args.vehicle),
        "sha256": _sha256(args.vehicle),
        **tables,
    }
    if vehicle.planning_path is not None:
        vehicle_doc["planning_sha256"] = _sha256(vehicle.planning_path)
    extra = {}
    if mintime is None:
        params["ini"] = tum_ini(vehicle)
    else:
        params.update(_mintime_parameters(args, vehicle, mintime["reference"]))
    if args.repair:
        params["repair"] = {
            "applied": args.repaired,
            "band": REPAIR_BAND_M,
            "width_extra": REPAIR_WIDTH_EXTRA,
        }
    if args.reprofile_speed:
        params["speed_reprofile"] = {"limit_scale": REPROFILE_LIMIT_SCALE}
        if args.share_grip is not None:
            params["speed_reprofile"]["shared_grip"] = {
                "linear_drag": args.share_grip
            }
    if mintime is not None:
        vehicle_doc["dynamics_sha256"] = _sha256(vehicle.dynamics_path)
        vehicle_doc["tyres_sha256"] = _sha256(
            load_tyres(vehicle, MINTIME_TYRE_SET).path
        )
        extra["solver"] = mintime["solver"]
        if "report" in mintime:
            extra["report"] = mintime["report"]
    return {
        "format_version": 1,
        "track": track.name,
        "vehicle_version": vehicle.version,
        "limit_set": args.limit_set,
        "optimizer": args.optimizer,
        "source": src,
        "ground_truth": (
            {"path": str(gt), "sha256": _sha256(gt)} if gt else None
        ),
        "ground_truth_map": gt_map_doc,
        "vehicle": vehicle_doc,
        "code": {p: _blob(PACKAGE / p) for p in CODE_FILES},
        "tum": _tum_pin(),
        "parameters": params,
        "verdict": _verdict_doc(verdict),
        **extra,
        "command": _recorded_command(argv),
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    if args.map:
        if args.start_pose is None or args.direction is None:
            sys.exit("--map needs --start-pose and --direction")
        args.walls = args.walls or "observed"
    elif args.walls or args.start_pose or args.direction:
        sys.exit("--walls, --start-pose and --direction go with --map")
    if args.ground_truth_map and not (args.ground_truth_track or args.track):
        print(
            "input: --ground-truth-map needs --ground-truth-track or --track",
            file=sys.stderr,
        )
        return 3
    mintime = args.optimizer == "tum_mintime"
    if args.reference and not mintime:
        sys.exit(
            f"--reference goes with --optimizer tum_mintime, not "
            f"{args.optimizer}"
        )
    if args.curvature_window is not None and not (
        mintime and 0 < args.curvature_window < math.inf
    ):
        sys.exit(
            "--curvature-window goes with --optimizer tum_mintime and must "
            f"be finite and > 0, got {args.curvature_window} with "
            f"{args.optimizer}"
        )
    if args.share_grip is not None and not (
        args.reprofile_speed and 0 <= args.share_grip < math.inf
    ):
        sys.exit(
            "--share-grip goes with --reprofile-speed and must be finite and "
            f">= 0, got {args.share_grip}"
        )
    if args.repair and not (mintime and args.map and args.walls == "drawn"):
        sys.exit(
            "--repair goes with --optimizer tum_mintime, --map and "
            "--walls drawn"
        )
    if args.walls == "drawn" and not mintime:
        sys.exit(
            "--walls drawn goes with --optimizer tum_mintime, not "
            f"{args.optimizer}"
        )
    if args.margin is None:
        args.margin = DEFAULT_MARGINS[args.optimizer]
    if args.passes is None:
        args.passes = DEFAULT_PASSES[args.optimizer]
    stem = (args.map or args.track).stem.lower()
    name = args.name or stem
    # The folder is keyed by the map file's stem with its case kept (the
    # scenario's `environment.map`); `name` is only the record's `track`.
    map_key = (args.map or args.track).stem
    vehicle: VehicleLimits = load_vehicle(args.vehicle)
    if args.live_view is not None:
        args.live_view.parent.mkdir(parents=True, exist_ok=True)

    try:
        if args.map:
            track, input_walls = _input_map(args, name)
        else:
            track = load_track(args.track)
            input_walls = verify.track_walls(track, "input")
    except ValueError as err:
        print(f"input: {err}", file=sys.stderr)
        return 3
    cells = None
    if args.ground_truth_map:
        cells = verify.observed_cells(
            load_map(args.ground_truth_map), str(args.ground_truth_map)
        )
    if args.ground_truth_track:
        truth = verify.track_walls(
            load_track(args.ground_truth_track), "ground_truth", cells
        )
    elif args.track:
        truth = verify.track_walls(track, "ground_truth", cells)
    else:
        truth = None
        print(
            "warning: no --ground-truth-track; ground truth is unchecked",
            file=sys.stderr,
        )

    folder = record_dir(args.out_dir, map_key, args.optimizer, args.limit_set)
    auto = args.margin == "auto"
    margins = [args.margin]
    if auto:
        width = float((track.w_left + track.w_right).min())
        try:
            margins = _margins(vehicle, width)
        except ValueError as err:
            print(f"input: {err}", file=sys.stderr)
            return 3
        print(
            f"narrowest corridor {width:.3f} m: margin {margins[0]:.2f} m "
            "first",
            file=sys.stderr,
        )
    # A drawn map's walls are exact, so the reference widths are measured to
    # them and the repair keeps to them.
    walls = None
    if args.walls == "drawn":
        walls = (input_walls.left, input_walls.right)
    # With neither option there is one attempt and an infeasible one raises.
    retrying = auto or args.repair

    with tempfile.TemporaryDirectory() as scratch:
        for margin in margins:
            args.margin, args.repaired = margin, False
            recorded = _with_margin(argv, margin) if auto else argv

            def judge(line, solved, recorded=recorded):
                return _verify_and_write(
                    args,
                    recorded,
                    vehicle,
                    track,
                    line,
                    input_walls,
                    truth,
                    folder,
                    solved,
                    name,
                )

            if retrying:
                print(f"attempt margin {margin:.2f} m", file=sys.stderr)
            try:
                line, solved, export_dir = _solve(
                    args, vehicle, track, walls, Path(scratch)
                )
                code = judge(line, solved)
                if code and args.repair:
                    print(
                        f"attempt margin {margin:.2f} m, repaired",
                        file=sys.stderr,
                    )
                    line = repair_line(
                        line, vehicle, margin, walls, args.timeout
                    )
                    args.repaired = True
                    line, solved = _finished(
                        args, vehicle, line, solved, export_dir
                    )
                    code = judge(line, solved)
            except (RuntimeError, subprocess.TimeoutExpired) as err:
                if not _rejected(err):
                    out = _out_of_time(err)
                    print(
                        f"{'out of time' if out else 'solver stopped'} at "
                        f"margin {margin:.2f} m, nothing written: {err}",
                        file=sys.stderr,
                    )
                    return EXIT_NO_VERDICT
                if not retrying:
                    raise
                print(f"  solver failed: {err}", file=sys.stderr)
                code = 2
            if code == 0:
                break
    return code


def _solve(args, vehicle, track, walls, scratch: Path):
    """One solve at ``args.margin``: (line, the min-time run's facts or None,
    the folder of the solver's export or None)."""
    mintime = args.optimizer == "tum_mintime"
    solver = None
    reference_csv = None
    export_dir = None
    started = time.monotonic()
    if mintime:
        if args.passes != DEFAULT_PASSES["tum_mintime"]:
            sys.exit("tum_mintime is one solve: --passes must be 1")
        reference_csv = args.reference or scratch / "ref.csv"
        # Only a planned vehicle gets a report, so only it keeps the export.
        if vehicle.planning_path is not None:
            export_dir = scratch / f"export-{args.margin:g}"
        line, status = mintime_chain(
            track,
            vehicle,
            args.margin,
            args.timeout,
            reference_csv=args.reference,
            reference_out=reference_csv,
            live_view=args.live_view,
            curv_window=_curvature_window(args),
            export_dir=export_dir,
            walls=walls,
        )
        solver = {
            "status": status["status"],
            "iterations": status["iterations"],
            "wall_s": status["wall_time_s"],
        }
    else:
        line: Raceline = optimize(
            track,
            vehicle,
            args.optimizer,
            margin=args.margin,
            passes=args.passes,
            timeout=args.timeout,
            live_view=args.live_view,
        )
    solved = None
    if solver is not None:
        solved = {"reference": reference_csv, "solver": solver}
    if args.reprofile_speed:
        line = _reprofiled(args, line, vehicle)
    print(
        f"stage {args.optimizer}: {time.monotonic() - started:.1f} s",
        file=sys.stderr,
    )
    if export_dir is not None:
        solved = _with_report(args, vehicle, line, solved, export_dir)
    return line, solved, export_dir


def _with_report(args, vehicle, line, solved, export_dir: Path) -> dict:
    ini = tum_mintime_ini(
        vehicle, args.margin, curv_window=_curvature_window(args)
    )
    return {**solved, "report": _report(line, vehicle, export_dir, ini)}


def _finished(args, vehicle, line, solved, export_dir):
    """A repaired line through what a solved one goes through after its
    solve. The report's limit shares stay the min-time solver's."""
    if args.reprofile_speed:
        line = _reprofiled(args, line, vehicle)
    if export_dir is not None:
        solved = _with_report(args, vehicle, line, solved, export_dir)
    return line, solved


def _verify_and_write(
    args, argv, vehicle, track, line, input_walls, truth, folder, mintime, name
) -> int:
    required = verify.required_clearances(vehicle, args.margin)
    pairs = [(input_walls, required["input"])]
    if truth is not None:
        pairs.append((truth, required["ground_truth"]))
    verdict = verify.verify(line, vehicle, pairs, track)
    if not args.no_plots:
        # On rejection too: the plot is how a rejected line is understood.
        plots = args.plots or (
            DEFAULT_PLOTS / name / args.optimizer / args.limit_set
        )
        diagnose.write(line, vehicle, pairs, track, plots)
        if args.live_view is not None and Path(args.live_view).is_file():
            plots.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(args.live_view, plots / "live_view.jsonl")
    if not verdict.ok:
        print("rejected by the verifier:", file=sys.stderr)
        for failure in verdict.failures:
            print(f"  {failure}", file=sys.stderr)
        return 2

    write_raceline_csv(line, folder / RACELINE_CSV)
    if mintime is not None and args.reference is None:
        written = folder / REFERENCE_CSV
        written.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mintime["reference"], written)
        mintime = {**mintime, "reference": written}
    doc = _provenance(args, vehicle, track, line, verdict, argv, mintime)
    (folder / RACELINE_YAML).write_text(yaml.safe_dump(doc, sort_keys=False))
    limits.write(folder / LIMITS_MD, doc, vehicle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

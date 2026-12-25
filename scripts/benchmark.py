#!/usr/bin/env python3
"""The benchmark command: implementations of one role, side by side.

``run`` drives a role's matrix (implementation x seed) and prints the tables,
``render`` re-renders a saved run, ``score`` scores one saved recording
against a line, ``roles`` names the roles a PR's new
implementations belong to, and ``history`` tabulates the nightly's quality
reports. It ranks nothing and gates nothing (ADR 0005, ADR 0008 section 5):
the only failure it reports is structural, meaning the data is broken. It is
run on demand, and by the Benchmark workflow on a PR that adds an
implementation to ``config/reference_stack.yaml``; never on a schedule.

Everything above ``run_role`` is pure (stdlib plus a lazy ``yaml``); the code
that launches the stack lives in ``scripts/benchmark_runs.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# `python3 scripts/benchmark.py` puts scripts/ first, not the repo root, so
# `from scripts.x import ...` and the probes' own `scripts.` import need both.
for _path in (REPO, REPO / "tests" / "lib"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scripts import (  # noqa: E402
    benchmark_runs,  # noqa: E402
    pose_source_report,
    raceline_report,
)
from scripts.changed_scope import stack_from_dict  # noqa: E402
from scripts.pose_source_report import cell  # noqa: E402

# reference_stack role -> the benchmark role that compares its implementations.
BENCHMARKED_ROLES = {"pose_source": "localization", "planner": "planning"}
# Implementations of a benchmarked role that are deliberately not rows.
NOT_BENCHMARKED = {
    "pose_source": {
        "ground_truth": (
            "not an estimator; publishes no composed /localization/odom "
            "(pose_source_report)"
        )
    }
}
# planner implementation -> the lines of a vehicle parameter version it
# drives: the track centerline, or each committed raceline.
PLANNER_RUNNABLE = {
    "track_centerline": lambda version: ["centerline"],
    "optimized_raceline": lambda version: [
        line
        for line in benchmark_runs.lines_of(version)
        if line != "centerline"
    ],
}
# The benchmark roles in the order they run and print.
ROLE_ORDER = ("localization", "planning")


def _implementations(stack: Mapping) -> set[tuple[str, str]]:
    parsed = stack_from_dict(stack, {}, {})
    return {(impl.role, impl.name) for impl in parsed.implementations}


def added_implementations(
    base: Mapping, head: Mapping
) -> list[tuple[str, str]]:
    """(role, implementation) pairs in ``head`` and not in ``base``, in the
    order ``head`` lists them. A promotion or a paths edit is not an addition;
    a rename is."""
    before = _implementations(base)
    parsed = stack_from_dict(head, {}, {})
    return [
        (impl.role, impl.name)
        for impl in parsed.implementations
        if (impl.role, impl.name) not in before
    ]


def benchmark_roles(
    added: list[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, str]]]:
    """(benchmark roles to run, additions in a role with no benchmark)."""
    wanted = {BENCHMARKED_ROLES[r] for r, _ in added if r in BENCHMARKED_ROLES}
    unbenchmarked = [(r, n) for r, n in added if r not in BENCHMARKED_ROLES]
    return [role for role in ROLE_ORDER if role in wanted], unbenchmarked


# THE trigger list of the Benchmark workflow (.github/workflows/benchmark.yaml
# `paths`, pinned by CHECK-2770). A change to one of these runs the roles it
# names; `roles` also runs a role for each implementation the diff adds to the
# reference stack. Globs are GitHub's: `**` crosses directories. To trigger on
# another path, add one line here and the same line to the workflow.
STACK_FILE = "config/reference_stack.yaml"
TRIGGER_PATHS: dict[str, tuple[str, ...]] = {
    # an added implementation (ADR 0008 section 5, Q9): roles come from the diff
    STACK_FILE: (),
    # a bump of the data repo (its racelines live there, ADR 0009) is a
    # new or changed line, a planning method
    # (owner call, 2026-11-10): it lands under the one optimized_raceline
    "third_party/GR-roboracer-data": ("planning",),
    # the runner's own edits run once, so a harness change cannot bit-rot
    "scripts/benchmark_runs.py": ROLE_ORDER,
    # what the runner imports to find the survey map and the raceline
    "ros_ws/src/roboracer_bringup/roboracer_bringup/track_data.py": ROLE_ORDER,
    "ros_ws/src/roboracer_bringup/roboracer_bringup/scenario_parameters.py": (
        ROLE_ORDER
    ),
}


def _glob_matches(glob: str, path: str) -> bool:
    import fnmatch  # noqa: PLC0415

    return fnmatch.fnmatchcase(path, glob.replace("**/", "*"))


def triggered_roles(changed: Sequence[str]) -> list[str]:
    """The benchmark roles a list of changed paths triggers, in run order."""
    wanted = {
        role
        for path in changed
        for glob, roles in TRIGGER_PATHS.items()
        for role in roles
        if _glob_matches(glob, path)
    }
    return [role for role in ROLE_ORDER if role in wanted]


def dispatch_roles(role: str) -> list[str]:
    """What a manual dispatch of ``role`` runs: ``all`` is both roles."""
    if role == "all":
        return list(ROLE_ORDER)
    if role in ROLE_ORDER:
        return [role]
    raise ValueError(
        f"unknown role {role!r}: expected one of {ROLE_ORDER} or all"
    )


def lap_cell(run) -> str:
    """A planning run as a table cell: the lap time, ``DNF <m> m`` with the
    distance reached, or the outcome word. A DNF is never a time."""
    if run is None:
        return "-"
    if run["outcome"] == "completed":
        return f"{run['metrics']['lap_time']:.2f}"
    if run["outcome"] == "dnf":
        return f"DNF {run['distance_m']:.1f} m"
    return str(run["outcome"])


def pivot(table: Mapping, row_keys, seeds, cell_of=cell) -> str:
    """An implementation x seed markdown table.

    ``table`` maps ``(row_key, seed)`` to a value; ``cell_of`` formats it. Rows
    appear in ``row_keys`` order and columns in ``seeds`` order: never sorted
    by value, because nothing here ranks. A missing (row, seed) is ``-``."""
    header = ["implementation", *map(str, seeds)]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for key in row_keys:
        label = " / ".join(key) if isinstance(key, tuple) else str(key)
        cells = [
            cell_of(table[(key, seed)]) if (key, seed) in table else "-"
            for seed in seeds
        ]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines) + "\n"


# -- run ----------------------------------------------------------------------

SCORED_AGAINST = "simulator ground truth (f1tenth_gym_jax)"
LEGACY_SCORED_AGAINST = "simulator ground truth (legacy nightly artifact)"
# Localization pivots: one table per scenario for each of these record fields.
LOCALIZATION_FIELDS = ("ate_rmse", "availability", "map_wall_median")
DEFAULT_OUT = REPO / "log" / "benchmark"


@dataclasses.dataclass(frozen=True)
class Matrix:
    roles: list[str]
    seeds: list[int]
    scenarios: list[str]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="drive a role's matrix")
    run.add_argument("--role", choices=(*ROLE_ORDER, "all"), default="all")
    run.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(benchmark_runs.SEEDS),
    )
    run.add_argument(
        "--scenarios",
        nargs="+",
        default=list(pose_source_report.SCENARIOS),
        help="localization only",
    )
    run.add_argument("--out", type=Path, default=DEFAULT_OUT)
    render = commands.add_parser("render", help="re-render a saved report.json")
    render.add_argument("report", type=Path)
    score = commands.add_parser(
        "score", help="score one saved recording against a line"
    )
    score.add_argument("recording", type=Path)
    score.add_argument(
        "--line",
        type=Path,
        required=True,
        help="a raceline CSV, or a track YAML for its centerline",
    )
    score.add_argument(
        "--ggv", type=Path, help="the vehicle's ggv.csv; grip needs it"
    )
    for bound, default in (
        ("start", "the first pose"),
        ("end", "the /scenario/metrics stamp, else the last sample"),
    ):
        score.add_argument(
            f"--{bound}",
            type=float,
            help=f"seconds after the first pose (default: {default})",
        )
    history = commands.add_parser(
        "history",
        help="tabulate downloaded nightly quality reports (write_report)",
    )
    history.add_argument("dirs", nargs="+", type=Path)
    history.add_argument(
        "--field",
        action="append",
        default=None,
        help="a flattened numbers key, e.g. live.ate_rmse; repeatable",
    )
    roles = commands.add_parser(
        "roles", help="the benchmark roles a PR triggers, as a JSON list"
    )
    roles.add_argument("--base-stack", type=Path)
    roles.add_argument(
        "--stack", type=Path, default=REPO / STACK_FILE, help="the head stack"
    )
    roles.add_argument(
        "--changed",
        type=Path,
        help="a file of changed paths, one per line (git diff --name-only)",
    )
    roles.add_argument(
        "--dispatch", choices=(*ROLE_ORDER, "all"), help="a manual run"
    )
    return parser


def plan_matrix(args: argparse.Namespace) -> Matrix:
    """Validate ``run``'s arguments; exits 2 with the reason on a bad one."""
    parser = build_parser()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error(f"--seeds repeats a seed: {args.seeds}")
    for scenario in args.scenarios:
        if scenario == "analytic_circle":
            parser.error(
                "localization on analytic_circle is refused: it is a "
                "rotationally symmetric annulus, so scan matching cannot "
                "observe position along the track and its error is "
                "unmeasurable (gotcha #18)"
            )
        if scenario not in pose_source_report.SCENARIOS:
            parser.error(
                f"unknown scenario {scenario!r}: expected one of "
                f"{list(pose_source_report.SCENARIOS)}"
            )
    return Matrix(
        roles=dispatch_roles(args.role),
        seeds=list(args.seeds),
        scenarios=list(args.scenarios),
    )


def _host_load() -> dict:
    try:
        from roboracer_test_keywords.scenario_runner import (  # noqa: PLC0415
            read_host_load,
        )

        return read_host_load()
    except Exception:  # noqa: BLE001 - a header field, never a failure
        return {}


def _revision() -> str:
    from roboracer_test_keywords import report  # noqa: PLC0415

    return report.revision()


def _write(out: Path, role: str, document: dict) -> None:
    folder = Path(out) / role
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.md").write_text(render_report(document), encoding="utf-8")
    (folder / "report.json").write_text(
        json.dumps(document, indent=2, default=str), encoding="utf-8"
    )


def _block(role, started, seeds, scenarios) -> dict:
    return {
        "role": role,
        "revision": _revision(),
        "started_utc": started.isoformat(),
        "host_load": _host_load(),
        "scored_against": SCORED_AGAINST,
        "seeds": list(seeds),
        "scenarios": list(scenarios),
    }


def _run_localization(seeds, scenarios, out, started, tmp) -> list[str]:
    keys = benchmark_runs.launch_keys()
    present, unknown = pose_source_report.present_sources(keys)
    length = benchmark_runs.track_length()
    expected = {"launch_keys": keys, "scenarios": scenarios, "seeds": seeds}
    records: list[dict] = []
    try:
        for source in pose_source_report.METHODS:
            for scenario in scenarios:
                for seed in seeds:
                    if source in present:
                        row = benchmark_runs.localization_run(
                            source, scenario, seed, length, tmp
                        )
                    else:
                        row = pose_source_report.absent_record(
                            source, scenario, seed
                        )
                    if row is None:
                        continue
                    records.append(row)
                    print(
                        f"localization {source}/{scenario}/seed {seed}: "
                        f"{row['outcome']}, ate_rmse {row['ate_rmse']}, "
                        f"pose {row['pose_rate_hz']} Hz, "
                        f"cpu {row['cpu_ms_per_scan']} ms/scan, "
                        f"map median {row['map_wall_median']}",
                        flush=True,
                    )
    finally:
        _write(
            out,
            "localization",
            {
                "benchmark": _block("localization", started, seeds, scenarios),
                "records": records,
                "unknown": unknown,
                "constants": {
                    "seeds": list(seeds),
                    "time_scale": benchmark_runs.TIME_SCALE,
                    "timeout_seconds": (
                        benchmark_runs.LOCALIZATION_TIMEOUT_SECONDS
                    ),
                    "scenarios": {
                        name: pose_source_report.SCENARIOS[name]
                        for name in scenarios
                    },
                },
                "reference": benchmark_runs.reference_row(),
            },
        )
    return pose_source_report.structural_failures(records, expected)


def _run_planning(seeds, out, started, tmp, session_start) -> list[str]:
    vehicles = benchmark_runs.VEHICLES
    expected = {
        "vehicles": {name: version for name, (_, version) in vehicles.items()},
        "default_vehicle": benchmark_runs.DEFAULT_VEHICLE,
        "seeds": list(seeds),
        "rows": {
            name: benchmark_runs.lines_of(version)
            for name, (_, version) in vehicles.items()
        },
    }
    length = benchmark_runs.track_length()
    runs: list[dict] = []
    try:
        for vehicle, lines in expected["rows"].items():
            for line in lines:
                for seed in seeds:
                    run = benchmark_runs.planning_run(
                        vehicle, line, seed, length, tmp
                    )
                    if run is None:
                        continue
                    runs.append(run)
                    print(
                        f"planning {vehicle}/{line}/seed {seed}: "
                        f"{run['outcome']}, lap "
                        f"{run.get('metrics', {}).get('lap_time')}, "
                        f"distance {run.get('distance_m')}",
                        flush=True,
                    )
    finally:
        regeneration = benchmark_runs.regeneration_record(session_start)
        statics = {}
        for vehicle, (_, version) in vehicles.items():
            for line in expected["rows"][vehicle]:
                fields = benchmark_runs.static_fields(version, line)
                # SIM-5040's key: the record's path under the tracks root
                key = benchmark_runs.regeneration_key(version, line)
                if key in regeneration:
                    fields["solve_seconds"] = regeneration[key]["solve_seconds"]
                statics[(vehicle, line)] = fields
        _write(
            out,
            "planning",
            {
                "benchmark": _block("planning", started, seeds, ["spielberg"]),
                "rows": raceline_report.summarise(runs, statics),
                "runs": runs,
                "regeneration": regeneration,
                "reference": raceline_report.upstream_reference(
                    benchmark_runs.UPSTREAM, "Spielberg"
                ),
            },
        )
    return raceline_report.structural_failures(runs, expected)


def run_role(
    role: str, seeds: Sequence[int], scenarios: Sequence[str], out: Path
) -> list[str]:
    """Drive ``role``'s matrix, write ``<out>/<role>/report.{md,json}`` (also
    when a launch raises) and return ``structural_failures``: why the data is
    broken, empty when it is not. Never judges a value."""
    started = datetime.now(UTC)
    session_start = time.time()
    with tempfile.TemporaryDirectory(prefix="benchmark-") as folder:
        tmp = Path(folder)
        if role == "localization":
            return _run_localization(
                list(seeds), list(scenarios), out, started, tmp
            )
        if role == "planning":
            return _run_planning(list(seeds), out, started, tmp, session_start)
    raise ValueError(f"unknown role {role!r}")


# -- render -------------------------------------------------------------------


def _unique(values) -> list:
    return list(dict.fromkeys(values))


def _header(role: str, block: dict) -> list[str]:
    load = block.get("host_load") or {}
    return [
        f"# Benchmark: {role}",
        "",
        "Research output, not a gate (ADR 0005, ADR 0008 section 5): nothing "
        "here ranks or bounds a value.",
        "",
        f"- revision: {block.get('revision', 'unknown')}",
        f"- started (UTC): {block.get('started_utc', 'unknown')}",
        f"- host load: {json.dumps(load) if load else 'not recorded'}",
        f"- scored against: {block['scored_against']}",
        "",
    ]


def _render_localization(document: dict, block: dict) -> str:
    records = document["records"]
    seeds = block.get("seeds") or _unique(r["seed"] for r in records)
    scenarios = block.get("scenarios") or _unique(
        r["scenario"] for r in records
    )
    out = _header("localization", block)
    for scenario in scenarios:
        for field in LOCALIZATION_FIELDS:
            table = {
                (r["source"], r["seed"]): r[field]
                for r in records
                if r["scenario"] == scenario
            }
            out += [
                f"## {scenario}: {field}",
                "",
                pivot(table, list(pose_source_report.METHODS), seeds),
            ]
    out += ["## Every record", "", pose_source_report.render(records)]
    out.append(
        "Reference (committed survey grid, this metric): "
        + json.dumps(document.get("reference"))
    )
    return "\n".join(out) + "\n"


LINE_SCORE_FIELDS = (
    "sample_count",
    "cross_track_rms",
    "cross_track_p95",
    "cross_track_max",
    "heading_rms",
    "heading_p95",
    "moving_count",
    "speed_error_mean",
    "speed_error_rms",
    "faster_share",
    "grip_p50",
    "grip_p95",
    "grip_max",
    "jump_count",
    "clamps",
)


def _score_cell(value) -> str:
    if isinstance(value, Mapping):
        return ", ".join(f"{k} {v}" for k, v in value.items()) or "none"
    return cell(value)


def line_score_table(runs: Sequence[Mapping], labels: Sequence[str]) -> str:
    """One row per run, in the order given, named by its ``labels`` keys."""
    header = [*labels, *LINE_SCORE_FIELDS]
    out = [
        "## Against the driven line",
        "",
        "Each run against the line it was driving (the track centerline for "
        "a `centerline` run), not against the other runs; nothing here is "
        "ranked or bounded. Metres, radians, m/s (car minus line) and "
        "fractions. Grip used is the measured acceleration over the "
        "vehicle's a_y limit, from a fit over +-0.12 s: read p95, and "
        "compare it only between runs.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for run in runs:
        score = run.get("line_score") or {}
        cells = [_score_cell(score.get(name)) for name in LINE_SCORE_FIELDS]
        if "line_score_error" in run:
            error = str(run["line_score_error"])
            cells[0] = " ".join(error.split()).replace("|", "/")
        named = [_score_cell(run.get(name)) for name in labels]
        out.append("| " + " | ".join([*named, *cells]) + " |")
    return "\n".join(out) + "\n"


def _render_planning(document: dict, block: dict) -> str:
    runs = document["runs"]
    seeds = block.get("seeds") or _unique(r["seed"] for r in runs)
    keys = [(r["vehicle"], r["line"]) for r in document["rows"]]
    table = {((r["vehicle"], r["line"]), r["seed"]): r for r in runs}
    out = _header("planning", block)
    out += [
        "Regeneration is measured by the nightly's SIM-5040, not here.",
        "",
        "## Lap time s (DNF = distance reached)",
        "",
        pivot(table, keys, seeds, lap_cell),
    ]
    if any("line_score" in r or "line_score_error" in r for r in runs):
        out.append(line_score_table(runs, ("vehicle", "line", "seed")))
    out.append(
        raceline_report.render(
            document["rows"],
            document.get("regeneration") or {},
            document.get("reference"),
        )
    )
    return "\n".join(out) + "\n"


def render_report(document: dict) -> str:
    """Markdown for a saved run: this command's own ``report.json`` or a
    legacy nightly ``pose-source-report`` / ``raceline-report`` artifact."""
    block = dict(document.get("benchmark") or {})
    block.setdefault("scored_against", LEGACY_SCORED_AGAINST)
    if "records" in document:
        return _render_localization(document, block)
    if "runs" in document and "rows" in document:
        return _render_planning(document, block)
    raise ValueError("not a benchmark report: no records, or rows and runs")


# -- history ------------------------------------------------------------------


def _flatten(value, prefix: str = "") -> dict:
    """Scalar leaves of nested dicts, keyed ``a.b``; lists are skipped."""
    if isinstance(value, Mapping):
        out: dict = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
        return out
    if isinstance(value, (list, tuple)):
        return {}
    return {prefix: value}


def history(
    dirs: Sequence[Path], fields: Sequence[str] | None = None
) -> tuple[str, list[Path]]:
    """(markdown, skipped files): one table per report ID from the
    ``write_report`` records under each run directory, one row per record.

    Rows are ordered by run directory (as given), revision and seed, never by
    value. Reads files only. A JSON file that is not a report is skipped."""
    by_id: dict[str, list[tuple]] = {}
    skipped: list[Path] = []
    for order, folder in enumerate(dirs):
        for path in sorted(Path(folder).rglob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                report_id, numbers = doc["id"], doc["numbers"]
                if not isinstance(numbers, Mapping):
                    raise TypeError("numbers is not a mapping")
            except (OSError, ValueError, KeyError, TypeError):
                skipped.append(path)
                continue
            seed = doc.get("seed")
            sort = (
                order,
                str(doc.get("revision")),
                -1 if seed is None else seed,
                str(doc.get("implementation")),
            )
            row = (
                Path(folder).name,
                str(doc.get("revision", "unknown"))[:7],
                seed,
                doc.get("implementation"),
            )
            by_id.setdefault(report_id, []).append(
                (sort, row, _flatten(numbers))
            )
    out: list[str] = []
    for report_id in by_id:
        entries = sorted(by_id[report_id], key=lambda e: e[0])
        columns = (
            list(fields)
            if fields
            else _unique(key for _, _, leaves in entries for key in leaves)
        )
        head = ["run", "revision", "seed", "implementation", *columns]
        out += [
            f"## {report_id}",
            "",
            "| " + " | ".join(head) + " |",
            "|" + "---|" * len(head),
        ]
        for _, row, leaves in entries:
            cells = [*row, *(leaves.get(c) for c in columns)]
            out.append("| " + " | ".join(cell(c) for c in cells) + " |")
        out.append("")
    return "\n".join(out), skipped


# -- main ---------------------------------------------------------------------


def _command_run(args: argparse.Namespace) -> int:
    matrix = plan_matrix(args)
    broken = False
    raised: BaseException | None = None
    for role in matrix.roles:
        try:
            failures = run_role(role, matrix.seeds, matrix.scenarios, args.out)
        except Exception as error:  # noqa: BLE001
            # The role's report is already written; the next role still runs
            # and the error is re-raised after it.
            print(f"BENCHMARK ERROR ({role}): {error!r}", flush=True)
            raised = raised or error
            continue
        print((Path(args.out) / role / "report.md").read_text(encoding="utf-8"))
        if failures:
            broken = True
            print(f"STRUCTURAL FAILURES ({role}):")
            print("\n".join(failures))
    if raised is not None:
        raise raised
    return 1 if broken else 0


def _command_render(args: argparse.Namespace) -> int:
    try:
        document = json.loads(args.report.read_text(encoding="utf-8"))
        text = render_report(document)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"benchmark render: {args.report}: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(text, end="")
    return 0


def _command_roles(args: argparse.Namespace) -> int:
    import yaml  # noqa: PLC0415

    if args.dispatch:
        print(json.dumps(dispatch_roles(args.dispatch)))
        return 0
    if args.base_stack is None:
        build_parser().error("roles needs --base-stack or --dispatch")
    base = yaml.safe_load(args.base_stack.read_text(encoding="utf-8"))
    head = yaml.safe_load(args.stack.read_text(encoding="utf-8"))
    roles, unbenchmarked = benchmark_roles(added_implementations(base, head))
    changed = []
    if args.changed:
        changed = [
            line.strip()
            for line in args.changed.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    wanted = set(roles) | set(triggered_roles(changed))
    for role, name in unbenchmarked:
        print(
            f"no benchmark for role {role} ({name} added); ADR 0008 section 5",
            file=sys.stderr,
        )
    print(json.dumps([role for role in ROLE_ORDER if role in wanted]))
    return 0


def _command_score(args: argparse.Namespace) -> int:
    """Print the score of one recording. Exit 0 whatever the values; 2 when
    an input cannot be read."""
    try:
        for path in (args.recording, args.line, args.ggv):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"no such file: {path}")
        from roboracer_evaluation.line_score import (  # noqa: PLC0415
            GripLimit,
        )

        from scripts.compare_localization import poses  # noqa: PLC0415

        events = raceline_report.read_recording_tolerant(args.recording)
        driven = poses(events, "/ground_truth/odom")
        if not driven:
            raise ValueError(f"{args.recording}: no ground-truth poses")
        first = driven[0].stamp
        start, end = (
            None if seconds is None else first + seconds
            for seconds in (args.start, args.end)
        )
        result = benchmark_runs.score_recording_against_line(
            events,
            benchmark_runs.load_line(args.line),
            None if args.ggv is None else GripLimit.from_ggv(args.ggv),
            start=start,
            end=end,
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"benchmark score: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    run = {
        "recording": args.recording.name,
        "line": args.line.name,
        "line_score": result,
    }
    print(line_score_table([run], ("recording", "line")), end="")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _command_run(args)
    if args.command == "render":
        return _command_render(args)
    if args.command == "roles":
        return _command_roles(args)
    if args.command == "score":
        return _command_score(args)
    if args.command == "history":
        text, skipped = history(args.dirs, args.field)
        for path in skipped:
            print(f"skipped (not a quality report): {path}", file=sys.stderr)
        print(text, end="")
        return 0
    raise SystemExit(2)


if __name__ == "__main__":
    raise SystemExit(main())

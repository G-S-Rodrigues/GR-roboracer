"""The ``limits.md`` beside a committed raceline: what it was optimized under.

The table between ``<!-- limits:begin -->`` and ``<!-- limits:end -->`` is
rendered from the record and the vehicle tables, so it cannot drift from them;
the ``## Provenance`` section below it is written by a human and kept.
"""

import re
from pathlib import Path

from raceline.vehicle import VehicleLimits

BEGIN = "<!-- limits:begin -->"
END = "<!-- limits:end -->"
PROVENANCE = "## Provenance"
STUB = (
    "TODO: say which simulator, where the numbers come from, which caps and "
    "which grip basis, with the vehicle-file lines that justify each."
)


def _ini_number(ini: str, key: str) -> str:
    found = re.search(rf'"{key}": *(-?[0-9.eE+-]+)', ini or "")
    return found.group(1) if found else "n/a"


def shares(report: dict) -> str:
    """``report``'s active limits as one line of percentages."""
    return ", ".join(
        f"{name.replace('_', ' ')} {100 * share:.0f} %"
        for name, share in report["active_limits"].items()
    )


def _extra_rows(record: dict) -> list[tuple[str, str]]:
    """Rows for what only some records have, so older tables keep their text."""
    params = record["parameters"]
    ini = params.get("ini", "")
    veh = record["vehicle"]
    rows = []
    if '"omega_z_max"' in ini:
        bound = _ini_number(ini, "omega_z_max")
        rows.append(("yaw-rate bound (rad/s)", bound))
    if "planning_sha256" in veh:
        rows.append(("planning.yaml sha256", f"`{veh['planning_sha256']}`"))
    if "curvature_window" in params:
        rows.append(("curvature window (m)", f"{params['curvature_window']}"))
    reprofile = params.get("speed_reprofile", {})
    if "shared_grip" in reprofile:
        drag = reprofile["shared_grip"]["linear_drag"]
        shared = (
            f"hypot(a_y, a_x + {drag:g} v) at most "
            f"{reprofile['limit_scale']:g} x ay"
        )
        rows.append(("speed reprofile shares the grip", shared))
    repair = params.get("repair", {})
    repaired = repair.get("applied", False)
    if repaired:
        how = (
            f"yes: one min-curvature run in a {repair['band']:g} m band, the "
            "min-time line having been rejected"
        )
        rows.append(("repaired", how))
    report = record.get("report")
    if report is None:
        return rows
    mass = float(_ini_number(ini, "mass"))
    grip = report["combined_grip"]
    braking = report["hardest_braking"]
    # the shares are read from the solve, which a repair comes after
    nodes = "share of solver nodes" + (", before the repair" * repaired)
    rows += [
        ("lap estimate (s)", f"{report['lap_estimate_s']:.3f}"),
        (f"active limits ({nodes})", shares(report)),
        (
            "combined grip",
            f"max {grip['max']:.3f}, {100 * grip['share_over']:.1f} % of the "
            "lap over 1",
        ),
        (
            "drive the solver was given (m/s^2)",
            f"{float(_ini_number(ini, 'f_drive_max')) / mass:.2f}",
        ),
        (
            "brake the solver was given (m/s^2)",
            f"{float(_ini_number(ini, 'f_brake_max')) / mass:.2f}",
        ),
        ("line top speed (m/s)", f"{report['top_speed_mps']:.2f}"),
        (
            "line's hardest braking",
            f"{braking['decel_mps2']:.2f} m/s^2 at "
            f"{braking['speed_mps']:.2f} m/s",
        ),
    ]
    return rows


def render(record: dict, vehicle: VehicleLimits) -> str:
    """The marked table block (markers included) for ``record``."""
    params = record["parameters"]
    ini = params.get("ini", "")
    veh = record["vehicle"]
    ggv_ay = float(vehicle.ggv[0, 2])
    rows = [
        ("limit set", record["limit_set"]),
        ("vehicle version", record["vehicle_version"]),
        ("optimizer", record["optimizer"]),
        ("v_max (m/s)", _ini_number(ini, "v_max")),
        ("ax cap (m/s^2)", f"{vehicle.a_x_max:g}"),
        ("brake cap (m/s^2)", "= ax (GGV)"),
        ("ay, GGV at v=0 (m/s^2)", f"{ggv_ay:.6f}"),
        ("mue used", _ini_number(ini, "mue") if "mue" in ini else "n/a"),
        ("width_opt (m)", _ini_number(ini, "width_opt")),
        ("safety_width (m)", f"{params['safety_width']:.4f}"),
        ("margin (m per side)", f"{params['margin']:g}"),
        ("curvlim (1/m)", _ini_number(ini, "curvlim")),
        ("tyre set", str(params.get("tyre_set", "n/a"))),
        ("vehicle file", f"`{veh['path']}` sha256 `{veh['sha256']}`"),
        ("ggv.csv sha256", f"`{veh['ggv_sha256']}`"),
        ("ax_max_machines.csv sha256", f"`{veh['ax_max_machines_sha256']}`"),
        *_extra_rows(record),
    ]
    lines = [BEGIN, "", "| Limit | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    lines += ["", END]
    return "\n".join(lines)


def write(
    path: Path, record: dict, vehicle: VehicleLimits, title: str | None = None
) -> None:
    """Write ``limits.md``: replace the table block, keep ``## Provenance``."""
    path = Path(path)
    block = render(record, vehicle)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        if BEGIN in text and END in text:
            head, rest = text.split(BEGIN, 1)
            _, tail = rest.split(END, 1)
            path.write_text(head + block + tail, encoding="utf-8")
            return
    head = f"# {title or record['limit_set']}\n\n"
    path.write_text(
        f"{head}{block}\n\n{PROVENANCE}\n\n{STUB}\n", encoding="utf-8"
    )


def has_provenance(text: str) -> bool:
    """A real ``## Provenance`` section: present and not the stub."""
    if PROVENANCE not in text:
        return False
    body = text.split(PROVENANCE, 1)[1].strip()
    return bool(body) and STUB not in body

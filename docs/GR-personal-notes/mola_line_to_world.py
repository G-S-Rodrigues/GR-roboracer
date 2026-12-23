"""Move racelines made on a manual MOLA map into Porto's world frame.

A MOLA map's frame starts where the car was parked (yaw 0); ground truth and
the committed maps use the world frame. This finds the rigid transform by
fitting the MOLA map's walls onto the world map's walls (ICP from 72 starting
yaws, best median residual wins), then writes a world-frame copy of every
raceline under --in-root to --out-root and a scenario that points at it.
The originals are not touched.

Run inside the dev container from /ws:
  env -u PYTHONPATH uv run --project raceline --locked python \
      docs/GR-personal-notes/mola_line_to_world.py
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from raceline.extract import load_map
from raceline.track import load_track

TRACK = "Porto"


def wall_points(path: Path, boundary: bool) -> np.ndarray:
    """Occupied cell centres; with ``boundary`` only those touching free space."""
    g = load_map(path)
    occ = g.data == 100
    if boundary:
        free = g.data == 0
        nb = np.zeros_like(free)
        nb[1:] |= free[:-1]
        nb[:-1] |= free[1:]
        nb[:, 1:] |= free[:, :-1]
        nb[:, :-1] |= free[:, 1:]
        occ &= nb
    if abs(g.origin.yaw) > 1e-9:
        raise SystemExit(f"{path}: rotated map origins are not handled")
    i, j = np.nonzero(occ)
    return np.c_[
        g.origin.x + (j + 0.5) * g.resolution, g.origin.y + (i + 0.5) * g.resolution
    ]


def rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def fit(src: np.ndarray, dst: np.ndarray):
    """Rigid R, t with dst ~ src @ R.T + t; returns (R, t, median, p90)."""
    tree = cKDTree(dst)
    best = None
    for yaw0 in np.radians(np.arange(0, 360, 5)):
        R = rot(yaw0)
        t = dst.mean(0) - src.mean(0) @ R.T
        for _ in range(60):
            p = src @ R.T + t
            d, k = tree.query(p)
            keep = d < np.quantile(d, 0.8)
            a, b = p[keep], dst[k[keep]]
            ma, mb = a.mean(0), b.mean(0)
            U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
            dR = (U @ Vt).T
            if np.linalg.det(dR) < 0:
                continue
            R = dR @ R
            t = dR @ (t - ma) + mb
        d, _ = tree.query(src @ R.T + t)
        if best is None or np.median(d) < best[2]:
            best = (R, t, np.median(d), np.quantile(d, 0.9))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--map", default="log/maps/manual/Porto.yaml")
    ap.add_argument(
        "--world-map", default="third_party/GR-roboracer-data/tracks/Porto/Porto.yaml"
    )
    ap.add_argument("--track", default="config/tracks/porto.yaml")
    ap.add_argument("--in-root", default="log/tracks")
    ap.add_argument("--out-root", default="log/tracks_world")
    ap.add_argument("--scenario", default="config/scenarios/porto.yaml")
    ap.add_argument("--scenario-out", default="log/porto_manual_world.yaml")
    ap.add_argument(
        "--max-residual",
        type=float,
        default=0.15,
        help="refuse a fit whose median wall residual is above this (m)",
    )
    args = ap.parse_args()

    R, t, med, p90 = fit(
        wall_points(Path(args.map), False), wall_points(Path(args.world_map), True)
    )
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    print(
        f"MOLA -> world: x {t[0]:.4f} y {t[1]:.4f} yaw {yaw:.5f} rad "
        f"({np.degrees(yaw):.1f} deg); wall residual median {med:.3f} m, p90 {p90:.3f} m"
    )
    if med > args.max_residual:
        raise SystemExit(
            f"median residual {med:.3f} m > {args.max_residual} m: the maps don't line up, "
            "nothing written"
        )

    track = load_track(Path(args.track))
    tree = cKDTree(track.xy)
    lines = sorted(Path(args.in_root, TRACK, "racelines").glob("*/*/raceline.csv"))
    if not lines:
        raise SystemExit(f"no raceline.csv under {args.in_root}/{TRACK}/racelines")
    for csv in lines:
        src = csv.parent
        dst = Path(args.out_root) / src.relative_to(args.in_root)
        dst.mkdir(parents=True, exist_ok=True)
        d = np.loadtxt(csv, delimiter=";", ndmin=2)  # s;x;y;psi;kappa;v;a
        d[:, 1:3] = d[:, 1:3] @ R.T + t
        d[:, 3] = (d[:, 3] + yaw + np.pi) % (2 * np.pi) - np.pi
        np.savetxt(dst / "raceline.csv", d, delimiter=";", fmt="%.9f")
        for f in ("raceline.yaml", "limits.md"):
            if (src / f).exists():
                shutil.copy(src / f, dst / f)
        (dst / "TRANSFORM.txt").write_text(
            f"from {csv} (frame of {args.map}) to the frame of {args.world_map}: "
            f"x {t[0]:.4f} y {t[1]:.4f} yaw {yaw:.5f}; wall residual median {med:.3f} m\n"
        )
        # Checks: the line runs the centreline's way, psi follows the travel
        # direction, and it stays off the walls.
        k = tree.query(d[:, 1:3])[1]
        n_pts = len(track.xy)
        fwd = np.mean(np.diff(k) % n_pts < n_pts / 2)
        travel = np.arctan2(np.diff(d[:, 2]), np.diff(d[:, 1]))
        dpsi = np.degrees(np.abs(np.angle(np.exp(1j * (travel - d[:-1, 3])))).max())
        c = track.xy[k]
        nrm = np.c_[-np.gradient(track.xy[:, 1])[k], np.gradient(track.xy[:, 0])[k]]
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        off = np.einsum("ij,ij->i", d[:, 1:3] - c, nrm)
        margin = np.min(np.minimum(track.w_left[k] - off, track.w_right[k] + off))
        flag = "" if fwd > 0.95 and dpsi < 10 and margin > 0 else "  <-- CHECK"
        print(
            f"  {dst}: along centreline {fwd:.2f}, psi err max {dpsi:.1f} deg, "
            f"min wall margin {margin:.2f} m{flag}"
        )

    text = Path(args.scenario).read_text().splitlines()
    out = []
    for line in text:
        if line.startswith("track:"):
            line = f"track: {Path(args.track).resolve()}"
        elif line.startswith("map_directory:"):
            line = f"map_directory: {Path(args.out_root).resolve()}"
        out.append(line)
    Path(args.scenario_out).write_text("\n".join(out) + "\n")
    print(f"scenario: {args.scenario_out}")


if __name__ == "__main__":
    main()

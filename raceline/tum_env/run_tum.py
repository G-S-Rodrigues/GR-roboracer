"""Run ForzaETH's trajectory_optimizer in the isolated py3.8 environment.

argv: track_csv inputs_dir curv_opt_type safety_width out_csv
Python 3.8 syntax only. Writes the 7-column trajectory to out_csv. With
``RACELINE_LIVE_VIEW`` set, appends TUM's per-iteration records to that JSONL
under the stage ``RACELINE_LIVE_STAGE`` (``live_sink``); unset, the call is
the one it always was.
"""

import os
import sys

import numpy as np


def live_sink(default_stage):
    """A ``LiveSink`` on ``RACELINE_LIVE_VIEW``, or None when it is unset."""
    path = os.environ.get("RACELINE_LIVE_VIEW")
    if not path:
        return None
    from live_sink import LiveSink  # this script's directory

    return LiveSink(path, os.environ.get("RACELINE_LIVE_STAGE", default_stage))


def main(argv):
    track_csv, inputs_dir, curv_opt_type, safety_width, out_csv = argv
    # Headless: TUM imports pyplot at module load.
    os.environ.setdefault("MPLBACKEND", "Agg")
    from global_racetrajectory_optimization.trajectory_optimizer import (
        trajectory_optimizer,
    )

    track_name = os.path.splitext(os.path.abspath(track_csv))[0]
    sink = live_sink("mincurv_pass1")
    extra = {} if sink is None else {"iteration_sink": sink}
    try:
        traj, _, _, _ = trajectory_optimizer(
            os.path.abspath(inputs_dir),
            track_name,
            curv_opt_type,
            safety_width=float(safety_width),
            plot=False,
            **extra,
        )
    finally:
        if sink is not None:
            sink.close()
    np.savetxt(out_csv, traj, delimiter=";")


if __name__ == "__main__":
    main(sys.argv[1:])

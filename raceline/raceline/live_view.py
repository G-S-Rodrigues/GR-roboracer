"""raceline's stage events for the live view (schema v1, writer "raceline").

The py3.8 child writes its ``iter`` records with ``tum_env/live_sink.py``; this
is the parent's copy of that writer, reached by no shared import path (gotcha
24). RACELINE-1635 keeps the two ``SCHEMA_VERSION``s equal. The parent writes
only between child runs, so the two never append at once.
"""

import json
import math
import time

SCHEMA_VERSION = 1
WRITER = "raceline"


def _plain(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def write_event(path, stage, kind, **fields):
    """Append one flushed record; the manifest first when the file is empty."""
    with open(path, "a", encoding="utf-8") as f:
        records = [
            {"stage": stage, "kind": kind, "t_wall": time.time(), **fields}
        ]
        if f.tell() == 0:
            manifest = {"record_type": "manifest"}
            manifest.update(schema_version=SCHEMA_VERSION, writer=WRITER)
            records.insert(0, manifest)
        for record in records:
            f.write(json.dumps(_plain(record), allow_nan=False) + "\n")
            f.flush()

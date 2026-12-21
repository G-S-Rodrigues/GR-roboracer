"""Live-view JSONL writer for the py3.8 TUM child (schema v1).

Stdlib only, Python 3.8 syntax: the child imports this from the script
directory, and raceline's 3.12 tests load it by path. One record per line,
written whole and flushed (gotcha 47), so a tailer never reads half a record
from a finished one. The file is opened in append mode: raceline's parent
writes its stage events between child runs, into the same file.

Every record carries ``stage``, ``kind`` and ``t_wall``. ndarrays become
lists, and NaN/inf become null; the dump then uses ``allow_nan=False``.

xy length may change between iterations, including within a stage; readers must
not assume a fixed point count.
"""

import json
import math
import time

SCHEMA_VERSION = 1
WRITER = "tum_env"


def plain(value):
    """``value`` as JSON-able Python: arrays to lists, NaN/inf to None."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


class LiveSink:
    """Appends schema-v1 records for one stage to the JSONL at ``path``.

    Writes the manifest first when the file is empty. Called with a record
    dict (TUM's ``iteration_sink``), it writes an ``iter`` record tagged with
    this sink's stage, adding ``dt_iter`` (seconds since the previous one).
    """

    def __init__(self, path, stage):
        self.stage = stage
        # Held across iterations; closed by close() or the with-block.
        self._file = open(path, "a", encoding="utf-8")  # noqa: SIM115
        self._last = time.monotonic()
        if self._file.tell() == 0:
            self._line(
                {
                    "record_type": "manifest",
                    "schema_version": SCHEMA_VERSION,
                    "writer": WRITER,
                }
            )

    def _line(self, record):
        self._file.write(json.dumps(plain(record), allow_nan=False) + "\n")
        self._file.flush()

    def write(self, kind, **fields):
        record = {"stage": self.stage, "kind": kind, "t_wall": time.time()}
        record.update(fields)
        self._line(record)

    def __call__(self, record):
        now = time.monotonic()
        fields = dict(record)
        fields.pop("stage", None)
        fields.pop("kind", None)
        fields.setdefault("dt_iter", now - self._last)
        self._last = now
        self.write("iter", **fields)

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

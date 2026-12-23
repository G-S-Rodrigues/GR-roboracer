"""One ROS domain per pabot worker, so parallel stacks never hear each other.

pabot runs each acceptance case in its own ``robot`` process and hands it
``${PABOTEXECUTIONPOOLID}``: the index of the worker running it, unique among
the cases running at one moment. The worker's domain is ``base + index``. Two
stacks on one domain feed each other's metrics node and both fail
(repo-gotchas #10), so an index outside the range raises instead of wrapping.

The range starts clear of the domains this repository already uses: 42 (`dev`),
43 (`gpu`), 60-69 (AutoDRIVE) and 77 (`map_track.sh`). It ends at 101, the last
domain whose UDP ports stay below Linux's ephemeral range.
"""

from __future__ import annotations

import os

BASE_VARIABLE = "ACCEPTANCE_DOMAIN_BASE"
DEFAULT_BASE = 80
LAST_DOMAIN = 101


def domain_base() -> int:
    """The first worker's domain: ``$ACCEPTANCE_DOMAIN_BASE``, else 80."""
    base = int(os.environ.get(BASE_VARIABLE) or DEFAULT_BASE)
    if not 0 <= base <= LAST_DOMAIN:
        raise ValueError(f"{BASE_VARIABLE} must be 0-{LAST_DOMAIN}, got {base}")
    return base


def domain_capacity() -> int:
    """How many workers the range has room for."""
    return LAST_DOMAIN - domain_base() + 1


def use_worker_domain(worker: str | int | None) -> int | None:
    """Point this process, and every node it launches, at its worker's domain.

    Must run before ``rclpy.init``, which reads ``ROS_DOMAIN_ID`` once per
    context. ``None`` (plain ``robot``, no pabot) leaves the caller's domain.
    """
    if worker is None:
        return None
    index = int(worker)
    if not 0 <= index < domain_capacity():
        raise ValueError(
            f"worker {index} has no ROS domain in "
            f"{domain_base()}-{LAST_DOMAIN}; run fewer processes"
        )
    domain = domain_base() + index
    os.environ["ROS_DOMAIN_ID"] = str(domain)
    return domain

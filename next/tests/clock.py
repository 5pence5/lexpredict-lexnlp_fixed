"""Time limits that hold on slow and busy machines."""

from __future__ import annotations

import time
from collections.abc import Callable


def least_seconds(run: Callable[[], object], limit: float = 0.0) -> float:
    """Return the processor time of a run: the least of three, or the first below ``limit``.

    Other work on the machine does not count. ``run`` has to start afresh each time, so
    make a new ``Document`` inside it: a document remembers what was worked out for it.
    """
    least = float("inf")
    for _ in range(3):
        begin = time.process_time()
        run()
        least = min(least, time.process_time() - begin)
        if least < limit:
            break
    return least

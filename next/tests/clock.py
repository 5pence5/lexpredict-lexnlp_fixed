"""Time limits that hold on slow and busy machines."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

# Windows counts processor time in steps of 1/64 s, so a short run is repeated until it is
# many steps long. One run of 0.02 s would come out as 0.0156 or as 0.0312.
_LONG_ENOUGH = 0.15


@contextmanager
def without_collection() -> Iterator[None]:
    """Keep the garbage collector out of a timed run.

    It looks through everything that the test process holds. After thousands of tests that
    takes seconds, and it falls into a long run more often than into a short one.
    """
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


def least_seconds(run: Callable[[], object], limit: float = 0.0) -> float:
    """Return the processor time of a run: the least of three, or the first below ``limit``.

    Other work on the machine does not count. ``run`` has to start afresh each time, so
    make a new ``Document`` inside it: a document remembers what was worked out for it.
    """
    least = float("inf")
    for _ in range(3):
        begin = time.process_time()
        spent, runs = 0.0, 0
        with without_collection():
            while spent < _LONG_ENOUGH:
                run()
                runs += 1
                spent = time.process_time() - begin
        least = min(least, spent / runs)
        if least < limit:
            break
    return least

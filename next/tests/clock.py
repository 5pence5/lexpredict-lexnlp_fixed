"""Time limits that hold on slow and busy machines."""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial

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


def least_seconds(
    run: Callable[[], object], limit: float = 0.0, *, enough: float = _LONG_ENOUGH
) -> float:
    """Return the processor time of a run: the least of three, or the first below ``limit``.

    Other work on the machine does not count. ``run`` has to start afresh each time, so
    make a new ``Document`` inside it: a document remembers what was worked out for it.
    A short run is repeated until ``enough`` seconds are spent.
    """
    least = float("inf")
    for _ in range(3):
        begin = time.process_time()
        spent, runs = 0.0, 0
        with without_collection():
            while spent < enough:
                run()
                runs += 1
                spent = time.process_time() - begin
        least = min(least, spent / runs)
        if least < limit:
            break
    return least


# How the cost of reading grows with the length of what is read

_STEP = 1.6  # from one short text to the next
_LONGEST = 1_000_000
_SUDDEN = 0.005  # seconds: below this, a jump from one short text to the next is noise
_AT_ONCE = 0.005  # seconds for ``_LONGEST``
_LONG = 0.3  # seconds
_TRIES = 6
_FURTHER = 4  # how much longer the text is that has the last word
# ``process_time`` is exact on Linux and macOS. Windows counts it in steps of 1/64 s, so
# there the first look is at the time that passes. It can only make a run look too slow,
# and then processor time decides.
_look = time.perf_counter if sys.platform == "win32" else time.process_time
_ENOUGH = _LONG_ENOUGH if sys.platform == "win32" else 0.02


def check_growth[T, R](
    run: Callable[[T], R],
    text: Callable[[int], T],
    size: int,
    what: str,
    *,
    times: int = 20,
    limit: float = 1.5,
    first: int = 8,
    least: float = 0.0005,
) -> R:
    """Fail when the cost of ``run`` grows clearly faster than the length of its text.

    ``text(n)`` makes the text of length ``n``, in any unit, such as repeats. That is not timed.
    ``run`` has to start afresh each time. Returns what it gives for the long text.

    A text of length ``size`` is compared with one of ``size // times``, on the same machine.
    With linear cost the long one takes ``times`` as long, and it may take ``limit`` times
    that. A cost that grows with the square goes over it as soon as the square is two thirds
    of the linear part at ``size``. Texts that are read within ``least`` seconds are made longer.

    The shorter text has to be past the point where the code stops looking further, if it has
    one, because up to there cost may grow with the square. Before that comes a climb from
    length ``first``, because cost that explodes shows in short texts, and a long one
    would never end.
    """

    def look(value: T) -> tuple[float, R]:
        with without_collection():
            begin = _look()
            result = run(value)
            return _look() - begin, result

    small = max(1, size // times)
    look(text(1))  # what loads at first use is no part of the cost
    previous, length, before = 0, first, 0.0
    while length < small:
        value = text(length)
        spent = look(value)[0]
        if spent > _SUDDEN and spent > 5 * before > 0:
            spent = min(spent, *(look(value)[0] for _ in range(3)))
            assert spent <= max(_SUDDEN, 5 * before), (
                f"{what}: the time explodes, from {before * 1000:.1f} ms for a length of "
                f"{previous} to {spent * 1000:.1f} ms for {length}"
            )
        before, previous, length = spent, length, max(length + 1, int(length * _STEP))

    while True:
        short = text(small)
        quick = max(look(short)[0], 1e-6)
        if quick < _LONG / 3:  # a longer one evens out by itself
            quick = min(quick, max(look(short)[0], 1e-6))
        if quick >= least or small * times >= _LONGEST:
            break
        small *= 2
    long = text(small * times)
    slow, result = look(long)
    if small * times >= _LONGEST and slow < _AT_ONCE:
        return result  # there is hardly any work, only memory to go through
    growth = slow / quick / times
    if growth <= limit:
        return result

    def grown(short: T, long: T, times: int) -> float:
        """Growth between looks close together, as a busy machine is slow for seconds on end."""
        near = max(2, times // 6)
        looks = [look(short)[0] for _ in range(near)]
        slow = look(long)[0]
        looks += [look(short)[0] for _ in range(near)]
        return slow / max(min(looks), 1e-6) / times

    for _ in range(_TRIES):
        growth = min(growth, grown(short, long, times))
        if growth <= limit:
            return result
        if growth > 3 * limit and slow > _LONG:
            break  # so much is no chance
        # Memory that comes from another place can double the cost at one certain length. That
        # is one step, but a square goes on: it also shows when the long text grows again.
        if slow < _LONG and grown(long, text(small * times * _FURTHER), _FURTHER) <= limit:
            return result
    # Processor time decides, on Windows too.
    quick, slow = (least_seconds(partial(run, value), enough=_ENOUGH) for value in (short, long))
    growth = min(growth, slow / quick / times)
    if growth > limit and slow < _LONG:  # one step, as above, or more?
        further = least_seconds(partial(run, text(small * times * _FURTHER)), enough=_ENOUGH)
        if further / slow / _FURTHER <= limit:
            return result
    assert growth <= limit, (
        f"{what}: the cost for each unit of length grew {growth:.1f} times, from {small} "
        f"({quick * 1000:.1f} ms) to {small * times} ({slow * 1000:.1f} ms)"
    )
    return result

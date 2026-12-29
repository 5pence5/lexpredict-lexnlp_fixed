"""Checks for plug-in authors. Works with any test runner.

Example:
    def test_contract():
        check_extractor(MyExtractor(), SAMPLES, "en")
        check_scaling(MyExtractor(), SAMPLES[0])
        check_hostile(MyExtractor())
"""

from __future__ import annotations

import gc
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from typing import Final

from lexnext.core.document import Document
from lexnext.core.engine import Engine
from lexnext.core.errors import ExtractorError
from lexnext.core.plugins import Extractor
from lexnext.core.registry import Registry
from lexnext.core.result import ExtractionResult

__all__ = ["check_extractor", "check_fragments", "check_hostile", "check_scaling", "engine_for"]

_THREADS: Final = 8
_HOSTILE: Final = {
    "letters": "a",
    "capitals": "A",
    "digits": "1",
    "spaces": " ",
    "line breaks": "\n",
    "open brackets": "(",
    "quotes": '"',
    "digits and commas": "1,",
    "digits and dots": "1.",
    "short words": "a ",
    "capitalised words": "Aa ",
    "capitalised words with commas": "Aa, ",
    "initials": "A. ",
    "words with 'and'": "Aa and ",
    "dashes": "-",
    "dots": ".",
    "tabs": "\t",
    "joined capitals": "S-K",
    "section signs": "§ 1 ",
    "currency signs": "$",
    "combining marks": "e\u0301",
}


def engine_for(
    extractor: Extractor, setup: Callable[[Registry], None] | None = None, *, triggers: bool = True
) -> Engine:
    """Return an engine with one extractor, plus whatever ``setup`` registers."""
    registry = Registry()
    if setup is not None:
        setup(registry)
    if extractor.spec.id not in registry.extractors:
        registry.add(extractor)
    engine = Engine(registry)
    engine._use_triggers = triggers
    return engine


def check_extractor(
    extractor: Extractor,
    samples: Iterable[str | Document],
    locale: str,
    *,
    setup: Callable[[Registry], None] | None = None,
) -> None:
    """Raise ``AssertionError`` when an extractor breaks the plug-in rules.

    Args:
        extractor: The extractor to check.
        samples: Texts to run on. Include some that it should find things in.
        locale: The locale to ask for.
        setup: Registers anything else the extractor needs, such as its value
            types, layers and the extractors it depends on.
    """
    documents = [s if isinstance(s, Document) else Document(s) for s in samples]
    assert documents, "give at least one sample"
    engine = engine_for(extractor, setup)
    untriggered = engine_for(extractor, setup, triggers=False)
    only = [extractor.spec.id]

    def run(with_engine: Engine, document: Document) -> ExtractionResult:
        return with_engine.extract(document, locale=locale, extractors=only, overlaps="all")

    expected = [run(engine, document) for document in documents]
    assert any(expected), "the extractor found nothing in any sample, so nothing was checked"
    for number, (document, first) in enumerate(zip(documents, expected, strict=True)):
        assert run(engine, document) == first, f"sample {number}: two runs differ"
        assert run(untriggered, document) == first, (
            f"sample {number}: the triggers hide results; every result needs a trigger in the text"
        )
        again = ExtractionResult.from_dict(first.to_dict(), document, codec=engine.codec)
        assert again == first, f"sample {number}: a value changes when written as JSON"
    order = [index for index in range(len(documents)) for _ in range(_THREADS)]
    with ThreadPoolExecutor(_THREADS) as pool:
        results = pool.map(lambda index: run(engine, documents[index]), order)
        for index, result in zip(order, results, strict=True):
            assert result == expected[index], f"sample {index}: differs when run on several threads"


def check_fragments(
    extractor: Extractor,
    samples: Iterable[str],
    *,
    locale: str | None = None,
    setup: Callable[[Registry], None] | None = None,
    cuts: int = 200,
) -> None:
    """Raise ``AssertionError`` when an extractor fails on text that is cut off.

    Real documents have headings, table cells and broken pages, so a sentence
    can stop anywhere. This runs on the start and the end of each sample, cut
    at up to ``cuts`` places.
    """
    engine = engine_for(extractor, setup)
    where = _locale_of(extractor, locale)
    for number, sample in enumerate(samples):
        step = max(1, len(sample) // cuts)
        for cut in range(0, len(sample) + 1, step):
            for name, piece in (("before", sample[:cut]), ("after", sample[cut:])):
                try:
                    engine.extract(piece, locale=where, extractors=[extractor.spec.id])
                except ExtractorError as error:
                    raise AssertionError(
                        f"sample {number}: fails on the text {name} position {cut}: {error}"
                    ) from error


def _now() -> float:
    """Processor time, so that other work on the machine does not count."""
    return time.process_time()


@contextmanager
def _no_collection() -> Iterator[None]:
    """Keep the garbage collector out of a timed run.

    It looks through all that the process holds. After many tests that takes longer than a
    short run, and it falls into the runs on long texts.
    """
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


# Windows counts processor time in steps of 1/64 s, so a short run is repeated there until it
# is many steps long. One run of 0.02 s would come out as 0.0156 or as 0.0312.
_LONG_ENOUGH: Final = 0.15 if sys.platform == "win32" else 0.0


def _seconds(engine: Engine, extractor: Extractor, text: str, locale: str) -> float:
    """Return the processor time of one run: the least of three."""
    best = float("inf")
    for _ in range(3):
        runs = 0
        with _no_collection():
            begin = _now()
            while True:
                engine.extract(Document(text), locale=locale, extractors=[extractor.spec.id])
                runs += 1
                spent = _now() - begin
                if spent >= _LONG_ENOUGH:
                    break
        best = min(best, spent / runs)
        if best > 1:
            break
    return best


def _locale_of(extractor: Extractor, locale: str | None) -> str:
    return locale or min(extractor.spec.locales)


def check_scaling(
    extractor: Extractor,
    text: str,
    *,
    locale: str | None = None,
    setup: Callable[[Registry], None] | None = None,
) -> None:
    """Raise ``AssertionError`` when cost grows clearly faster than text length.

    Times the text repeated 1, 2, 4 and 8 times. Short texts are repeated first
    until one run is long enough to time.
    """
    assert text, "give a non-empty text"
    engine = engine_for(extractor, setup)
    where = _locale_of(extractor, locale)
    unit = text + "\n"
    while (once := _seconds(engine, extractor, unit, where)) < 0.004 and len(unit) < 500_000:
        unit += unit
    times = [once, *(_seconds(engine, extractor, unit * n, where) for n in (2, 4, 8))]
    # Linear cost gives 8, quadratic gives 64. The middle leaves room for noise.
    assert times[3] < 22 * times[0], (
        f"eight times the text took {times[3] / times[0]:.0f} times as long "
        f"({', '.join(f'{t * 1000:.1f} ms' for t in times)})"
    )


_SMALL: Final = 1000  # characters that any extractor should read at once, on any machine
_LINEAR: Final = 8  # four times the text should take four times the time; a square takes 16


def _too_slow(run: Callable[[int], float], size: int, seconds: float) -> float | None:
    """Return the time for this size if it is a fault, or ``None``.

    A slow or busy machine is not a fault. So a run over the limit is repeated, and one
    that grows with the length of the text may take up to ten times as long.
    """
    if run(size) < seconds:
        return None
    taken = min(run(size), run(size))
    if taken < seconds:
        return None
    if size > _SMALL and taken < 10 * seconds:
        quarter = min(run(size // 4), run(size // 4))
        if taken < _LINEAR * quarter:
            return None
    return taken


def check_hostile(
    extractor: Extractor,
    *,
    locale: str | None = None,
    setup: Callable[[Registry], None] | None = None,
    characters: int = 20_000,
    seconds: float = 1.0,
    extra: Iterable[str] = (),
    samples: Iterable[str] = (),
) -> None:
    """Raise ``AssertionError`` when repetitive text makes an extractor very slow.

    This finds regular expressions that backtrack without end. ``extra`` adds
    more strings to repeat, such as words your patterns look for. ``samples`` are short
    texts with a match. The repeated text also follows each of them, because
    some patterns are slow only after a real start, as in "within 30 days" and many spaces.
    The limit in ``seconds`` allows for slow machines: see ``_too_slow``.
    """
    engine = engine_for(extractor, setup, triggers=False)
    where = _locale_of(extractor, locale)
    patterns = {**_HOSTILE, **{f"extra pattern {i}": text for i, text in enumerate(extra)}}

    def timed(text: str) -> float:
        with _no_collection():
            begin = _now()
            engine.extract(text, locale=where, extractors=[extractor.spec.id])
            return _now() - begin

    def repeated(start: str, unit: str, length: int) -> float:
        return timed(start + unit * (length // len(unit)) + " x")

    timed("x")  # data that loads at first use is not part of the measurement
    for name, unit in patterns.items():
        # Exponential cost doubles with every step or two. Growing slowly at first
        # means that it is reported within seconds and never hangs.
        sizes = [*range(10, 60), *range(60, 200, 20), characters // 100, characters // 10]
        for size in (*sorted(size for size in sizes if size < characters), characters):
            taken = _too_slow(partial(repeated, "x ", unit), size, seconds)
            assert taken is None, f"{size} characters of {name} took {taken:.1f} s"
    for sample in samples:
        start = sample.rstrip()[:-1]
        for name, unit in patterns.items():
            for size in (100, 1000, characters // 4, characters):
                taken = _too_slow(partial(repeated, start, unit), size, seconds)
                assert taken is None, (
                    f"{size} characters of {name} after {start[-40:]!r} took {taken:.1f} s"
                )

"""Measures what the engine itself costs, apart from any real extractor.

Run ``python tools/bench.py``. With ``--check`` it fails on a clear regression.
Times are compared with a fixed Python workload, so that slow machines pass too.
"""

from __future__ import annotations

import argparse
import pickle
import re
import time
from collections.abc import Callable

from lexnext import Candidate, Engine, ExtractorSpec, MoneyValue, Registry, extract

_LIMIT = 12.0  # times the reference workload


class Amounts:
    """Finds plain amounts. Cheap, so that the engine dominates."""

    def __init__(self, view: str) -> None:
        self.spec = ExtractorSpec(
            id=f"bench.{view}",
            version="1.0.0",
            kinds=frozenset({f"money.{view}"}),
            locales=frozenset({"und"}),
            view=view,
        )
        self._pattern = re.compile(r"GBP (\d+)")

    def extract(self, view, context):  # type: ignore[no-untyped-def]  # noqa: ARG002, D102
        for m in self._pattern.finditer(view.text):
            yield Candidate(
                kind=f"money.{view.name}",
                start=m.start(),
                end=m.end(),
                value=MoneyValue(int(m[1]), "GBP"),  # type: ignore[arg-type]
                rule_id="plain",
            )


def best(run: Callable[[], object], repeats: int = 5) -> float:
    """Return the shortest of several runs, in seconds."""
    times = []
    for _ in range(repeats):
        begin = time.perf_counter()
        run()
        times.append(time.perf_counter() - begin)
    return min(times)


def reference() -> None:
    """Do a fixed amount of ordinary Python work."""
    seen = {}
    for i in range(200_000):
        seen[str(i)] = (i, i + 1)


def main() -> None:
    """Measure and report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a clear regression")
    check = parser.parse_args().check
    chunk = "The Supplier shall pay GBP 12345 on demand,\n"
    chunk += "x" * (99 - len(chunk)) + " "
    text = chunk * 10_000
    unit = best(reference)
    print(f"reference workload: {unit * 1000:.0f} ms")
    slow = []
    for view in ("source", "whitespace"):
        registry = Registry()
        registry.add(Amounts(view))
        engine = Engine(registry)
        result = extract(text, locale="en", engine=engine)
        assert len(result) == 10_000
        taken = best(lambda engine=engine: extract(text, locale="en", engine=engine))
        ratio = taken / unit
        print(
            f"{view} view, 1,000,000 characters, 10,000 candidates: "
            f"{taken * 1000:.0f} ms ({ratio:.1f} x reference)"
        )
        if ratio > _LIMIT:
            slow.append(view)
    print(f"write JSON: {best(result.to_json) * 1000:.0f} ms")
    parts = (result.extractions, result.relations, result.issues)
    packed = pickle.dumps(parts, protocol=5)
    print(
        f"to another process: {best(lambda: pickle.dumps(parts, protocol=5)) * 1000:.0f} ms out, "
        f"{best(lambda: pickle.loads(packed)) * 1000:.0f} ms in, {len(packed) // 1000} kB"
    )
    if check and slow:
        raise SystemExit(f"slower than {_LIMIT} x the reference: {', '.join(slow)}")


if __name__ == "__main__":
    main()

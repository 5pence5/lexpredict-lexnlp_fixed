"""Finds made-up references such as REF-0042."""

from __future__ import annotations

import re
from collections.abc import Iterator

from lexnext import Candidate, Context, ExtractorSpec, Registry, TextValue, TextView


class RefExtractor:
    """The example from the specification."""

    spec = ExtractorSpec(
        id="sample.ref",
        version="1.0.0",
        kinds=frozenset({"sample_ref"}),
        locales=frozenset({"und"}),
        triggers=frozenset({"REF-"}),
    )
    _pattern = re.compile(r"REF-([0-9]{4})")

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:  # noqa: ARG002
        """Return every reference."""
        for m in self._pattern.finditer(view.text):
            yield Candidate(
                kind="sample_ref",
                start=m.start(),
                end=m.end(),
                value=TextValue(m[1]),
                rule_id="plain",
            )


def register(registry: Registry) -> None:
    """Add the plug-in. Named in this package's entry points."""
    registry.add(RefExtractor())

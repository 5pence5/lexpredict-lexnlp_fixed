# SPDX-License-Identifier: MIT
"""Returns the passages that a small network marks."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Final

from lexnext import Candidate, Context, ExtractorSpec, LazyResource, Registry, TextValue, TextView
from lexnext.models import read_manifest

from .network import PassageNetwork
from .questions import KINDS

VERSION: Final = "1.0.0"
SURE: Final = 0.6
"""Passages with a lower score are left out. Chosen on practice contracts: see MODEL_CARD.md."""


class PassageExtractor:
    """Finds the words that answer CUAD's 41 questions about a contract.

    It reads the whole contract once for all questions. It works beside the
    other extractors and takes the place of none of them. The results are
    passages of a few words up to a few sentences, not whole clauses.
    """

    def __init__(self, folder: str | Path, *, least: float = SURE) -> None:
        if not 0 < least <= 1:
            raise ValueError("least must be above 0 and at most 1")
        self._least = least
        fingerprint = read_manifest(folder).fingerprint
        self._network = LazyResource(
            lambda: PassageNetwork(folder, expected_fingerprint=fingerprint)
        )
        version = f"{VERSION}+{fingerprint[:8]}"
        if least != SURE:
            # Rounding to six significant figures can put different decisions under one version.
            version += ".least-" + str(least).removesuffix(".0")
        self.spec: ExtractorSpec = ExtractorSpec(
            id="passages.model",
            version=version,
            kinds=frozenset(KINDS.values()),
            locales=frozenset({"en"}),
        )

    def load(self) -> None:
        """Load the network now instead of on first use."""
        self._network.get()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield the passages for the wanted questions."""
        names = [name for name, kind in KINDS.items() if kind in context.wanted]
        if not names or not view.text.strip():
            return
        for found in self._network.get().passages(view.text, names):
            if found.score >= self._least:
                yield Candidate(
                    kind=KINDS[found.name],
                    start=found.start,
                    end=found.end,
                    value=TextValue(found.name),
                    raw_score=min(1.0, found.score),
                    rule_id="network",
                )


def register_with(registry: Registry, folder: str | Path) -> None:
    """Add the extractor to a registry. No other extractor has to be left out for it."""
    registry.add(PassageExtractor(folder))

"""Registers the pack for laws of the world."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Final

from lexnext import Candidate, Context, ExtractorSpec, Link, ReferenceValue, Registry, TextView

from .laws import Law, find_laws
from .local import find_local_laws
from .treaties import Treaty, find_treaties

VERSION: Final = "1.0.0"


class WorldLaws:
    """Laws of any country that an English text names, found and not resolved."""

    spec = ExtractorSpec(
        id="world.law",
        version=VERSION,
        kinds=frozenset({"citation.legislation"}),
        locales=frozenset({"en"}),
        relations=frozenset({"citation.antecedent"}),
        fallback=True,
        priority=1,
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every law, or each of its provisions that the text names."""
        given: set[int] = set()
        for law in find_laws(view.text, context.locale):
            links: tuple[Link, ...] = ()
            if law.antecedent is not None and law.antecedent in given:
                links = (Link(kind="citation.antecedent", key=str(law.antecedent)),)
            key = str(law.source) if law.source not in given else None
            given.add(law.source)
            yield Candidate(
                kind="citation.legislation",
                start=law.start,
                end=law.end,
                value=value_of(law),
                raw_score=law.score,
                rule_id=law.rule,
                key=key,
                links=links,
            )


class LocalLaws:
    """Laws by number in Czech, Slovak, Brazilian and Canadian French texts."""

    spec = ExtractorSpec(
        id="world.local",
        version=VERSION,
        kinds=frozenset({"citation.legislation"}),
        locales=frozenset({"und"}),
        fallback=True,
        priority=1,
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every law, or each of its provisions that the text names."""
        for law in find_local_laws(view.text, context.locale):
            yield Candidate(
                kind="citation.legislation",
                start=law.start,
                end=law.end,
                value=value_of(law),
                raw_score=law.score,
                rule_id=law.rule,
            )


class Treaties:
    """Treaties by a well-known name or by their full title, in English and French."""

    spec = ExtractorSpec(
        id="world.treaty",
        version=VERSION,
        kinds=frozenset({"citation.treaty"}),
        locales=frozenset({"en", "fr"}),
        relations=frozenset({"citation.antecedent"}),
        fallback=True,
        priority=1,
    )

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every treaty, or each of its provisions that the text names."""
        given: set[int] = set()
        for treaty in find_treaties(view.text, context.locale):
            links: tuple[Link, ...] = ()
            if treaty.antecedent is not None and treaty.antecedent in given:
                links = (Link(kind="citation.antecedent", key=str(treaty.antecedent)),)
            key = str(treaty.source) if treaty.source not in given else None
            given.add(treaty.source)
            yield Candidate(
                kind="citation.treaty",
                start=treaty.start,
                end=treaty.end,
                value=treaty_value(treaty),
                raw_score=treaty.score,
                rule_id=treaty.rule,
                key=key,
                links=links,
            )


def treaty_value(treaty: Treaty) -> ReferenceValue:
    """Return a treaty in the common form of the packs."""
    steps = "/".join(f"{unit}_{value}" for unit, value in treaty.pinpoint)
    work = treaty.work_id
    return ReferenceValue(
        "int",
        "short" if treaty.form == "short" else "full",
        "resolved" if work else "unresolved",
        id=f"{work}#{steps}" if work and steps else work,
        work_id=work,
        pinpoint=treaty.pinpoint,
        title=treaty.title,
        date=treaty.date,
        fields=tuple(treaty.fields.items()),
    )


def value_of(law: Law) -> ReferenceValue:
    """Return a law in the common form of the packs."""
    return ReferenceValue(
        law.jurisdiction,
        "short" if law.form == "short" else "full",
        "unresolved",
        pinpoint=law.pinpoint,
        title=law.title,
        date=law.date or law.year,
        fields=tuple(law.fields.items()),
    )


def register(registry: Registry) -> None:
    """Add the extractors of this pack."""
    registry.add(WorldLaws())
    registry.add(LocalLaws())
    registry.add(Treaties())

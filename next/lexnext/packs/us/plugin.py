"""Registers the US law pack with the core."""

from __future__ import annotations

from collections.abc import Iterator

from lexnext import Candidate, Context, ExtractorSpec, Link, Registry, TextView

from . import to_value
from ._data import load_small
from ._finder import find

KINDS = frozenset(
    {"citation.case", "citation.legislation", "citation.rule", "citation.court", "citation.other"}
)


class UsLawExtractor:
    """US cases, statutes, regulations, court rules and courts."""

    spec = ExtractorSpec(
        id="us.law",
        version="1.2.0",
        kinds=KINDS,
        locales=frozenset({"en"}),
        relations=frozenset({"citation.antecedent"}),
    )

    def load(self) -> None:
        """Read the tables that every text needs. Large ones wait until they are needed."""
        load_small()

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every reference, linked to the earlier mention it depends on."""
        refs = find(
            view.text, only_cases=context.wanted == {"citation.case"}, locale=context.locale
        )
        known = {id(ref) for ref in refs}
        for ref in refs:
            links: tuple[Link, ...] = ()
            if ref.antecedent is not None and id(ref.antecedent) in known:
                links = (Link(kind="citation.antecedent", key=str(ref.antecedent.start)),)
            yield Candidate(
                kind=f"citation.{ref.kind}",
                start=ref.start,
                end=ref.end,
                value=to_value(ref),
                raw_score=round(ref.raw_score, 3),
                rule_id=ref.rule_id,
                key=str(ref.start),
                links=links,
            )


def register(registry: Registry) -> None:
    """Add the pack."""
    registry.add(UsLawExtractor())

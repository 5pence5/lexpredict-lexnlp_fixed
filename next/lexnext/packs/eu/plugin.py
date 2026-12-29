"""Connects the pack to the core: one set of extractors for each language."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from lexnext import Candidate, Context, ExtractorSpec, Link, Registry, TextView

from .entities import companies, identifiers
from .lookalikes import is_other_court, without_lookalikes
from .references import references
from .rules import Words, languages, rules
from .seats import placed
from .values import values

VERSION: Final = "1.0.0"
_REFERENCES_VERSION: Final = "1.2.0"
_CITATIONS: Final = ("case", "legislation", "treaty", "rule", "court", "other")
_IDENTIFIERS: Final = ("company", "tax", "bank", "security", "person", "other")
_EVERYDAY: Final = "everyday"
"""Data files may set ``everyday = false`` to leave money, dates, companies
and clauses without a law to other extractors."""


@dataclass(frozen=True, slots=True)
class CompanyName:
    """A company as the text names it."""

    name: str
    """The name without its legal form."""
    form: str
    """The legal form in its short spelling, such as ``GmbH``."""
    form_code: str | None = None
    """ISO 20275 (ELF) code of the legal form, when the pack knows it."""


class References:
    """Laws, cases, treaties, gazettes and courts."""

    def __init__(self, language: str) -> None:
        self._language = language
        self.spec = ExtractorSpec(
            id=f"eu.references.{language}",
            version=_REFERENCES_VERSION,
            kinds=frozenset(f"citation.{kind}" for kind in _CITATIONS),
            locales=frozenset({language}),
            relations=frozenset({"citation.antecedent"}),
        )

    def load(self) -> None:
        """Read the rules and tables before the first document."""
        references(self._language)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield every reference and every court named."""
        reader = references(self._language)
        words = Words(view.text)
        # In a language shared with other packs, a bare "Section 5" is theirs to explain.
        shared = not rules(self._language).data["language"].get(_EVERYDAY, True)
        laws = context.wanted != {"citation.court"} and (
            context.wanted != {"citation.case"} or reader.cites_cases(view.text)
        )
        region = _region(context.locale)
        found = reader.find(view.text, words, region) if laws else ()
        for number, mention in without_lookalikes(view.text, found):
            if shared and mention.value.form == "relative" and mention.value.work_id is None:
                continue
            links: tuple[Link, ...] = ()
            if mention.antecedent is not None:
                links = (Link(kind="citation.antecedent", key=str(mention.antecedent)),)
            yield Candidate(
                kind=f"citation.{mention.kind}",
                start=mention.start,
                end=mention.end,
                value=mention.value,
                raw_score=mention.raw_score,
                rule_id=mention.rule_id,
                key=str(number),
                links=links,
            )
        for court in reader.courts(view.text, words) if "citation.court" in context.wanted else ():
            if is_other_court(view.text, court.start, court.end):
                continue
            value = reader.court_value(court, view.text, region)
            seated = placed(view.text, court, value, context.locale) if shared else (court, value)
            if seated is None:
                continue
            yield Candidate(
                kind="citation.court",
                start=seated[0].start,
                end=seated[0].end,
                value=seated[1],
                raw_score=0.95,
                rule_id="court",
            )


def _region(locale: str) -> str:
    """Return the country of a locale in lower case: ``fr-SN`` gives ``sn``."""
    parts = locale.replace("_", "-").split("-")[1:]
    return next((part.lower() for part in parts if len(part) == 2), "")


class Amounts:
    """Money, percentages and dates."""

    def __init__(self, language: str) -> None:
        self._language = language
        self.spec = ExtractorSpec(
            id=f"eu.values.{language}",
            version="1.0.1",
            kinds=frozenset({"money", "percent", "date"}),
            locales=frozenset({language}),
        )

    def load(self) -> None:
        """Build the patterns before the first document."""
        values(self._language)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield amounts of money, percentages and dates."""
        del context
        reader = values(self._language)
        for kind, find in (
            ("money", reader.money),
            ("percent", reader.percents),
            ("date", reader.dates),
        ):
            for found in find(view.text):
                yield Candidate(
                    kind=kind,
                    start=found.start,
                    end=found.end,
                    value=found.value,
                    raw_score=0.95,
                    rule_id=found.rule,
                )


class Companies:
    """Companies named with their legal form."""

    def __init__(self, language: str) -> None:
        self._language = language
        self.spec = ExtractorSpec(
            id=f"eu.companies.{language}",
            version=VERSION,
            kinds=frozenset({"organization"}),
            locales=frozenset({language}),
        )

    def load(self) -> None:
        """Build the patterns before the first document."""
        companies(self._language)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield each company."""
        del context
        for found in companies(self._language).find(view.text):
            yield Candidate(
                kind="organization",
                start=found.start,
                end=found.end,
                value=CompanyName(found.name, found.form, found.form_code),
                raw_score=0.85,
                rule_id=found.rule,
            )


class Identifiers:
    """Company, tax and bank numbers: those of one language, or those of any."""

    def __init__(self, language: str | None = None) -> None:
        self._language = language
        self.spec = ExtractorSpec(
            id=f"eu.identifiers.{language or 'any'}",
            version=VERSION,
            kinds=frozenset(f"identifier.{what}" for what in _IDENTIFIERS),
            locales=frozenset({language or "und"}),
        )

    def load(self) -> None:
        """Build the patterns before the first document."""
        identifiers(self._language)

    def extract(self, view: TextView, context: Context) -> Iterator[Candidate]:
        """Yield each number."""
        del context
        for found in identifiers(self._language).find(view.text):
            yield Candidate(
                kind=f"identifier.{found.what}",
                start=found.start,
                end=found.end,
                value=found.value,
                raw_score=found.raw_score,
                rule_id=found.rule_id,
            )


def register(registry: Registry) -> None:
    """Add the extractors of every language that has a data file."""
    registry.add_value("eu.company", CompanyName)
    registry.add(Identifiers())
    for language in languages():
        data = rules(language).data
        registry.add(References(language))
        if data.get("identifier"):
            registry.add(Identifiers(language))
        if data["language"].get(_EVERYDAY, True):
            registry.add(Amounts(language))
            registry.add(Companies(language))

"""Turn what a model said into verified results, or into reasons for refusing it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Final

from lexnext.ai.fields import Field, FieldValue, check_stated, parse_value
from lexnext.ai.prompts import PROBLEMS, Item
from lexnext.ai.quotes import (
    Failure,
    Match,
    QuoteFinder,
    near,
    omits_a_condition,
    sentence_around,
)
from lexnext.ai.reading import Mask
from lexnext.ai.results import Found, Quote, Statement
from lexnext.ai.stated import (
    readings_date,
    readings_duration,
    readings_number,
)
from lexnext.core.model import Span
from lexnext.core.values import DurationValue
from lexnext.core.views import TextView

_LONGEST_ECHO: Final = 300


@dataclass(frozen=True, slots=True)
class Problem:
    """Why something the model said was refused."""

    code: str
    quote: str = ""
    """The model's own words, shown back to the model only. Never put in an issue."""
    name: str = ""

    def tell(self) -> str:
        """Return the explanation for the model."""
        quote = self.quote if len(self.quote) <= _LONGEST_ECHO else self.quote[:_LONGEST_ECHO]
        return PROBLEMS[self.code].format(quote=repr(quote), name=self.name)


@dataclass(frozen=True, slots=True)
class Proof:
    """A verified quote in both forms: for the caller, and as the model saw it."""

    quote: Quote
    shown: Span
    """The position in the view, widened if the quote was."""
    sentence: Span
    """The whole sentence in the view."""


@dataclass(frozen=True, slots=True)
class Verified[T]:
    """A result whose quotes are all in the document."""

    result: T
    proofs: tuple[Proof, ...]
    said: str
    """What the model said, with names still masked."""


class Checker:
    """Checks items against one document."""

    def __init__(self, view: TextView, mask: Mask) -> None:
        self.view: Final = view
        self.finder: Final = QuoteFinder(view.text)
        self.mask: Final = mask

    # Quotes

    def _prove(self, match: Match, places: int) -> Proof:
        text = self.view.text
        sentence = sentence_around(text, match.span)
        widened = omits_a_condition(text, match.span, sentence)
        shown = sentence if widened else match.span
        source = self.view.to_source(shown.start, shown.end)
        original = self.view.document.text
        start, end = source.start, source.end
        while original[start].isspace():
            start += 1
        while original[end - 1].isspace():
            end -= 1
        quote = Quote(start, end, original[start:end], match.exact, widened, places)
        return Proof(quote, shown, sentence)

    def _look_up(
        self, item: Item, within: Sequence[Span]
    ) -> tuple[list[tuple[Match, ...]], list[Problem]]:
        problems = []
        places = []
        if not item.quotes:
            problems.append(Problem("no_quote"))
        for quote in dict.fromkeys(item.quotes):
            found = self.finder.find(quote, within=within)
            if isinstance(found, Failure):
                problems.append(Problem(found.code, quote))
            else:
                places.append(found)
        return places, problems

    # Statements

    def statement(
        self, item: Item, within: Sequence[Span], question: str
    ) -> Verified[Statement] | list[Problem]:
        """Check one sentence of an answer. ``question`` is in its masked form."""
        places, problems = self._look_up(item, within)
        if problems:
            return problems
        proofs = tuple(self._prove(matches[0], len(matches)) for matches in places)
        said = " ".join(str(item.content).split())
        evidence = "\n\n".join(self.view.text[p.shown.start : p.shown.end] for p in proofs)
        if not figures_agree(said, evidence, question):
            return [Problem("figure_not_in_quote")]
        statement = Statement(self.mask.reveal(said), tuple(p.quote for p in proofs), "unchecked")
        return Verified(statement, proofs, said)

    # Values

    def value(
        self, field: Field, item: Item, within: Sequence[Span]
    ) -> Verified[Found] | list[Problem]:
        """Check one value of a field."""
        places, problems = self._look_up(item, within)
        if problems:
            return [replace(p, name=field.name) for p in problems]
        try:
            value = parse_value(field, item.content)
        except (ValueError, TypeError):
            return [Problem("bad_value", name=field.name)]
        if field.type in ("yes_no", "choice"):
            proofs = tuple(self._prove(matches[0], len(matches)) for matches in places)
            found = Found(value, tuple(p.quote for p in proofs), "unchecked")
            return Verified(found, proofs, _in_words(value))
        if field.type == "text":
            return self._text_value(field, str(value), places)
        return self._exact_value(field, value, places)

    def _text_value(
        self, field: Field, value: str, places: list[tuple[Match, ...]]
    ) -> Verified[Found] | list[Problem]:
        for spelling in dict.fromkeys((value, value.rstrip(".,;:"))):
            for number, matches in enumerate(places):
                inside = self.finder.find(spelling, within=[matches[0].span])
                if isinstance(inside, Failure):
                    continue
                proofs = self._prove_all(places, number, matches[0])
                position = self.view.to_source(inside[0].span.start, inside[0].span.end)
                text = self.view.document.text[position.start : position.end]
                found = Found(text, tuple(p.quote for p in proofs), "stated", (), position)
                return Verified(found, proofs, spelling)
        return [Problem("value_not_in_quote", name=field.name)]

    def _exact_value(
        self, field: Field, value: FieldValue, places: list[tuple[Match, ...]]
    ) -> Verified[Found] | list[Problem]:
        text = self.view.text
        for number, matches in enumerate(places):
            for match in matches:
                span = match.span
                around = near(text, span)
                checked = check_stated(
                    value, text[span.start : span.end], text[around.start : around.end]
                )
                if checked is not None:
                    proofs = self._prove_all(places, number, match)
                    quotes = tuple(p.quote for p in proofs)
                    found = Found(checked.value, quotes, "stated", checked.alternatives)
                    return Verified(found, proofs, _in_words(value))
        return [Problem("value_not_in_quote", name=field.name)]

    def _prove_all(
        self, places: list[tuple[Match, ...]], number: int, chosen: Match
    ) -> tuple[Proof, ...]:
        """Put the quote that states the value first."""
        first = self._prove(chosen, len(places[number]))
        rest = (self._prove(m[0], len(m)) for i, m in enumerate(places) if i != number)
        return (first, *rest)


def _in_words(value: FieldValue) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    parts = [
        f"{name.replace('_', ' ')} {getattr(value, name)}"
        for name in value.__slots__
        if getattr(value, name) not in (None, False)
    ]
    return ", ".join(parts)


_FIGURE: Final = re.compile(r"\d{1,40}(?:[.,]\d{1,20})*")


def _figures(text: str) -> set[str]:
    return {m.group().replace(",", "") for m in _FIGURE.finditer(text)}


def figures_agree(statement: str, evidence: str, question: str) -> bool:
    """Return whether every figure in a statement is in its quotes or in the question.

    "$5 million" agrees with "$5,000,000", and "1 March" with "the first day of
    March". A sum, a difference or a converted unit does not agree.
    """
    missing = _figures(statement) - _figures(evidence) - _figures(question)
    if missing:
        numbers = readings_number(evidence)
        missing = {f for f in missing if not _is_among(f, numbers)}
    if missing:
        for date in readings_date(statement) & readings_date(evidence):
            missing -= {str(part) for part in (date.year, date.month, date.day)}
            missing -= {f"{part:02d}" for part in (date.month, date.day) if part}
    if missing:
        for number in readings_number(statement) & readings_number(evidence):
            digits = format(number.normalize(), "f").replace(".", "").strip("0")
            missing = {f for f in missing if f.replace(".", "").strip("0") != digits}
    return not missing and not _business_days_differ(statement, evidence)


def _is_among(figure: str, numbers: Iterable[Decimal]) -> bool:
    return figure.count(".") <= 1 and Decimal(figure) in numbers


def _business_days_differ(statement: str, evidence: str) -> bool:
    there = readings_duration(evidence)
    for duration in readings_duration(statement) - there:
        if DurationValue(duration.count, duration.unit, not duration.business) in there:
            return True
    return False


_ABSENT: Final = re.compile(
    r"\b(?:agreement|contract|document|text|passages?|provision|clause|section|excerpt)s?\b[^.]{0,60}?\b"
    r"(?:(?:does|do|did)\s+not|doesn['\u2019]t|don['\u2019]t)\s+(?:explicitly\s+|expressly\s+|specifically\s+)?"
    r"(?:mention|specify|state|contain|address|say|identify|indicate|define|include\s+(?:a|an|any)\b)"
    r"|\b(?:is|are|was|were)\s+(?:not|nowhere)\s+(?:explicitly\s+|expressly\s+|specifically\s+)?"
    r"(?:mentioned|specified|stated|addressed|indicated|found|provided)\b"
    r"|\bno\s+(?:mention|information|reference|specific\s+(?:mention|provision|clause))\b",
    re.IGNORECASE,
)


def says_absent(statement: str) -> bool:
    """Return whether a statement only says that the document is silent.

    No quote can prove that, so it is not an answer. It counts as finding nothing.
    """
    return _ABSENT.search(statement) is not None

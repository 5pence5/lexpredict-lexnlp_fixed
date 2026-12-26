"""Turn what a model said into verified results, or into reasons for refusing it."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Final

from lexnext.ai.fields import Field, FieldValue, check_stated, parse_value
from lexnext.ai.prompts import PROBLEMS, Item, Pointed
from lexnext.ai.quotes import (
    Failure,
    Match,
    QuoteFinder,
    clause_number,
    heading_before,
    merge_spans,
    near,
    omits_a_condition,
    sentence_around,
)
from lexnext.ai.reading import Mask, Passage, readable_runs
from lexnext.ai.results import Found, Quote, Statement
from lexnext.ai.stated import (
    _UNITS,
    _money_unit,
    _Text,
    readings_date,
    readings_duration,
    readings_money,
    readings_number,
    readings_percent,
)
from lexnext.core.model import Span
from lexnext.core.values import DateValue
from lexnext.core.views import TextView

_LONGEST_ECHO: Final = 300
_MOST_PLACES: Final = 100
"""How many places of one quote are tried when a value is checked."""
_AROUND: Final = (8, 20, 60)
"""How much of the text around a quote is read with it, in turn."""
_PRICE_CELL: Final = re.compile(
    r"(^|[\t|])([ ]*)\(([ ]*(?:[$£€¥]|USD|GBP|EUR|AUD|CAD|JPY)[ ]*\d[\d.,]*[ ]*)\)"
    r"(?=[ ]*(?:[\t|]|\r?$))",
    re.MULTILINE,
)


def _signed_cells(text: str) -> str:
    """Keep a currency cell's accounting sign when comparing figures, at the same offsets."""
    if "(" not in text or ("\t" not in text and "|" not in text):
        return text

    def sign(match: re.Match[str]) -> str:
        # Parentheses around a price in prose can simply introduce a restatement.
        if not match[1] and text[match.end() : match.end() + 64].lstrip(" ")[:1] not in {"|", "\t"}:
            return match[0]
        return f"{match[1]}{match[2]}\u2212{match[3]} "

    return _PRICE_CELL.sub(sign, text)


_FEWEST_WORDS: Final = 4
_SAME_WORDS: Final = 0.7
"""The share of a statement's words that a piece must have to be the one it was made from."""
_BETTER_WORDS: Final = 0.3
"""How much larger that share must be than for the pieces that were named."""
_WORD: Final = re.compile(r"[^\W\d_]{3,}|\d+")


def _words(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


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
        self.runs: Final = readable_runs(view)
        self._starts: Final = tuple(s.start for s in self.runs or ())
        self._parts: Final = tuple(
            (s, QuoteFinder(view.text[s.start : s.end])) for s in self.runs or ()
        )
        # Compare the sign even when the quote omits the surrounding columns.
        # Use the unmodified text for all quotes, positions and model requests.
        self._figures: Final = _signed_cells(view.text)

    # Quotes

    def _run(self, span: Span) -> Span | None:
        """Return the uninterrupted run of pages holding a quote, if any."""
        if self.runs is None:
            return Span(0, len(self.view.text))
        index = bisect_right(self._starts, span.start) - 1
        if index >= 0 and self.runs[index].contains(span):
            return self.runs[index]
        return None

    def heading(self, span: Span) -> str | None:
        """Return a heading only from the same run of pages as the quote."""
        run = self._run(span)
        return heading_before(self.view.text, span.start, since=run.start) if run else None

    def _context(self, span: Span, around: Span) -> Span:
        if self.runs is None:
            return around
        run = self._run(span)
        if run is None:
            return span
        return Span(max(run.start, around.start), min(run.end, around.end))

    def _prove(self, match: Match, places: int) -> Proof:
        text = self.view.text
        sentence = self._context(match.span, sentence_around(text, match.span))
        widened = omits_a_condition(text, match.span, sentence)
        shown = sentence if widened else match.span
        source = self.view.to_source(shown.start, shown.end)
        original = self.view.document.text
        start, end = source.start, source.end
        while original[start].isspace():
            start += 1
        while original[end - 1].isspace():
            end -= 1
        since = 0
        if self.runs is not None and (run := self._run(match.span)):
            since = self.view.to_source(run.start, run.end).start
        quote = Quote(
            start,
            end,
            original[start:end],
            match.exact,
            widened,
            places,
            match.over_page_break,
            clause_number(original, Span(start, end), since=since),
        )
        return Proof(quote, shown, sentence)

    def _matches(self, quote: str, within: Sequence[Span]) -> tuple[Match, ...] | Failure:
        """Check word and figure boundaries only against the pages that are present."""
        if self.runs is None:
            return self.finder.find(quote, within=within)
        matches = []
        for run, finder in self._parts:
            local = [
                Span(max(s.start, run.start) - run.start, min(s.end, run.end) - run.start)
                for s in within
                if run.overlaps(s)
            ]
            if not local:
                continue
            result = finder.find(quote, within=local)
            if not isinstance(result, Failure):
                for match in result:
                    span = Span(run.start + match.span.start, run.start + match.span.end)
                    matches.append(replace(match, span=span))
        if matches:
            return tuple(matches)
        # The flattened text can explain a failed match, never substantiate one.
        whole = self.finder.find(quote, within=within)
        return whole if isinstance(whole, Failure) else Failure("reading_gap")

    def _look_up(
        self, item: Item, within: Sequence[Span]
    ) -> tuple[list[tuple[Match, ...]], list[Problem]]:
        problems = []
        places = []
        if not item.quotes:
            problems.append(Problem("no_quote"))
        for quote in dict.fromkeys(item.quotes):
            found = self._matches(quote, within)
            if isinstance(found, Failure):
                problems.append(Problem(found.code, quote))
            else:
                places.append(found)
        if self.runs is not None and len(places) > 1 and not problems:
            # The same words can occur in several runs. Pick one that holds all
            # the quotes for this claim, rather than joining unrelated fragments.
            common = {self._run(m.span) for m in places[0]}
            for matches in places[1:]:
                common.intersection_update(self._run(m.span) for m in matches)
            if not common:
                return [], [Problem("reading_gap")]
            chosen = min(run for run in common if run is not None)
            places = [tuple(m for m in group if chosen.contains(m.span)) for group in places]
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
        evidence = "\n\n".join(self._figures[p.shown.start : p.shown.end] for p in proofs)
        if not figures_agree(said, evidence, question):
            return [Problem("figure_not_in_quote")]
        statement = Statement(self.mask.reveal(said), tuple(p.quote for p in proofs), "unchecked")
        return Verified(statement, proofs, said)

    def pointed(
        self, item: Pointed, pieces: Sequence[Span], question: str
    ) -> Verified[Statement] | list[Problem]:
        """Check a statement that rests on numbered pieces. The quotes are cut from the text."""
        item = replace(item, pieces=self._meant(item, pieces))
        if not item.pieces:
            return [Problem("no_quote")]
        if not all(1 <= number <= len(pieces) for number in item.pieces):
            return [Problem("no_such_piece")]
        checked = self._pointed_at(item, item.pieces, pieces, question)
        if isinstance(checked, Verified):
            return checked
        # A figure may stand in the next piece, when a sentence was cut at an abbreviation.
        near = {n + step for n in item.pieces for step in (-1, 1)} - set(item.pieces)
        for number in sorted(n for n in near if 1 <= n <= len(pieces)):
            wider = self._pointed_at(item, (*item.pieces, number), pieces, question)
            if isinstance(wider, Verified):
                return wider
        return checked

    def _meant(self, item: Pointed, pieces: Sequence[Span]) -> tuple[int, ...]:
        """Correct a slip of the finger: a statement in the words of a piece it does not name."""
        said = _words(item.said)
        if len(said) < _FEWEST_WORDS:
            return item.pieces
        text = self.view.text
        shared = {
            number: said & _words(text[piece.start : piece.end])
            for number, piece in enumerate(pieces, 1)
        }
        named = [shared[n] for n in item.pieces if n in shared]
        best = max(shared, key=lambda n: len(shared[n]), default=0)
        if not best or best in item.pieces:
            return item.pieces
        most, now = len(shared[best]) / len(said), len(set().union(*named)) / len(said)
        if most < _SAME_WORDS or most < now + _BETTER_WORDS:
            return item.pieces
        fitting = (n for n in item.pieces if len(shared.get(n, ())) > len(said) * _BETTER_WORDS)
        return (*fitting, best)

    def _pointed_at(
        self, item: Pointed, numbers: Sequence[int], pieces: Sequence[Span], question: str
    ) -> Verified[Statement] | list[Problem]:
        spans = sorted({pieces[number - 1] for number in numbers}, key=lambda s: s.start)
        if self.runs is not None:
            whole = Span(spans[0].start, max(s.end for s in spans))
            if self._run(whole) is None:
                return [Problem("reading_gap")]
        proofs = tuple(_kept_short(self._prove(Match(span, exact=True), 1)) for span in spans)
        said = " ".join(item.said.split())
        # The number of the clause may be in the answer, and stands above the quote.
        headings = {self.heading(p.shown) or "" for p in proofs}
        parts = [self._figures[p.sentence.start : p.sentence.end] for p in proofs]
        evidence = "\n\n".join((*sorted(headings), *parts))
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
        code = "value_not_in_quote"
        for spelling in dict.fromkeys((value, value.rstrip(".,;:"))):
            for number, matches in enumerate(places):
                inside = self._matches(spelling, [matches[0].span])
                if isinstance(inside, Failure):
                    continue
                whole = [m.span for m in inside if not cuts_a_name(self.view.text, m.span)]
                if not whole:
                    code = "part_of_a_name"
                    continue
                proofs = self._prove_all(places, number, matches[0])
                position = self.view.to_source(whole[0].start, whole[0].end)
                text = self.view.document.text[position.start : position.end]
                found = Found(text, tuple(p.quote for p in proofs), "stated", (), position)
                return Verified(found, proofs, spelling)
        return [Problem(code, name=field.name)]

    def _exact_value(
        self, field: Field, value: FieldValue, places: list[tuple[Match, ...]]
    ) -> Verified[Found] | list[Problem]:
        text = self._figures
        for number, matches in enumerate(places):
            for match in matches[:_MOST_PLACES]:
                span = match.span
                checked = None
                # The value must also hold with more of the text around it. Short stretches
                # are there because a long one may state the value a second time.
                for distance in _AROUND:
                    around = self._context(span, near(text, span, distance))
                    checked = check_stated(
                        value, text[span.start : span.end], text[around.start : around.end]
                    )
                    if checked is None:
                        break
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


_LONGEST_SHOWN: Final = 1200


def _kept_short(proof: Proof) -> Proof:
    """Leave out most of a list of definitions or items that runs on as one sentence."""
    if len(proof.sentence) <= _LONGEST_SHOWN:
        return proof
    return replace(proof, sentence=proof.shown)


_CLAUSE_ROOM: Final = 900


def clauses_around(
    text: str, passages: Iterable[Passage], quotes: Sequence[Span]
) -> tuple[Span, ...]:
    """Return the passages that hold the quotes, cut to a readable length around them.

    What stands next to a quote often changes it: "for the first year, however, ...".
    """
    clauses = merge_spans(p.span for p in passages if any(p.span.overlaps(q) for q in quotes))
    found = []
    for clause in clauses:
        inside = [q for q in quotes if q.overlaps(clause)]
        start = max(clause.start, min(q.start for q in inside) - _CLAUSE_ROOM)
        end = min(clause.end, max(q.end for q in inside) + _CLAUSE_ROOM)
        while clause.start < start < inside[0].start and not text[start - 1].isspace():
            start += 1
        while inside[-1].end < end < clause.end and not text[end].isspace():
            end -= 1
        found.append(Span(start, end))
    return tuple(found)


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


_NAME_WORD: Final = r"[^\W\d_a-z][\w&'\u2019-]{0,40}\.?"
_COMPANY_FORM: Final = (
    r"(?:Inc|Incorporated|Ltd|Limited|LLC|L\.L\.C|LLP|L\.L\.P|LP|L\.P|PLC|plc|Corp|Corporation|"
    r"Company|Co|GmbH|AG|SE|S\.A|SA|N\.A|N\.V|NV|B\.V|BV|S\.p\.A|Pty|Bank|Trust|Fund|"
    r"INC|INCORPORATED|LTD|LIMITED|CORP|CORPORATION|COMPANY|CO|BANK|TRUST|FUND)"
)
_NAME_GOES_ON: Final = re.compile(
    rf"(?:[^\S\n]+(?:&[^\S\n]+)?{_NAME_WORD}){{0,4}}?"
    rf"(?:[^\S\n]+|,[^\S\n]+(?!(?:Company|Co|Bank|Trust|Fund)\b)){_COMPANY_FORM}(?!\w)",
)
_NAME_BEFORE: Final = re.compile(r"([^\W\d_a-z][\w&'\u2019-]*)[^\S\n]+$")
_GENERIC_START: Final = re.compile(
    rf"(?:{_COMPANY_FORM}|Holdings?|Group|Partners|Capital|International|Services|Financial|"
    r"Industries|Technologies|Systems)(?!\w)"
)
_NOT_A_NAME: Final = frozenset(
    ("the", "this", "each", "any", "a", "an", "such", "by", "between", "and", "of")
)


def cuts_a_name(text: str, span: Span) -> bool:
    """Return whether a span is part of a longer company name: "Acme" in "Acme Bank Ltd"."""
    said = text[span.start : span.end]
    last = said.rsplit(maxsplit=1)[-1]
    before = _NAME_BEFORE.search(text[max(0, span.start - 40) : span.start])
    if text[max(0, span.start - 4) : span.start].casefold().split()[-1:] in (["a"], ["an"]):
        return False  # "a Delaware Corporation"
    if last[:1].isupper() and last[-1:].isalnum() and _NAME_GOES_ON.match(text, span.end):
        return True
    return bool(
        before and _GENERIC_START.match(said) and before.group(1).casefold() not in _NOT_A_NAME
    )


_FIGURE: Final = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,20})?(?![\d,])|\d{1,40}(?:\.\d{1,20})*")
_CLAUSE_NUMBER: Final = re.compile(
    r"(?:\b(?:section|clause|article|paragraph|schedule|exhibit|annex|appendix|rule)s?|\u00a7)"
    r"\s{0,3}(\d{1,9}(?:\.\d{1,9})*)",
    re.IGNORECASE,
)
_DIGITS: Final = re.compile(r"\d[\d.,]*")
_OTHER_DAYS: Final = re.compile(r"\b(?:business|working|banking|trading|court)\b", re.IGNORECASE)
_LONGEST_COUNT: Final = 12
"""A writer may count up to this in words ("two conditions apply") without quoting a figure."""


def _figure_places(text: str) -> Iterable[tuple[str, Span]]:
    """Yield each figure. Letters before it belong to it, as in the stand-in "Name1"."""
    for match in _FIGURE.finditer(text):
        start = match.start()
        while start > 0 and match.start() - start < 40 and text[start - 1].isalpha():
            start -= 1
        letters = text[start : match.start()]
        if len(letters) <= 3 and letters.isupper():
            letters = ""  # "USD5"
        yield letters.casefold() + match.group().replace(",", ""), Span(*match.span())


def _figures(text: str) -> set[str]:
    return {figure for figure, _ in _figure_places(text)}


def figures_agree(statement: str, evidence: str, question: str) -> bool:
    """Return whether every figure in a statement is in its quotes or in the question.

    "$5 million" agrees with "$5,000,000", and "1 March" with "the first day of
    March". A sum, a difference or a converted unit does not agree. Nor does the
    same figure with another meaning: "$5" and "5 years", "$5" and "\u20ac5".
    """
    # At the start of a value "minus $5" has one sign. In "$10 minus $5"
    # the general number reader rightly allows it to be a subtraction.
    statement = _UNARY_MINUS.sub(r"\1 negative ", statement)
    evidence = _UNARY_MINUS.sub(r"\1 negative ", _signed_cells(evidence))
    question = _UNARY_MINUS.sub(r"\1 negative ", question)
    known = _figures(evidence) | _figures(question)
    if any(m.group(1) not in known for m in _CLAUSE_NUMBER.finditer(statement)):
        return False
    missing = [(f, place) for f, place in _figure_places(statement) if f not in known]
    if missing:
        numbers = readings_number(evidence)
        dates = readings_date(evidence)
        for figure, place in missing:
            if not _is_among(figure, numbers) and not _is_reworded(
                statement, place, numbers, dates
            ):
                return False
    return (
        _amounts_agree(statement, evidence, question)
        and _terms_agree(statement, evidence, question)
        and _dates_agree(statement, evidence, question)
        and _number_words_agree(statement, evidence, question)
    )


def _is_among(figure: str, numbers: Iterable[Decimal]) -> bool:
    return figure[0].isdigit() and figure.count(".") <= 1 and Decimal(figure) in numbers


def _is_reworded(statement: str, place: Span, numbers: Set[Decimal], dates: Set[DateValue]) -> bool:
    """Return whether a figure is a needed part of a number or date that the evidence has."""
    around = near(statement, place, 30)
    whole = statement[around.start : around.end]
    without = f"{statement[around.start : place.start]}x{statement[place.end : around.end]}"
    return bool(
        (readings_number(whole) & numbers) - readings_number(without)
        or (readings_date(whole) & dates) - readings_date(without)
    )


def _amounts_agree(statement: str, evidence: str, question: str) -> bool:
    """Compare money, percentages and durations as such, not only their figures."""
    money, percents = readings_money(statement), readings_percent(statement)
    durations = readings_duration(statement)
    if not (money or percents or durations):
        return True
    there_money, there_percents = readings_money(evidence), readings_percent(evidence)
    there_durations = readings_duration(evidence)
    # Figures without a unit, as in a table.
    bare = (
        readings_number(evidence)
        - {m.amount for m in there_money}
        - {p.percent for p in there_percents}
        - {d.count for d in there_durations}
    )
    asked_money = readings_money(question)
    for amount in {m.amount for m in money}:
        said = {m for m in money if m.amount == amount}
        if any(m.amount == amount for m in there_money):
            if not said & there_money:
                return False  # another currency
        elif amount not in bare and not (said & asked_money and _also(money, there_money)):
            return False
    asked_percents = readings_percent(question)
    for percent in percents - there_percents:
        asked = percent in asked_percents and _also(percents, there_percents)
        if percent.percent not in bare and not asked:
            return False
    asked_durations = readings_duration(question)
    for duration in durations - there_durations:
        if duration in asked_durations and _also(durations, there_durations):
            continue
        if duration.count == 1 and not there_durations:
            continue  # "a year" as a manner of speaking
        # "18 full months", or a table with the unit in its heading.
        loose = duration.count in bare and duration.unit in evidence.casefold()
        if not loose or duration.business or _OTHER_DAYS.search(evidence):
            return False
    return True


_UNARY_MINUS: Final = re.compile(
    r"(^|[:=]|\b(?:is|was|at|of|equals)\b)[^\S\n]*(?:minus|[-\u2212])[^\S\n]+(?=\S)",
    re.IGNORECASE | re.MULTILINE,
)
type _Rate = tuple[str, ...]
_BARE: Final = ""  # no unit on the figure, e.g. a table entry
_ANY_UNIT: Final = "*"  # a claim that gives just the number
_PERIODS: Final = {
    "hourly": "hour",
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "quarterly": "quarter",
    "annual": "year",
    "annually": "year",
    "yearly": "year",
    "annum": "year",
}
_MODIFIERS: Final = frozenset(
    {
        "business",
        "calendar",
        "working",
        "square",
        "ordinary",
        "preferred",
        "common",
        "registered",
        "active",
        "licensed",
        "named",
        "contract",
        "fiscal",
    }
)


def _rate(doc: _Text, start: int, end: int) -> _Rate:
    """Keep every denominator together, as in "$5 per user per month"."""
    low = doc.low
    parts: list[str] = []
    # Bound lookahead even for repeated "per 10 users per 10 users ...".
    while len(parts) < 8:
        if low[end] == "for" and low[end + 1] in {"each", "every"}:
            end += 1
        if low[end] not in {"per", "/", "a", "an", "each", "every"}:
            break
        word = low[end + 1]
        if (
            low[end] in {"a", "an", "each", "every"}
            and word not in _UNITS
            and word not in _MODIFIERS
            and word not in {"user", "unit", "share", "device", "seat"}
        ):
            break
        while len(parts) < 8 and (word.isdecimal() or word in _MODIFIERS):
            parts.append(word)
            end += 1
            word = low[end + 1]
        if not word.isalpha() or word in {"section", "clause", "article", "the", "this"}:
            break
        parts.append(_UNITS.get(word, _PERIODS.get(word, word)))
        end += 2
    if low[end] in _PERIODS:
        parts.append(_PERIODS[low[end]])
    # "monthly rent of $500", "an annual fee of $500".
    if start >= 3 and low[start - 1] in {"of", "is", "was"} and low[start - 3] in _PERIODS:
        parts.append(_PERIODS[low[start - 3]])
    return tuple(parts)


def _terms(text: str) -> Iterable[tuple[set[Decimal], tuple[str | None, ...], _Rate]]:
    """Keep the number reader's alternative amounts and currencies for each mention."""
    doc = _Text(text)
    taken: set[int] = set()
    for index, group in enumerate(doc.groups):
        values = {value for item in group.items for value in item.signed()}
        if not values:
            continue
        unit = _money_unit(doc, index, taken)
        codes, end = unit or ((_BARE,), group.end)
        if doc.low[end] in {"%", "percent", "pct"}:
            codes, end = ("%",), end + 1
        elif doc.low[end : end + 2] == ["per", "cent"]:
            codes, end = ("%",), end + 2
        elif doc.low[end] in {"bp", "bps"}:
            codes, end = ("bp",), end + 1
        elif doc.low[end] == "basis" and doc.low[end + 1] in {"point", "points"}:
            codes, end = ("bp",), end + 2
        elif doc.low[end] in _UNITS:
            codes, end = (_UNITS[doc.low[end]],), end + 1
        yield values, codes, _rate(doc, group.start, end)


def _terms_agree(statement: str, evidence: str, question: str) -> bool:
    """Do not borrow another amount's denominator or lose the sign of a bare number."""
    said = list(_terms(statement))
    if not said:
        return True
    known: dict[Decimal, dict[str | None, set[_Rate]]] = {}
    rated = set()
    for text in (evidence, question):
        if not text:
            continue
        # The question supplies only figures absent from the quotes.
        quoted = set(known)
        for values, codes, rate in _terms(text):
            for value in values:
                if value in quoted or value.copy_negate() in quoted:
                    continue
                options = known.setdefault(value, {})
                for code in (*codes, _ANY_UNIT):
                    options.setdefault(code, set()).add(rate)
                if rate:
                    rated.add(value)
                if "%" in codes and rate == ("year",):
                    options["%"].add(())  # "5%" for "5% per annum"
    for values, codes, rate in said:
        if values.isdisjoint(known):
            if any(value.copy_negate() in known for value in values) or rate:
                return False
            continue
        if not rate and values.isdisjoint(rated):
            continue
        for value in values:
            options = known.get(value, {})
            units = (_ANY_UNIT,) if codes == (_BARE,) else codes
            if not any(unit in options for unit in units):
                units = (_BARE,)
            if any(rate in options.get(unit, ()) for unit in units):
                break
        else:
            return False
    return True


def _also(said: Set[object], there: Set[object]) -> bool:
    """Return whether an amount from the question may be repeated.

    Not when the quotes give another one that the statement keeps silent about.
    """
    return not there or bool(said & there)


def _dates_agree(statement: str, evidence: str, question: str) -> bool:
    there = readings_date(evidence)
    if not there:
        return True
    there |= readings_date(question)
    for date in readings_date(statement):
        readings = [date]
        if date.month and date.day and date.day <= 12:
            readings.append(DateValue(date.year, date.day, date.month))  # 01/03/2024
        if not any(_same_day(a, b) for a in readings for b in there):
            return False
    return True


def _same_day(one: DateValue, other: DateValue) -> bool:
    pairs = ((one.year, other.year), (one.month, other.month), (one.day, other.day))
    return all(a is None or b is None or a == b for a, b in pairs)


def _number_words_agree(statement: str, evidence: str, question: str) -> bool:
    said = readings_number(_DIGITS.sub(" x ", statement))
    large = {number for number in said if abs(number) > _LONGEST_COUNT}
    return not large or large <= readings_number(evidence) | readings_number(question)


_TEXT: Final = (
    r"(?:agreement|contract|document|text|passage|provision|clause|section|excerpt|quote)s?"
)
_HOW: Final = r"(?:(?:explicitly|expressly|specifically|clearly|directly|otherwise)\s+)?"
_NO: Final = r"(?:(?:does|do|did)\s+not|(?:does|do|did)n['\u2019]t|never|fails?\s+to)"
_ABSENT: Final = re.compile(
    # "The agreement does not say"
    rf"\b{_TEXT}\b(?:(?!\b(?:that|which|who|may|shall|can|must|will|is|are|if|be)\b)[^.]){{0,60}}?"
    rf"\b{_NO}\s+{_HOW}(?:mentions?|specify|specifies|states?|contains?|address(?:es)?|says?|"
    r"identify|identifies|indicates?|defines?|(?:includes?|provides?|gives?)\s+(?:a|an|any)\b)"
    rf"|\b{_TEXT}\s+(?:is|are)\s+silent\b|\b{_TEXT}\s+(?:contains?|makes?)\s+no\b"
    # "It is not mentioned"
    rf"|\b(?:(?:is|are|was|were)\s+(?:not|nowhere)|(?:is|are|was|were)n['\u2019]t)\s+{_HOW}"
    rf"(?:(?:mentioned|specified|stated|addressed|indicated)\b"
    rf"|(?:found|provided|given|defined)(?=\s*(?:[.;,]|$)|\s+(?:any)?(?:where|in|within|by)\s+"
    rf"(?:the|this|these)\s+(?:\w+\s+)?{_TEXT}\b))"
    # "There is no mention"
    r"|\bno\s+(?:mention|reference|specific\s+(?:mention|provision|clause))\b"
    r"|\bno\s+(?:\w+\s+)?information\s+(?:is|was|about|on|regarding|concerning|in|given|provided)\b"
    rf"|\bthere\s+(?:is|are)\s+(?:no|nothing)\b[^.]{{0,60}}?\s(?:in|within)\s+(?:the|this|these)\s+"
    rf"(?:\w+\s+)?{_TEXT}\b"
    r"|\b(?:cannot|can\s?not|could\s+not|can['\u2019]t)\s+be\s+(?:determined|found|answered)\b"
    r"|\b(?:could\s+not|cannot|unable\s+to)\s+(?:find|determine|answer)\b"
    r"|\A\W*(?:not\s+(?:applicable|available|specified|stated|mentioned|provided|found)|n/a|none|"
    r"unknown)\W*\Z",
    re.IGNORECASE,
)


def says_absent(statement: str) -> bool:
    """Return whether a statement only says that the document is silent.

    No quote can prove that, so it is not an answer. It counts as finding nothing.
    """
    return _ABSENT.search(statement) is not None


_EMPTY_FIELD: Final = re.compile(
    r"\[[^\[\]]{0,120}\]|\d{0,3}_{2,}|\.{4,}|\u2026{1,40}|[\u25cf\u2022]|\b[xX]{2,}\b"
)
_LETTERS_OR_DIGITS: Final = re.compile(r"[^\W_]{2,}|\d")


def is_empty_field(statement: str) -> bool:
    """Return whether a statement only repeats a space left open, such as "\u00a3[insert]"."""
    rest, spaces = _EMPTY_FIELD.subn(" ", statement)
    return spaces > 0 and _LETTERS_OR_DIGITS.search(rest) is None

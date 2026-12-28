# SPDX-License-Identifier: MIT
"""Fills the columns for one contract from what ``extract()`` found in it.

Nothing here reads a value that the words do not hold. Where the extractors leave a
doubt, the cell says so and why, and where they find nothing, the cell stays empty.
"""

from __future__ import annotations

import contextlib
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from typing import Final, final

from lexnext._durations import duration_text, notice_text, renewal_limit_text
from lexnext.core.model import Extraction, Span
from lexnext.core.result import ExtractionResult
from lexnext.core.values import DateValue, DurationValue, MoneyValue, TextValue
from lexnext.extractors.deadlines.compute import add_months
from lexnext.extractors.deadlines.plugin import DeadlineRule
from lexnext.extractors.deadlines.timeline import timeline
from lexnext.extractors.keyfacts import (
    AssignmentValue,
    AuditValue,
    ChangeOfControlValue,
    EndValue,
    ExclusivityValue,
    FirstRefusalValue,
    InsuranceValue,
    LawValue,
    LiabilityExclusion,
    NoChallengeValue,
    NonCompeteValue,
    NonSolicitValue,
    OwnershipValue,
    RenewalValue,
)
from lexnext.extractors.money import MoneyTerm
from lexnext.extractors.money.expr import Const
from lexnext.extractors.parties.plugin import PartyRecord
from lexnext.review import GROUPS, Review
from lexnext.structure import outline, sentences

from .cells import COLUMN_KEYS, Cell, Finding, KeyDate, Row, Source, State
from .exits import Exit, find_exits

type Fact = Extraction[object]

KINDS: Final = (
    "party",
    "date",
    "money",
    "payment",
    "duration",
    "deadline",
    "recurrence",
    "period",
    "contract.title",
    "contract.law",
    "contract.end",
    "contract.renewal",
    "contract.renewal_notice",
    "contract.assignment",
    "contract.exclusivity",
    "contract.non_compete",
    "contract.audit",
    "contract.insurance",
    "contract.ip_ownership",
    "contract.first_refusal",
    "contract.non_solicit",
    "contract.warranty_period",
    "contract.change_of_control",
    "contract.no_challenge",
    "liability.exclusion",
)
"""What the columns need. Asking for no more keeps a long run short."""

READING_VERSION: Final = 9
"""Raise it whenever a row can come out differently, so that saved rows are not reused."""

_LONGEST_QUOTE: Final = 700
_AROUND: Final = 300
_MOST_NAMED: Final = 8
_MOST_AMOUNTS: Final = 4
_SURE_PURPOSE: Final = 70
_BLANK: Final = re.compile(r"\[\s*(?:[·•●*_.…\s-]*|[^\]\w]*)\]|_{3,}|…{2,}|\.{5,}")
# Which payment time matters most to someone who gets an invoice.
_INVOICE: Final = re.compile(
    r"\binvoic\w*|\bstatements?\s+of\s+account\b|\bbilled\b", re.IGNORECASE
)
_FEE: Final = re.compile(
    r"\b(?:fees?|rent|rental|price|charges|royalt(?:y|ies)|commissions?|compensation|salary|premium|"
    r"instal\w+|purchase\s+price)\b",
    re.IGNORECASE,
)
_SIDE_PAYMENT: Final = re.compile(
    r"\b(?:refund\w*|reimburs\w*|indemni\w*|terminat\w*|expir\w*|interest|overdue|late|disput\w*|audit\w*|tax(?:es)?|"
    r"insur\w*|damages|underpa\w+|overpa\w+|credit(?:ed)?|expenses|default\w*|breach\w*)\b",
    re.IGNORECASE,
)
_PAID: Final = re.compile(r"\b(?:paid|pay|payable|due|instal\w+)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)
_PAR_VALUE: Final = re.compile(r"\bpar\s+value\b", re.IGNORECASE)
_JOINED: Final = re.compile(r"\W*\s(?:or|and|nor)\s(?:the\s)?\W*", re.IGNORECASE)
_OTHER_PAYMENT: Final = "this may be the time for another payment than the price"
_CLEARLY_THE_PRICE: Final = -3
_NOT_THE_PRICE: Final = frozenset({"insurance", "liability", "audit", "tax", "financial_test"})
_PURPOSE_SHOWN: Final = {
    "late_charge": "late charge",
    "minimum_commitment": "minimum commitment",
    "revenue_share": "revenue share",
}


def read_row(
    result: ExtractionResult, file: str, *, day_first: bool = False, review: Review | None = None
) -> Row:
    """Return the row for one contract.

    Args:
        result: What ``extract()`` returned. It must hold the kinds in :data:`KINDS`.
        file: The name to give the row.
        day_first: Whether 03/04/2020 is 3 April. Only used when no other date shows it.
        review: What ``lexnext.review.review()`` found in the same contract.
    """
    reader = _Reader(result, day_first=day_first)
    row = reader.row(file)
    return row if review is None else replace(row, findings=reader.findings(review))


@dataclass(frozen=True, slots=True)
class _Amount:
    fact: Fact
    money: MoneyValue
    per: str | None
    purpose: str | None
    sure: bool


@final
class _Reader:
    def __init__(self, result: ExtractionResult, *, day_first: bool) -> None:
        self.result: Final = result
        self.document: Final = outline(result.document)
        self.text: Final = result.document.text
        self.sentences: Final = sentences(result.document)
        self.day_first: Final = day_first
        self._starts: Final = [span.start for span in self.sentences]
        self._misread: Final = [
            Span(note.start, note.end)
            for note in result.document.annotations
            if note.kind == "reading.doubtful"
        ]

    def row(self, file: str) -> Row:
        found = {
            "title": self.title(),
            "parties": self.parties(),
            "date": self.made(),
            "start": self.start(),
            "end": self.end(),
            "renewal": self.renewal(),
            "notice": self.notice(),
            "exit": self.exit(),
            "law": self.law(),
            "assignment": self._rules("contract.assignment", _assignment),
            "exclusivity": self._rules("contract.exclusivity", _exclusivity, _OFTEN_WRONG),
            "compete": self._rules("contract.non_compete", _ban, _OFTEN_WRONG),
            "control": self._rules("contract.change_of_control", _new_owner, _OFTEN_WRONG),
            "audit": self._rules("contract.audit", _audit),
            "excluded": self._rules("liability.exclusion", _exclusion),
            "insurance": self._rules("contract.insurance", _insurance),
            "ownership": self._rules("contract.ip_ownership", _ownership, _OFTEN_WRONG),
            "refusal": self._rules("contract.first_refusal", _refusal),
            "solicit": self._rules("contract.non_solicit", _solicit),
            "warranty": self._rules("contract.warranty_period", _warranty, _OFTEN_WRONG),
            "challenge": self._rules("contract.no_challenge", _no_challenge, _OFTEN_WRONG),
            "payment": self.payment(),
            "cap": self.cap(),
            **self.amounts(),
        }
        cells = {key: self._scanned(found[key]) for key in COLUMN_KEYS if key in found}
        issues = (*self.result.document.issues, *self.result.issues)
        partly = any(i.extractor_id or i.code in _TEXT_MISSING for i in issues)
        problems = list(dict.fromkeys(i.message for i in issues if i.code not in _HARMLESS))
        if any(a.kind.startswith("revision.") for a in self.result.document.annotations):
            problems.append("has tracked changes, read as if all were accepted")
        return Row(file, "partly" if partly else "read", cells, self.dates(), tuple(problems))

    # -- where things stand ----------------------------------------------------------

    def source(self, start: int, end: int) -> Source:
        """Return the sentence around a place, cut to a readable length."""
        first = max(0, bisect_right(self._starts, start) - 1)
        low, high = start, end
        for span in self.sentences[first:]:
            if span.start >= end:
                break
            if span.end > start:
                low, high = min(low, span.start), max(high, span.end)
        if high - low > _LONGEST_QUOTE:
            low = self._word_edge(max(low, start - _AROUND), low)
            high = min(high, max(end, low + _LONGEST_QUOTE))
            high = min(high, low + 2 * _LONGEST_QUOTE)
        quote = " ".join(self.text[low:high].split())
        return Source(low, high, quote, self._clause(start), self._page(start))

    def _word_edge(self, position: int, lowest: int) -> int:
        while position > lowest and not self.text[position - 1].isspace():
            position -= 1
        return position

    def _clause(self, position: int) -> str | None:
        block = self.document.block_at(position, position + 1)
        while block is not None:
            if block.label is not None and (block.kind.startswith("clause") or "att" in block.kind):
                return block.label.full or block.label.text
            block = self.document.block(block.parent) if block.parent else None
        return None

    def _page(self, position: int) -> int | None:
        for origin in self.document.origins_of(position, position + 1):
            if match := re.fullmatch(r"pdf:page=(\d+)", origin.locator):
                return int(match[1])
        return None

    def _scanned(self, cell: Cell) -> Cell:
        """Add a doubt when the words under a value were hard to read in a scan."""
        if cell.state != "found" or not self._misread:
            return cell
        places = [Span(s.start, s.end) for s in cell.sources]
        if any(place.overlaps(bad) for place in places for bad in self._misread):
            return replace(cell, state="check", why=(*cell.why, "the scan is hard to read here"))
        return cell

    def _of(self, *kinds: str) -> list[Fact]:
        return [e for e in self.result.extractions if e.kind in kinds]

    def _cell(
        self, shown: str, facts: Iterable[Fact], why: Sequence[str] = (), *, day: str | None = None
    ) -> Cell:
        sources = tuple(dict.fromkeys(self.source(f.start, f.end) for f in facts))
        reasons = tuple(dict.fromkeys(why))
        return Cell(shown, "check" if reasons else "found", reasons, sources, day)

    # -- the columns -----------------------------------------------------------------

    def parties(self) -> Cell:
        facts = self._of("party")
        shown, blanks = [], 0
        for fact in facts:
            if not isinstance(fact.value, PartyRecord):
                continue
            value = fact.value
            if value.name is None:
                blanks += 1
            role = value.role or next(iter(value.aliases), None)
            name = value.name or "(name left blank)"
            shown.append(f"{name} ({role})" if role and role != value.name else name)
        if not shown:
            return Cell()
        why = []
        if len(shown) == 1:
            why.append("only one party was found")
        if len(shown) > _MOST_NAMED:
            shown[_MOST_NAMED:] = [f"and {len(shown) - _MOST_NAMED} more"]
            why.append("a long list of parties is often incomplete")
        if any(fact.provenance.rule_id in _DOUBTED_PARTY for fact in facts):
            why.append("a party was found by the model alone")
        cell = self._cell("; ".join(shown), facts[:_MOST_NAMED], why)
        if blanks == len(facts):
            return replace(cell, state="blank", why=("the names are left blank",))
        return replace(cell, state="check") if blanks else cell

    def title(self) -> Cell:
        for fact in self._of("contract.title"):
            if isinstance(fact.value, TextValue):
                return self._cell(fact.value.normalized, [fact])
        return Cell()

    def law(self) -> Cell:
        facts = []
        named: dict[str, str] = {}  # "Spanish law" and "the laws of Spain" are one
        for fact in self._of("contract.law"):
            if isinstance(fact.value, LawValue):
                facts.append(fact)
                name, code = fact.value.name, fact.value.code
                if name:
                    named.setdefault(code or name, f"{name} ({code})" if code else name)
        shown = list(named.values())
        if not facts:
            return Cell()
        if not shown:
            return replace(self._cell(_LEFT_BLANK, facts), state="blank")
        why = ["the contract names several laws; see which applies"] if len(shown) > 1 else []
        return self._cell("; ".join(shown), facts, why)

    def end(self) -> Cell:
        """Return when the first term ends. Without a day, say what the contract says instead."""
        fact = self._end
        if fact is None or not isinstance(fact.value, EndValue):
            return Cell()
        value, why = fact.value, []
        if doubt := fact.attribute("doubt"):
            why.append(str(doubt))
        if fact.alternatives:
            endings = [
                show_date(v.date)
                for v in (value, *fact.alternatives)
                if isinstance(v, EndValue) and v.date
            ]
            shown = " or ".join(endings) if len(endings) > 1 else "Check the date order"
            return self._cell(shown, [fact], why)
        if value.outcome == "blank":
            return replace(self._cell(_LEFT_BLANK, [fact]), state="blank")
        if value.outcome == "open":
            return self._cell("No fixed end", [fact], why)
        if value.date is not None:
            day = _iso(value.date)
            if day is None:
                why.append("the date is incomplete")
            return self._cell(show_date(value.date), [fact], why, day=day)
        if value.length is not None:
            if why:
                return self._cell("Check the term length", [fact], why)
            if value.start is not None:
                why.append("the end date could not be calculated")
            else:
                why.append("the day from which the term is counted was not found")
            return self._cell(f"After {show_length(value.length)}", [fact], why)
        return self._cell("On an event, see quote", [fact], why)

    def renewal(self) -> Cell:
        fact = self._renewal
        if fact is None or not isinstance(fact.value, RenewalValue):
            return Cell()
        shown = _RENEWS[fact.value.how]
        if doubt := fact.attribute("doubt"):
            return self._cell(f"{shown}, check the length", [fact], [str(doubt)])
        if limit := renewal_limit_text(fact):
            shown += f", {limit}"
        if fact.value.length is not None:
            each = " each time" if fact.value.repeats else ""
            shown = f"{shown}, {show_length(fact.value.length)}{each}"
        return self._cell(shown, [fact])

    def notice(self) -> Cell:
        fact = self._notice_to_stop
        if fact is None:
            return Cell()
        renewal = self._renewal.value if self._renewal else None
        asked = isinstance(renewal, RenewalValue) and renewal.how in _ASKED
        purpose = ", to ask for a renewal" if asked else ""
        if doubt := fact.attribute("doubt"):
            return self._cell(f"Check the notice period{purpose}", [fact], [str(doubt)])
        if not isinstance(fact.value, DurationValue):
            return Cell()
        shown = f"{notice_text(fact)} before the end{purpose}"
        if date_doubt := fact.attribute("date_doubt"):
            return self._cell(shown, [fact], [str(date_doubt)])
        first = fact.attribute("first_day_to_renew" if asked else "first_day")
        last = fact.attribute("last_day_to_renew" if asked else "last_day")
        if isinstance(first, str) and isinstance(last, str):
            shown += f" ({first} through {last})"
        return self._cell(shown, [fact])

    @property
    def _end(self) -> Fact | None:
        return next(iter(self._of("contract.end")), None)

    @property
    def _renewal(self) -> Fact | None:
        return next(iter(self._of("contract.renewal")), None)

    @property
    def _notice_to_stop(self) -> Fact | None:
        return next(iter(self._of("contract.renewal_notice")), None)

    def made(self) -> Cell:
        facts = self._of("date.agreement")
        cell = self._day(facts)
        if cell.state == "found" and facts[0].attribute("signed"):
            return replace(cell, state="check", why=("it is only the last date by a signature",))
        return cell

    def start(self) -> Cell:
        if facts := self._of("date.effective"):
            return self._day(facts)
        same = [f for f in self._of("date.agreement") if f.attribute("effective")]
        return self._day(same)

    def _day(self, facts: list[Fact]) -> Cell:
        """Return the first date. Others that differ from it are a doubt."""
        if not facts:
            return Cell()
        dated = [f for f in facts if isinstance(f.value, DateValue)]
        if not dated:
            return replace(self._cell(_BLANK_DATE, facts[:1]), state="blank")
        first, why = dated[0], []
        assert isinstance(first.value, DateValue)  # noqa: S101 - chosen above
        for other in first.alternatives:
            if isinstance(other, DateValue):
                why.append(f"{first.text} could also be {show_date(other)}")
        others = {show_date(f.value) for f in dated if isinstance(f.value, DateValue)}
        others.discard(show_date(first.value))
        if others:
            why.append(f"the contract also gives {', '.join(sorted(others))}")
        shown, day = show_date(first.value), _iso(first.value)
        if day is None:
            why.append("the date is incomplete")
        return self._cell(shown, dated if others else dated[:1], why, day=day)

    def exit(self) -> Cell:
        rights = list(find_exits(self.text, self.sentences))
        if not rights:
            return Cell()
        shown: dict[str, None] = {}
        for right in rights:
            who = "Either party" if right.either else self._who(right)
            shown.setdefault(f"{who}, {self._notice(right.span)}")
        why = []
        if not any(right.sure for right in rights):
            why.append("the contract names no reason but does not say that none is needed")
        sources = tuple(self.source(r.span.start, r.span.end) for r in rights[:_MOST_AMOUNTS])
        state: State = "check" if why else "found"
        return Cell("; ".join(list(shown)[:_MOST_AMOUNTS]), state, tuple(why), sources)

    def _who(self, right: Exit) -> str:
        """Return the party that the sentence names first, with those joined to it by "or"."""
        start = right.lead.start if right.lead else right.span.start
        words = self.text[start : right.span.end]
        places: list[tuple[int, int, str]] = []
        for fact in self._of("party"):
            if not isinstance(fact.value, PartyRecord):
                continue
            value = fact.value
            called = value.role or next(iter(value.aliases), None)
            for name in (value.role, *value.aliases, *value.short_names, value.name):
                if not name or len(name) < _SHORTEST_NAME:
                    continue
                for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", words):
                    places.append((match.start(), -match.end(), called or name))
        if not places:
            return "See quote"
        places.sort()
        named, end = [places[0][2]], -places[0][1]
        for begin, stop, name in places[1:]:
            # "terminated by Transporter or Shipper" names both.
            if begin >= end and _JOINED.fullmatch(words[end:begin]) and name not in named:
                named.append(name)
                end = -stop
        return " or ".join(named)

    def _notice(self, span: Span) -> str:
        """Return the period next to the word "notice" in a sentence."""
        if re.search(r"\bimmediate(?:ly)?\b", self.text[span.start : span.end], re.IGNORECASE):
            instead = "at once"
        else:
            instead = "length of notice not read"
        best: tuple[int, str] | None = None
        for fact in self._of("duration"):
            if not span.contains(fact.span) or not isinstance(fact.value, DurationValue):
                continue
            near = self.text[max(span.start, fact.start - 90) : min(span.end, fact.end + 60)]
            if at := re.search(r"\bnoti(?:ce|f)", near, re.IGNORECASE):
                place = (at.start(), show_length(fact.value))
                best = min(best, place) if best else place
        if best is None:
            return instead
        return _with_notice(best[1])

    def _rules(self, kind: str, say: Callable[[object], str | None], *why: str) -> Cell:
        """Return what every sentence with such a rule says, each wording once."""
        shown: dict[str, Fact] = {}
        for fact in self._of(kind):
            if words := say(fact.value):
                shown.setdefault(words, fact)
        if not shown:
            return Cell()
        # "One side" says nothing next to "One side, 2 years after the end".
        full = [w for w in shown if not any(other.startswith(f"{w},") for other in shown)]
        named = full[:_MOST_AMOUNTS]
        if len(full) > len(named):
            named.append(f"and {len(full) - len(named)} more")
        return self._cell("; ".join(named), list(shown.values())[:_MOST_NAMED], why)

    def payment(self) -> Cell:
        """Return when an ordinary bill must be paid, before any special payment."""
        ranked = []
        for fact in self._of("deadline"):
            value = fact.value
            if not isinstance(value, DeadlineRule) or value.role != "payment":
                continue
            quote = self.source(fact.start, fact.end).quote
            score = 3 * bool(_INVOICE.search(quote)) + 2 * bool(_FEE.search(quote))
            score -= 3 * bool(_SIDE_PAYMENT.search(quote))
            score -= 1 if value.offset is None else 0
            ranked.append((-score, fact.start, fact))
        for fact in self._of("recurrence", "period.event"):
            if fact.attribute("role") != "payment":
                continue
            sentence = self.source(fact.start, fact.end)
            score = 2 * bool(_FEE.search(sentence.quote))
            score -= 3 * bool(_SIDE_PAYMENT.search(sentence.quote))
            near = self.text[max(sentence.start, fact.start - 25) : fact.start]
            # "accrued daily and paid monthly": the time that stands beside the paying.
            score += 1 if _PAID.search(near) else -1
            ranked.append((-score, fact.start, fact))
        if not ranked:
            return Cell()
        score, _, best = min(ranked, key=lambda item: item[:2])
        why = [] if score <= _CLEARLY_THE_PRICE else [_OTHER_PAYMENT]
        return self._cell(_one_line(best.text), [best], why)

    def cap(self) -> Cell:
        facts: list[Fact] = []
        shown: dict[str, None] = {}
        why = []
        for fact in self._of("payment.cap"):
            term = fact.value
            if not isinstance(term, MoneyTerm) or term.purpose != "liability":
                continue
            facts.append(fact)
            shown.setdefault(self._cap_words(fact, term))
            if term.issues:
                why.append("part of the limit was not read")
        if not facts:
            return Cell()
        if len(shown) > 1:
            why.append("there are several limits; see which applies")
        cell = self._cell("; ".join(list(shown)[:_MOST_AMOUNTS]), facts[:_MOST_AMOUNTS], why)
        if list(shown) == [_LEFT_BLANK]:
            return replace(cell, state="blank", why=("the figure is left blank or taken out",))
        return cell

    def _cap_words(self, fact: Fact, term: MoneyTerm) -> str:
        if isinstance(term.formula, Const):
            return str(term.formula.quantity)
        words = _one_line(fact.text)
        if not re.search(r"[A-Za-z0-9]{2}", _BLANK.sub("", words)):
            return _LEFT_BLANK
        return words.lower() if words.isupper() else words

    def amounts(self) -> dict[str, Cell]:
        found = self._amounts()
        if not found:
            return {}
        biggest: dict[tuple[str | None, Decimal, str | None], _Amount] = {}
        # A sum per hour says less than a sum of money, however large.
        for item in sorted(found, key=lambda a: (a.per is not None, -a.money.amount, a.fact.start)):
            biggest.setdefault((item.money.currency, item.money.amount, item.per), item)
        top = list(biggest.values())
        first = top[0]
        why = []
        if len({item.money.currency for item in top[:_MOST_AMOUNTS]}) > 1:
            why.append("there are several currencies; the largest number is shown")
        largest = self._cell(f"{first.money.amount:,f}", [first.fact], why)
        currency = self._cell(
            first.money.currency or "not stated",
            [first.fact],
            ["the contract does not say which country's money this is"]
            if first.fact.attribute("currency_basis") == "assumed" or not first.money.currency
            else (),
        )
        shown = [_show_amount(item) for item in top[:_MOST_AMOUNTS]]
        unsure = any(not item.sure for item in top[:_MOST_AMOUNTS])
        return {
            "largest": replace(largest, number=f"{first.money.amount:f}"),
            "currency": currency,
            "amounts": self._cell(
                "; ".join(shown),
                [item.fact for item in top[:_MOST_AMOUNTS]],
                ["what some of these are for is a guess"] if unsure else (),
            ),
        }

    def _amounts(self) -> list[_Amount]:
        """Return the sums that somebody may have to pay, with what each is for."""
        terms = [
            (e.start, e.end, e)
            for e in self.result.extractions
            if e.kind in ("payment.term", "payment.cap", "payment.floor")
            and isinstance(e.value, MoneyTerm)
        ]
        found = []
        for fact in self._of("money"):
            money = fact.value
            if not isinstance(money, MoneyValue) or not money.amount:
                continue
            purpose, sure = None, False
            for start, end, term in terms:
                if start <= fact.start and fact.end <= end:
                    assert isinstance(term.value, MoneyTerm)  # noqa: S101 - chosen above
                    purpose = term.value.purpose
                    percent = term.attribute("purpose_probability_percent")
                    sure = isinstance(percent, int) and percent >= _SURE_PURPOSE
                    break
            near = self.text[max(0, fact.start - 40) : fact.end + 40]
            if purpose in _NOT_THE_PRICE or _PAR_VALUE.search(near):
                continue
            per = fact.attribute("per")
            found.append(_Amount(fact, money, per if isinstance(per, str) else None, purpose, sure))
        return found

    # -- risks and gaps --------------------------------------------------------------

    def findings(self, review: Review) -> tuple[Finding, ...]:
        """Return the points of a review, the sure ones first."""
        return tuple(
            Finding(
                check=point.check,
                group=GROUPS[point.group],
                what=point.title,
                why=point.why,
                sure=point.sure,
                weight=point.weight,
                sources=tuple(self._quoted(q.start, q.end, q.clause) for q in point.quotes),
            )
            for point in review
        )

    def _quoted(self, start: int, end: int, clause: str) -> Source:
        quote = _one_line(self.text[start:end])
        if len(quote) > 2 * _LONGEST_QUOTE:
            quote = quote[: 2 * _LONGEST_QUOTE - 1] + "\u2026"
        return Source(start, end, quote, clause or None, self._page(start))

    # -- the calendar ----------------------------------------------------------------

    def dates(self) -> tuple[KeyDate, ...]:
        """Return the days on which something ends or falls due, as far as they are settled."""
        found: dict[tuple[str, str], KeyDate] = {}
        measured = [Span(f.start, f.end) for f in self._of("period.lookback", "period.event")]
        term = self._term_dates()
        end = self._end
        unsettled = end and end.attribute("doubt") and not self.end().day
        for fact in (end, self._notice_to_stop):
            if fact is None:
                continue
            # A generic timeline must not reintroduce a date withheld by the term reader.
            if (
                unsettled
                or fact.attribute("doubt")
                or any(item.source == self._sentence(fact) for item in term)
            ):
                measured.extend(Span(part.start, part.end) for part in fact.parts)
        for item in term:
            found.setdefault((item.what, item.day), item)
        for entry in timeline(self.text, day_first=self.day_first):
            place = Span(entry.start, entry.end)
            if entry.due is None or any(place.overlaps(span) for span in measured):
                continue
            words = _one_line(self.text[entry.start : entry.end])
            what = "Not before" if entry.meaning == "earliest" else "Due"
            day = entry.due.date.isoformat()[:10]
            source = self.source(entry.start, entry.end)
            item = KeyDate(f"{what}: {words}", day, entry.certain, entry.due.doubts, source)
            found.setdefault((item.what, day), item)
        return tuple(sorted(found.values(), key=lambda item: (item.day, item.what)))

    def _sentence(self, fact: Fact) -> Source:
        return self.source(fact.start, fact.end)

    def _term_dates(self) -> list[KeyDate]:
        """Return the end of the term, and the last day to stop its renewal or to ask for one."""
        fact = self._end
        cell = self.end()
        if fact is None or cell.day is None:
            return []
        renewal = self._renewal.value if self._renewal else None
        automatic = isinstance(renewal, RenewalValue) and renewal.how == "automatic"
        months = None
        if isinstance(renewal, RenewalValue) and automatic and renewal.length is not None:
            months = _months(renewal.length)
        repeats = months if isinstance(renewal, RenewalValue) and renewal.repeats else None
        allowed = self._renewal.attribute("max_renewals") if self._renewal else None
        limit = allowed if repeats and isinstance(allowed, int) else None
        why = cell.why if months or not automatic else (*cell.why, _NEXT_UNKNOWN)
        source = self._sentence(fact)
        what = "The term ends"
        if automatic and limit is None:
            what += ", and renews itself unless stopped"
        found = [KeyDate(what, cell.day, not why, why, source, repeats, max_repeats=limit)]
        if months and not repeats:
            why = (*cell.why, "only if the contract was renewed")
            with contextlib.suppress(ValueError):  # after the last year that a date can have
                later = add_months(date.fromisoformat(cell.day), months).isoformat()
                found.append(KeyDate("The renewed term ends", later, False, why, source))
        notice = self._notice_to_stop
        last = notice.attribute("last_day") if notice else None
        if notice and isinstance(last, str):
            why = (*cell.why, _WHEN_GIVEN)
            source = self._sentence(notice)
            stop = "Last day to stop the renewal"
            notice_months = None
            if repeats and isinstance(notice.value, DurationValue):
                # A calculated last day always uses a whole number of these units.
                notice_months = int(notice.value.count) * _UNIT_MONTHS.get(notice.value.unit, 0)
            # The last allowed term ends without another chance to opt out.
            stops = limit - 1 if limit is not None else None
            found.append(
                KeyDate(stop, last, False, why, source, repeats, cell.day, notice_months, stops)
            )
        ask = notice.attribute("last_day_to_renew") if notice else None
        if notice and isinstance(ask, str):
            why = (*cell.why, _WHEN_GIVEN)
            source = self._sentence(notice)
            found.append(KeyDate("Last day to ask for a renewal", ask, False, why, source))
        return found


_DOUBTED_PARTY: Final = frozenset({"model_only", "model-party"})
_TEXT_MISSING: Final = frozenset(
    {
        "pdf.no_text",
        "pdf.picture_not_read",
        "pdf.page_damaged",
        "pdf.page_gap",
        "pdf.unread_marks",
        "timeout",
    }
)
# Margin numbers and rows of dashes are no words of the contract.
_HARMLESS: Final = frozenset({"pdf.line_number_removed", "pdf.typed_rule_removed"})
_MOST_MONTHS: Final = 12 * 100
_UNIT_MONTHS: Final = {"year": 12, "quarter": 3, "month": 1}
_NEXT_UNKNOWN: Final = "it may have been renewed; for how long was not understood"
_WHEN_GIVEN: Final = "see how and when a notice counts as given"
_ASKED: Final = frozenset({"optional", "agreed"})
_RENEWS: Final = {
    "automatic": "Automatic unless stopped",
    "optional": "If a party chooses to",
    "agreed": "Only if both agree",
    "none": "No renewal",
}
_BLANK_DATE: Final = "(left blank)"
_LEFT_BLANK: Final = "(left blank)"
_SHORTEST_NAME: Final = 2


def show_date(value: DateValue) -> str:
    """Write a date as "17 December 2004", with only the parts that are known."""
    month = _MONTHS[value.month - 1] if value.month else None
    return " ".join(str(part) for part in (value.day, month, value.year) if part)


def show_length(value: DurationValue) -> str:
    """Write a length of time as "30 business days"."""
    return duration_text(value)


# The people who marked the test contracts saw no such rule in many of these places.
_OFTEN_WRONG: Final = "this is often found where there is no such promise; read the quote"
_SIDES: Final = {"both": "Both sides", "one": "One side"}
_NEW_OWNER: Final = {
    "ends": "it can end the contract",
    "transfer": "counts as a transfer or needs consent",
    "allowed": "allowed without consent",
    "notice": "the other side must be told",
    "payment": "something falls due",
    "defined": "only says what it means",
    "other": "see the quote",
}
_PEACE: Final = {
    "contest": "not to contest rights",
    "sue": "not to sue",
    "release": "claims given up",
}
_OWNED: Final = {
    "assigned": "Passes at once",
    "promised": "Must be passed on later",
    "for_hire": "Work made for hire",
    "owned": "Says whose it is",
}
_FIRST: Final = {
    "refusal": "Right of first refusal",
    "offer": "Must be offered first",
    "negotiation": "Right to negotiate first",
    "match": "Right to match an offer",
}
_POLICIES: Final = {
    "employers_liability": "employers' liability",
    "workers_compensation": "workers' compensation",
    "directors": "directors and officers",
}
_PASSING: Final = {"consent": "only with consent", "free": "freely", "barred": "not allowed"}
_CONTROL: Final = {
    "allowed": ", a sale of the business is allowed",
    "counts": ", a change of control counts too",
}
_ONLY_ONE: Final = {
    "rights": "Exclusive rights or role",
    "purchase": "Must buy from one source",
    "others": "No dealing with others",
}


def _with_notice(length: str) -> str:
    return f"{length}{"'" if length.endswith('s') else "'s"} notice"


def _assignment(value: object) -> str | None:
    if not isinstance(value, AssignmentValue):
        return None
    control = _CONTROL[value.change_of_control] if value.change_of_control else ""
    return f"{_SIDES[value.scope]}: {_PASSING[value.rule]}{control}"


def _exclusivity(value: object) -> str | None:
    return _ONLY_ONE[value.form] if isinstance(value, ExclusivityValue) else None


def _ban(value: object) -> str | None:
    if not isinstance(value, NonCompeteValue):
        return None
    return f"{_SIDES[value.scope]}{_lasting(value)}"


def _lasting(ban: NonCompeteValue | NonSolicitValue) -> str:
    length = f", {show_length(ban.length)}" if ban.length else ""
    after = (" after the end" if length else ", also after the end") if ban.after_end else ""
    return f"{length}{after}"


def _solicit(value: object) -> str | None:
    if not isinstance(value, NonSolicitValue):
        return None
    whom = f", {' and '.join(value.whom)}" if value.whom else ""
    return f"{_SIDES[value.scope]}{whom}{_lasting(value)}"


def _new_owner(value: object) -> str | None:
    if not isinstance(value, ChangeOfControlValue):
        return None
    return f"{_SIDES[value.scope]}: {_NEW_OWNER[value.effect]}"


def _no_challenge(value: object) -> str | None:
    if not isinstance(value, NoChallengeValue):
        return None
    after = ", also after the end" if value.after_end else ""
    return f"{_SIDES[value.scope]}: {_PEACE[value.form]}{after}"


def _insurance(value: object) -> str | None:
    if not isinstance(value, InsuranceValue):
        return None
    kinds = "".join(f", {_POLICIES.get(kind, kind.replace('_', ' '))}" for kind in value.covers)
    named = ", somebody else named on the policy" if value.additional_insured else ""
    return f"{_SIDES[value.scope]}{kinds}{named}"


def _ownership(value: object) -> str | None:
    return _OWNED[value.how] if isinstance(value, OwnershipValue) else None


def _refusal(value: object) -> str | None:
    if not isinstance(value, FirstRefusalValue):
        return None
    return f"{_FIRST[value.form]}{f', {show_length(value.length)}' if value.length else ''}"


def _warranty(value: object) -> str | None:
    return show_length(value) if isinstance(value, DurationValue) else None


def _audit(value: object) -> str | None:
    if not isinstance(value, AuditValue):
        return None
    shown = _SIDES[value.scope]
    if value.covers:
        shown += f", {' and '.join(value.covers)}"
    if value.notice:
        shown += f", {_with_notice(show_length(value.notice))}"
    if value.per_year:
        shown += f", {'once' if value.per_year == 1 else f'{value.per_year} times'} a year"
    return shown


def _exclusion(value: object) -> str | None:
    if not isinstance(value, LiabilityExclusion):
        return None
    losses = ", ".join(loss.replace("_", " ") for loss in value.losses)
    return f"{'For both sides' if value.scope == 'both' else 'For one side'}: {losses}"


def _months(value: DurationValue) -> int | None:
    """Return a length in months, when it is a whole number of them and a believable one."""
    scale = _UNIT_MONTHS.get(value.unit)
    if not scale or not Decimal("0.25") <= value.count <= _MOST_MONTHS:
        return None
    # A quarter-year is the smallest finite decimal fraction giving whole months.
    top, bottom = value.count.as_integer_ratio()
    months, rest = divmod(top * scale, bottom)
    return months if not rest and months <= _MOST_MONTHS else None


_MONTHS: Final = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def _iso(value: DateValue) -> str | None:
    if value.year is None or value.month is None or value.day is None:
        return None
    return f"{value.year:04}-{value.month:02}-{value.day:02}"


def _one_line(words: str) -> str:
    return " ".join(words.split())


def _show_amount(item: _Amount) -> str:
    shown = f"{item.money.currency or ''} {item.money.amount:,f}".strip()
    if item.per:
        shown = f"{shown} per {item.per}"
    purpose = item.purpose if item.purpose not in (None, "other") else None
    if purpose is None:
        return shown
    named = _PURPOSE_SHOWN.get(purpose, purpose.replace("_", " "))
    return f"{shown} ({named}{'' if item.sure else '?'})"


__all__ = ["KINDS", "READING_VERSION", "read_row", "show_date", "show_length"]

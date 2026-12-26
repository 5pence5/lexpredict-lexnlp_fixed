# SPDX-License-Identifier: MIT
"""What one contract gives: a cell for each column, each with the words it rests on.

Everything here turns into plain JSON and back, because finished rows are saved while a
long run is still going.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Final, Literal

from lexnext.extractors.deadlines.compute import add_months

type State = Literal["found", "check", "blank", "none"]
"""``found``; ``check``: found, with a doubt; ``blank``: left open in the text; ``none``."""
type RowStatus = Literal["read", "partly", "failed"]

STATES: Final[dict[State, str]] = {
    "found": "found",
    "check": "check this",
    "blank": "left blank in the contract",
    "none": "not found",
}


@dataclass(frozen=True, slots=True)
class Column:
    """One question that is asked of every contract."""

    key: str
    title: str
    width: int
    about: str
    """One sentence for the page that explains the columns."""


COLUMNS: Final = (
    Column("title", "Contract", 34, "The name the document gives itself."),
    Column("parties", "Parties", 44, "Who makes the contract, with the short name it gives them."),
    Column("date", "Date", 13, "The day the contract is made or dated."),
    Column("start", "Starts", 13, "The day it takes effect."),
    Column(
        "end",
        "Ends",
        15,
        "The last day of the first term. The page Dates counts on through renewals.",
    ),
    Column("renewal", "Renewal", 30, "Whether and for how long it is renewed."),
    Column(
        "notice",
        "Notice about renewal",
        26,
        "How long before the end to stop a renewal, or to ask.",
    ),
    Column("exit", "Ending it without a reason", 32, "Who may end it early, and the notice."),
    Column("law", "Governing law", 22, "The law that governs the contract."),
    Column("assignment", "Passing it on", 30, "Whether it can be passed to somebody else."),
    Column("exclusivity", "Exclusivity", 26, "Promises that somebody will be the only one."),
    Column("compete", "Ban on competing", 26, "Whom a ban binds, and for how long."),
    Column("control", "New owner", 28, "What happens when a party is sold or gets a new owner."),
    Column("audit", "Audit rights", 30, "Who may look at the other's records or premises."),
    Column("excluded", "Losses not covered", 34, "Types of loss that nobody can claim."),
    Column("insurance", "Insurance", 34, "Who must hold insurance, and of which types."),
    Column("ownership", "Who owns the work", 28, "Whether inventions and works pass to somebody."),
    Column("refusal", "First refusal", 26, "A right to be asked before anybody else."),
    Column("solicit", "Ban on poaching", 32, "Who may not hire away staff or take customers."),
    Column(
        "warranty", "Warranty period", 18, "How long goods, software or work are under warranty."
    ),
    Column("challenge", "Promise not to sue", 30, "Not to contest rights or sue, or a release."),
    Column("payment", "Time to pay", 34, "When invoices or fees must be paid."),
    Column("cap", "Limit on liability", 34, "The most a party can have to pay."),
    Column("largest", "Largest amount", 17, "The largest sum of money, leaving out insurance."),
    Column("currency", "Currency", 10, "The currency of the largest amount."),
    Column("amounts", "Main amounts", 40, "The largest sums, each with what it seems to be for."),
)
COLUMN_KEYS: Final = tuple(column.key for column in COLUMNS)


@dataclass(frozen=True, slots=True)
class Source:
    """The words of the contract that a value rests on."""

    start: int
    end: int
    quote: str
    """The literal text from ``start`` to ``end``, with single spaces."""
    clause: str | None = None
    page: int | None = None


@dataclass(frozen=True, slots=True)
class Cell:
    """One value for one contract."""

    shown: str = ""
    """The value in words. Empty when nothing was found."""
    state: State = "none"
    why: tuple[str, ...] = ()
    """What to check, or why there is no value."""
    sources: tuple[Source, ...] = ()
    day: str | None = None
    """The value as an ISO date, when it is one."""
    number: str | None = None
    """The value as an exact decimal, when it is one."""


@dataclass(frozen=True, slots=True)
class KeyDate:
    """A day on which something ends, falls due or must be decided."""

    what: str
    day: str
    certain: bool
    why: tuple[str, ...] = ()
    source: Source | None = None
    repeats: int | None = None
    """It comes back after this many months, because the contract renews itself."""
    ends: str | None = None
    """The end of the term that this day is counted back from."""
    notice_months: int | None = None
    """Whole months of notice before counting any extra days. Zero for days or weeks.

    The original cutoff and end fix the remaining days, including clear days.
    For months, only "more than" adds an extra day. Older rows did not distinguish
    a calendar month from 28 to 31 days.
    """
    max_repeats: int | None = None
    """How many times this date can move on. A final term has no new notice to give."""

    def __post_init__(self) -> None:
        months = self.notice_months
        limit = self.max_repeats
        if months is None and limit is None:
            return
        if not isinstance(self.repeats, int) or isinstance(self.repeats, bool) or self.repeats <= 0:
            raise ValueError("a repeating date needs a positive renewal interval")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0
        ):
            raise ValueError("a renewal limit must be a positive whole number")
        if months is None:
            return
        if not isinstance(months, int) or isinstance(months, bool):
            raise TypeError("expected a whole number of months")
        if self.ends is None:
            raise ValueError("a repeating notice needs a term end")
        end = date.fromisoformat(self.ends)
        if not 0 <= months <= (end.year - 1) * 12 + end.month - 1:
            raise ValueError("notice months out of range")
        days = (add_months(end, -months) - date.fromisoformat(self.day)).days
        if days < 0 or (months and days > 1):
            raise ValueError("notice period does not match the cutoff")


@dataclass(frozen=True, slots=True)
class Finding:
    """One risk or gap that is worth a person's attention."""

    check: str
    """The name of the check, one of ``lexnext.review.CHECKS``."""
    group: str
    what: str
    why: str
    sure: bool
    """False when it may well be nothing."""
    weight: int = 0
    """What to read first, from 0 to 100. It is no probability."""
    sources: tuple[Source, ...] = ()
    """Empty when the point is that something is missing."""


@dataclass(frozen=True, slots=True)
class Row:
    """Everything read from one file."""

    file: str
    """The path below the folder that was read, with forward slashes."""
    status: RowStatus
    cells: Mapping[str, Cell] = field(default_factory=dict)
    dates: tuple[KeyDate, ...] = ()
    problems: tuple[str, ...] = ()
    """What went wrong, or what may be missing."""
    same_as: str | None = None
    """An earlier file with exactly the same content."""
    findings: tuple[Finding, ...] | None = None
    """Risks and gaps, the most important first. ``None`` when nobody looked for them."""

    def cell(self, key: str) -> Cell:
        """Return the cell of a column, which is empty for a file that was not read."""
        return self.cells.get(key, _EMPTY)

    @property
    def to_check(self) -> int:
        """How many cells carry a doubt."""
        return sum(cell.state in ("check", "blank") for cell in self.cells.values())


_EMPTY: Final = Cell()


def row_to_json(row: Row) -> dict[str, Any]:
    """Return a row as plain JSON values. Empty fields are left out."""
    return {
        "file": row.file,
        "status": row.status,
        "cells": {key: _pack(cell) for key, cell in row.cells.items()},
        "dates": [_pack(item) for item in row.dates],
        "problems": list(row.problems),
        "same_as": row.same_as,
        "findings": None if row.findings is None else [_pack(item) for item in row.findings],
    }


def row_from_json(data: Mapping[str, Any]) -> Row:
    """Read a row back. Raises ``ValueError``, ``KeyError`` or ``TypeError`` for anything else."""
    if data["status"] not in ("read", "partly", "failed"):
        raise ValueError("unknown status")
    return Row(
        file=_text(data["file"]),
        status=data["status"],
        cells={key: _cell(value) for key, value in _mapping(data["cells"]).items()},
        dates=tuple(map(_key_date, _items(data["dates"]))),
        problems=tuple(map(_text, _items(data["problems"]))),
        same_as=_optional(data["same_as"], _text),
        findings=None
        if data["findings"] is None
        else tuple(map(_finding, _items(data["findings"]))),
    )


def _pack(item: Cell | KeyDate | Source | Finding) -> dict[str, Any]:
    packed: dict[str, Any] = {}
    for entry in fields(item):
        value = getattr(item, entry.name)
        if isinstance(value, Source):
            value = _pack(value)
        elif isinstance(value, tuple):
            value = [_pack(v) if isinstance(v, Source) else v for v in value]
        if value not in (None, "", []):
            packed[entry.name] = value
    return packed


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("expected text")
    return value


def _optional[T](value: object, read: Callable[[object], T]) -> T | None:
    return None if value is None else read(value)


def _mapping(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("expected an object")
    return value


def _items(value: object) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("expected a list")
    return value


def _integer(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("expected an integer")
    return value


def _flag(value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError("expected true or false")
    return value


def _day(value: object) -> str:
    text = _text(value)
    date.fromisoformat(text)
    return text


def _number(value: object) -> str:
    text = _text(value)
    try:
        if Decimal(text).is_finite():
            return text
    except InvalidOperation:
        pass
    raise ValueError("expected a finite decimal")


def _source(value: object) -> Source:
    data = _mapping(value)
    start, end = _integer(data.get("start", 0)), _integer(data["end"])
    if not 0 <= start <= end:
        raise ValueError("invalid source positions")
    return Source(
        start,
        end,
        _text(data.get("quote", "")),
        _optional(data.get("clause"), _text),
        _optional(data.get("page"), _integer),
    )


def _cell(value: object) -> Cell:
    data = _mapping(value)
    if data["state"] not in STATES:
        raise ValueError("unknown state")
    return Cell(
        shown=_text(data.get("shown", "")),
        state=data["state"],
        why=tuple(map(_text, _items(data.get("why", ())))),
        sources=tuple(map(_source, _items(data.get("sources", ())))),
        day=_optional(data.get("day"), _day),
        number=_optional(data.get("number"), _number),
    )


def _key_date(value: object) -> KeyDate:
    data = _mapping(value)
    repeats = _optional(data.get("repeats"), _integer)
    if repeats is not None and repeats <= 0:
        raise ValueError("a renewal interval must be positive")
    return KeyDate(
        notice_months=data.get("notice_months"),
        max_repeats=data.get("max_repeats"),
        what=_text(data["what"]),
        day=_day(data["day"]),
        certain=_flag(data.get("certain", False)),
        why=tuple(map(_text, _items(data.get("why", ())))),
        source=_source(data["source"]) if "source" in data else None,
        repeats=repeats,
        ends=_optional(data.get("ends"), _day),
    )


def _finding(value: object) -> Finding:
    data = _mapping(value)
    return Finding(
        check=_text(data["check"]),
        group=_text(data["group"]),
        what=_text(data["what"]),
        why=_text(data.get("why", "")),
        sure=_flag(data["sure"]),
        weight=_integer(data["weight"]),
        sources=tuple(map(_source, _items(data.get("sources", ())))),
    )


__all__ = [
    "COLUMNS",
    "COLUMN_KEYS",
    "STATES",
    "Cell",
    "Column",
    "Finding",
    "KeyDate",
    "Row",
    "RowStatus",
    "Source",
    "State",
    "row_from_json",
    "row_to_json",
]

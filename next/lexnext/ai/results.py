"""What asking returns. All positions are code points in the original text."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from lexnext.ai.fields import FieldValue
from lexnext.core.model import Issue, Span
from lexnext.core.values import ValueCodec

SCHEMA: Final = "answers/2"

type Status = Literal[
    "answered",
    "check_the_text",
    "left_blank",
    "not_found",
    "not_found_in_part_read",
    "conflict",
    "withheld",
    "failed",
]
"""``answered``
    There is an answer, and all of its quotes are in the document. Look at ``read_all``
    and at the issue ``withheld_in_part`` to see whether it may be incomplete.
``check_the_text``
    There is an answer and all of its quotes are in the document, but the two checks of
    whether they support it disagree, or a quote stands beside words that seem meant for an
    AI (issue ``speaks_to_ai``), or it quotes none of the facts that the library's own
    search picked (issue ``no_fact_agrees``). Read the quotes before you use it. An answer with
    this status is false in ``if answer:``.
``left_blank``
    The document has a place for it, but the place is empty, as in a form or template:
    "[insert date]". The quotes show where. Also false in ``if answer:``.
``not_found``
    The whole document was read and nothing was found.
``not_found_in_part_read``
    Nothing was found, but some of the document was not read.
``conflict``
    The document gives several different values. They are in ``alternatives``.
``withheld``
    The model gave an answer that failed the checks. It is not returned.
``failed``
    The model could not be used or its replies could not be read. ``issues`` says why.
"""

type Purpose = Literal["read", "correct", "again", "complete", "write", "combine", "judge", "blind"]
"""Why a request was sent. ``complete`` asks what an answer left out.
``write`` has the answer written again from the chosen sentences alone.
``judge`` and ``blind`` are the two checks of support."""

type Support = Literal["stated", "judged", "doubtful", "unchecked"]
"""How it was checked that the quotes say what the answer says.

``stated``
    By code: the quote itself states the value.
``judged``
    By a model, twice. Once it compared the answer with the quotes. Once it answered the
    question from the clause alone, without seeing the answer. Both times it agreed.
    Or by the ``check`` that was passed in.
``doubtful``
    Only one of those two agreed, or the ``check`` was not sure, or a quote stands beside
    words that seem meant for an AI.
``unchecked``
    Not checked. Only the quotes were.
"""


@dataclass(frozen=True, slots=True)
class Quote:
    """Words that stand in the document. ``text`` is always cut from the source."""

    start: int
    end: int
    text: str
    exact: bool
    """False when the model's copy differed in spacing or in the shape of quotes and dashes."""
    widened: bool
    """True when the model left out part of the sentence that could change the meaning."""
    places: int
    """How often these words occur in what the model was shown. The first place is given."""
    over_page_break: bool = False
    """True when a page number, running header or ruled line stands in the middle of
    ``text``, and the model left it out."""
    clause: str | None = None
    """The number of the clause it stands in, such as ``12.3``, read from the layout of the
    document by code. ``None`` when no number was found. It can be wrong in an odd layout."""

    @property
    def span(self) -> Span:
        """The position."""
        return Span(self.start, self.end)

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "exact": self.exact,
            "widened": self.widened,
            "places": self.places,
            "over_page_break": self.over_page_break,
            "clause": self.clause,
        }


@dataclass(frozen=True, slots=True)
class Statement:
    """One sentence of an answer with the quotes behind it."""

    text: str
    quotes: tuple[Quote, ...]
    support: Support

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {
            "text": self.text,
            "quotes": [q.to_dict() for q in self.quotes],
            "support": self.support,
        }


@dataclass(frozen=True, slots=True)
class Call:
    """A record of one request, for an audit trail. Holds no document text."""

    purpose: Purpose
    model: str
    host: str
    left_this_machine: bool
    characters: int
    """How much was sent."""
    request_sha256: str
    seconds: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {name: getattr(self, name) for name in self.__slots__}


@dataclass(frozen=True, slots=True)
class Unconfirmed:
    """A fact that another program found and no model confirmed.

    It can be wrong or beside the point, so say so wherever you show it.
    """

    kind: str
    start: int
    end: int
    text: str
    """Its words, as they stand in the document."""
    says: str | None = None
    """What it means, in the words of the program that found it."""
    clause: str | None = None

    @property
    def span(self) -> Span:
        """The position."""
        return Span(self.start, self.end)

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {name: getattr(self, name) for name in self.__slots__}


@dataclass(frozen=True, slots=True)
class Answer:
    """The answer to an open question."""

    question: str
    status: Status
    statements: tuple[Statement, ...]
    read: tuple[Span, ...]
    """Source spans read for this question, including successful follow-up readings."""
    read_all: bool
    """Whether these readings covered all the text apart from whitespace."""
    issues: tuple[Issue, ...]
    calls: tuple[Call, ...]
    document_sha256: str
    prompt_version: str
    unconfirmed: tuple[Unconfirmed, ...] = ()
    """The facts given as ``hints``, the best first, when there is no firm answer. Empty
    when the status is ``answered`` or ``left_blank``."""

    def __bool__(self) -> bool:
        return self.status == "answered"

    @property
    def text(self) -> str | None:
        """The answer in words, or ``None``."""
        return " ".join(s.text for s in self.statements) or None

    @property
    def quotes(self) -> tuple[Quote, ...]:
        """Every quote, once each."""
        return tuple(dict.fromkeys(q for s in self.statements for q in s.quotes))

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON. As confidential as the document."""
        return {
            "schema": SCHEMA,
            "offset_unit": "codepoint",
            "document_sha256": self.document_sha256,
            "prompt_version": self.prompt_version,
            "question": self.question,
            "status": self.status,
            "text": self.text,
            "statements": [s.to_dict() for s in self.statements],
            "unconfirmed": [u.to_dict() for u in self.unconfirmed],
            **_coverage(self),
        }

    def to_json(self) -> str:
        """Return JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


@dataclass(frozen=True, slots=True)
class Found:
    """One value of a field with the quotes behind it."""

    value: FieldValue
    quotes: tuple[Quote, ...]
    support: Support
    other_readings: tuple[FieldValue, ...] = ()
    """Other values the same words could mean, as with 01/03/2024 or a bare "$"."""
    position: Span | None = None
    """Where a ``text`` value itself stands."""

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {
            "value": _encode(self.value),
            "other_readings": [_encode(v) for v in self.other_readings],
            "position": [self.position.start, self.position.end] if self.position else None,
            "quotes": [q.to_dict() for q in self.quotes],
            "support": self.support,
        }


@dataclass(frozen=True, slots=True)
class FieldResult:
    """What was found for one field."""

    name: str
    status: Status
    found: tuple[Found, ...]
    """The value, or several for a field with ``many``."""
    alternatives: tuple[Found, ...]
    """Different values that are also in the document."""
    read: tuple[Span, ...]
    read_all: bool
    issues: tuple[Issue, ...]

    @property
    def value(self) -> FieldValue | None:
        """The value of a single field, or ``None``. Doubtful values are only in ``found``."""
        values = self.values
        return values[0] if len(self.found) == 1 and values else None

    @property
    def values(self) -> tuple[FieldValue, ...]:
        """All values that are not doubtful."""
        return tuple(f.value for f in self.found if f.support != "doubtful")

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON."""
        return {
            "name": self.name,
            "status": self.status,
            "found": [f.to_dict() for f in self.found],
            "alternatives": [f.to_dict() for f in self.alternatives],
            "read": [[s.start, s.end] for s in self.read],
            "read_all": self.read_all,
            "issues": [{"code": i.code, "message": i.message} for i in self.issues],
        }


@dataclass(frozen=True, slots=True)
class Filled(Mapping[str, FieldResult]):
    """The results of :func:`~lexnext.ai.fill`, by field name."""

    results: tuple[FieldResult, ...]
    calls: tuple[Call, ...]
    document_sha256: str
    prompt_version: str

    def __getitem__(self, name: str) -> FieldResult:
        for result in self.results:
            if result.name == name:
                return result
        raise KeyError(name)

    def __iter__(self) -> Iterator[str]:
        return (result.name for result in self.results)

    def __len__(self) -> int:
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        """Return a form for JSON. As confidential as the document."""
        return {
            "schema": SCHEMA,
            "offset_unit": "codepoint",
            "document_sha256": self.document_sha256,
            "prompt_version": self.prompt_version,
            "fields": [r.to_dict() for r in self.results],
            "calls": [c.to_dict() for c in self.calls],
        }

    def to_json(self) -> str:
        """Return JSON text."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


_CODEC: Final = ValueCodec()


def _encode(value: FieldValue) -> Any:
    return value if isinstance(value, (str, bool)) else _CODEC.encode(value)


def _coverage(answer: Answer) -> dict[str, Any]:
    return {
        "read": [[s.start, s.end] for s in answer.read],
        "read_all": answer.read_all,
        "issues": [{"code": i.code, "message": i.message} for i in answer.issues],
        "calls": [c.to_dict() for c in answer.calls],
    }

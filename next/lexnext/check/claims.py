"""Turn a find into a plain sentence, and cut out the text to read beside it."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final

from lexnext import DateValue, DurationValue, Extraction, MoneyValue, PercentValue, RangeValue, Span

type Find = Extraction[Any]

_BEFORE: Final = 600
_AFTER: Final = 350
_LONGEST: Final = 900
"""Characters read before a find, after it, and of the find itself."""
_LONG_PART: Final = 500
_BRIDGE: Final = 120
_CUT: Final = " [...] "
_NAMED: Final = 80
_TOGETHER: Final = 12
"""Finds that share one passage at most."""

_MONTHS: Final = (
    *("January", "February", "March", "April", "May", "June"),
    *("July", "August", "September", "October", "November", "December"),
)
_NORMS: Final = {
    "obligation": ("puts a duty on", "sets a duty"),
    "permission": ("gives a right or permission to", "gives a right or permission"),
    "prohibition": ("bans something for", "sets a ban"),
    "exemption": ("releases from a duty or liability", "releases someone from a duty or liability"),
}
_NOBODY: Final = re.compile(r"(neither|no|none)\s+(?:of\s+)?", re.IGNORECASE)
"""So that a ban on "neither party" is said to bind either party."""
_LIMITS: Final = {"max": "at most ", "min": "at least ", "exact": "exactly ", "prompt": "promptly "}
_ROLES: Final = {
    "performance": "doing something",
    "payment": "paying",
    "notice": "giving notice",
    "survival": "how long a duty lasts after the end",
    "cure": "putting a breach right",
    "lookback": "how far back something reaches",
}


@dataclass(frozen=True, slots=True)
class Claim:
    """One statement about a contract, and the words that should bear it out."""

    statement: str
    passage: str
    """The text around the find, with ``<<`` and ``>>`` around the words it rests on."""
    kind: str = "statement"


def _clean(text: str, longest: int = _LONG_PART) -> str:
    text = " ".join(text.split())
    return text if len(text) <= longest else text[:longest].rsplit(" ", 1)[0] + " ..."


def _number(value: object) -> str:
    text = format(value, "f") if hasattr(value, "is_finite") else str(value)
    return text.rstrip("0").rstrip(".") if "." in text else text


def describe(value: object) -> str | None:
    """Say a value in words, or return None when there is no plain way to say it."""
    match value:
        case MoneyValue():
            return f"{_number(value.amount)} {value.currency or '(currency not stated)'}"
        case PercentValue():
            return f"{_number(value.percent)} percent"
        case DurationValue():
            unit = f"business {value.unit}" if value.business else value.unit
            return f"{_number(value.count)} {unit}{'' if value.count == 1 else 's'}"
        case DateValue():
            month = _MONTHS[value.month - 1] if value.month else None
            return " ".join(str(x) for x in (value.day, month, value.year) if x)
        case RangeValue():
            low, high = describe(value.low), describe(value.high)
            return f"from {low or 'no lower limit'} to {high or 'no upper limit'}"
        case _:
            said = getattr(value, "normalized", None)
            return said if isinstance(said, str) else None


def _said(find: Find, role: str, text: str) -> list[str]:
    return [_clean(text[p.start : p.end]) for p in find.parts_of(role)]


def _norm(find: Find, text: str) -> str:
    named, unnamed = _NORMS[find.kind]
    actor = next(iter(_said(find, "actor", text)), None)
    subject = next(iter(_said(find, "subject", text)), "")
    does = [*_said(find, "trigger", text)[:1], "; ".join(_said(find, "action", text))]
    if actor and (nobody := _NOBODY.match(actor)):
        whom = ("either " if nobody[1].casefold() == "neither" else "every ") + actor[
            nobody.end() :
        ]
        out = f'This text {named} {whom}: "{" ".join([actor, *does])}".'
    elif actor:
        out = f'This text {named} {actor}: "{" ".join(does)}".'
    else:
        out = f'This text {unnamed}: "{" ".join([subject, *does]).strip()}".'
    if conditions := _said(find, "condition", text):
        out += f" Only if or when: {'; '.join(conditions)}."
    if exceptions := _said(find, "exception", text):
        out += f" Except: {'; '.join(exceptions)}."
    return out


def _deadline(find: Find, text: str) -> str:
    value: Any = find.value
    if value is None:
        return f'"{_clean(find.text)}" is a time limit.'
    event = next(iter(_said(find, "trigger", text)), None)
    length = describe(value.offset) if value.offset is not None else None
    limit = _LIMITS.get(value.limit, "")
    if value.relation == "notice":
        what = f"{limit}{length or ''} notice"
    else:
        what = f"{limit}{length + ' ' if length else ''}{value.relation}"
        what += f" {event or 'an event that is not named here'}"
    role = _ROLES.get(value.role, value.role)
    return f'"{_clean(find.text)}" is a time limit for {role}: {" ".join(what.split())}.'


def _party(find: Find, _text: str) -> str:
    value: Any = find.value
    name = value.name or _clean(find.text)
    out = f"{name} is a party to this contract"
    if value.role:
        out += f', called "{value.role}"'
    others = [x for x in value.aliases if x not in {value.role, value.name}]
    if others:
        out += f", also called {', '.join(others)}"
    return out + "."


def _definition(find: Find, text: str) -> str:
    out = f'This text defines the term "{_clean(find.text)}"'
    meaning = next(iter(_said(find, "meaning", text)), None)
    return f"{out}, in these words: {meaning}" if meaning else out + "."


def _reference(find: Find, text: str) -> str:
    said = next(iter(_said(find, "mention", text)), _clean(find.text))
    label = getattr(find.value, "label", "")
    target = f": {label}" if label else ""
    return (
        f'"{said}" points to a part of this same contract, not of a law or another paper{target}.'
    )


def _plain(noun: str) -> Callable[[Find, str], str]:
    def say(find: Find, _text: str) -> str:
        said = describe(find.value)
        if find.value is None:
            return f'"{_clean(find.text)}" is a blank to be filled in with {noun}.'
        return f'"{_clean(find.text)}" is {noun}: {said}.'

    return say


_WORDINGS: Final[dict[str, Callable[[Find, str], str]]] = {
    **dict.fromkeys(_NORMS, _norm),
    "deadline": _deadline,
    "party": _party,
    "term.definition": _definition,
    "reference.clause": _reference,
    "money": _plain("a sum of money"),
    "percent": _plain("a percentage"),
    "duration": _plain("a length of time"),
    "date": _plain("a calendar date"),
}

CHECKED_KINDS: Final = frozenset(_WORDINGS)
"""Kinds that can be put into a sentence. Sub-kinds, such as ``date.effective``, are not."""


def statement(find: Find, text: str) -> str | None:
    """Say in one sentence what a find claims. Return None for a kind without a wording."""
    say = _WORDINGS.get(find.kind)
    return say(find, text) if say else None


def _snap(text: str, start: int, end: int) -> Span:
    """Widen to whole words."""
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return Span(start, end)


def _cut(text: str, marks: Sequence[tuple[Span, str]], wanted: Iterable[Span]) -> str:
    """Return the wanted places, with each marked span inside ``<<`` + its label and ``>>``."""
    joined: list[Span] = []
    for span in sorted(_snap(text, x.start, x.end) for x in wanted):
        if joined and span.start <= joined[-1].end + _BRIDGE:
            joined[-1] = Span(joined[-1].start, max(joined[-1].end, span.end))
        else:
            joined.append(span)
    # At one place, marks close before others open, and the longest opens first.
    signs = sorted(
        [(m.end, 0, 0, ">>") for m, _ in marks]
        + [(m.start, 1, -m.end, f"<<{label}") for m, label in marks]
    )
    pieces = []
    for span in joined:
        piece, at = "", span.start
        for place, _, _, sign in signs:
            if span.start <= place <= span.end:
                piece += text[at:place] + sign
                at = place
        piece += text[at : span.end]
        pieces.append(re.sub(r"[^\S\n]+", " ", re.sub(r"\s*\n\s*", "\n", piece)).strip())
    return _CUT.join(pieces)


def _around(start: int, end: int, text: str) -> Span:
    return Span(max(0, start - _BEFORE), min(len(text), end + _AFTER))


def _far(others: Iterable[Span], text: str) -> list[Span]:
    return [
        Span(max(0, x.start - _BRIDGE), min(len(text), x.end, x.start + _LONG_PART)) for x in others
    ]


def passage(text: str, marked: Span, others: Iterable[Span] = ()) -> str:
    """Return the text around some words, which get ``<<`` and ``>>`` round them.

    ``others`` are places that must be readable too, such as the words that open a list.
    Where they are far away, ``[...]`` stands for what was left out.
    """
    marked = Span(marked.start, min(marked.end, marked.start + _LONGEST))
    return _cut(
        text, [(marked, "")], [_around(marked.start, marked.end, text), *_far(others, text)]
    )


def _places(find: Find) -> tuple[Span, list[Span]]:
    """Return the words a find rests on, and the other places to read."""
    marked = find.span
    if find.kind in _NORMS:
        marked = next((p.span for p in find.parts_of("trigger")), marked)
    if find.kind == "party":
        return marked, [p.span for p in find.parts if p.role in {"name", "role", "alias"}]
    return marked, [p.span for p in find.parts if p.role != "signatory"]


def claim(find: Find, text: str) -> Claim | None:
    """Return the claim a find makes about ``text``, or None for a kind without a wording."""
    said = statement(find, text)
    if said is None:
        return None
    marked, others = _places(find)
    return Claim(said, passage(text, marked, others), find.kind)


def marked_words(find: Find, text: str) -> str:
    """Return the start of the words a find rests on, to name them in a question."""
    marked, _ = _places(find)
    words = " ".join(text[marked.start : marked.end].split())
    return words if len(words) <= _NAMED else words[: _NAMED - 20].rsplit(" ", 1)[0] + " ..."


def shared_passages(finds: Sequence[Find], text: str) -> Iterator[tuple[list[int], str]]:
    """Group finds that stand close together, so that their clause is read once.

    Yields the places of the finds in ``finds``, and one passage for all of them, in which the
    words each one rests on are marked ``<<1:`` ... ``>>``, ``<<2:`` ... ``>>`` and so on.
    """
    places = []
    for find in finds:
        marked, others = _places(find)
        places.append((Span(marked.start, min(marked.end, marked.start + _LONGEST)), others))
    order = sorted(range(len(places)), key=lambda n: places[n][0])
    while order:
        first = places[order[0]][0].start
        near = [n for n in order[:_TOGETHER] if places[n][0].start < first + _LONGEST]
        order = order[len(near) :]
        marks = [(places[n][0], f"{i}:") for i, n in enumerate(near, 1)]
        wanted = [_around(first, max(m.end for m, _ in marks), text)]
        for n in near:
            wanted += _far(places[n][1], text)
        yield near, _cut(text, marks, wanted)
